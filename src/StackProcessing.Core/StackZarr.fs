// SPDX-License-Identifier: MPL-2.0
module internal StackZarr

open System
open System.Buffers
open System.IO
open System.Threading
open System.Threading.Tasks
open FSharp.Control
open SlimPipeline
open StackCore
open ZarrNET.Core
open ChunkProcessing

let access () =
    match Environment.GetEnvironmentVariable "STACKPROCESSING_ZARR" with
    | "net" -> None
    | null | ""
    | "chunkprocessing" -> Some ZarrAccess.Close
    | "sync" -> Some ZarrAccess.SyncAll
    | value -> invalidArg "STACKPROCESSING_ZARR" $"Unknown Zarr backend '{value}'."

let private extent (layout:ChunkLayout) (i,j,k) =
    let w,h,d = layout.VolumeSize
    let x,y,z = layout.ChunkSize
    min x (w - uint64 i*x), min y (h - uint64 j*y), min z (d - uint64 k*z)

let private setKey (key:uint64[]) (i,j,k) =
    key[2] <- uint64 k
    key[3] <- uint64 j
    key[4] <- uint64 i

// Edge blocks alone need packing. Neither the oversized rental tail nor
// padding outside the logical volume belongs to the downstream chunk.
let private edge (a:ZarrArray) (key:uint64[]) (located:LocatedChunk<'T>) writing =
    let w,h,d = located.Chunk.Size
    let x,y = a.Chunks[4],a.Chunks[3]
    let row = int w * sizeof<'T>
    let pitch = int x * sizeof<'T>
    let scratch = ArrayPool<byte>.Shared.Rent a.ChunkBytes
    try
        let full = scratch.AsSpan(0,a.ChunkBytes)
        if writing then
            // OmeZarrWriter creates numeric datasets with zero fill.
            full.Clear()
        else a.ReadChunkInto(key,full)
        for z in 0 .. int d - 1 do
            for j in 0 .. int h - 1 do
                let padded = full.Slice((z*int y+j)*pitch,row)
                let active = located.Chunk.Bytes.AsSpan((z*int h+j)*row,row)
                if writing then active.CopyTo padded else padded.CopyTo active
        if writing then a.WriteChunk(key,Span.op_Implicit full)
    finally ArrayPool<byte>.Shared.Return scratch

let private checkArray (a:ZarrArray) (layout:ChunkLayout) shape =
    let x,y,z = layout.ChunkSize
    if a.DataType <> layout.PixelType || a.Shape.ToArray() <> shape ||
       a.Chunks.ToArray() <> [|1UL;1UL;z;y;x|] then
        invalidOp "Unexpected Zarr dtype, shape or chunk grid. Expected scalar TCZYX with unit T and C chunks."

let private readBlock<'T when 'T:equality> (a:ZarrArray) layout key index =
    setKey key index
    let chunk = Chunk.create<'T> (extent layout index)
    try
        let located : LocatedChunk<'T> = { Index=index; Layout=layout; Chunk=chunk }
        if chunk.ByteLength = a.ChunkBytes then a.ReadChunkInto(key,chunk.Bytes.AsSpan(0,chunk.ByteLength))
        else edge a key located false
        located
    with _ ->
        Chunk.decRef chunk
        reraise()

let read<'T when 'T:equality> path (shape:uint64[]) (layout:ChunkLayout) t c (pl:Plan<unit,unit>) =
    use header = new ZarrArray(path)
    checkArray header layout shape
    let nx,ny,nz = layout.ChunkCounts
    let length = Checked.(*) (Checked.(*) (uint64 nx) (uint64 ny)) (uint64 nz)
    let w,h,d = layout.VolumeSize
    let x,y,z = layout.ChunkSize
    let bytes = uint64 header.ChunkBytes
    let peak = if w%x = 0UL && h%y = 0UL && d%z = 0UL then bytes else 2UL*bytes
    let apply _ (_:AsyncSeq<unit>) = asyncSeq {
        use a = new ZarrArray(path)
        checkArray a layout shape
        let key = [|uint64 t;uint64 c;0UL;0UL;0UL|]
        for k in 0 .. nz-1 do
            for j in 0 .. ny-1 do
                for i in 0 .. nx-1 do
                    yield readBlock<'T> a layout key (i,j,k)
    }
    let stage =
        Stage.fromAsyncSeqWithPipeProfile "readZarrLocatedChunks" apply Unit
            (ProfileTransition.create Unit Streaming)
            (StageMemoryModel.fromSinglePeak Source (fun _ -> peak)) (fun _ -> x*y*z)
    Plan.createWithOptimizer (Some stage) pl.memAvail peak (x*y*z) length pl.debug pl.optimize
    |> Plan.withRuntimeOptionsFrom pl
    |> Plan.withSourcePeek (SourcePeek.create "readZarrLocatedChunks" bytes (Some length)
        (Map.ofList ["kind","zarr-located-chunks"; "path",path; "pixelType",typeof<'T>.Name
                     "width",string w; "height",string h; "depth",string d
                     "chunkX",string x; "chunkY",string y; "chunkZ",string z]))

// Copy only the intersecting rows between a packed image and one physical tile.
let private rows writing itemBytes (tile:byte[]) tx ty tz (image:byte[]) w h iz x y count =
    let bytes = min tx (w-x) * itemBytes
    for z in 0 .. count-1 do
        for row in 0 .. min ty (h-y)-1 do
            let a = ((tz+z)*ty + row)*tx*itemBytes
            let b = (((iz+z)*h + y+row)*w + x)*itemBytes
            if writing then Buffer.BlockCopy(image,b,tile,a,bytes)
            else Buffer.BlockCopy(tile,a,image,b,bytes)

type Input =
    { Directory: string
      Shape: uint64[]
      Layout: ChunkLayout
      Time: int
      Channel: int }

let private workerLimit requested (array:ZarrArray) =
    let limit =
        if requested > 0 then requested
        elif array.Direct || array.ChunkBytes < 65536 || array.ChunkBytes > 8*1024*1024 then 1
        else 2
    min Environment.ProcessorCount limit

// Each lane owns its handle and coordinate array. Parallel.For joins all
// lanes on failure; no queue of images or per-key tasks survives a layer.
type private TileWorkers(first:ZarrArray, path, access, count, t, c, ct:CancellationToken) =
    let handles = ResizeArray<ZarrArray>()
    let keys = Array.init count (fun _ -> [|uint64 t;uint64 c;0UL;0UL;0UL|])
    let options = ParallelOptions(MaxDegreeOfParallelism=count, CancellationToken=ct)
    do
        handles.Add first
        try
            for _ in 2 .. count do
                ct.ThrowIfCancellationRequested()
                handles.Add(new ZarrArray(path,access))
        with _ ->
            for i in 1 .. handles.Count-1 do handles[i].Dispose()
            reraise()

    member _.Count = count
    member _.Run(nx,ny,k,transfer: int -> ZarrArray -> uint64[] -> int -> int -> unit) =
        let total = Checked.(*) nx ny
        let lane id (state:ParallelLoopState) =
            let a,key = handles[id],keys[id]
            let mutable pos = int64 id
            while pos < int64 total && (isNull state || not state.ShouldExitCurrentIteration) do
                ct.ThrowIfCancellationRequested()
                let i,j = int pos%nx,int pos/nx
                setKey key (i,j,k)
                transfer id a key i j
                pos <- pos+int64 count
        if count = 1 then lane 0 null
        else Parallel.For(0,count,options,Action<int,ParallelLoopState>(lane)) |> ignore

    interface IDisposable with
        member _.Dispose() =
            // The caller owns the first handle.
            for i in 1 .. handles.Count-1 do handles[i].Dispose()

let planes<'T when 'T:equality> (src:Input) name length (region:int -> int*int) maxDepth maxParallelChunks peek (pl:Plan<unit,unit>) =
    use header = new ZarrArray(src.Directory)
    checkArray header src.Layout src.Shape
    let w,h = int src.Shape[4], int src.Shape[3]
    let tx,ty,tz = int header.Chunks[4], int header.Chunks[3], int header.Chunks[2]
    let bytes = Checked.(*) (Checked.(*) w h) sizeof<'T>
    let blockBytes = header.ChunkBytes
    let nx,ny,_ = src.Layout.ChunkCounts
    // A small budget can require revisiting a tile instead of caching an entire layer.
    let scratch = if tx = w && ty = h && tz = 1 then 0UL else uint64 blockBytes
    let room = (max pl.memAvail scratch - scratch) / uint64 bytes
    let batch =
        if maxDepth = 1 then min (min length tz) (int (min (uint64 tz) (max 1UL room)))
        else 1
    let images = uint64 bytes * uint64 (max maxDepth batch)
    let available = (max pl.memAvail images - images) / uint64 blockBytes
    let workers = min (workerLimit maxParallelChunks header) (Checked.(*) nx ny)
    let workers = int (min (uint64 workers) (max 1UL available))
    let peak = images + uint64 workers * scratch
    let apply debug (_:AsyncSeq<unit>) = asyncSeq {
        let! ct = Async.CancellationToken
        use a = new ZarrArray(src.Directory)
        checkArray a src.Layout src.Shape
        use lanes = new TileWorkers(a,src.Directory,ZarrAccess.ReadOnly,workers,src.Time,src.Channel,ct)
        let tiles = Array.zeroCreate<byte[]> workers
        let pending = ResizeArray<Chunk<'T>>()
        let mutable sent = 0
        let load start n =
            let z0,depth = region start
            for _ in 1 .. n do
                pending.Add(Chunk.create<'T> (uint64 w,uint64 h,uint64 depth))
            let mutable offset = 0
            while offset < depth do
                let z = z0+offset
                let count = min (depth-offset) (tz - z%tz)
                lanes.Run(nx,ny,z/tz,fun lane reader key i j ->
                    if tx = w && ty = h && count = tz then
                        reader.ReadChunkInto(key,pending[0].Bytes.AsSpan(offset*bytes,blockBytes))
                    else
                        if isNull tiles[lane] then tiles[lane] <- ArrayPool<byte>.Shared.Rent blockBytes
                        let tile = tiles[lane]
                        reader.ReadChunkInto(key,tile.AsSpan(0,blockBytes))
                        for p in 0 .. n-1 do
                            let frame = if p = 0 then z else fst (region (start+p))
                            rows false sizeof<'T> tile tx ty (frame%tz) pending[p].Bytes w h offset (i*tx) (j*ty) count)
                offset <- offset + count
        try
            let mutable start = 0
            while start < length do
                // Group selected slices from one Z block, including strides and reverse ranges.
                let block = fst (region start) / tz
                let mutable n = 1
                while n < batch && start+n < length && fst (region (start+n))/tz = block do
                    n <- n+1
                if debug then printfn $"[{name}] Reading {n} item(s) at {start} from {src.Directory} with {workers} lane(s)"
                sent <- 0
                load start n
                while sent < n do
                    let chunk = pending[sent]
                    sent <- sent+1
                    yield chunk
                pending.Clear()
                start <- start+n
        finally
            for p in sent .. pending.Count-1 do Chunk.decRef pending[p]
            for tile in tiles do
                if not (isNull tile) then ArrayPool<byte>.Shared.Return tile
    }
    let memory = StageMemoryModel.fromSinglePeak Source (fun _ -> peak)
    let time = StageTimeCostModel.ioRead Source (Some $"{name}.{typeof<'T>.Name}") (fun _ -> uint64 bytes * uint64 maxDepth) (fun _ -> uint64 maxDepth)
    let stage =
        Stage.fromAsyncSeqWithPipeProfile name apply Unit (ProfileTransition.create Unit Streaming)
            memory (fun _ -> uint64 w * uint64 h * uint64 maxDepth)
        |> StackProcessingCost.withCostModel (StageCostModel.create memory time)
    Plan.createWithOptimizer (Some stage) pl.memAvail peak (uint64 w * uint64 h * uint64 maxDepth) (uint64 length) pl.debug pl.optimize
    |> Plan.withRuntimeOptionsFrom pl
    |> Plan.withSourcePeek peek

let private create path access compression name sx sy sz (layout:ChunkLayout) =
    let w,h,d = layout.VolumeSize
    let x,y,z = layout.ChunkSize
    let count n step =
        if n = 0UL || step = 0UL then invalidOp "Expected positive Zarr dimensions."
        Checked.int (1UL + (n-1UL)/step)
    if layout.ChunkCounts <> (count w x,count h y,count d z) then invalidOp "Invalid Zarr grid."
    let descriptor =
        BioImageDescriptor(Checked.int w,Checked.int h,ZCT(Checked.int d,1,1),
            Name=name, DataType=layout.PixelType, ChunkX=Checked.int x, ChunkY=Checked.int y,
            ChunkZ=Checked.int z, ChunkC=1, ChunkT=1, PhysicalSizeX=sx, PhysicalSizeY=sy,
            PhysicalSizeZ=sz, Compression=compression)
    let metadata = OmeZarrWriter.CreateAsync(path,descriptor,CancellationToken.None).GetAwaiter().GetResult()
    metadata.DisposeAsync().AsTask().GetAwaiter().GetResult()
    let a = new ZarrArray(Path.Combine(path,"0"),access)
    try
        // OmeZarrWriter limits X/Y blocks to the level dimensions.
        checkArray a {layout with ChunkSize=(min w x,min h y,z)} [|1UL;1UL;d;h;w|]
        a
    with _ ->
        a.Dispose()
        reraise()

let write<'T when 'T:equality> access compression path name sx sy sz dtype : Stage<LocatedChunk<'T>,unit> =
    let target = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path:string))
    let apply _ (input:AsyncSeq<LocatedChunk<'T>>) = asyncSeq {
        let temp = target + ".partial-" + Guid.NewGuid().ToString("N")
        let mutable state : (ChunkLayout * ZarrArray) option = None
        let mutable written = 0UL
        let key = Array.zeroCreate<uint64> 5
        let writeOne (located:LocatedChunk<'T>) =
            let layout = located.Layout
            let a =
                match state with
                | Some (first,a) when first = layout -> a
                | Some _ -> invalidOp "Zarr chunk layout changed."
                | None ->
                    if Directory.Exists target || File.Exists target then raise (IOException $"Existing Zarr output: {target}")
                    if layout.PixelType <> dtype || layout.Components <> 1u then invalidOp "Expected matching scalar Zarr blocks."
                    let a = create temp access compression name sx sy sz layout
                    state <- Some(layout,a)
                    a
            // The source is X-fastest. Require this order so duplicates and
            // missing keys are detectable without keeping a volume-sized set.
            let nx,ny,nz = layout.ChunkCounts
            let i,j,k = located.Index
            if i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ||
               (uint64 k * uint64 ny + uint64 j)*uint64 nx + uint64 i <> written ||
               located.Chunk.Size <> extent layout located.Index then
                invalidOp $"Invalid or out-of-order Zarr block {located.Index}."
            setKey key located.Index
            let w,h,d = located.Chunk.Size
            if uint64 located.Chunk.ByteLength <> w*h*d*uint64 sizeof<'T> then
                invalidOp "Incorrect active Zarr block length."
            if located.Chunk.ByteLength = a.ChunkBytes then
                a.WriteChunk(key,ReadOnlySpan<byte>(located.Chunk.Bytes,0,a.ChunkBytes))
            else edge a key located true
            written <- written + 1UL
        // Release synchronously, including failures before the first yield.
        let consume located =
            try writeOne located
            finally Chunk.decRef located.Chunk
        try
            try
                for located in input do
                    consume located
                    yield ()
                match state with
                | None -> invalidOp "Empty Zarr stream."
                | Some (layout,_) ->
                    let nx,ny,nz = layout.ChunkCounts
                    if written <> uint64 nx * uint64 ny * uint64 nz then invalidOp "Incomplete Zarr stream."
            finally
                state |> Option.iter (fun (_,a) -> a.Dispose())
            Directory.Move(temp,target)
        finally
            if Directory.Exists temp then Directory.Delete(temp,true)
    }
    Stage.fromAsyncSeqWithPipeProfile "writeZarrLocatedChunks" apply Streaming
        (ProfileTransition.create Streaming Streaming)
        (StageMemoryModel.fromSinglePeak Map (fun n -> n * uint64 sizeof<'T> * 2UL)) id

let writePlanes<'T when 'T:equality> access compression path name (depth:uint) cx cy cz sx sy sz dtype thick maxConcurrentWrites stageName : Stage<Chunk<'T>,unit> =
    let target = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path:string))
    let depth = Checked.int depth
    if depth <= 0 then invalidArg "depth" "Expected positive Zarr depth."
    let tx,ty,tz = Checked.int (max 1u cx), Checked.int (max 1u cy), Checked.int (max 1u cz)
    let apply debug (input:AsyncSeq<Chunk<'T>>) = asyncSeq {
        let! ct = Async.CancellationToken
        let temp = target + ".partial-" + Guid.NewGuid().ToString("N")
        let mutable handle : (ZarrArray * TileWorkers) option = None
        let pending = ResizeArray<byte[]>()
        let mutable written = 0
        let openArray w h =
            match handle with
            | Some (a,lanes) ->
                if uint64 w <> a.Shape[4] || uint64 h <> a.Shape[3] then invalidOp "Zarr plane size changed."
                a,lanes
            | None ->
                if Directory.Exists target || File.Exists target then raise (IOException $"Existing Zarr output: {target}")
                let layout : ChunkLayout =
                    { VolumeSize=uint64 w,uint64 h,uint64 depth
                      ChunkSize=uint64 tx,uint64 ty,uint64 tz
                      ChunkCounts=1+(w-1)/tx,1+(h-1)/ty,1+(depth-1)/tz
                      PixelType=dtype; Components=1u }
                let a = create temp access compression name sx sy sz layout
                try
                    let nx,ny,_ = layout.ChunkCounts
                    let workers = min (workerLimit maxConcurrentWrites a) (Checked.(*) nx ny)
                    let lanes = new TileWorkers(a,Path.Combine(temp,"0"),access,workers,0,0,ct)
                    handle <- Some (a,lanes)
                    a,lanes
                with _ ->
                    a.Dispose()
                    reraise()
        let consume (chunk:Chunk<'T>) =
            try
                let width,height,depthIn = chunk.Size
                let w,h,d = Checked.int width, Checked.int height, Checked.int depthIn
                if w <= 0 || h <= 0 || d <= 0 || (not thick && d <> 1) || d > depth-written then
                    invalidOp $"Invalid Zarr input size {chunk.Size} at plane {written}."
                let bytes = Checked.(*) (Checked.(*) w h) sizeof<'T>
                if chunk.ByteLength <> Checked.(*) bytes d then invalidOp "Incorrect active Zarr plane length."
                let a,lanes = openArray w h
                let tx,ty = int a.Chunks[4],int a.Chunks[3]
                let nx,ny = 1+(w-1)/tx,1+(h-1)/ty
                let mutable offset = 0
                while offset < d do
                    let local = written%tz
                    let count = min (d-offset) (tz-local)
                    let flush = local+count = tz || written+count = depth
                    if debug then printfn $"[{stageName}] Writing {count} planes at {written} to {target} with {lanes.Count} lane(s)"
                    let direct = tx = w && ty = h && count = tz
                    let complete = local = 0 && flush
                    // Complete layers reuse scratch by lane. Split layers retain
                    // one unfinished tile per key until all its planes arrive.
                    let slots = if direct then 0 elif complete then lanes.Count else nx*ny
                    while pending.Count < slots do
                        ct.ThrowIfCancellationRequested()
                        pending.Add(ArrayPool<byte>.Shared.Rent a.ChunkBytes)
                    lanes.Run(nx,ny,written/tz,fun lane writer key i j ->
                        if direct then
                            writer.WriteChunk(key,ReadOnlySpan<byte>(chunk.Bytes,offset*bytes,a.ChunkBytes))
                        else
                            let slot = if complete then lane else j*nx+i
                            let tile = pending[slot]
                            if local = 0 && (w-i*tx < tx || h-j*ty < ty || depth-written < tz) then
                                tile.AsSpan(0,a.ChunkBytes).Clear()
                            rows true sizeof<'T> tile tx ty local chunk.Bytes w h offset (i*tx) (j*ty) count
                            if flush then writer.WriteChunk(key,ReadOnlySpan<byte>(tile,0,a.ChunkBytes)))
                    if flush && pending.Count > lanes.Count then
                        for slot in lanes.Count .. pending.Count-1 do ArrayPool<byte>.Shared.Return pending[slot]
                        pending.RemoveRange(lanes.Count,pending.Count-lanes.Count)
                    offset <- offset+count
                    written <- written+count
            finally Chunk.decRef chunk
        try
            try
                for chunk in input do
                    consume chunk
                    yield ()
                if written <> depth then invalidOp $"Expected {depth} Zarr planes, received {written}."
            finally
                for tile in pending do ArrayPool<byte>.Shared.Return tile
                handle |> Option.iter (fun (a,lanes) ->
                    (lanes :> IDisposable).Dispose()
                    a.Dispose())
            ct.ThrowIfCancellationRequested()
            Directory.Move(temp,target)
        finally
            if Directory.Exists temp then Directory.Delete(temp,true)
    }
    let peak n = n * uint64 sizeof<'T> * (1UL + uint64 tz)
    Stage.fromAsyncSeqWithPipeProfile stageName apply Streaming (ProfileTransition.create Streaming Streaming)
        (StageMemoryModel.fromSinglePeak Map peak) id
