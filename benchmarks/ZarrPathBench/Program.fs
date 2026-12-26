// SPDX-License-Identifier: MPL-2.0
module ZarrPathBench

open System
open System.Diagnostics
open System.IO
open System.Runtime.InteropServices
open System.Security.Cryptography
open System.Threading
open SlimPipeline
open StackProcessing
open ZarrNET.Core.Zarr
open ZarrNET.Core.Zarr.Store
module Chunk = StackCore.Chunk

[<DllImport("libSystem.dylib")>]
extern int private getrusage(int who, [<Out>] int64[] usage)

let private peakRss () =
    if OperatingSystem.IsMacOS() then
        // Darwin: ru_maxrss is in bytes, following two 64-bit timeval pairs.
        let usage = Array.zeroCreate<int64> 32
        if getrusage(0,usage) <> 0 then failwith "getrusage failed"
        usage[4]
    else
        use p = Process.GetCurrentProcess()
        p.PeakWorkingSet64

let private init count bytes mapper =
    let stage = Stage.init "probe" (uint count) mapper
                    (ProfileTransition.create Unit Streaming) (fun _ -> bytes) (fun _ -> bytes)
    Plan.createWithOptimizer (Some stage) (1UL <<< 40) bytes bytes (uint64 count) false false

// Buffer-size control, following ChunkProcessing's storage benchmark.
// Keep Zarr.NET metadata, codecs and byte-array reads unchanged.
let private unbuffered root (inner:LocalFileSystemStore) =
    let path (key:string) =
        if Path.IsPathRooted key || key.Contains("..") then invalidArg "key" key
        Path.Combine(root,key)
    let options = FileOptions.Asynchronous ||| FileOptions.SequentialScan
    let write key (data:ReadOnlyMemory<byte>) ct = task {
        let file = path key
        Directory.CreateDirectory(Path.GetDirectoryName file) |> ignore
        use stream = new FileStream(file,FileMode.Create,FileAccess.Write,FileShare.None,1,options)
        do! stream.WriteAsync(data,ct)
    }
    { new IZarrStore with
        member _.ReadAsync(key,ct) = inner.ReadAsync(key,ct)
        member _.ReadAsync(key,destination:Memory<byte>,ct) = task {
            let file = path key
            if File.Exists file then
                let n = Checked.int (FileInfo(file).Length)
                use stream = new FileStream(file,FileMode.Open,FileAccess.Read,FileShare.Read,1,options)
                do! stream.ReadExactlyAsync(destination.Slice(0,n),ct)
                return Nullable n
            else return Nullable()
        }
        member _.WriteAsync(key,bytes:byte[],ct) : System.Threading.Tasks.Task = write key (ReadOnlyMemory<byte>(bytes)) ct
        member _.WriteAsync(key,data:ReadOnlyMemory<byte>,ct) : System.Threading.Tasks.Task = write key data ct
        member _.ExistsAsync(key,ct) = inner.ExistsAsync(key,ct)
        member _.ListAsync(prefix,ct) = inner.ListAsync(prefix,ct)
        member _.DeleteAsync(key,ct) = inner.DeleteAsync(key,ct)
        member _.DisposeAsync() = System.Threading.Tasks.ValueTask.CompletedTask }

[<AllowNullLiteral>]
type private Store(backend:string, path:string, layout:int64[], size:int, writing:bool) =
    let local = if backend = "net" || backend = "direct" then Some (new LocalFileSystemStore(path)) else None
    let array =
        local |> Option.map (fun store ->
            try
                let selected = if backend = "direct" then unbuffered path store else store :> IZarrStore
                let group = ZarrGroup.OpenRootAsync(selected,CancellationToken.None).GetAwaiter().GetResult()
                let a = group.OpenArrayAsync("0",CancellationToken.None).GetAwaiter().GetResult()
                let expected = if size = 1 then "uint8" else "uint16"
                if a.Metadata.Shape <> [|1L;1L;layout[0];layout[1];layout[2]|] ||
                   a.Metadata.ChunkShape <> [|1;1;int layout[3];int layout[4];int layout[5]|] ||
                   a.Metadata.DataType.TypeString <> expected then failwith "Unexpected array metadata"
                a
            with _ ->
                store.Dispose()
                reraise())
    let handle =
        if local.IsSome then None
        else
            let mode =
                if not writing then ChunkProcessing.ZarrAccess.ReadOnly
                elif backend = "close" then ChunkProcessing.ZarrAccess.Close
                else ChunkProcessing.ZarrAccess.SyncAll
            let a = new ChunkProcessing.ZarrArray(Path.Combine(path,"0"),mode)
            let expected = if size = 1 then "uint8" else "uint16"
            let dims offset = [|1UL;1UL;uint64 layout[offset];uint64 layout[offset+1];uint64 layout[offset+2]|]
            if a.Shape.ToArray() <> dims 0 || a.Chunks.ToArray() <> dims 3 || a.DataType <> expected then
                a.Dispose()
                failwith "Unexpected array metadata"
            Some a
    let nativeKey = Array.zeroCreate<uint64> 5
    member _.Transfer(key:int64[], data:byte[], length:int) =
        if length > data.Length || length <= 0 then failwith "Invalid byte length"
        match array with
        | Some a ->
            let task =
                if writing then a.WriteChunkDecodedAsync(key,ReadOnlyMemory<byte>(data,0,length),true,CancellationToken.None)
                else a.ReadChunkDecodedAsync(key,Memory<byte>(data,0,length),true,CancellationToken.None)
            task.GetAwaiter().GetResult()
        | None ->
            let a = handle.Value
            for i = 0 to 4 do nativeKey[i] <- uint64 key[i]
            if writing then a.WriteChunk(nativeKey,ReadOnlySpan<byte>(data,0,length))
            else a.ReadChunkInto(nativeKey,data.AsSpan(0,length))

    interface IDisposable with
        member _.Dispose() =
            local |> Option.iter (fun s -> s.Dispose())
            handle |> Option.iter (fun a -> a.Dispose())

let private pipelines (args:string[]) =
    let mode,input,output = args[1],args[2],args[3]
    let depth = uint args[4]
    let lanes = args[5..] |> Array.map int
    Environment.SetEnvironmentVariable("STACKPROCESSING_ZARR","chunkprocessing")
    let measure trial workers =
        let target = Path.Combine(output,string trial)
        Chunk.resetStats()
        let before = GC.GetTotalAllocatedBytes(true)
        let sw = Stopwatch.StartNew()
        let src = source (512UL <<< 20)
        let plan =
            match mode with
            | "slices" ->
                src |> readZarrRange<uint16> 0u 1 (depth-1u) input 0 0 0 0 workers
                >=> writeZarr target mode depth 128u 128u 8u 1.0 1.0 1.0 workers
            | "thick" ->
                src |> readZarrThick<uint16> 0u (depth-1u) 8u input 0 0 0 0 workers
                >=> writeZarrThick target mode depth 128u 128u 8u 1.0 1.0 1.0 workers
            | _ -> invalidArg "mode" mode
        plan |> sink
        sw.Stop()
        let stats = Chunk.stats()
        if stats.Live <> 0L || stats.Created <> stats.Released then failwith "Unbalanced pool"
        {| workers=workers; ms=sw.Elapsed.TotalMilliseconds; peak_bytes=stats.PeakLiveBytes
           allocated=GC.GetTotalAllocatedBytes(true)-before; rentals=stats.Created |}
    let passes = Array.mapi measure lanes
    printfn "%s" (System.Text.Json.JsonSerializer.Serialize {| passes=passes; rss=peakRss() |})
    0

let private blocks (args:string[]) =
    let backend,op = args[0],args[1]
    if not (List.contains backend ["net";"direct";"zarrs";"close"]) ||
       not (List.contains op ["read";"write";"copy";"threshold"]) then failwith "Unknown path"
    let layout = args[5..] |> Array.map int64
    if layout.Length <> 6 || Array.exists (fun n -> n < 1L || n > int64 Int32.MaxValue) layout then
        failwith "Expected positive ZYX shape and chunk size"
    let d,h,w = int layout[0],int layout[1],int layout[2]
    let bz,by,bx = int layout[3],int layout[4],int layout[5]
    let blocks n b = 1 + (n-1)/b
    let ny,nx = blocks h by, blocks w bx
    let count = Checked.(*) (blocks d bz) (Checked.(*) ny nx)
    let bytes = Checked.(*) 2 (Checked.(*) bz (Checked.(*) bx by))
    let template = if op = "write" then File.ReadAllBytes(Path.Combine(args[2],"..","template.bin")) else [||]
    if op = "write" && template.Length <> bytes then failwith "Incorrect template length"
    let execute trial (digest:IncrementalHash option) =
        use input = if op = "write" then null else new Store(backend,args[2],layout,2,false)
        use output =
            if op = "read" then null
            else new Store(backend,Path.Combine(args[3],string trial),layout,(if op = "threshold" then 1 else 2),true)
        let key = Array.zeroCreate<int64> 5
        let position i =
            key[2] <- int64 (i/nx/ny)
            key[3] <- int64 (i/nx%ny)
            key[4] <- int64 (i%nx)
        let mutable reads, writes, consumed = 0,0,0
        let plan = init count (uint64 bytes) (fun i ->
            let c = Chunk.create<uint16>(uint64 bx,uint64 by,uint64 bz)
            try
                if op = "write" then template.CopyTo(c.Bytes,0)
                else
                    position i
                    input.Transfer(key,c.Bytes,c.ByteLength)
                    reads <- reads + 1
                c
            with _ ->
                Chunk.decRef c
                reraise())
        let consume (c:StackCore.Chunk<'T>) =
            try
                position consumed
                if op <> "read" then
                    output.Transfer(key,c.Bytes,c.ByteLength)
                    writes <- writes + 1
                match digest with
                | None -> ()
                | Some hash ->
                    let rowBytes = 2 * min bx (w - int key[4]*bx)
                    for z in 0 .. min bz (d - int key[2]*bz) - 1 do
                        for y in 0 .. min by (h - int key[3]*by) - 1 do
                            hash.AppendData(c.Bytes,2*bx*(z*by+y),rowBytes)
                consumed <- consumed + 1
            finally Chunk.decRef c
        if op = "threshold" then plan >=> StackChunk.threshold 128.0 >=> Stage.ignore consume |> StackCore.sinkOp
        else plan >=> Stage.ignore consume |> StackCore.sinkOp
        if consumed <> count || reads <> (if op = "write" then 0 else count) ||
           writes <> (if op = "read" then 0 else count) then failwith "Incomplete run"
        reads,writes
    let measure trial =
        Chunk.resetStats()
        let allocated = GC.GetTotalAllocatedBytes(true)
        let timer = Stopwatch.StartNew()
        let reads,writes = execute trial None
        timer.Stop()
        let allocated = GC.GetTotalAllocatedBytes(true) - allocated
        let stats = Chunk.stats()
        if stats.Live <> 0L || stats.Created <> stats.Released then failwith "Unbalanced pool"
        {| ms=timer.Elapsed.TotalMilliseconds; allocated=allocated; reads=reads; writes=writes
           rentals=stats.Created; returns=stats.Released; peak_bytes=stats.PeakLiveBytes; peak_chunks=stats.PeakLive |}
    let passes = Array.init (int args[4]+1) measure
    let rss = peakRss()
    use hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
    if op = "read" then execute 0 (Some hash) |> ignore
    if (Chunk.stats()).Live <> 0L then failwith "Validation leak"
    let digest = if op = "read" then Convert.ToHexStringLower(hash.GetHashAndReset()) else null
    printfn "%s" (System.Text.Json.JsonSerializer.Serialize {| passes=passes; rss=rss; digest=digest |})
    0

[<EntryPoint>]
let main args =
    if args[0] = "pipeline" then pipelines args else blocks args
