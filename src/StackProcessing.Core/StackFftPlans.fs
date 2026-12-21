// SPDX-License-Identifier: MPL-2.0
module internal StackFftPlans

open System
open System.Buffers
open System.Runtime.InteropServices
open FSharp.Control
open StackCore
open ChunkProcessing

type Backend = Fftw | RustZ | Rust

let backend () =
    match Environment.GetEnvironmentVariable "STACKPROCESSING_FFT" with
    | null | "" | "fftw" -> Fftw
    | "rust-z" -> RustZ
    | "rust" -> Rust
    | value -> invalidArg "STACKPROCESSING_FFT" $"Unknown FFT backend '{value}'. Expected fftw, rust-z or rust."

let private invoke f = ChunkCore.NativeKernels.invoke f
let private pool = ArrayPool<float32>.Shared

// One shape per lane. Replace the old plan on shape changes, including a short Z tail.
type private Workspace(consume:bool) =
    let mutable key = struct (0,0)
    let mutable plan = Unchecked.defaultof<FftPlan>
    let mutable scratch = Array.empty<float32>
    let clear () =
        if not (isNull plan) then plan.Dispose()
        if scratch.Length > 0 then pool.Return scratch
        scratch <- Array.empty
        plan <- null
    member _.Ensure(w,h,create:unit -> FftPlan) =
        if isNull plan || key <> struct (w,h) then
            clear()
            let next = create()
            try
                let inverse = if consume then next.ConsumeScratchLength else next.InverseScratchLength
                let n = max next.ForwardScratchLength inverse
                scratch <- pool.Rent n
                plan <- next
                key <- struct (w,h)
            with _ ->
                next.Dispose()
                reraise()
        plan
    member _.Scratch = scratch.AsSpan()
    interface IDisposable with member _.Dispose() = clear()

let private plane (c:Chunk<float32>) =
    let w,h,d = c.Size
    if w=0UL || h=0UL || d<>1UL || w>uint64 Int32.MaxValue/4UL/h || w*h*4UL<>uint64 c.ByteLength then
        invalidArg "input" "Expected one complete Float32 XY plane."
    int w,int h

let validatePacked (depth:uint64) (s:SpectralChunk) =
    let w,h,d = s.LogicalSize
    let sw,sh = plane s.Chunk
    if d<>depth || h<>uint64 sh || w=0UL || w>uint64 Int32.MaxValue ||
       s.Layout<>SpectralLayout.HermitianPackedComplex64Interleaved(0,w) || uint64 sw<>2UL*(w/2UL+1UL) then
        invalidArg "input" "Expected matching X-packed spectral planes and original logical dimensions."

// Transfers the caller's reference on success. A fan-out may still need the spectrum.
let exclusive (c:Chunk<float32>) =
    if lock c.RefCount (fun () -> c.RefCount.Value = 1) then c
    else
        let result = ChunkCore.ChunkFunctions.copyChunk c
        Chunk.decRef c
        result

let private destination size fill =
    let dst = Chunk.create<float32> size
    try
        fill dst
        dst
    with _ ->
        Chunk.decRef dst
        reraise()

type XY(packed:bool) =
    let work = new Workspace(packed)
    let ensure w h =
        work.Ensure(w,h,fun () -> if packed then FftPlan.RealXY(h,w) else FftPlan.ComplexXY(h,w))

    member _.Forward(src:Chunk<float32>) =
        let w,h = plane src
        let columns = if packed then w/2+1 else w
        if columns > Int32.MaxValue/8/h then invalidArg "input" "FFT output exceeds the chunk byte limit."
        let plan = ensure w h
        destination (2UL*uint64 columns,uint64 h,1UL) (fun dst ->
            invoke (fun () ->
                let data = Chunk.span dst
                if packed then
                    plan.ForwardInto(Span.op_Implicit (Chunk.span src),data,work.Scratch)
                else
                    let real = Chunk.span src
                    for i = 0 to real.Length-1 do
                        data[2*i] <- real[i]
                        data[2*i+1] <- 0.f
                    plan.ForwardInPlace(data,work.Scratch)))

    member _.Inverse(width:int,src:Chunk<float32>) =
        let sw,h = plane src
        if width<=0 || sw<>2*(if packed then width/2+1 else width) then
            invalidArg "src" "Invalid interleaved spectrum width."
        let plan = ensure width h
        destination (uint64 width,uint64 h,1UL) (fun dst ->
            invoke (fun () ->
                let data = Chunk.span src
                let real = Chunk.span dst
                if packed then plan.InverseConsume(data,real,work.Scratch)
                else
                    plan.InverseInPlace(data,work.Scratch)
                    for i = 0 to real.Length-1 do real[i] <- data[2*i]))

    interface IDisposable with member _.Dispose() = (work :> IDisposable).Dispose()

type Z() =
    let work = new Workspace(false)
    let mutable table = Array.empty<Plane>
    let mutable pins = Array.empty<byte>
    let ensure d = work.Ensure(1,d,fun () -> FftPlan.ComplexZ d)

    member _.Slabs(inverse,planes:ResizeArray<Chunk<float32>>) =
        let depth = planes.Count
        let plan = ensure depth
        let columns = planes[0].ByteLength / 8
        if table.Length < depth then table <- Array.zeroCreate depth
        let bytes = Native.PlaneWorkspaceBytes depth
        if pins.Length < bytes then pins <- Array.zeroCreate bytes
        try
            for i = 0 to depth-1 do
                let c = planes[i]
                table[i] <- Plane(uint64 i,c.Bytes,c.ByteLength)
            invoke (fun () ->
                let slabs = ReadOnlySpan<Plane>(table,0,depth)
                if inverse then plan.InverseZInPlace(slabs,columns,work.Scratch,pins.AsSpan())
                else plan.ForwardZInPlace(slabs,columns,work.Scratch,pins.AsSpan()))
        finally Array.Clear(table,0,depth)

    member _.Tile(inverse,depth,values:Span<float32>) =
        let plan = ensure depth
        if inverse then plan.InverseZInPlace(values,work.Scratch)
        else plan.ForwardZInPlace(values,work.Scratch)

    interface IDisposable with member _.Dispose() = (work :> IDisposable).Dispose()

// The IO layer supplies one active, full-depth tile, even for clipped edges.
type TileTransform(depth:int) =
    let rust = backend() <> Fftw
    let z = new Z()
    do if not rust then NativeSp.ensureAvailable()

    member _.Run(inverse:bool,w:int,h:int,owner:Array) =
        let n = Checked.(*) (Checked.(*) w h) (Checked.(*) 2 depth)
        if rust then
            invoke (fun () ->
                match owner with
                | :? (float32[]) as values -> z.Tile(inverse,depth,values.AsSpan(0,n))
                | :? (byte[]) as bytes ->
                    z.Tile(inverse,depth,MemoryMarshal.Cast<byte,float32>(bytes.AsSpan(0,Checked.(*) 4 n)))
                | _ -> invalidArg "owner" "Expected Float32 or byte tile storage.")
        else
            let handle = GCHandle.Alloc(owner,GCHandleType.Pinned)
            try
                NativeSp.fftwfComplexZInplace(handle.AddrOfPinnedObject(),w,h,depth,if inverse then 1 else 0)
                |> NativeSp.checkStatus "fftwf z complex tile"
            finally handle.Free()

    interface IDisposable with member _.Dispose() = (z :> IDisposable).Dispose()

let packedPlane (width,height,_) (depth:int) c : SpectralChunk =
    { LogicalSize=(width,height,uint64 depth)
      Layout=SpectralLayout.HermitianPackedComplex64Interleaved(0,width)
      Chunk=c }

// The array remains ours until each individual yield transfers its reference.
let transfer release (outputs:'T[]) = asyncSeq {
    let mutable i = 0
    try
        while i < outputs.Length do
            let item = outputs[i]
            i <- i+1
            yield item
    finally
        for j = i to outputs.Length-1 do release outputs[j]
}

let forward backend packed (length:int) wrap (input:AsyncSeq<Chunk<float32>>) = asyncSeq {
    use xy = new XY(packed)
    use z = new Z()
    let planes = ResizeArray<Chunk<float32>>(length)
    let mutable size = (0UL,0UL,0UL)
    let flush () = asyncSeq {
        let n = planes.Count
        z.Slabs(false,planes)
        for i = 0 to n-1 do
            let result = wrap size n planes[i]
            planes[i] <- Unchecked.defaultof<_>
            yield result
        planes.Clear()
    }
    let accept (c:Chunk<float32>) =
        try
            if planes.Count=0 then size <- c.Size
            elif c.Size<>size then invalidArg "input" "Mixed FFT plane sizes."
            let output =
                if backend=Rust then xy.Forward c
                elif packed then (ChunkCore.ChunkFunctions.fftRealXYFloat32ToHermitianPackedComplex64InterleavedChunk c).Chunk
                else ChunkCore.ChunkFunctions.fftXYFloat32ToComplex64InterleavedChunk c
            planes.Add output
        finally Chunk.decRef c
    try
        for c in input do
            accept c
            if planes.Count=length then yield! flush()
        if planes.Count>0 then yield! flush()
    finally
        for c in planes do if not (isNull (box c)) then Chunk.decRef c
}

let inverse backend (length:int) (input:AsyncSeq<SpectralChunk>) = asyncSeq {
    use xy = new XY(true)
    use z = new Z()
    let planes = ResizeArray<Chunk<float32>>(length)
    let mutable first = Unchecked.defaultof<SpectralChunk>
    let flush () = asyncSeq {
        let w,_,d = first.LogicalSize
        if d<>uint64 planes.Count then invalidArg "input" "Logical depth differs from FFT window."
        for i = 0 to planes.Count-1 do planes[i] <- exclusive planes[i]
        z.Slabs(true,planes)
        for i = 0 to planes.Count-1 do
            let c = planes[i]
            let result =
                if backend=Rust then xy.Inverse(int w,c)
                else ChunkCore.ChunkFunctions.invFftXYHermitianPackedComplex64InterleavedToFloat32Chunk (packedPlane first.LogicalSize 1 c)
            planes[i] <- Unchecked.defaultof<_>
            Chunk.decRef c
            yield result
        planes.Clear()
    }
    try
        for s in input do
            planes.Add s.Chunk
            if planes.Count=1 then first <- s
            if s.LogicalSize<>first.LogicalSize then invalidArg "input" "Mixed logical FFT shapes."
            let _,_,d = first.LogicalSize
            validatePacked d s
            if planes.Count=length then yield! flush()
        if planes.Count>0 then yield! flush()
    finally
        for c in planes do if not (isNull (box c)) then Chunk.decRef c
}
