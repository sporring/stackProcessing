// SPDX-License-Identifier: MPL-2.0
module internal ChunkCore.ChunkFft

open System
open System.Buffers
open System.Collections.Generic
open Chunk
open ChunkProcessing

let private invoke f = NativeKernels.invoke f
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

    member _.Slabs(inverse,planes:IReadOnlyList<Chunk<float32>>) =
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

let packedPlane (width,height,_) (depth:int) c : SpectralChunk =
    { LogicalSize=(width,height,uint64 depth)
      Layout=SpectralLayout.HermitianPackedComplex64Interleaved(0,width)
      Chunk=c }

// Direct calls borrow the source. Only consuming stages can elide the copy.
let inverseBorrowed (plan:XY) width input =
    let scratch = ChunkLayoutOps.copyChunk input
    try plan.Inverse(width,scratch)
    finally Chunk.decRef scratch

type Volume(packed) =
    let xy = new XY(packed)
    let z = new Z()
    let mutable disposed = false

    member _.Forward(input:IReadOnlyList<Chunk<float32>>,wrap) =
        ObjectDisposedException.ThrowIf(disposed,"FFT plan")
        ArgumentNullException.ThrowIfNull input
        let n = input.Count
        if n=0 then [||]
        else
            let size = input[0].Size
            let planes = Array.zeroCreate<Chunk<float32>> n
            try
                for i = 0 to n-1 do
                    if input[i].Size<>size then invalidArg "input" "Mixed FFT plane sizes."
                    planes[i] <- xy.Forward input[i]
                z.Slabs(false,planes)
                Array.map (wrap size n) planes
            with _ ->
                for c in planes do if not (isNull (box c)) then Chunk.decRef c
                reraise()

    member _.Inverse(input:IReadOnlyList<SpectralChunk>) =
        ObjectDisposedException.ThrowIf(disposed,"FFT plan")
        ArgumentNullException.ThrowIfNull input
        let n = input.Count
        let planes = Array.zeroCreate<Chunk<float32>> n
        try
            for i = 0 to n-1 do
                let s = input[i]
                if s.LogicalSize<>input[0].LogicalSize then invalidArg "input" "Mixed FFT shapes."
                validatePacked (uint64 n) s
                planes[i] <- ChunkLayoutOps.copyChunk s.Chunk
            if n>0 then
                let w,_,_ = input[0].LogicalSize
                z.Slabs(true,planes)
                for i = 0 to n-1 do
                    let spectrum = planes[i]
                    planes[i] <- xy.Inverse(int w,spectrum)
                    Chunk.decRef spectrum
            planes
        with _ ->
            for c in planes do if not (isNull (box c)) then Chunk.decRef c
            reraise()

    interface IDisposable with
        member _.Dispose() =
            disposed <- true
            (xy :> IDisposable).Dispose()
            (z :> IDisposable).Dispose()
