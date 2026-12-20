// SPDX-License-Identifier: MPL-2.0
module internal KernelBackend

open System
open System.Threading
open System.Runtime.InteropServices
open StackCore
#if CHUNKPROCESSING
open ChunkProcessing
#endif

type Counters =
    { Calls: int64
      Unsupported: int64
      Unavailable: int64
      Errors: int64 }

let mutable private calls = 0L
let mutable private unsupported = 0L
let mutable private unavailable = 0L
let mutable private errors = 0L

let snapshot () =
    { Calls = Interlocked.Read(&calls)
      Unsupported = Interlocked.Read(&unsupported)
      Unavailable = Interlocked.Read(&unavailable)
      Errors = Interlocked.Read(&errors) }

[<Runtime.CompilerServices.MethodImpl(Runtime.CompilerServices.MethodImplOptions.NoInlining)>]
let private probe () =
#if CHUNKPROCESSING
    Native.IsAvailable
#else
    false
#endif

let private available () =
    try probe ()
    with
    | :? IO.FileNotFoundException | :? IO.FileLoadException | :? BadImageFormatException -> false

// Resolve at construction, before taking ownership of any stream elements.
let private selectChecked operation supported compatible =
    match Environment.GetEnvironmentVariable("STACKPROCESSING_BACKEND") with
    | null | "" | "stack" -> false
    | ("chunk" | "require") as mode ->
        if not supported then
            Interlocked.Increment(&unsupported) |> ignore
            let reason = $"ChunkProcessing does not support {operation}."
            if mode = "require" then raise (NotSupportedException reason)
            eprintfn "%s Using StackProcessing." reason
            false
        elif not (available ()) then
            Interlocked.Increment(&unavailable) |> ignore
            let reason = $"ChunkProcessing binding or native ABI v1 unavailable for {operation}."
            if mode = "require" then raise (PlatformNotSupportedException reason)
            eprintfn "%s Using StackProcessing." reason
            false
        elif not (compatible ()) then
            Interlocked.Increment(&unsupported) |> ignore
            let reason = $"Incompatible multiply-add rounding for {operation}."
            if mode = "require" then raise (NotSupportedException reason)
            eprintfn "%s Using StackProcessing." reason
            false
        else true
    | value -> invalidArg "STACKPROCESSING_BACKEND" $"Expected stack, chunk or require, got '{value}'."

let select operation supported = selectChecked operation supported (fun () -> true)

// Parameterless DSL stages are shared module values. Only resolve the
// backend when building their pipe, never while initializing the module.
let chooseMap (original: Stage<'T,'U>) (candidate: Stage<'T,'U>) =
    let build () =
        if select original.Name true then candidate.Build() else original.Build()
    { original with Build = build }

let nonempty name length =
    if length > 0 then true else select $"{name} empty input" false

let selectConvolution<'T> operation supported (uint16Compatible:Lazy<bool>) =
    selectChecked operation
        (supported && (typeof<'T> = typeof<float32> || typeof<'T> = typeof<uint16>))
        (fun () -> typeof<'T> <> typeof<uint16> || uint16Compatible.Value)

let selectAxis<'T> operation supported (compatible:Lazy<bool>) =
    selectChecked operation
        (supported && (typeof<'T> = typeof<float32> || typeof<'T> = typeof<uint16>))
        (fun () -> compatible.Value)

#if CHUNKPROCESSING
let private samples<'T when 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType>
    (bytes:byte[]) length =
    MemoryMarshal.Cast<byte,'T>(ReadOnlySpan<byte>(bytes,0,length))
#endif

// Resolve the overload and narrow the DSL level once, before the first chunk.
let thresholdInto<'T when 'T:equality> (level:double) : Chunk<'T> -> Chunk<byte> -> unit =
#if CHUNKPROCESSING
    let integer lo hi = Math.Clamp(Math.Ceiling level, lo, hi)
    if typeof<'T> = typeof<byte> then
        let t = byte (integer 0. 255.)
        fun src dst -> Native.ThresholdInto(samples<byte> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<sbyte> then
        let t = sbyte (integer (float SByte.MinValue) (float SByte.MaxValue))
        fun src dst -> Native.ThresholdInto(samples<sbyte> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<uint16> then
        let t = uint16 (integer 0. (float UInt16.MaxValue))
        fun src dst -> Native.ThresholdInto(samples<uint16> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<int16> then
        let t = int16 (integer (float Int16.MinValue) (float Int16.MaxValue))
        fun src dst -> Native.ThresholdInto(samples<int16> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<uint32> then
        let t = uint32 (integer 0. (float UInt32.MaxValue))
        fun src dst -> Native.ThresholdInto(samples<uint32> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<int32> then
        let t = int32 (integer (float Int32.MinValue) (float Int32.MaxValue))
        fun src dst -> Native.ThresholdInto(samples<int32> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<float32> then
        let t = float32 level
        fun src dst -> Native.ThresholdInto(samples<float32> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<double> then
        fun src dst -> Native.ThresholdInto(samples<double> src.Bytes src.ByteLength, level, Chunk.span dst)
    else invalidArg "T" "Unsupported threshold sample type."
#else
    invalidOp "No ChunkProcessing binding."
#endif

#if CHUNKPROCESSING
let private localPlanes (items:Chunk<'T>[]) =
    // The host window already includes physical zero planes. Rebase locally;
    // source indices may be sparse, absent or relative to a different stream.
    Array.init items.Length (fun i ->
        let c = items[i]
        Plane(uint64 i, c.Bytes, c.ByteLength))
#endif

let convolveInto (kx:int) (ky:int) (kz:int) (weights:float32[]) (items:Chunk<'T>[]) (dst:Chunk<'T>) : unit =
#if CHUNKPROCESSING
    let w,h,_ = dst.Size
    let planes = localPlanes items
    let active = dst.Bytes.AsSpan(0,dst.ByteLength)
    if typeof<'T> = typeof<uint16> then
        Native.ConvolvePlaneInto(uint64 kz,h,w,uint64 (kz/2), ReadOnlySpan<Plane>(planes),
            uint64 kz,uint64 ky,uint64 kx, ReadOnlySpan<float32>(weights),
            MemoryMarshal.Cast<byte,uint16>(active))
    elif typeof<'T> = typeof<float32> then
        Native.ConvolvePlaneInto(uint64 kz,h,w,uint64 (kz/2), ReadOnlySpan<Plane>(planes),
            uint64 kz,uint64 ky,uint64 kx, ReadOnlySpan<float32>(weights),
            MemoryMarshal.Cast<byte,float32>(active))
    else invalidArg "dst" "Expected a UInt16 or Float32 destination."
#else
    invalidOp "No ChunkProcessing binding."
#endif

let inline private compute size run =
    let dst = Chunk.create size
    try
        run dst
        Interlocked.Increment(&calls) |> ignore
        dst
    with _ ->
        Interlocked.Increment(&errors) |> ignore
        Chunk.decRef dst
        reraise()

let threshold<'T when 'T:equality> level =
    let run = thresholdInto<'T> level
    fun (src:Chunk<'T>) -> compute src.Size (run src)

let convolve kx ky kz weights (items:Chunk<'T>[]) =
    compute items[0].Size (convolveInto kx ky kz weights items)

type Direction = AlongX | AlongY | AlongZ

// Planning does not process a plane and must not inflate kernel call counts.
let planGaussianAxis (sigma:float) (width:uint option) : float32[] option =
#if CHUNKPROCESSING
    let pass = Native.PlanGaussianAxis(sigma, Option.toNullable width)
    if pass.IsIdentity then None else Some (pass.Taps.ToArray())
#else
    invalidOp "No ChunkProcessing binding."
#endif

let medianScratchLength (radius:int) : int =
#if CHUNKPROCESSING
    let struct (_,_,length) = Native.MedianRequirements(uint64 (2*radius+1),uint64 radius,uint radius)
    length
#else
    invalidOp "No ChunkProcessing binding."
#endif

let median scratchLength width height radius (items:Chunk<'T>[]) : Chunk<'T> =
    compute (uint64 width,uint64 height,1UL) (fun dst ->
#if CHUNKPROCESSING
        let shape = Shape3(uint64 items.Length,uint64 height,uint64 width)
        let planes = ReadOnlySpan<Plane>(localPlanes items)
        let z,r = uint64 radius,uint radius
        let output = dst.Bytes.AsSpan(0,dst.ByteLength)
        let scratchBytes = scratchLength * sizeof<'T>
        let pool = Buffers.ArrayPool<byte>.Shared
        let rental = pool.Rent scratchBytes
        try
            let work = rental.AsSpan(0,scratchBytes)
            if typeof<'T> = typeof<byte> then
                Native.MedianPlaneInto(shape,z,planes,r,output,work)
            elif typeof<'T> = typeof<uint16> then
                Native.MedianPlaneInto(shape,z,planes,r,MemoryMarshal.Cast<byte,uint16>(output),MemoryMarshal.Cast<byte,uint16>(work))
            elif typeof<'T> = typeof<int32> then
                Native.MedianPlaneInto(shape,z,planes,r,MemoryMarshal.Cast<byte,int32>(output),MemoryMarshal.Cast<byte,int32>(work))
            elif typeof<'T> = typeof<float32> then
                Native.MedianPlaneInto(shape,z,planes,r,MemoryMarshal.Cast<byte,float32>(output),MemoryMarshal.Cast<byte,float32>(work))
            else invalidArg "items" "Unsupported median type."
        finally pool.Return rental)
#else
        invalidOp "No ChunkProcessing binding.")
#endif

let axisPass direction (taps:float32[]) (items:Chunk<'T>[]) : Chunk<'T> =
    compute items[0].Size (fun dst ->
#if CHUNKPROCESSING
        let axis = match direction with AlongX -> Axis.X | AlongY -> Axis.Y | AlongZ -> Axis.Z
        let w,h,_ = dst.Size
        let depth,z = uint64 items.Length, uint64 (items.Length/2)
        let planes = ReadOnlySpan<Plane>(localPlanes items)
        let active = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'T> = typeof<uint16> then
            Native.ConvolveAxisPlaneInto(depth,h,w,z,planes,axis,ReadOnlySpan taps,MemoryMarshal.Cast<byte,uint16>(active))
        else
            Native.ConvolveAxisPlaneInto(depth,h,w,z,planes,axis,ReadOnlySpan taps,MemoryMarshal.Cast<byte,float32>(active)))
#else
        invalidOp "No ChunkProcessing binding.")
#endif

type ByteLogic = And | Or | Xor | Difference

#if CHUNKPROCESSING
let private readBytes (c:Chunk<byte>) = ReadOnlySpan<byte>(c.Bytes,0,c.ByteLength)
let private readFloats (c:Chunk<float32>) = Span<float32>.op_Implicit (Chunk.span c)
#endif

let logic op (a:Chunk<byte>) (b:Chunk<byte>) : Chunk<byte> =
    compute a.Size (fun dst ->
#if CHUNKPROCESSING
        let code =
            match op with
            | And -> Logic.And
            | Or -> Logic.Or
            | Xor -> Logic.Xor
            | Difference -> Logic.Difference
        Native.LogicInto(code, readBytes a, readBytes b, Chunk.span dst))
#else
        invalidOp "No ChunkProcessing binding.")
#endif

let maskNot (src:Chunk<byte>) : Chunk<byte> =
    compute src.Size (fun dst ->
#if CHUNKPROCESSING
        Native.NotInto(readBytes src, Chunk.span dst))
#else
        invalidOp "No ChunkProcessing binding.")
#endif

type ArithmeticOp = Plus | Minus | Times | Divide | Minimum | Maximum
type FloatOp =
    | Scalar of ArithmeticOp * bool * float32
    | Absolute | Root | Square | Logarithm
    | ShiftScale of float32 * float32
    | Clamp of float32 * float32
type Comparison = Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual

#if CHUNKPROCESSING
let private arithmetic = function
    | Plus -> Arithmetic.Add | Minus -> Arithmetic.Subtract
    | Times -> Arithmetic.Multiply | Divide -> Arithmetic.DivideIeee
    | Minimum -> Arithmetic.Minimum | Maximum -> Arithmetic.Maximum

#endif

let pointwise op (src:Chunk<float32>) : Chunk<float32> =
    compute src.Size (fun dst ->
#if CHUNKPROCESSING
        let x = readFloats src
        let y = Chunk.span dst
        match op with
        | Scalar (code,true,v) -> Native.ArithmeticInto(arithmetic code,v,x,y)
        | Scalar (code,false,v) -> Native.ArithmeticInto(arithmetic code,x,v,y)
        | Absolute -> Native.UnaryInto(Unary.Abs,x,y)
        | Root -> Native.UnaryInto(Unary.Sqrt,x,y)
        | Square -> Native.UnaryInto(Unary.Square,x,y)
        | Logarithm -> Native.UnaryInto(Unary.Log,x,y)
        | ShiftScale (s,k) -> Native.ShiftScaleInto(x,s,k,y)
        | Clamp (lo,hi) -> Native.ClampInto(x,lo,hi,y))
#else
        invalidOp "No ChunkProcessing binding.")
#endif

let pair op (a:Chunk<float32>) (b:Chunk<float32>) : Chunk<float32> =
    compute a.Size (fun dst ->
#if CHUNKPROCESSING
        Native.ArithmeticInto(arithmetic op,readFloats a,readFloats b,Chunk.span dst))
#else
        invalidOp "No ChunkProcessing binding.")
#endif

let comparePair op (a:Chunk<'T>) (b:Chunk<'T>) : Chunk<byte> =
    compute a.Size (fun dst ->
#if CHUNKPROCESSING
        let code =
            match op with
            | Equal -> Relation.Equal | NotEqual -> Relation.NotEqual
            | Less -> Relation.Less | LessEqual -> Relation.LessEqual
            | Greater -> Relation.Greater | GreaterEqual -> Relation.GreaterEqual
        if typeof<'T> = typeof<byte> then
            Native.CompareInto(code,samples<byte> a.Bytes a.ByteLength,samples<byte> b.Bytes b.ByteLength,Chunk.span dst)
        elif typeof<'T> = typeof<uint16> then
            Native.CompareInto(code,samples<uint16> a.Bytes a.ByteLength,samples<uint16> b.Bytes b.ByteLength,Chunk.span dst)
        elif typeof<'T> = typeof<float32> then
            Native.CompareInto(code,samples<float32> a.Bytes a.ByteLength,samples<float32> b.Bytes b.ByteLength,Chunk.span dst)
        else invalidArg "a" "Unsupported comparison type.")
#else
        invalidOp "No ChunkProcessing binding.")
#endif

let range lo hi (src:Chunk<float32>) : Chunk<byte> =
    compute src.Size (fun dst ->
#if CHUNKPROCESSING
        Native.RangeInto(readFloats src,lo,hi,Chunk.span dst))
#else
        invalidOp "No ChunkProcessing binding.")
#endif

let cast (src:Chunk<'T>) : Chunk<'U> =
    compute src.Size (fun dst ->
#if CHUNKPROCESSING
        let active = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'T> = typeof<byte> && typeof<'U> = typeof<float32> then
            Native.CastInto(samples<byte> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,float32>(active))
        elif typeof<'T> = typeof<uint16> && typeof<'U> = typeof<float32> then
            Native.CastInto(samples<uint16> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,float32>(active))
        elif typeof<'T> = typeof<float32> && typeof<'U> = typeof<byte> then
            Native.CastInto(samples<float32> src.Bytes src.ByteLength,active)
        elif typeof<'T> = typeof<float32> && typeof<'U> = typeof<uint16> then
            Native.CastInto(samples<float32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,uint16>(active))
        else invalidArg "src" "Unsupported cast.")
#else
        invalidOp "No ChunkProcessing binding.")
#endif

let inline private invoke f =
    try
        let result = f ()
        Interlocked.Increment(&calls) |> ignore
        result
    with _ ->
        Interlocked.Increment(&errors) |> ignore
        reraise()

type ProjectionOp = Identity | Abs | Squared | SqrtAbs | LogAbs

let accumulateProjection op (src:Chunk<'T>) (sum:float32[]) =
#if CHUNKPROCESSING
    let code =
        match op with
        | Identity -> Projection.Identity | Abs -> Projection.Abs | Squared -> Projection.Square
        | SqrtAbs -> Projection.SqrtAbs | LogAbs -> Projection.LogAbs
    invoke (fun () -> Native.AccumulateProjection(samples<float32> src.Bytes src.ByteLength,code,sum.AsSpan()))
#else
    invalidOp "No ChunkProcessing binding."
#endif

let statistics () : (Chunk<'T> -> unit) * (unit -> ImageStats) =
#if CHUNKPROCESSING
    let mutable state = Statistics(Min=Double.PositiveInfinity,Max=Double.NegativeInfinity)
    let update (src:Chunk<'T>) =
        let part = invoke (fun () -> Native.StatisticsOf(samples<float32> src.Bytes src.ByteLength))
        state <- if state.Count = 0UL then part else invoke (fun () -> Native.Merge(state,part))
    let finish () =
        { NumPixels=state.Count; Min=state.Min; Max=state.Max; Sum=state.Sum
          Mean=state.Mean; Std=state.StdDev; Var=state.Variance }
    update,finish
#else
    invalidOp "No ChunkProcessing binding."
#endif

let covariance () : (VectorChunk<float32> -> unit) * (unit -> VectorizedMatrix) =
#if CHUNKPROCESSING
    let mutable state = Moments3()
    let update (v:VectorChunk<float32>) =
        let c = v.Components
        if c.Length <> 3 then invalidArg "vector" "Expected three components."
        invoke (fun () -> Native.UpdateCovariance3(&state,readFloats c[0],readFloats c[1],readFloats c[2]))
    let finish () =
        if state.Count = 0UL then invalidOp "chunkCovarianceMatrix cannot reduce an empty vector sequence."
        let rows = Array.zeroCreate<float> 9
        invoke (fun () -> Native.Covariance3Into(&state,rows.AsSpan()))
        { Rows=3u; Columns=3u; Values=Array.toList rows }
    update,finish
#else
    invalidOp "No ChunkProcessing binding."
#endif

let magnitude squared (v:VectorChunk<float32>) : Chunk<float32> =
    let c = v.Components
    for part in c do
        if part.Size <> v.SpatialSize then invalidArg "vector" "Vector component size mismatch."
    compute v.SpatialSize (fun dst ->
#if CHUNKPROCESSING
        let x,y,z = c[0],c[1],c[2]
        if squared then
            Native.SquaredMagnitudeInto(readFloats x, readFloats y, readFloats z, Chunk.span dst)
        else
            Native.MagnitudeInto(readFloats x, readFloats y, readFloats z, Chunk.span dst))
#else
        invalidOp "No ChunkProcessing binding.")
#endif

let projectInto (weights:float32[]) (c:Chunk<float32>[]) (dst:Chunk<float32>[]) =
#if CHUNKPROCESSING
    try
        Native.Project3Into(readFloats c[0], readFloats c[1], readFloats c[2],
            ReadOnlySpan<float32>(weights), Chunk.span dst[0], Chunk.span dst[1], Chunk.span dst[2])
        Interlocked.Increment(&calls) |> ignore
    with _ ->
        Interlocked.Increment(&errors) |> ignore
        reraise()
#else
    invalidOp "No ChunkProcessing binding."
#endif
