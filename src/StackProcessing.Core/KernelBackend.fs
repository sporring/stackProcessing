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

// The dense overload accumulates in Float64. Only use it where every
// Float32 product and partial sum is exact, with or without contraction.
let exactIntegerXY<'T> (weights:float32[]) =
    let maxPixel =
        if typeof<'T> = typeof<byte> then 255.
        elif typeof<'T> = typeof<sbyte> then 128.
        elif typeof<'T> = typeof<int16> then 32768.
        else 0.
    let limit = 16777216. // 2^24
    let mutable scale = 1.
    let mutable total = 0.
    let mutable valid = maxPixel > 0.
    for tap in weights do
        if valid then
            let weight = Math.Abs(float tap)
            while scale < limit && weight * scale <> Math.Truncate(weight * scale) do
                scale <- scale * 2.
                total <- total * 2.
            let units = weight * scale
            total <- total + units
            valid <- units = Math.Truncate units && total * maxPixel <= limit
    valid

let correlateXY (kx:int) (ky:int) (weights:float32[]) (src:Chunk<'T>) : Chunk<'T> =
#if CHUNKPROCESSING
    let w,h,_ = src.Size
    let shape = Shape3(1UL,h,w)
    let kernel = Shape3(1UL,uint64 ky,uint64 kx)
    compute src.Size (fun dst ->
        let taps = ReadOnlySpan<float32>(weights)
        let active = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'T> = typeof<byte> then
            Native.CorrelateInto(shape,samples<byte> src.Bytes src.ByteLength,kernel,taps,active)
        elif typeof<'T> = typeof<sbyte> then
            Native.CorrelateInto(shape,samples<sbyte> src.Bytes src.ByteLength,kernel,taps,MemoryMarshal.Cast<byte,sbyte>(active))
        elif typeof<'T> = typeof<int16> then
            Native.CorrelateInto(shape,samples<int16> src.Bytes src.ByteLength,kernel,taps,MemoryMarshal.Cast<byte,int16>(active))
        else invalidArg "src" "Unsupported integer XY convolution type.")
#else
    invalidOp "No ChunkProcessing binding."
#endif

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

let selectGeometry<'T> name =
    let t = typeof<'T>
    // Interpolation and Euler coordinates depend on the target's FMA profile.
    let verified = OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture = Architecture.Arm64
    select $"{name}.{t.Name}" (verified &&
        (t = typeof<byte> || t = typeof<sbyte> || t = typeof<uint16> ||
         t = typeof<int16> || t = typeof<int32> || t = typeof<float32>))

#if CHUNKPROCESSING
let private geometryShape (src:Chunk<'T>) =
    let w,h,d = src.Size
    if d <> 1UL || w = 0UL || h = 0UL || w > uint64 Int32.MaxValue || h > uint64 Int32.MaxValue then
        invalidArg "src" "Expected a nonempty XY plane."
    Shape2(h,w)

let private geometrySize (w:uint) (h:uint) =
    if w = 0u || h = 0u || w > uint Int32.MaxValue || h > uint Int32.MaxValue then
        invalidArg "size" "Expected positive output dimensions fitting Int32."
    uint64 w,uint64 h,1UL

let private sampling nearest = if nearest then Interpolation.Nearest else Interpolation.Linear
#endif

let resample2D nearest (width:uint) (height:uint) (sx:float) (sy:float) (src:Chunk<'T>) : Chunk<'T> =
#if CHUNKPROCESSING
    let input = geometryShape src
    let output = Shape2(uint64 height,uint64 width)
    let mode = sampling nearest
    compute (geometrySize width height) (fun dst ->
        let active = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'T> = typeof<byte> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<byte> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,byte>(active))
        elif typeof<'T> = typeof<sbyte> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<sbyte> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,sbyte>(active))
        elif typeof<'T> = typeof<uint16> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<uint16> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,uint16>(active))
        elif typeof<'T> = typeof<int16> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<int16> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,int16>(active))
        elif typeof<'T> = typeof<int32> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<int32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,int32>(active))
        elif typeof<'T> = typeof<float32> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<float32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,float32>(active))
        else invalidArg "src" "Unsupported resampling type.")
#else
    invalidOp "No ChunkProcessing binding."
#endif

let resizePair nearest (width:uint) (height:uint) (sx:float) (sy:float) (fraction:float)
               (lower:Chunk<'T>) (upper:Chunk<'T>) : Chunk<'T> =
#if CHUNKPROCESSING
    let input = geometryShape lower
    if lower.Size <> upper.Size then invalidArg "upper" "Expected equal source plane sizes."
    let output = Shape2(uint64 height,uint64 width)
    let mode = sampling nearest
    compute (geometrySize width height) (fun dst ->
        let active = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'T> = typeof<byte> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<byte> lower.Bytes lower.ByteLength,samples<byte> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,byte>(active))
        elif typeof<'T> = typeof<sbyte> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<sbyte> lower.Bytes lower.ByteLength,samples<sbyte> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,sbyte>(active))
        elif typeof<'T> = typeof<uint16> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<uint16> lower.Bytes lower.ByteLength,samples<uint16> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,uint16>(active))
        elif typeof<'T> = typeof<int16> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<int16> lower.Bytes lower.ByteLength,samples<int16> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,int16>(active))
        elif typeof<'T> = typeof<int32> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<int32> lower.Bytes lower.ByteLength,samples<int32> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,int32>(active))
        elif typeof<'T> = typeof<float32> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<float32> lower.Bytes lower.ByteLength,samples<float32> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,float32>(active))
        else invalidArg "lower" "Unsupported resize type.")
#else
    invalidOp "No ChunkProcessing binding."
#endif

let euler2D (inverse:bool) (cx:float,cy:float,angle:float) (dx:float,dy:float) (src:Chunk<'T>) : Chunk<'T> =
#if CHUNKPROCESSING
    let shape = geometryShape src
    compute src.Size (fun dst ->
        let active = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'T> = typeof<byte> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<byte> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,byte>(active))
        elif typeof<'T> = typeof<sbyte> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<sbyte> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,sbyte>(active))
        elif typeof<'T> = typeof<uint16> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<uint16> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,uint16>(active))
        elif typeof<'T> = typeof<int16> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<int16> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,int16>(active))
        elif typeof<'T> = typeof<int32> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<int32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,int32>(active))
        elif typeof<'T> = typeof<float32> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<float32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,float32>(active))
        else invalidArg "src" "Unsupported Euler type.")
#else
    invalidOp "No ChunkProcessing binding."
#endif

let distanceSlab (radius:uint) (start:int) (count:int) (items:Chunk<byte>[]) : Chunk<float32> list =
#if CHUNKPROCESSING
    // Drop only our empty padding markers. A complete interior halo puts
    // the local virtual background strictly outside the emitted band.
    let mutable first = 0
    let mutable last = items.Length
    while first < start && items[first].Size = (0UL,0UL,0UL) do first <- first+1
    while last > start+count && items[last-1].Size = (0UL,0UL,0UL) do last <- last-1
    let size = items[start].Size
    let w,h,d = size
    if d <> 1UL || w = 0UL || h = 0UL then invalidArg "items" "Expected nonempty mask planes."
    let masks = Array.init (last-first) (fun i ->
        let c = items[first+i]
        if c.Size <> size then invalidArg "items" "Expected equal mask plane sizes."
        Plane(uint64 i,c.Bytes,c.ByteLength))
    let shape = Shape3(uint64 masks.Length,h,w)
    let scratch = Native.DistanceScratchFor(shape,uint count,radius)
    let fieldPool = Buffers.ArrayPool<double>.Shared
    let linePool = Buffers.ArrayPool<byte>.Shared
    let outputs = Array.zeroCreate<Chunk<float32>> count
    let mutable rented = 0
    let run (field:double[]) (line:byte[]) =
        try
            let destinations = Array.init count (fun i ->
                let c = Chunk.create<float32> size
                outputs[i] <- c
                rented <- rented+1
                Plane(uint64 (start-first+i),c.Bytes,c.ByteLength))
            invoke (fun () ->
                Native.SignedDistanceSlabInto(shape,radius,ReadOnlySpan<Plane>(masks),
                    ReadOnlySpan<Plane>(destinations),field.AsSpan(0,scratch.FieldLength),line.AsSpan(0,scratch.LineBytes)))
            Array.toList outputs
        with _ ->
            for i = 0 to rented-1 do Chunk.decRef outputs[i]
            reraise()
    let field = fieldPool.Rent scratch.FieldLength
    try
        let line = linePool.Rent scratch.LineBytes
        try run field line
        finally linePool.Return line
    finally
        fieldPool.Return field
#else
    invalidOp "No ChunkProcessing binding."
#endif

type VectorStencil = Gradient | Hessian
type ScalarStencil = Laplacian | SobelMagnitude

#if CHUNKPROCESSING
let private stencilShape (items:Chunk<float32>[]) =
    if items.Length <> 3 then invalidArg "items" "Expected three planes."
    let w,h,d = items[1].Size
    for c in items do
        if d <> 1UL || c.Size <> items[1].Size then
            invalidArg "items" "Expected equal XY planes of depth one."
    Shape3(3UL,h,w)
#endif

let vectorStencil (op:VectorStencil) (items:Chunk<float32>[]) : VectorChunk<float32> =
#if CHUNKPROCESSING
    let shape = stencilShape items
    let center = items[1]
    let outputs = Array.zeroCreate<Chunk<float32>> (match op with Gradient -> 3 | Hessian -> 6)
    let mutable rented = 0
    try
        while rented < outputs.Length do
            outputs[rented] <- Chunk.create<float32> center.Size |> Chunk.withSameIndex center
            rented <- rented + 1
        invoke (fun () ->
            let planes = ReadOnlySpan<Plane>(localPlanes items)
            match op with
            | Gradient ->
                Native.GradientPlaneInto(shape,1UL,planes,
                    Chunk.span outputs[0],Chunk.span outputs[1],Chunk.span outputs[2])
            | Hessian ->
                Native.HessianPlaneInto(shape,1UL,planes,
                    Chunk.span outputs[0],Chunk.span outputs[1],Chunk.span outputs[2],
                    Chunk.span outputs[3],Chunk.span outputs[4],Chunk.span outputs[5]))
        { SpatialSize = center.Size; Components = outputs }
    with _ ->
        for i = 0 to rented-1 do Chunk.decRef outputs[i]
        reraise()
#else
    invalidOp "No ChunkProcessing binding."
#endif

let scalarStencil (op:ScalarStencil) (items:Chunk<float32>[]) : Chunk<float32> =
#if CHUNKPROCESSING
    let shape = stencilShape items
    compute items[1].Size (fun dst ->
        let planes = ReadOnlySpan<Plane>(localPlanes items)
        match op with
        | Laplacian -> Native.LaplacianPlaneInto(shape,1UL,planes,Chunk.span dst)
        | SobelMagnitude -> Native.SobelMagnitudePlaneInto(shape,1UL,planes,Chunk.span dst))
#else
    invalidOp "No ChunkProcessing binding."
#endif

let accumulateHistogram (counts:uint64[]) (src:Chunk<'T>) : unit =
#if CHUNKPROCESSING
    invoke (fun () ->
        if typeof<'T> = typeof<byte> then
            Native.AccumulateHistogramInto(samples<byte> src.Bytes src.ByteLength,counts.AsSpan())
        elif typeof<'T> = typeof<sbyte> then
            Native.AccumulateHistogramInto(samples<sbyte> src.Bytes src.ByteLength,counts.AsSpan())
        elif typeof<'T> = typeof<uint16> then
            Native.AccumulateHistogramInto(samples<uint16> src.Bytes src.ByteLength,counts.AsSpan())
        elif typeof<'T> = typeof<int16> then
            Native.AccumulateHistogramInto(samples<int16> src.Bytes src.ByteLength,counts.AsSpan())
        else invalidArg "src" "Expected 8-bit or 16-bit integers.")
#else
    invalidOp "No ChunkProcessing binding."
#endif

let mergeHistogram (target:uint64[]) (source:uint64[]) : unit =
#if CHUNKPROCESSING
    invoke (fun () -> Native.MergeCounts(target.AsSpan(),ReadOnlySpan<uint64>(source)))
#else
    invalidOp "No ChunkProcessing binding."
#endif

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
