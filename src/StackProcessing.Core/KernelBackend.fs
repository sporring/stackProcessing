// SPDX-License-Identifier: MPL-2.0
module internal KernelBackend

open System
open System.Threading
open StackCore
open ChunkCore.NativeKernels
open ChunkProcessing

type Counters =
    { Calls: int64
      Unsupported: int64
      Unavailable: int64
      Errors: int64 }

let mutable private unsupported = 0L
let mutable private unavailable = 0L

let snapshot () =
    { Calls = callCount ()
      Unsupported = Interlocked.Read(&unsupported)
      Unavailable = Interlocked.Read(&unavailable)
      Errors = errorCount () }

let private requiredRevision = 11u

[<Runtime.CompilerServices.MethodImpl(Runtime.CompilerServices.MethodImplOptions.NoInlining)>]
let private probe () =
    if Native.ApiRevision < requiredRevision then
        Some $"Managed numerical API revision {Native.ApiRevision}, need at least {requiredRevision}."
    elif Native.IsAvailable then None
    else Some Native.UnavailableReason

// Delay binding resolution until a numerical stage is selected. Native owns
// the ABI, native revision and export checks; storage is independent.
let private unavailableReason = lazy (
    try probe ()
    with
    | :? IO.FileNotFoundException | :? IO.FileLoadException
    | :? BadImageFormatException | :? MissingMethodException as ex ->
        Some $"Cannot load the managed binding (numerical API revision {requiredRevision} or later required): {ex.Message}")

let require operation supported =
    if not supported then
        Interlocked.Increment(&unsupported) |> ignore
        raise (NotSupportedException $"ChunkProcessing does not support {operation}.")
    match unavailableReason.Value with
    | None -> ()
    | Some reason ->
        Interlocked.Increment(&unavailable) |> ignore
        raise (PlatformNotSupportedException $"ChunkProcessing unavailable for {operation}: {reason}")

// Shared DSL values must not load the native runtime at module initialization.
let checkedStage (stage:Stage<'T,'U>) =
    { stage with Build = fun () -> require stage.Name true; stage.Build() }

let private convolutionType<'T> =
    let t = typeof<'T>
    t = typeof<byte> || t = typeof<sbyte> || t = typeof<uint16> ||
    t = typeof<int16> || t = typeof<int32> || t = typeof<uint32> || t = typeof<float32>

let requireConvolution<'T> operation (weights:float32[]) =
    require operation (convolutionType<'T> && Array.forall Single.IsFinite weights)

let requireGeometry<'T> name =
    require $"{name}.{typeof<'T>.Name}" ChunkCore.NativeKernels.isScalar<'T>

type ByteLogic = And | Or | Xor | Difference

let private readBytes (c:Chunk<byte>) = ReadOnlySpan<byte>(c.Bytes,0,c.ByteLength)
let private readFloats (c:Chunk<float32>) = Span<float32>.op_Implicit (Chunk.span c)

let splitRgb (packed:Chunk<byte>) (channels:Chunk<byte>[]) =
    invoke (fun () ->
        Native.SplitRgbInto(readBytes packed, Chunk.span channels[0], Chunk.span channels[1], Chunk.span channels[2]))

let joinRgb (vector:VectorChunk<byte>) : Chunk<byte> =
    let w,h,d = vector.SpatialSize
    let channels = vector.Components
    if channels.Length <> 3 || channels |> Array.exists (fun c -> c.Size <> vector.SpatialSize) then
        invalidArg "vector" "RGB requires three equally sized channels."
    compute (3UL*w,h,d) (fun dst ->
        Native.JoinRgbInto(readBytes channels[0], readBytes channels[1], readBytes channels[2], Chunk.span dst))


let logicCode = function
    | And -> Logic.And
    | Or -> Logic.Or
    | Xor -> Logic.Xor
    | Difference -> Logic.Difference

let logic op (a:Chunk<byte>) (b:Chunk<byte>) : Chunk<byte> =
    compute a.Size (fun dst ->
        Native.LogicInto(logicCode op, readBytes a, readBytes b, Chunk.span dst))

let maskNot (src:Chunk<byte>) : Chunk<byte> =
    compute src.Size (fun dst ->
        Native.NotInto(readBytes src, Chunk.span dst))

type ArithmeticOp = Plus | Minus | Times | Divide | Minimum | Maximum
type FloatOp =
    | Scalar of ArithmeticOp * bool * float32
    | Absolute | Root | Square | Logarithm
    | ShiftScale of float32 * float32
    | Clamp of float32 * float32
type Comparison = Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual

let private arithmetic = function
    | Plus -> Arithmetic.Add | Minus -> Arithmetic.Subtract
    | Times -> Arithmetic.Multiply | Divide -> Arithmetic.DivideIeee
    | Minimum -> Arithmetic.Minimum | Maximum -> Arithmetic.Maximum


let pointwise op (src:Chunk<float32>) : Chunk<float32> =
    compute src.Size (fun dst ->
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
        | Clamp (lo,hi) -> Native.ClampExtendedInto(x,lo,hi,y))

let pair op (a:Chunk<float32>) (b:Chunk<float32>) : Chunk<float32> =
    compute a.Size (fun dst ->
        Native.ArithmeticInto(arithmetic op,readFloats a,readFloats b,Chunk.span dst))

let relationCode = function
    | Equal -> Relation.Equal | NotEqual -> Relation.NotEqual
    | Less -> Relation.Less | LessEqual -> Relation.LessEqual
    | Greater -> Relation.Greater | GreaterEqual -> Relation.GreaterEqual

let comparePair op (a:Chunk<'T>) (b:Chunk<'T>) : Chunk<byte> =
    compute a.Size (fun dst ->
        let code = relationCode op
        if typeof<'T> = typeof<byte> then
            Native.CompareInto(code,samples<byte> a.Bytes a.ByteLength,samples<byte> b.Bytes b.ByteLength,Chunk.span dst)
        elif typeof<'T> = typeof<uint16> then
            Native.CompareInto(code,samples<uint16> a.Bytes a.ByteLength,samples<uint16> b.Bytes b.ByteLength,Chunk.span dst)
        elif typeof<'T> = typeof<float32> then
            Native.CompareInto(code,samples<float32> a.Bytes a.ByteLength,samples<float32> b.Bytes b.ByteLength,Chunk.span dst)
        elif typeof<'T> = typeof<int64> then
            Native.CompareInto(code,samples<int64> a.Bytes a.ByteLength,samples<int64> b.Bytes b.ByteLength,Chunk.span dst)
        elif typeof<'T> = typeof<uint64> then
            Native.CompareInto(code,samples<uint64> a.Bytes a.ByteLength,samples<uint64> b.Bytes b.ByteLength,Chunk.span dst)
        else invalidArg "a" "Unsupported comparison type.")

let range lo hi (src:Chunk<float32>) : Chunk<byte> =
    compute src.Size (fun dst ->
        Native.RangeInto(readFloats src,lo,hi,Chunk.span dst))

let accumulateHistogram (counts:uint64[]) (src:Chunk<'T>) =
    accumulateDense<'T> src.Bytes src.ByteLength counts

let mergeHistogram (target:uint64[]) (source:uint64[]) : unit =
    ChunkCore.ChunkHistogram.addCountsInto target source

type ProjectionOp = Identity | Abs | Squared | SqrtAbs | LogAbs

let accumulateProjection op (src:Chunk<'T>) (sum:Chunk<float32>) =
    let code =
        match op with
        | Identity -> Projection.Identity | Abs -> Projection.Abs | Squared -> Projection.Square
        | SqrtAbs -> Projection.SqrtAbs | LogAbs -> Projection.LogAbs
    ChunkCore.NativeKernels.accumulateProjection code src sum

let statistics () : (Chunk<'T> -> unit) * (unit -> ImageStats) =
    let mutable state = Statistics(Min=Double.PositiveInfinity,Max=Double.NegativeInfinity)
    let update (src:Chunk<'T>) =
        let part = statisticsOf src
        state <- if state.Count = 0UL then part else invoke (fun () -> Native.Merge(state,part))
    let finish () =
        { NumPixels=state.Count; Min=state.Min; Max=state.Max; Sum=state.Sum
          Mean=state.Mean; Std=state.StdDev; Var=state.Variance }
    update,finish

let covariance () : (VectorChunk<float32> -> unit) * (unit -> VectorizedMatrix) =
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

let magnitude squared (v:VectorChunk<float32>) : Chunk<float32> =
    let c = v.Components
    for part in c do
        if part.Size <> v.SpatialSize then invalidArg "vector" "Vector component size mismatch."
    compute v.SpatialSize (fun dst ->
        let x,y,z = c[0],c[1],c[2]
        if squared then
            Native.SquaredMagnitudeInto(readFloats x, readFloats y, readFloats z, Chunk.span dst)
        else
            Native.MagnitudeInto(readFloats x, readFloats y, readFloats z, Chunk.span dst))

let outerProduct3Into (c:Chunk<float32>[]) (dst:Chunk<float32>[]) =
    invoke (fun () ->
        Native.OuterProduct3Into(readFloats c[0], readFloats c[1], readFloats c[2],
            Chunk.span dst[0], Chunk.span dst[1], Chunk.span dst[2],
            Chunk.span dst[3], Chunk.span dst[4], Chunk.span dst[5]))

let projectInto (weights:float32[]) (c:Chunk<float32>[]) (dst:Chunk<float32>[]) =
    invoke (fun () ->
        Native.Project3Into(readFloats c[0], readFloats c[1], readFloats c[2],
            ReadOnlySpan<float32>(weights), Chunk.span dst[0], Chunk.span dst[1], Chunk.span dst[2]))
