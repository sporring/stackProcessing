// SPDX-License-Identifier: MPL-2.0
module OperatorsAudit

open System
open System.Diagnostics
open System.Security.Cryptography
open System.Text.Json
open FSharp.Control
open StackProcessing
open ChunkProcessing
module C = StackCore.Chunk
module M = StackBinaryMorphology

// Each process measures one operation. Output hashing uses a separate, untimed replay.
let private measure count directCalls expectedCalls (run: IncrementalHash option -> unit) =
    let initial = C.stats()
    let times = ResizeArray<float>()
    let allocations = ResizeArray<int64>()
    let mutable rents = 0L
    let mutable calls = 0L
    let trial n hash =
        let before = C.stats()
        let k = KernelBackend.snapshot()
        let allocated = GC.GetTotalAllocatedBytes(true)
        let start = Stopwatch.GetTimestamp()
        for _ = 1 to n do run hash
        let elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds
        let bytes = GC.GetTotalAllocatedBytes(true) - allocated
        let s = C.stats()
        let last = KernelBackend.snapshot()
        rents <- (s.Created-before.Created)/int64 n
        calls <- (last.Calls-k.Calls)/int64 n + int64 directCalls
        if last.Errors<>k.Errors || last.Unsupported<>k.Unsupported || last.Unavailable<>k.Unavailable ||
           last.Calls-k.Calls <> int64 (expectedCalls-directCalls)*int64 n then
            failwithf "Wrong dispatch: %A -> %A, expected %d" k last expectedCalls
        if s.Live<>before.Live || s.LiveBytes<>before.LiveBytes || s.Created-before.Created<>s.Released-before.Released then
            failwithf "Pool imbalance %A" s
        if Option.isNone hash then
            times.Add(elapsed / float n)
            allocations.Add(bytes/int64 n)
    trial 1 None
    for _ = 1 to 9 do trial count None
    let peak = C.stats()
    use digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
    trial 1 (Some digest)
    let result = Convert.ToHexString(digest.GetHashAndReset())
    printfn "%s" (JsonSerializer.Serialize
        {| ms=times.ToArray(); managed=allocations.ToArray(); sha256=result
           peak=peak.PeakLiveBytes; chunks=peak.PeakLive; resident=initial.LiveBytes
           rentals=rents; returns=rents; calls=calls |})

let private append (hash:IncrementalHash) (c:Chunk<'T>) =
    hash.AppendData(c.Bytes,0,c.ByteLength)

let private emit hash c =
    try Option.iter (fun h -> append h c) hash
    finally C.decRef c

let private vector hash (v:StackCore.VectorChunk<'T>) =
    try Option.iter (fun h -> Array.iter (append h) v.Components) hash
    finally C.decRefVector v

let private numbers (hash:IncrementalHash) (n:uint64) lo hi sum mean variance std =
    hash.AppendData(BitConverter.GetBytes(uint64 n))
    for value:double in [lo;hi;sum;mean;variance;std] do hash.AppendData(BitConverter.GetBytes value)

let private stats hash (s:StackCore.ImageStats) =
    Option.iter (fun h -> numbers h s.NumPixels s.Min s.Max s.Sum s.Mean s.Var s.Std) hash

let private stream depth calls (stage:Stage<'T,'U>) source consume outputs =
    let pipe = stage.Build()
    measure 1 0 calls (fun hash ->
        let mutable length = 0
        source() |> pipe.Apply false |> AsyncSeq.iter (fun item ->
            length <- length+1
            consume hash item) |> Async.RunSynchronously
        if length<>outputs then failwithf "Output length %d rather than %d (depth %d)" length outputs depth)

let private inputs side depth init usePlanes =
    let planes = Array.init depth (fun z ->
        let c = C.create (uint64 side,uint64 side,1UL)
        let pixels = C.span c
        for i = 0 to pixels.Length-1 do pixels[i] <- init z i
        if c.Bytes.Length <> c.ByteLength then failwith "Use power-of-two plane bytes for exact capacity"
        c)
    try usePlanes planes (fun () -> planes |> AsyncSeq.ofSeq |> AsyncSeq.map C.incRef)
    finally
        for c in planes do
            if c.RefCount.Value<>1 then failwith "Input retained"
            C.decRef c

let private scalar side depth op init (castStage:Stage<Chunk<'T>,Chunk<'U>>) directCast directStats =
    inputs side depth init (fun planes source ->
        let c = planes[0]
        match op with
        | "direct" ->
            let output = C.create<'U> c.Size
            try measure 16 1 1 (fun h -> directCast c output; Option.iter (fun d -> append d output) h)
            finally C.decRef output
        | "cast" -> stream depth depth castStage source emit depth
        | "summary" ->
            measure 8 1 1 (fun hash ->
                let s:Statistics = directStats c
                Option.iter (fun h -> numbers h s.Count s.Min s.Max s.Sum s.Mean s.Variance s.StdDev) hash)
        | "stats" -> stream depth (2*depth-1) (computeStats ()) source stats 1
        | _ -> invalidArg "op" op)

let private borrowed (planes:Chunk<'T>[]) =
    planes |> Array.mapi (fun z c -> Plane(uint64 z,c.Bytes,c.ByteLength))

let private binary op side depth radius workers =
    let erode = op="erode" || op="opening" || op="lineY" || op="lineXYZ"
    let filter =
        match op with
        | "opening" -> BinaryFilter.Open
        | "closing" -> BinaryFilter.Close
        | _ when erode -> BinaryFilter.Erode
        | _ -> BinaryFilter.Dilate
    let plan = Native.BinaryPlan(filter,radius)
    let mutable rng = Random(0)
    let init z i =
        if i=0 then rng <- Random(z)
        if (rng.Next(1500)=0) <> erode then 1uy else 0uy
    inputs side depth init (fun planes source ->
        if op.StartsWith("line") then
            let index = match op with "lineX" -> 0 | "lineY" -> 1 | "lineZ" -> 2 | _ -> 3
            let pass = plan[index]
            let d,z,w = uint64 depth,uint64 (depth/2),uint64 side
            let struct(first,length) = pass.InputRange(d,z)
            let descriptors = borrowed planes
            let dst = C.create<byte> planes[0].Size
            try
                measure 16 1 1 (fun hash ->
                    pass.ApplyInto(d,w,w,z,ReadOnlySpan<Plane>(descriptors,int first,length),C.span dst)
                    Option.iter (fun h -> append h dst) hash)
            finally C.decRef dst
        else
            let stage =
                match op with
                | "erode" -> M.binaryErodeZonohedralParallel
                | "dilate" -> M.binaryDilateZonohedralParallel
                | "opening" -> M.binaryOpeningZonohedralParallel
                | "closing" -> M.binaryClosingZonohedralParallel
                | _ -> invalidArg "op" op
            stream depth (depth*plan.Length) (stage radius workers) source emit depth)

let private basis : StackCore.VectorizedMatrix =
    { Rows=3u; Columns=3u; Values=[0.6;-0.8;0.;0.8;0.6;0.;0.;0.;1.] }

let private u16 z i = uint16 ((i*73+z*13)%65536)
let private f32 z i = float32 ((i*73+z*13)%131072)*0.625f-513.5f

let run (op:string) side depth workers radius =
    setWorkers workers
    C.resetStats()
    let w = uint64 side
    match op.Split('-') with
    | [|scope;"u16"|] ->
        scalar side depth scope u16 cast<uint16,byte>
            (fun c d -> Native.CastInto(Span<uint16>.op_Implicit(C.span c),C.span d))
            (fun c -> Native.StatisticsOf(Span<uint16>.op_Implicit(C.span c)))
    | [|scope;"i16"|] ->
        scalar side depth scope (fun z i -> int16 (u16 z i)) cast<int16,byte>
            (fun c d -> Native.CastInto(Span<int16>.op_Implicit(C.span c),C.span d))
            (fun c -> Native.StatisticsOf(Span<int16>.op_Implicit(C.span c)))
    | [|scope;"i32"|] ->
        scalar side depth scope (fun z i -> (i*73+z*13)%131072-32768) cast<int32,uint16>
            (fun c d -> Native.CastInto(Span<int32>.op_Implicit(C.span c),C.span d))
            (fun c -> Native.StatisticsOf(Span<int32>.op_Implicit(C.span c)))
    | [|scope;"u8"|] ->
        scalar side depth scope (fun z i -> byte (u16 z i)) cast<byte,uint16>
            (fun c d -> Native.CastInto(Span<byte>.op_Implicit(C.span c),C.span d))
            (fun c -> Native.StatisticsOf(Span<byte>.op_Implicit(C.span c)))
    | [|scope;"i8"|] ->
        scalar side depth scope (fun z i -> sbyte (u16 z i)) cast<sbyte,uint16>
            (fun c d -> Native.CastInto(Span<sbyte>.op_Implicit(C.span c),C.span d))
            (fun c -> Native.StatisticsOf(Span<sbyte>.op_Implicit(C.span c)))
    | [|scope;"f32"|] ->
        scalar side depth scope f32 cast<float32,byte>
            (fun c d -> Native.CastInto(Span<float32>.op_Implicit(C.span c),C.span d))
            (fun c -> Native.StatisticsOf(Span<float32>.op_Implicit(C.span c)))
    | [|scope;"f32u16"|] ->
        scalar side depth scope f32 cast<float32,uint16>
            (fun c d -> Native.CastInto(Span<float32>.op_Implicit(C.span c),C.span d))
            (fun c -> Native.StatisticsOf(Span<float32>.op_Implicit(C.span c)))
    | [|"max16"|] -> inputs side depth u16 (fun _ src -> stream depth depth (maximumFilter3D ()) src emit depth)
    | [|"min64"|] -> inputs side depth (fun z i -> Int64.MaxValue-int64 (u16 z i))
                         (fun _ src -> stream depth depth (minimumFilter3D ()) src emit depth)
    | [|"max64"|] -> inputs side depth (fun z i -> UInt64.MaxValue-uint64 (u16 z i))
                         (fun _ src -> stream depth depth (maximumFilter3D ()) src emit depth)
    | [|"minFloatVolume"|] ->
        let size = w,w,uint64 depth
        let src,dst = C.create<float32> size,C.create<float32> size
        try
            let values = C.span src
            for i = 0 to values.Length-1 do values[i] <- f32 0 i
            measure 1 1 1 (fun hash ->
                Native.MinimumInto(Shape3(uint64 depth,w,w),Span<float32>.op_Implicit(C.span src),C.span dst)
                Option.iter (fun h -> append h dst) hash)
        finally
            C.decRef src
            C.decRef dst
    | [|"mask"|] | [|"range"|] ->
        inputs side depth (fun z i -> byte (u16 z i)) (fun _ src ->
            if op="mask" then stream depth depth (StackChunk.threshold 128.) src emit depth
            // Retain the pre-audit two-stage control even after open ranges are optimized.
            else stream depth (2*depth) (cast<byte,float32> --> StackChunk.thresholdRange 128. infinity) src emit depth)
    | [|"stretchFloat"|] ->
        inputs side depth f32 (fun _ src ->
            stream depth (2*depth) (intensityStretch 0. 65535. 0. 255. --> cast<float32,byte>) src emit depth)
    | [|"stretchCast"|] ->
        inputs side depth u16 (fun _ src ->
            stream depth (2*depth) (intensityStretch 0. 65535. 0. 255. --> cast<uint16,byte>) src emit depth)
    | [|"stretchFloatToByte"|] ->
        inputs side depth f32 (fun _ src ->
            stream depth depth (intensityStretchTo<float32,byte> 0. 65535. 0. 255.) src emit depth)
    | [|"stretchUInt16ToByte"|] ->
        inputs side depth u16 (fun _ src ->
            stream depth depth (intensityStretchTo<uint16,byte> 0. 65535. 0. 255.) src emit depth)
    | [|"stretchFloatCastUInt16"|] ->
        inputs side depth f32 (fun _ src ->
            stream depth (2*depth) (intensityStretch 0. 50000. 0. 65535. --> cast<float32,uint16>) src emit depth)
    | [|"stretchFloatToUInt16"|] ->
        inputs side depth f32 (fun _ src ->
            stream depth depth (intensityStretchTo<float32,uint16> 0. 50000. 0. 65535.) src emit depth)
    | [|"castStats"|] ->
        inputs side depth u16 (fun _ src ->
            stream depth (3*depth-1) (cast<uint16,byte> --> computeStats ()) src stats 1)
    | [|"thresholdOpen"|] ->
        let plan = Native.BinaryPlan(BinaryFilter.Open,radius)
        inputs side depth u16 (fun _ src ->
            stream depth ((plan.Length+1)*depth) (StackChunk.threshold 25000. --> M.binaryOpeningZonohedralParallel radius workers) src emit depth)
    | [|"gradient"|] ->
        inputs side depth f32 (fun _ src ->
            stream depth (5*depth) (gradientVector 1. 7u --> projectVectorBasis basis) src vector depth)
    | [|"directProject"|] ->
        inputs side 3 f32 (fun planes _ ->
            let rows = basis.Values |> List.map float32 |> List.toArray
            let dst = Array.init 3 (fun _ -> C.create<float32> planes[0].Size)
            try
                measure 8 1 1 (fun h ->
                    Native.Project3Into(Span<float32>.op_Implicit(C.span planes[0]),
                                        Span<float32>.op_Implicit(C.span planes[1]),
                                        Span<float32>.op_Implicit(C.span planes[2]),ReadOnlySpan<float32> rows,
                                        C.span dst[0],C.span dst[1],C.span dst[2])
                    Option.iter (fun d -> Array.iter (append d) dst) h)
            finally Array.iter C.decRef dst)
    | [|"project"|] ->
        inputs side (3*depth) f32 (fun planes _ ->
            let vectors : StackCore.VectorChunk<float32>[] =
                Array.init depth (fun z -> {SpatialSize=planes[0].Size; Components=planes[3*z..3*z+2]})
            stream depth depth (projectVectorBasis basis)
                (fun () -> vectors |> AsyncSeq.ofSeq |> AsyncSeq.map C.incRefVector) vector depth)
    | _ -> binary op side depth radius workers
    if (C.stats()).Live<>0L then failwith "Outstanding chunks"
