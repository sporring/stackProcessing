// SPDX-License-Identifier: MPL-2.0
module Tests.StreamingTests

open System
open Expecto
open FSharp.Control
open SlimPipeline
open StackCore
open TinyLinAlg

let private apply (stage: Stage<'T,'U>) input = (stage.Build()).Apply false input
let private source count make = Seq.init count make |> AsyncSeq.ofSeq
let private drain input = input |> AsyncSeq.toListAsync |> Async.RunSynchronously
let private checkPool () =
    let stats = Chunk.stats ()
    Expect.equal stats.Live 0L (Chunk.formatStats stats)
    Expect.equal stats.LiveBytes 0L "All active bytes returned"

let private slice size z =
    let c = Chunk.create<byte> (uint64 size, uint64 size, 1UL)
    c.Bytes.AsSpan(0,c.ByteLength).Clear()
    if z = 3 || z = 13 then c.Bytes[size * (size / 2) + size / 2] <- 255uy
    c

let private geom depth : StackAffineResampler.ImageGeom =
    { W=9; H=9; D=depth; Origin=v3 0. 0. 0.; Spacing=v3 1. 1. 1.; Direction=identity3 }

let private affine depth =
    StackAffineResampler.resampleAffineChunk (fun a b t -> if t < 0.5f then a else b)
        (geom depth) (geom depth) { A=identity3; T=(geom depth).Origin } 0uy

let private labels = StackConnectedComponents.connectedComponentsSauf3DUInt8UInt32ParallelCollect 4 2
let private serial = StackSerialSections.serialEstTransChunk<byte> 1 "SSDAffine" 0.5 1.
let private dilate () = StackBinaryMorphology.binaryDilateZonohedralParallel 3u 3
let private log stride = StackPoints.logBlobKeypointsChunk<byte> 0.5 1.0 stride
let private phase stride = StackPoints.phaseCongruencyKeypointsChunk<byte> 0.8 0.0001 stride
let private dog stride = StackPoints.dogKeypointsChunk<byte> 0.6 1.4 5u 0.0001 stride
let private mesh = StackMesh.marchingCubesChunk<byte> 127.5

let private early name makeStage release =
    testCase (name + " transfers only requested outputs") <| fun _ ->
        let stage = makeStage ()
        for n in [1; 4; 7] do
            Chunk.resetStats ()
            let items = source 8 (slice 9) |> apply stage |> AsyncSeq.take n |> drain
            Expect.equal items.Length n "Requested prefix"
            items |> List.iter release
            checkPool ()

let private release (c:Chunk<'T>) =
    Expect.equal c.RefCount.Value 1 "The caller owns the returned chunk even after disposal"
    Chunk.decRef c

let private interrupted name makeStage releaseOutput =
    testCase (name + " releases on upstream failure") <| fun _ ->
        Chunk.resetStats ()
        let stage = makeStage ()
        let input = asyncSeq {
            yield! source 11 (slice 9)
            failwith "source interrupted"
        }
        let mutable failed = false
        try
            input |> apply stage |> AsyncSeq.iter releaseOutput |> Async.RunSynchronously
        with ex when ex.GetBaseException().Message = "source interrupted" ->
            failed <- true
        Expect.isTrue failed "Upstream failure propagated"
        checkPool ()

let suite =
    testList "Streaming ownership" [
#if CHUNKPROCESSING_PACKED
        testCase "packed threshold preserves shape, metadata, ties and independent padded rows" <| fun _ ->
            for w in [1;63;64;65;129] do
                Chunk.resetStats ()
                let make z =
                    let c = Chunk.create<uint16> (uint64 w,3UL,1UL)
                            |> Chunk.withIndex (1,2,z) |> Chunk.withSourceDepth 7u
                    c.Bytes.AsSpan().Fill(255uy)
                    for i=0 to 3*w-1 do (Chunk.span c)[i] <- uint16 (i%3)
                    c
                let packed = source 7 make |> apply (StackProcessing.Packed.threshold 0.5) |> drain
                for z,mask in List.indexed packed do
                    Expect.equal mask.Size (uint64 w,3UL,1UL) "Logical pixel size"
                    Expect.equal mask.ByteLength (24*((w+63)/64)) "Only active words"
                    Expect.equal mask.Index (Some (1,2,z)) "Index"
                    Expect.equal mask.SourceDepth (Some 7u) "Source depth"
                let output = packed |> AsyncSeq.ofSeq |> apply StackProcessing.Packed.unpack |> drain
                for c in output do
                    Expect.equal ((Chunk.span c).ToArray()) (Array.init (3*w) (fun i -> if i%3=0 then 0uy else 1uy)) "Inclusive threshold"
                    release c
                let volume =
                    source 7 make |> apply (StackProcessing.Packed.threshold 1.0 --> StackProcessing.Packed.objectVolume 0.25 1.0 2.0)
                    |> drain
                Expect.equal volume [float (7*w)] "Count without unpacking"
                checkPool ()

        testCase "packed morphology borrows full support and preserves boundaries" <| fun _ ->
            let make z =
                let c = Chunk.create<byte> (65UL,5UL,1UL) |> Chunk.withIndex (0,0,z)
                for i=0 to c.ByteLength-1 do c.Bytes[i] <- if (i+13*z)%107=0 then 1uy else 0uy
                c
            let run stage =
                source 19 make |> apply stage
                |> AsyncSeq.map (fun (c:Chunk<byte>) ->
                    try (Chunk.span c).ToArray()
                    finally Chunk.decRef c)
                |> drain
            for r in [0u;1u;3u;32u] do
                Chunk.resetStats ()
                let expected = run (StackBinaryMorphology.binaryDilateZonohedralParallel r 3)
                let actual = run (StackProcessing.Packed.pack --> StackProcessing.Packed.dilateParallel r 3 --> StackProcessing.Packed.unpack)
                Expect.equal actual expected "Byte and packed dilation"
                checkPool ()

        testCase "packed admission rejects grayscale and returns both buffers" <| fun _ ->
            Chunk.resetStats ()
            Expect.throws (fun () -> source 1 (fun _ -> slice 9 3) |> apply StackProcessing.Packed.pack |> drain |> ignore) "Reject 255"
            checkPool ()

        testCase "packed comparison and complement feed a packed fork and difference" <| fun _ ->
            Chunk.resetStats ()
            let make _ =
                let c = Chunk.create<uint16> (65UL,2UL,1UL)
                c.Bytes.AsSpan().Clear()
                c,Chunk.incRef c
            let stage =
                StackProcessing.Packed.greaterEqual
                --> fork (Stage.map "original" (fun _ c -> c) id id, StackProcessing.Packed.maskNot)
                --> StackProcessing.Packed.difference
                --> StackProcessing.Packed.objectVolume 1.0 1.0 1.0
            Expect.equal (source 4 make |> apply stage |> drain) [520.] "Ignore padding"
            checkPool ()

        testCase "packed fork releases delayed results when the producer fails" <| fun _ ->
            Chunk.resetStats ()
            let input = asyncSeq {
                for _ in 1..11 do yield slice 9 0
                failwith "packed producer stopped"
            }
            let mutable failed = false
            try
                input |> apply (StackProcessing.Packed.pack --> StackProcessing.Packed.whiteTopHatParallel 3u 3)
                |> AsyncSeq.iter (fun mask -> (mask :> IDisposable).Dispose()) |> Async.RunSynchronously
            with ex when ex.GetBaseException().Message = "packed producer stopped" -> failed <- true
            Expect.isTrue failed "Producer exception propagated"
            checkPool ()

        testCase "packed logic rejects differing logical widths with identical row pitch" <| fun _ ->
            Chunk.resetStats ()
            let make width =
                let c = Chunk.create<byte> (width,2UL,1UL)
                c.Bytes.AsSpan().Clear()
                source 1 (fun _ -> c) |> apply StackProcessing.Packed.pack |> drain |> List.exactlyOne
            let a,b = make 63UL,make 64UL
            Expect.throws (fun () ->
                source 1 (fun _ -> a,b) |> apply StackProcessing.Packed.maskOr |> drain |> ignore) "Logical shape mismatch"
            checkPool ()
#endif
        testCase "forkChunk releases unconsumed owners immediately after taking one pair" <| fun _ ->
            let identity name = Stage.map name (fun _ (c:Chunk<byte>) -> c) id id
            let pipe = (forkChunk (identity "left", identity "right")).Build()
            let stream = source 19 (slice 9) |> pipe.Apply false
            for count in [1;19;1] do
                Chunk.resetStats ()
                let pairs =
                    stream |> AsyncSeq.take count |> AsyncSeq.toListAsync
                    |> fun work -> Async.RunSynchronously(work,timeout=5000)
                Expect.equal pairs.Length count "A fresh tee per enumeration"
                for a,b in pairs do
                    Expect.equal a.RefCount.Value 2 "Both references belong to the consumer"
                    Chunk.decRef a
                    Chunk.decRef b
                checkPool ()
                Expect.equal (Chunk.stats()).Created (int64 count) "Identity branches need no prefetch"

        early "forked top hat" (fun () -> StackBinaryMorphology.binaryWhiteTopHatZonohedralParallel 3u 3) release
        interrupted "forked top hat" (fun () -> StackBinaryMorphology.binaryWhiteTopHatZonohedralParallel 3u 3) Chunk.decRef

        testCase "cancelling a fork releases delayed outputs and retained windows" <| fun _ ->
            Chunk.resetStats ()
            use cancel = new Threading.CancellationTokenSource()
            let stage = StackBinaryMorphology.binaryWhiteTopHatZonohedralParallel 3u 3
            let mutable seen = 0
            let work =
                source 65 (slice 9) |> apply stage
                |> AsyncSeq.iter (fun c ->
                    release c
                    seen <- seen + 1
                    cancel.Cancel())
            Expect.throwsT<OperationCanceledException> (fun () ->
                Async.RunSynchronously(work,timeout=5000,cancellationToken=cancel.Token)) "Cancellation"
            Expect.equal seen 1 "Only the first output was transferred"
            checkPool ()

        testCase "rented capacity counts owners, not active lengths or shared references" <| fun _ ->
            Chunk.resetStats ()
            let first = Chunk.create<byte> (65UL,1UL,1UL)
            let other = Chunk.create<byte> (17UL,1UL,1UL)
            let shared = Chunk.incRef first
            let capacity = int64 first.Bytes.Length + int64 other.Bytes.Length
            Chunk.decRef first
            Chunk.decRef other
            Chunk.decRef shared
            let last = Chunk.create<byte> (65UL,1UL,1UL)
            Chunk.decRef last
            let stats = Chunk.stats ()
            Expect.equal stats.PeakLiveBytes 82L "Active bytes"
            Expect.equal stats.PeakRentedBytes capacity "Rounded pool capacity counted once per live array"
            checkPool ()

        early "LoG" (fun () -> log 1u) ignore
        early "Phase" (fun () -> phase 1u) ignore
        early "DoG" (fun () -> dog 1u) ignore
        early "Harris" (fun () -> StackPoints.harris3DKeypointsChunk<byte> 1. 1.5 0.005 0. 1u) ignore
        early "mesh" (fun () -> mesh) ignore
        early "serial" (fun () -> serial) (fst >> release)
        early "batched dilation" dilate release
        early "slab labels" (fun () -> labels) release
        early "serial labels" StackConnectedComponents.connectedComponentsSauf3DUInt8UInt32 release
        early "affine" (fun () -> affine 8) release
        interrupted "LoG" (fun () -> log 1u) ignore
        interrupted "Phase" (fun () -> phase 1u) ignore
        interrupted "DoG" (fun () -> dog 1u) ignore
        interrupted "Hessian" (fun () -> StackPoints.hessianKeypointsChunk<byte> 1. "Blob" 0. 1u) ignore
        interrupted "mesh" (fun () -> mesh) ignore
        interrupted "serial" (fun () -> serial) (fst >> Chunk.decRef)
        interrupted "batched dilation" dilate Chunk.decRef
        interrupted "slab labels" (fun () -> labels) Chunk.decRef
        interrupted "affine" (fun () -> affine 12) Chunk.decRef

        testCase "batched lines release retained planes after a bad input shape" <| fun _ ->
            Chunk.resetStats ()
            let input z = slice (if z = 10 then 8 else 9) z
            Expect.throws (fun () ->
                source 12 input |> apply (dilate ()) |> AsyncSeq.iter Chunk.decRef |> Async.RunSynchronously)
                "Inconsistent XY shape must stop the stream"
            checkPool ()

        testCase "serial starts with independent identity on each enumeration" <| fun _ ->
            Chunk.resetStats ()
            let stage = StackSerialSections.serialEstTransChunk<byte> 1 "SSDAffine" 0.5 1.
            let stream = source 3 (slice 9) |> apply stage
            for _ in 1..2 do
                let manifests =
                    stream |> AsyncSeq.map (fun (c,m) -> Chunk.decRef c; m.Transforms.Head) |> drain
                Expect.equal (manifests |> List.map _.Slice) [0;1;2] "Fresh ordinals"
                Expect.equal manifests.Head.Matrix [[1.;0.;0.];[0.;1.;0.];[0.;0.;1.]] "No predecessor"
            checkPool ()

        testCase "LoG emits physical indices or logical coordinates, independent of stride" <| fun _ ->
            for indexed in [false;true] do
                let point z = if indexed then 14.,24.,float (50 + 2*z) else 4.,4.,float z
                for stride in [1u;4u;18u] do
                    Chunk.resetStats ()
                    let input z =
                        let c = slice 9 z
                        if indexed then Chunk.withIndex (10,20,50 + 2*z) c else c
                    let points =
                        source 18 input |> apply (log stride) |> drain
                        |> List.collect _.Points |> List.map (fun p -> p.X,p.Y,p.Z)
                        |> List.filter (fun (x,y,_) -> if indexed then x=14. && y=24. else x=4. && y=4.)
                    Expect.equal points [point 3; point 13] "Two distinct global impulses"
                    checkPool ()

        testCase "scale detectors dispatch, preserve signed impulse scores and include both Z ends" <| fun _ ->
            let run (stage:Stage<Chunk<float32>,StackPoints.PointSet>) z0 =
                Chunk.resetStats()
                let input z =
                    let c = Chunk.create<float32> (11UL,9UL,1UL)
                    let data = Chunk.span c
                    data.Clear()
                    if z = z0 then data[48] <- 1.f
                    Chunk.withIndex (10,20,50+2*z) c
                let before = KernelBackend.snapshot()
                let groups = source 10 input |> apply stage |> drain
                checkPool()
                Expect.isGreaterThan (KernelBackend.snapshot()).Calls before.Calls "Rust processed Float32 planes"
                Expect.equal groups.Length 3 "Two full groups and a partial tail"
                groups |> List.collect _.Points
                |> List.find (fun p -> p.X = 14. && p.Y = 24. && p.Z = float (50+2*z0))
            // Frozen center scores (Float64 LoG/DoG, Float32 Hessian).
            for stage,score,tol in
                [ StackPoints.logBlobKeypointsChunk 0.8 0.0001 4u, 0.25817881144817822, 3e-4*0.8*0.8
                  // At the center gradient=0, so divide the unscaled LoG by epsilon.
                  StackPoints.phaseCongruencyKeypointsChunk 0.8 0.0001 4u, 403404.39288777841, 4.034
                  StackPoints.dogKeypointsChunk 0.6 1.4 5u 0.0001 4u, -0.18538627661894846, 4e-5
                  StackPoints.hessianKeypointsChunk 0.8 "Blob" 0. 4u, 0.00063737970776855946, 2e-5 ] do
                for z in [0;4;9] do
                    let peak = run stage z
                    Expect.isLessThan (abs (peak.Response-score)) tol "Centered response including physical Z ends"

        testCase "phase scores use the shared blur and inclusive Double threshold" <| fun _ ->
            let run threshold =
                Chunk.resetStats()
                let input z =
                    let c = Chunk.create<float32> (11UL,9UL,1UL)
                    let rng = Random(z+123)
                    let pixels = Chunk.span c
                    for i = 0 to pixels.Length-1 do pixels[i] <- rng.NextSingle()
                    c
                let stage = StackPoints.phaseCongruencyKeypointsChunk<float32> 0.8 threshold 4u
                let before = (KernelBackend.snapshot()).Calls
                let groups = source 10 input |> apply stage |> drain
                checkPool()
                Expect.equal ((KernelBackend.snapshot()).Calls-before) 15L "Ten advances and five flush planes"
                groups |> List.collect _.Points
            let points = run 0.0001
            Expect.equal points.Length 21 "Seeded Double baseline"
            let p = points.Head
            Expect.equal (p.X,p.Y,p.Z,p.Scale) (2.,1.,1.,0.8) "First strict peak"
            let score = 6.1414129320000086
            Expect.isLessThan (abs (p.Response-score)) (1e-3*(1.+score)) "Double score baseline"
            Expect.contains (run p.Response) p "Threshold is inclusive"
            Expect.isFalse (List.contains p (run (Math.BitIncrement p.Response))) "Do not narrow the threshold"

        testCase "phase scratch does not grow with stride or depth" <| fun _ ->
            let run depth stride =
                Chunk.resetStats()
                source depth (slice 9) |> apply (phase stride) |> drain |> ignore
                checkPool()
                (Chunk.stats()).PeakLiveBytes
            Expect.equal (run 16 1u) (run 128 64u) "Fixed plane budget"

        testCase "phase rejects flat plateaus without mutating a borrowed singleton" <| fun _ ->
            Chunk.resetStats()
            let c = Chunk.create<double> (11UL,9UL,1UL)
            try
                (Chunk.span c).Fill 0.75
                let saved = Array.copy c.Bytes
                let stage = StackPoints.phaseCongruencyKeypointsChunk<double> 0.8 0. 1u
                let groups = AsyncSeq.singleton (Chunk.incRef c) |> apply stage |> drain
                Expect.equal (groups |> List.map _.Points) [[];[]] "Strict selector and exact-stride tail"
                Expect.equal c.Bytes saved "Source and guard unchanged"
                Expect.equal c.RefCount.Value 1 "Only the caller retains the source"
            finally Chunk.decRef c
            checkPool()

        testCase "DoG uses the double contrast boundary and leaves borrowed input untouched" <| fun _ ->
            Chunk.resetStats()
            let c = Chunk.create<float32> (11UL,9UL,1UL)
            try
                let values = Chunk.span c
                values.Clear()
                values[48] <- 1.f
                let original = Array.copy c.Bytes
                let run threshold =
                    let stage = StackPoints.dogKeypointsChunk<float32> 0.6 1.4 5u threshold 4u
                    AsyncSeq.singleton (Chunk.incRef c) |> apply stage |> drain |> List.collect _.Points
                    |> List.tryFind (fun p -> p.X=4. && p.Y=4. && p.Scale=0.6)
                let peak = (run 0.).Value
                let contrast = abs peak.Response
                Expect.equal (run contrast) (Some peak) "Include exact threshold"
                Expect.isNone (run (Math.BitIncrement contrast)) "Do not narrow the threshold"
                Expect.equal c.Bytes original "Active bytes and pool slack are unchanged"
                Expect.equal c.RefCount.Value 1 "Only the caller retains the input"
            finally Chunk.decRef c
            checkPool()

        testCase "keypoint strides preserve scores, global coordinates and scale grouping" <| fun _ ->
            let input z =
                let c = Chunk.create<byte> (13UL,9UL,1UL)
                Random(z+17).NextBytes(c.Bytes.AsSpan(0,c.ByteLength))
                c
            for detector in
                [ dog; log; phase
                  StackPoints.hessianKeypointsChunk 0.8 "Tube" 0.
                  StackPoints.hessianKeypointsChunk 0.8 "Sheet" 0. ] do
                let run stride =
                    Chunk.resetStats()
                    let groups = source 17 input |> apply (detector stride) |> drain
                    checkPool()
                    for i,g in List.indexed groups do
                        let order = g.Points |> List.map (fun p -> p.Scale,p.Z,p.Y,p.X)
                        Expect.equal order (List.sort order) "Scale first within each group"
                        for p in g.Points do Expect.equal (int p.Z / int stride) i "Correct emission group"
                    groups |> List.collect _.Points |> List.sort
                let expected = run 17u
                Expect.isNonEmpty expected "Actual peaks"
                for stride in [1u;4u;25u] do Expect.equal (run stride) expected "Same peaks at every stride"

        testCase "DoG storage is independent of depth and releases after invalid input" <| fun _ ->
            let stage = dog 4u
            let run depth =
                Chunk.resetStats()
                source depth (slice 9) |> apply stage |> drain |> ignore
                checkPool()
                (Chunk.stats()).PeakLiveBytes
            Expect.equal (run 32) (run 128) "No pyramid or accumulated history"
            Expect.throws (fun () ->
                source 15 (fun z -> slice (if z=11 then 8 else 9) z) |> apply stage |> drain |> ignore)
                "Shape change after warm-up"
            checkPool()

        testCase "keypoint rings survive singleton axes, long support and cancellation" <| fun _ ->
            let stage = StackPoints.logBlobKeypointsChunk<byte> 11. 0. 1u
            Chunk.resetStats()
            Expect.isEmpty (source 0 (slice 9) |> apply stage |> drain) "Empty stream"
            for width,height in [1UL,4UL;4UL,1UL;1UL,1UL] do
                let singleton _ = Chunk.create<byte> (width,height,1UL)
                let groups = source 1 singleton |> apply stage |> drain
                Expect.equal (groups |> List.map _.Points) [[];[]] "No XY interior; preserve terminal group"
                checkPool()

            for detector in [dog;phase] do
                use cts = new Threading.CancellationTokenSource()
                let input = asyncSeq {
                    yield! source 16 (slice 9)
                    cts.Cancel()
                    do! Async.Sleep 1
                }
                let work = input |> apply (detector 3u) |> AsyncSeq.iter ignore
                Expect.throwsT<OperationCanceledException>
                    (fun () -> Async.RunSynchronously(work,cancellationToken=cts.Token)) "Cancellation must propagate"
                checkPool()

        testCase "concurrent streams share plans but never keypoint scratch" <| fun _ ->
            Chunk.resetStats()
            let stage = dog 3u
            let run seed =
                let input z =
                    let c = slice 9 z
                    Random(seed+z).NextBytes(c.Bytes.AsSpan(0,c.ByteLength))
                    c
                source 15 input |> apply stage |> AsyncSeq.toListAsync
            let expected = Array.init 3 (fun i -> run i |> Async.RunSynchronously)
            let actual = Array.init 3 run |> Async.Parallel |> Async.RunSynchronously
            Expect.equal actual expected "Each enumeration has its own buffers and coordinates"
            checkPool()

        testCase "tensor peaks and scores match single-window processing including seams" <| fun _ ->
            let input z =
                let c = slice 16 z
                Random(z).NextBytes(c.Bytes.AsSpan(0,c.ByteLength))
                c
            let detectors =
                [ StackPoints.forstner3DKeypointsChunk<byte> 1. 1. 0.
                  StackPoints.harris3DKeypointsChunk<byte> 0.5 1. 0.04 -1.e9 ]
            for detect in detectors do
                let run stride =
                    source 36 input |> apply (detect stride) |> drain |> List.collect _.Points
                let expected = run 36u
                Expect.isNonEmpty expected "Exercise actual peaks"
                for stride in [1u;7u] do
                    Expect.equal (run stride) expected "Same coordinates, order and scores"

        testCase "slab labels replay late bridges without retaining the label volume" <| fun _ ->
            Chunk.resetStats ()
            let input z =
                let c = slice 9 0
                c.Bytes[1] <- 1uy
                c.Bytes[3] <- 1uy
                if z = 32 then c.Bytes[2] <- 1uy
                c.Bytes[80] <- 1uy
                c
            let outputs =
                source 33 input |> apply labels
                |> AsyncSeq.map (fun c ->
                    try
                        let p = Chunk.span c
                        p[1],p[3],p[80]
                    finally Chunk.decRef c)
                |> drain
            Expect.equal outputs (List.replicate 33 (1u,1u,2u)) "Late merge preserves compact ordering"
            checkPool ()
            Expect.isLessThan (Chunk.stats()).PeakLive 16L "Only slab and boundary planes should be live"

        testCase "labels have identical scan-order IDs for all partitions" <| fun _ ->
            let input z =
                let c = slice 9 0
                let random = Random(z)
                for i = 0 to c.ByteLength-1 do
                    c.Bytes[i] <- if random.Next(4) = 0 then 1uy else 0uy
                c
            let run depth size workers =
                Chunk.resetStats ()
                let stage = StackConnectedComponents.connectedComponentsSauf3DUInt8UInt32ParallelCollect size workers
                let result =
                    source depth input |> apply stage
                    |> AsyncSeq.map (fun c ->
                        try (Chunk.span c).ToArray()
                        finally Chunk.decRef c)
                    |> drain
                checkPool ()
                result
            for depth in [0;1;8;13] do
                let expected = run depth 16 1
                for size, workers in [1,1; 3,4; 4,2; 7,3] do
                    Expect.equal (run depth size workers) expected "Same labels as the unpartitioned scan"

        testCase "labeling releases partial worker results and pending inputs" <| fun _ ->
            for bad in [8; 11] do
                Chunk.resetStats ()
                let input z = slice (if z = bad then 8 else 9) z
                Expect.throws (fun () ->
                    source 12 input |> apply labels |> AsyncSeq.iter Chunk.decRef |> Async.RunSynchronously)
                    "Reject inconsistent dimensions even after opening the replay file"
                checkPool ()

        testCase "window stages preserve their scheduler lead" <| fun _ ->
            Expect.equal (mesh.Build()).Profile (Window(2u,1u,1u,0u,2u)) "Two-plane mesh"
            Expect.equal ((log 4u).Build()).Profile (Window(12u,4u,4u,0u,12u)) "LoG support"

        testCase "mesh padding extends the actual slice origins" <| fun _ ->
            Chunk.resetStats ()
            let run start =
                let input z =
                    let c = slice 9 3
                    match start with
                    | Some first -> Chunk.withIndex (0,0,first + z) c
                    | None -> c
                let zs =
                    source 3 input |> apply mesh |> drain
                    |> List.collect _.Triangles
                    |> List.collect (fun t -> [t.A.Z; t.B.Z; t.C.Z])
                List.min zs, List.max zs
            Expect.equal (run None) (-0.5, 2.5) "Logical stack extent"
            Expect.equal (run (Some 50)) (49.5, 52.5) "Nonzero origin"
            checkPool ()

        testCase "affine streams outputs and cleans up interpolation errors" <| fun _ ->
            Chunk.resetStats ()
            source 8 (slice 9) |> apply (affine 8) |> AsyncSeq.iter Chunk.decRef |> Async.RunSynchronously
            checkPool ()
            Expect.isLessThanOrEqual (Chunk.stats()).PeakLive 9L "At most one output with source"
            let failing = StackAffineResampler.resampleAffineChunk (fun _ _ _ -> failwith "interpolate")
                              (geom 8) (geom 8) { A=identity3; T=(geom 8).Origin } 0uy
            Expect.throws (fun () -> source 8 (slice 9) |> apply failing |> drain |> ignore) "Interpolation error"
            checkPool ()
    ]
