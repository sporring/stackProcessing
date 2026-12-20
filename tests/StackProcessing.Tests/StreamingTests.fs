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
        early "LoG" (fun () -> log 1u) ignore
        early "mesh" (fun () -> mesh) ignore
        early "serial" (fun () -> serial) (fst >> release)
        early "batched dilation" dilate release
        early "slab labels" (fun () -> labels) release
        early "serial labels" StackConnectedComponents.connectedComponentsSauf3DUInt8UInt32 release
        early "affine" (fun () -> affine 8) release
        interrupted "LoG" (fun () -> log 1u) ignore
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
