// SPDX-License-Identifier: MPL-2.0
// Run with --lib:<Release test output> against both builds, in separate processes.
#r "ChunkProcessing.dll"
#r "Chunk.Core.dll"
#r "FSharp.Control.AsyncSeq.dll"
#r "SlimPipeline.dll"
#r "StackProcessing.Core.dll"
open System
open FSharp.Control
open StackCore
open StackPoints

let run name (stage:Stage<Chunk<float32>,PointSet>) width height depth pattern =
    Chunk.resetStats()
    let input = AsyncSeq.init (int64 depth) (fun z ->
        let c = Chunk.create<float32>(uint64 width,uint64 height,1UL)
        let values = Chunk.span c
        let rng = Random(int z + 123)
        for i in 0..values.Length-1 do
            values[i] <-
                match pattern with
                | "random" -> rng.NextSingle()
                | "flat" -> 0.75f
                | "tie" when z = 4L && i / width = 4 && (i % width = 4 || i % width = 5) -> 1.f
                | "impulse" when z = 4L && i = 4*width+4 -> 1.f
                | _ -> 0.f
        c)
    let before = GC.GetTotalAllocatedBytes(true)
    let timer = Diagnostics.Stopwatch.StartNew()
    let groups = (stage.Build()).Apply false input |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
    timer.Stop()
    let allocated = GC.GetTotalAllocatedBytes(true) - before
    let stats = Chunk.stats()
    let points = groups |> Array.collect (fun group -> List.toArray group.Points)
    printfn "run %s %s %dx%dx%d %d %d %.3f %d %d %d" name pattern width height depth groups.Length points.Length timer.Elapsed.TotalMilliseconds allocated stats.PeakLiveBytes stats.Live
    if stats.Live <> 0L then failwith "Unbalanced keypoint stage"
    if width < 32 && not (fsi.CommandLineArgs |> Array.contains "--timings") then
        for p in points do
            printfn "point %s %s %g %g %g %.17g %.17g" name pattern p.X p.Y p.Z p.Scale p.Response

let detectors =
    [ "log", logBlobKeypointsChunk<float32> 0.8 0.0001 4u
      "dog", dogKeypointsChunk<float32> 0.6 1.4 5u 0.0001 4u
      "blob", hessianKeypointsChunk<float32> 0.8 "Blob" 0.000001 4u
      "harris", harris3DKeypointsChunk<float32> 1. 1.5 0.005 0. 4u
      "forstner", forstner3DKeypointsChunk<float32> 1. 1.5 0. 4u
      "phase", phaseCongruencyKeypointsChunk<float32> 0.8 0.0001 4u ]
    |> List.filter (fun (name,_) -> name = "phase" || not (Array.contains "--phase-only" fsi.CommandLineArgs))
for name,stage in detectors do
    for pattern in ["random";"impulse";"tie";"flat"] do run name stage 11 9 10 pattern
if fsi.CommandLineArgs |> Array.contains "--timings" then
    for name,stage in detectors do
        for _ = 1 to 7 do run name stage 11 9 10 "random"
        if fsi.CommandLineArgs |> Array.contains "--depth" then
            for depth in [16;16;16;16;32;128] do run name stage 64 64 depth "random"
