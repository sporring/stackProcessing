// SPDX-License-Identifier: MPL-2.0
// dotnet fsi --optimize+ --lib:<Release test output> --exec TypedSpans.fsx
#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Cost.dll"
#r "StackProcessing.Core.dll"
#r "StackProcessing.dll"
#r "ChunkProcessing.dll"

open System
open System.Diagnostics
open StackCore
open StackProcessing
open FSharp.Control

let width, height, depth = 512, 256, 8
let size = width * height
let sample i = i % 4096
let input = Array.init depth (fun _ -> Chunk.create<uint16> (uint64 width,uint64 height,1UL))

let benchmark name (stage:Stage<Chunk<uint16>,'U>) expectedCount check release =
    let run verify =
        let mutable n = 0
        let stream = input |> Seq.map Chunk.incRef |> AsyncSeq.ofSeq
        (stage.Build()).Apply false stream
        |> AsyncSeq.iter (fun result ->
            try
                if verify then check result
                n <- n + 1
            finally release result)
        |> Async.RunSynchronously
        if n <> expectedCount then failwithf "%s emitted %d items" name n

    let timed () =
        let before = Chunk.stats()
        let bytes = GC.GetTotalAllocatedBytes(true)
        let start = Stopwatch.GetTimestamp()
        run false
        let ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds
        let allocated = GC.GetTotalAllocatedBytes(true) - bytes
        let after = Chunk.stats()
        let rentals = after.Created - before.Created
        if after.Released - before.Released <> rentals || after.LiveBytes <> before.LiveBytes then
            failwithf "%s pool imbalance" name
        ms, allocated, rentals

    run true
    let warmup,_,_ = timed ()
    let trials = Array.init 7 (fun _ -> timed ())
    let elapsed,_,rentals = (Array.sort trials)[3]
    let allocated = (trials |> Array.map (fun (_,b,_) -> b) |> Array.sort)[3]
    printfn "%s,%.4f,%.4f,%d,%d" name warmup elapsed allocated rentals

let checkPixels expected chunk =
    let pixels = Chunk.span chunk
    if pixels.Length <> size then failwith "Incorrect plane size"
    for i = 0 to size - 1 do
        if pixels[i] <> expected (sample i) then failwithf "Mismatch at %d" i

try
    for plane in input do
        let pixels = Chunk.span plane
        for i = 0 to size - 1 do pixels[i] <- uint16 (sample i)
    printfn "operation,warmup_ms,median_ms,managed_bytes,rentals"
    benchmark "stats" (computeStats ()) 1 (fun s ->
        let n = float (size * depth)
        let variance = (4096. * 4096. - 1.) / 12. * n / (n - 1.)
        if s.NumPixels <> uint64 n || s.Min <> 0. || s.Max <> 4095. || s.Sum <> n * 2047.5
           || Operators.abs (s.Mean - 2047.5) > 1e-7 || Operators.abs (s.Var - variance) > 1e-4
           || Operators.abs (s.Std - Operators.sqrt variance) > 1e-7 then failwith "Statistics mismatch") ignore
    let squareSum x =
        let mutable total = 0.f
        for _ = 1 to depth do total <- total + float32 (x * x)
        total
    benchmark "square" (sumProjection "square") 1 (checkPixels squareSum) Chunk.decRef
    for bins in [16;4096] do
        let step = 4096 / bins
        benchmark $"bins{bins}" (imageHistogramFixedBins 0. (float (4096-step)) (uint32 bins)) 1 (fun h ->
            if h.Counts.Count <> bins then failwith "Wrong bin count"
            for i = 0 to bins - 1 do
                if h.Counts[float (step*i)] <> uint64 (size * depth / bins) then failwith "Bin mismatch") ignore
    benchmark "cast" cast<uint16,float32> depth (checkPixels float32) Chunk.decRef
    benchmark "stretch" (intensityStretch 0. 4095. 4095. 0.) depth
        (checkPixels (fun x -> uint16 (4095-x))) Chunk.decRef
finally
    Array.iter Chunk.decRef input
