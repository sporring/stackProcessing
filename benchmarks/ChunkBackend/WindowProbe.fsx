// SPDX-License-Identifier: MPL-2.0
// Run via window_probe.py, which isolates the instrumented binding.
#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Cost.dll"
#r "StackProcessing.Core.dll"
#r "ChunkProcessing.dll"

open System
open System.Diagnostics
open System.IO
open FSharp.Control
open StackCore
open ChunkProcessing

let width, height, depth = 512, 384, 32

let measure (csv:StreamWriter) workers name init (stage:Stage<Chunk<'T>,Chunk<'T>>) =
    let rng = Random(42)
    let source = Array.init depth (fun _ ->
        let c = Chunk.create<'T> (uint64 width,uint64 height,1UL)
        init rng c
        c)
    let bytes = source[0].ByteLength
    let expected = Array.zeroCreate<byte> (bytes * depth)
    let apply = (stage.Build()).Apply false
    let run verify packed =
        Native.PackWindows <- packed
        Native.CountCopies <- verify
        let before = Chunk.stats()
        let mutable z = 0
        let start = Stopwatch.GetTimestamp()
        source |> AsyncSeq.ofSeq |> AsyncSeq.map Chunk.incRef |> apply
        |> AsyncSeq.iter (fun c ->
            try
                if c.ByteLength <> bytes then failwith "Plane size changed"
                if verify then
                    let plane = expected.AsSpan(z*bytes, bytes)
                    let actual = c.Bytes.AsSpan(0,bytes)
                    if not packed then actual.CopyTo(plane)
                    elif not (actual.SequenceEqual(plane)) then failwithf "%s plane %d differs" name z
                z <- z + 1
            finally Chunk.decRef c)
        |> Async.RunSynchronously
        let ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds
        let after = Chunk.stats()
        if z <> depth || after.Live <> before.Live || after.LiveBytes <> before.LiveBytes ||
           after.Created-before.Created <> after.Released-before.Released ||
           source |> Array.exists (fun c -> c.RefCount.Value <> 1) then
            failwith "Incorrect output count or outstanding rentals"
        ms
    try
        Native.CopiedBytes <- 0L
        Native.Rentals <- 0L
        Native.Returns <- 0L
        run true false |> ignore
        if Native.CopiedBytes <> 0L then failwith "Unexpected packing"
        run true true |> ignore
        if Native.Rentals = 0L || Native.Rentals <> Native.Returns then failwith "Check packed control"
        for packed in [true;false] do run false packed |> ignore
        let times = Array.init 8 (fun i ->
            let firstPacked = i % 2 = 1
            let a = run false firstPacked
            let b = run false (not firstPacked)
            let borrowed,packed = if firstPacked then b,a else a,b
            csv.WriteLine(FormattableString.Invariant(
                $"{name},{width},{height},{depth},{workers},{i+1},{firstPacked},{borrowed:F6},{packed:F6},{Native.CopiedBytes},{Native.Rentals}"))
            borrowed,packed)
        let median f =
            let sorted = times |> Array.map f |> Array.sort
            (sorted[3]+sorted[4])/2.
        let borrowed,packed = median fst, median snd
        printfn "%s w%d: %.2f / %.2f ms (%.2fx), %.1f MiB" name workers borrowed packed
            (packed/borrowed) (float Native.CopiedBytes/1048576.)
    finally
        Array.iter Chunk.decRef source

let floats (rng:Random) (c:Chunk<float32>) =
    let s = Chunk.span c
    for i = 0 to s.Length-1 do s[i] <- rng.NextSingle()

let randomBytes (rng:Random) (c:Chunk<'T>) = rng.NextBytes(c.Bytes.AsSpan(0,c.ByteLength))
let mask (rng:Random) (c:Chunk<byte>) =
    for i = 0 to c.ByteLength-1 do c.Bytes[i] <- if rng.Next(500)=0 then 1uy else 0uy

let main () =
    use csv = new StreamWriter(fsi.CommandLineArgs[1])
    csv.WriteLine("stage,width,height,depth,workers,pair,packedFirst,borrowedMs,packedMs,copiedBytes,slabRentals")
    for w in [1;3] do
        let test = measure csv w
        test "z7-f32" floats (StackConvolve.convolveNativeZParallelCollect (Array.create 7 (1.f/7.f)) w)
        test "cube3-f32" floats (StackConvolve.convolveFixedKernelNativeFloat32Parallel (Array3D.create 3 3 3 (1.f/27.f)) w)
        test "gaussian7-f32" floats (StackConvolve.gaussianFilterNativeParallelCollect 1. 3 w)
        test "laplacian-f32" floats (StackChunk.laplacianFromSmoothed w)
        test "sobel-f32" floats (StackChunk.sobelMagnitudeNativeParallelCollect w)
        measure csv w "dilate3-u8" mask (StackBinaryMorphology.binaryDilateZonohedralParallel 3u w)
        measure csv w "median3-u8" randomBytes (StackMedian.median<byte> 1 w)
        measure csv w "median7-u8" randomBytes (StackMedian.median<byte> 3 w)
        measure csv w "median7-u16" randomBytes (StackMedian.median<uint16> 3 w)

main ()
