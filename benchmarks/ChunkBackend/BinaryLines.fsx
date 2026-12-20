// SPDX-License-Identifier: MPL-2.0
// Run first with --define:BASELINE and the previous Release assemblies.
// Pass the same scratch directory to both runs. See CHUNKPROCESSING_RESULTS.md.
#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Core.dll"
#r "ChunkProcessing.dll"

open System
open System.Diagnostics
open System.IO
open FSharp.Control
open StackBinaryMorphology
module Chunk = StackCore.Chunk

let directory = fsi.CommandLineArgs[1]
Directory.CreateDirectory(directory) |> ignore

let measure width height depth radius workers erosion =
    let stage = if erosion then binaryErodeZonohedralParallel else binaryDilateZonohedralParallel
    let apply = ((stage radius workers).Build()).Apply false
    let n = width * height
    Chunk.resetStats()
    let src = Array.init depth (fun z ->
        let c = Chunk.create<byte> (uint64 width,uint64 height,1UL)
        let random = Random(z)
        for i = 0 to n-1 do
            c.Bytes[i] <- if (random.Next(1500)=0) <> erosion then 1uy else 0uy
        c)
    let op = if erosion then "erode" else "dilate"
    let path = Path.Combine(directory,$"{op}-{width}-{height}-{depth}-{radius}-{workers}.bin")
    let run (file:FileStream option) =
        let before = Chunk.stats()
        let mutable z = 0
        let start = Stopwatch.GetTimestamp()
        src |> AsyncSeq.ofSeq |> AsyncSeq.map Chunk.incRef |> apply
        |> AsyncSeq.iter (fun c ->
            try
                if c.ByteLength <> n then failwith "Incorrect active byte count"
                match file with
                | None -> ()
                | Some stream ->
#if BASELINE
                    stream.Write(c.Bytes,0,n)
#else
                    let expected = Array.zeroCreate<byte> n
                    stream.ReadExactly(expected)
                    if not ((Chunk.span c).SequenceEqual(expected.AsSpan())) then
                        failwithf "%s plane %d differs" path z
#endif
                z <- z + 1
            finally Chunk.decRef c)
        |> Async.RunSynchronously
        let ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds
        let after = Chunk.stats()
        if z <> depth || after.Live <> before.Live || after.LiveBytes <> before.LiveBytes then
            failwith "Incorrect output length or outstanding rentals"
        ms, after.Created - before.Created, after.Released - before.Released
    try
#if BASELINE
        use file = File.Open(path,FileMode.CreateNew,FileAccess.Write)
#else
        use file = File.OpenRead(path)
        if file.Length <> int64 n * int64 depth then failwith "Wrong baseline size"
#endif
        run (Some file) |> ignore
        run None |> ignore
        let ms,rentals,returns = (Array.init 7 (fun _ -> run None) |> Array.sort)[3]
        printfn "%s,%d,%d,%d,%d,%d,%.3f,%d,%d,%d" op width height depth radius workers
            ms rentals returns (Chunk.stats()).PeakLiveBytes
    finally
        src |> Array.iter Chunk.decRef
    if (Chunk.stats()).Live <> 0L then failwith "Outstanding input owners"

printfn "operation,width,height,depth,radius,workers,median_ms,rentals,returns,peak_bytes"
for workers in [1;3] do
    for radius in [1u;3u;5u] do
        for erosion in [false;true] do
            measure 512 509 25 radius workers erosion
