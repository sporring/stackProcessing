// SPDX-License-Identifier: MPL-2.0
// Run with each Release assembly directory, as in CHUNKPROCESSING_RESULTS.md.
#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Core.dll"
#r "ChunkProcessing.dll"

open System
open System.Diagnostics
open System.Security.Cryptography
open FSharp.Control
open StackCore

let measure width height depth workers =
    Chunk.resetStats()
    let random = Random(31)
    let src = Array.init depth (fun _ ->
        let c = Chunk.create<float32> (uint64 width,uint64 height,1UL)
        for i = 0 to width*height-1 do
            (Chunk.span c)[i] <- random.NextSingle() - 0.5f
        c)
    let stage = StackChunk.structureTensorNativeParallelCollect workers 1. 2 1.5 3
    let apply = (stage.Build()).Apply false
    use hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
    let run verify =
        let before = Chunk.stats()
        let mutable count = 0
        let start = Stopwatch.GetTimestamp()
        src |> AsyncSeq.ofSeq |> AsyncSeq.map Chunk.incRef |> apply
        |> AsyncSeq.iter (fun v ->
            try
                if verify then
                    if v.Components.Length <> 6 then failwith "Incorrect channel count"
                    for c in v.Components do
                        if c.ByteLength <> width*height*4 then failwith "Incorrect plane size"
                        hash.AppendData(c.Bytes,0,c.ByteLength)
                count <- count + 1
            finally Chunk.decRefVector v)
        |> Async.RunSynchronously
        let ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds
        let after = Chunk.stats()
        if count <> depth || after.Live <> before.Live || after.LiveBytes <> before.LiveBytes then
            failwith "Incorrect output length or outstanding rentals"
        ms, after.Created - before.Created, after.Released - before.Released
    try
        run true |> ignore
        let digest = Convert.ToHexString(hash.GetHashAndReset())
        run false |> ignore
        let ms,rentals,returns = (Array.init 7 (fun _ -> run false) |> Array.sort)[3]
        printfn "%d,%d,%d,%d,%.3f,%d,%d,%d,%s" width height depth workers ms rentals returns
            (Chunk.stats()).PeakLiveBytes digest
    finally
        Array.iter Chunk.decRef src
    if (Chunk.stats()).Live <> 0L then failwith "Outstanding input owners"

printfn "width,height,depth,workers,median_ms,rentals,returns,peak_bytes,sha256"
for workers in [1;3] do
    measure 65 33 11 workers
    measure 257 129 17 workers
