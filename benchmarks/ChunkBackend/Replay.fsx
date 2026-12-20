// SPDX-License-Identifier: MPL-2.0
// See docs/CHUNKPROCESSING_RESULTS.md. Define BASELINE for the old host.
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

type Transform = Stage<Chunk<uint16>, Chunk<uint16>>

let measure label n depth (stage:unit -> Transform) (oracle:uint16[] -> uint16[]) =
    let random = Random 42
    let pixels = Array.init (n * depth) (fun _ -> uint16 (random.Next 65536))
    let expected = oracle pixels
    let inputs = Array.init depth (fun z ->
        let c = Chunk.create<uint16> (uint64 n,1UL,1UL)
        pixels.AsSpan(z*n,n).CopyTo(Chunk.span c)
        c)
    let run verify =
        let before = Chunk.stats()
        let bytes = GC.GetTotalAllocatedBytes(true)
        let start = Stopwatch.GetTimestamp()
        let mutable index = 0
        let stream = inputs |> Seq.map Chunk.incRef |> AsyncSeq.ofSeq
        ((stage ()).Build()).Apply false stream
        |> AsyncSeq.iter (fun c ->
            try
                if verify && not ((Chunk.span c).SequenceEqual(expected.AsSpan(index,n))) then
                    failwithf "%s: output mismatch at chunk %d" label (index/n)
                index <- index + n
            finally Chunk.decRef c)
        |> Async.RunSynchronously
        let time = Stopwatch.GetElapsedTime(start).TotalMilliseconds
        let allocated = GC.GetTotalAllocatedBytes(true) - bytes
        let after = Chunk.stats()
        if index <> pixels.Length || after.Created-before.Created <> int64 depth ||
           after.Released-before.Released <> int64 depth || after.LiveBytes <> before.LiveBytes then
            failwithf "%s: cardinality or pool imbalance" label
        time,allocated
    try
        run true |> ignore
        let warm,_ = run false
        let trials = Array.init 7 (fun _ -> run false)
        for z = 0 to depth-1 do
            if not ((Chunk.span inputs[z]).SequenceEqual(pixels.AsSpan(z*n,n))) then failwith "Source modified"
        printfn "%s,%d,%d,%.5f,%.5f,%d" label n depth warm (Array.sort (Array.map fst trials)).[3] (Array.sort (Array.map snd trials)).[3]
    finally Array.iter Chunk.decRef inputs

let expected model pixels =
    let rank = Array.zeroCreate<int> 65536
    let next key count =
        let value = float rank[key] + 0.5
        rank[key] <- (rank[key]+1) % count
        value
    Array.map (fun (sample:uint16) ->
        let x = int sample
        let value =
            match model with
            | "dense" ->
                let block = x / 4096
                let pos = if x%4096 = 0 then 2.*float block + next x 2 else 2.*float (block+1)
                pos * (65535./32.)
            | "keys" when x%256 <> 0 ->
                (min 255. (float x/256.) + 0.5) * 255.
            | _ ->
                let i = x/256
                (float i + next i 4/4.) * 255.
        uint16 (Math.Round value)) pixels

printfn "operation,samples_per_chunk,chunks,warm_ms,median_ms,managed_bytes"
let dense = ChunkCore.ChunkFunctions.UInt16Counts(Array.init 65536 (fun i -> if i%4096=0 then 2UL else 0UL))
let keys = Map.ofArray (Array.init 256 (fun i -> uint16 (i*256),4UL))
let bins = StackCore.Histogram.withFixedEdges 0. 65280. 256u (Map.ofArray (Array.init 256 (fun i -> float (i*256),4UL)))
for n,depth in [257,64;65536,8;262144,4] do
    measure "dense" n depth (fun () -> histogramEqualization dense) (expected "dense")
measure "keys" 262144 4 (fun () -> histogramEqualization keys) (expected "keys")
measure "bins" 262144 4 (fun () -> histogramEqualization bins) (expected "bins")

#if !BASELINE
// Check every split output against one contiguous call with the same seed.
let noise name (stage:unit -> Transform) =
    let whole (pixels:uint16[]) =
        let c = Chunk.create<uint16> (uint64 pixels.Length,1UL,1UL)
        pixels.AsSpan().CopyTo(Chunk.span c)
        let dst = ((stage ()).Build()).Apply false (AsyncSeq.singleton c)
                  |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.exactlyOne
        try (Chunk.span dst).ToArray()
        finally Chunk.decRef dst
    measure name 65536 4 stage whole
noise "normal" (fun () -> addNormalNoiseWithSeed 27UL 0. 10.)
noise "saltPepper" (fun () -> addSaltAndPepperNoiseWithSeed 27UL 0.2 None None)
for lambda in [2.;30.;10000.] do
    noise $"poisson{lambda}" (fun () -> addPoissonNoiseWithSeed 27UL lambda)
#endif
