// SPDX-License-Identifier: MPL-2.0
module StorageInterop

open StackProcessing
open FSharp.Control
module Chunk = StackCore.Chunk

[<EntryPoint>]
let main args =
    let src = source (256UL <<< 20)
    let input, output = args[1], args[2]
    let dataset = "/entry/data/data"
    let run () =
        match args[0] with
        | "cancel" ->
            use cts = new System.Threading.CancellationTokenSource()
            let plan =
                src |> readZarrRange<uint16> 0u 1 6u input 0 0 1 1 4
                >=> writeZarr output "cancel" 7u 6u 5u 2u 1.0 1.0 1.0 4
            let mutable seen = 0
            let work =
                (plan.stage.Value.Build()).Apply false (AsyncSeq.singleton ())
                |> AsyncSeq.iterAsync (fun () -> async {
                    seen <- seen+1
                    if seen = 2 then
                        cts.Cancel()
                        do! Async.Sleep 1
                })
            try
                Async.RunSynchronously(work,cancellationToken=cts.Token)
                failwith "Cancellation did not propagate."
            with :? System.OperationCanceledException when seen = 2 -> ()
        | "limited" ->
            // One 234-byte plane plus one 120-byte tile, not a three-plane layer.
            source 400UL |> readZarrRange<uint16> 0u 1 6u input 0 0 1 1 8
            >=> ignoreSingles () |> sink
            if (Chunk.stats()).PeakLive <> 1L then failwith "Exceeded slice budget."
        | "budget" ->
            let plan = source 500UL |> readZarrRange<uint16> 0u 1 6u input 0 0 1 1 8
            if plan.memPeak > 500UL then failwith "Exceeded worker budget."
            plan >=> ignoreSingles () |> sink
        | "rangeZ" ->
            src |> readZarrRange<uint16> 6u -2 0u input 0 0 1 1 1
            >=> writeZarr output "range" 4u 6u 5u 3u 1.0 2.0 3.0 1 |> sink
        | "aligned" ->
            src |> readZarrAlignedSlices<uint16> 1u 5u input 0 0 1 1
            >=> writeZarrAlignedSlices output "aligned" 5u 6u 5u 3u 1.0 2.0 3.0 1 |> sink
        | "randomZ" ->
            src |> readZarrRandom<uint16> 4u input 0 0 1 1 1
            >=> writeZarr output "random" 4u 6u 5u 3u 1.0 2.0 3.0 1 |> sink
        | "thick" ->
            let workers = int args[3]
            let read n = src |> readZarrThick<uint16> 0u System.UInt32.MaxValue 4u input 0 0 1 1 n
            let plan = read workers
            if workers > 1 && System.Environment.ProcessorCount > 1 && plan.memPeak <= (read 1).memPeak then
                failwith "Parallel Zarr scratch is missing from the plan."
            plan >=> writeZarrThick output "thick" 7u 6u 5u 3u 1.0 2.0 3.0 workers |> sink
        | "packed" ->
            src |> readZarrThick<uint16> 0u 6u 3u input 0 0 0 0 1
            >=> writeZarrThickWithCompression ZarrNET.Core.ZarrCompression.None output "packed" 7u 13u 9u 3u 1.0 1.0 1.0 1 |> sink
        | "shortZ" ->
            src |> readZarrAlignedSlices<uint16> 0u 6u input 0 0 1 1
            >=> take 1u
            >=> writeZarr output "short" 7u 6u 5u 3u 1.0 1.0 1.0 4 |> sink
        | "stop" ->
            src |> readZarrChunks<uint16> input 0 0 1 1
            >=> writeZarrChunks output "stop" 1.0 1.0 1.0 1
            >=> take 1u |> sink
        | "short" ->
            src |> readZarrChunks<uint16> input 0 0 1 1
            >=> take 1u
            >=> writeZarrChunks output "short" 1.0 1.0 1.0 1 |> sink
        | "zarr" ->
            src |> readZarrChunks<uint16> input 0 0 1 1
            >=> writeZarrChunks output "copy" 1.0 1.0 1.0 1
            |> sink
        | "uint64" ->
            src |> readNexusSlab<uint64> input dataset 0 1 2
            >=> writeNexus output dataset 7u 5u 3u 2u 0 1 2 |> sink
        | "float32" ->
            src |> readNexusSlab<float32> input dataset 0 1 2
            >=> writeNexus output dataset 7u 5u 3u 2u 0 1 2 |> sink
        | mode ->
            let f,y,x = int args[3],int args[4],int args[5]
            let data =
                match mode with
                | "range" -> src |> readNexusRange<uint16> 6u -2 0u input dataset f y x
                | "random" -> src |> readNexusRandom<uint16> 4u input dataset f y x
                | _ -> src |> readNexusSlab<uint16> input dataset f y x
            data >=> writeNexus output dataset (uint args[6]) 5u 3u 2u f y x |> sink
    try
        try run (); 0
        with ex -> eprintfn "%s" ex.Message; 2
    finally
        let stats = Chunk.stats()
        if stats.Live <> 0L || stats.Created <> stats.Released then failwith $"Leaked chunks: {stats}"
