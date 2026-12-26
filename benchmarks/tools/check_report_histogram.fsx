// SPDX-License-Identifier: MPL-2.0
// Run with dotnet fsi --lib:<benchmark host directory> --exec ... <input root>
#r "ChunkProcessing.dll"
#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Core.dll"
#r "StackProcessing.dll"

open StackProcessing

let inputRoot = fsi.CommandLineArgs[1]
for n in [256; 512; 1024] do
    let stack = System.IO.Path.Combine(inputRoot, $"UInt8_{n}x{n}x{n}")
    // The X ramp step (3) is coprime to 256 and each row spans whole cycles.
    let expected = uint64 n * uint64 n * uint64 n / 256UL
    for workers in 1 .. 4 do
        for dense in [true; false] do
            let reducer =
                match dense, workers with
                | true, 1 -> StackChunk.histogramDenseReducer<byte> ()
                | true, w -> StackChunk.histogramDenseReducerParallel<byte> w
                | false, 1 -> StackChunk.histogramReducer<byte> ()
                | false, w -> StackChunk.histogramReducerParallel<byte> w
            let result =
                sourceWithOptimizer false (1024UL * 1024UL * 1024UL * 1024UL)
                |> read<byte> stack ".tiff"
                >=> reducer
                |> drain
            for i in 0 .. 255 do
                let actual = result.Counts[byte i]
                if actual <> expected then
                    failwith $"Side {n}, workers {workers}, dense={dense}, bin {i}: expected {expected}, got {actual}"
    printfn "Side %d: both histograms passed with 1-4 workers" n
