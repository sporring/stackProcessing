// SPDX-License-Identifier: MPL-2.0
module Batched

open System.Diagnostics
open FSharp.Control
open StackCore

let private measure name depth (stage:Stage<'T,'U>) borrow release =
    let run () =
        let before = Chunk.stats()
        let calls = (KernelBackend.snapshot()).Calls
        let timer = Stopwatch.StartNew()
        AsyncSeq.init (int64 depth) (fun _ -> borrow())
        |> (stage.Build()).Apply false
        |> AsyncSeq.iter release
        |> Async.RunSynchronously
        timer.Stop()
        let after = Chunk.stats()
        if after.Live<>before.Live then failwith "Unbalanced chunk ownership"
        timer.Elapsed.TotalMilliseconds,after.Created-before.Created,(KernelBackend.snapshot()).Calls-calls
    let cold,_,_ = run()
    let ms,rents,calls = Array.init 9 (fun _ -> run()) |> Array.sort |> fun a -> a[4]
    printfn "%s depth=%d cold=%.3f ms=%.3f rentals=%d calls=%d" name depth cold ms rents calls

let run () =
    for n,d in [1,512;4096,128;65536,16] do
        let c = Chunk.create<uint16> (uint64 n,1UL,1UL)
        try
            for i = 0 to n-1 do (Chunk.span c)[i] <- uint16 (i*37)
            let model = ChunkCore.ChunkFunctions.UInt16Counts(Array.create 65536 3UL)
            measure $"dense-{n}" d (StackChunk.histogramEqualizationDense model) (fun () -> Chunk.incRef c) Chunk.decRef
        finally Chunk.decRef c
    let size = 128UL,128UL,1UL
    let input : VectorChunk<float32> =
        { SpatialSize=size; Components=Array.init 6 (fun _ -> Chunk.create size) }
    try
        let rng = System.Random 37
        for c in input.Components do
            let a = Chunk.span c
            for i = 0 to a.Length-1 do a[i] <- rng.NextSingle()-0.5f
        for name,stage in ["values", StackChunk.symmetricMatrixEigenvaluesFloat32 1
                           "vector", StackChunk.symmetricMatrixEigenvectorFloat32 1 0u
                           "system", StackChunk.symmetricMatrixEigensystemFloat32 1] do
            measure name 16 stage (fun () -> Chunk.incRefVector input) Chunk.decRefVector
    finally Chunk.decRefVector input

// Uniform masses with an integral CDF midpoint and integral gap interpolation.
let wide () =
    for bins,n,depth in [16,4096,64;4096,65536,8] do
        let key i = uint64 (2*bins*i)
        let model = Map.ofList [for i in 0..bins-1 -> key i,1UL]
        let stage = StackChunk.histogramEqualizationSparse model
        let c = Chunk.create<uint64> (uint64 n,1UL,1UL)
        try
            let position i = (i*37) % (2*bins-1)
            for i = 0 to n-1 do (Chunk.span c)[i] <- uint64 (bins * position i)
            let name = $"sparse-u64-{bins}"
            let validate (dst:Chunk<uint64>) =
                try
                    for i = 0 to n-1 do
                        if (Chunk.span dst)[i] <> uint64 ((bins-1)*(position i+1)) then
                            failwithf "Incorrect sparse replay at %d" i
                finally Chunk.decRef dst
            AsyncSeq.singleton (Chunk.incRef c) |> (stage.Build()).Apply false
            |> AsyncSeq.iter validate |> Async.RunSynchronously
            measure name depth stage (fun () -> Chunk.incRef c) Chunk.decRef
        finally Chunk.decRef c
