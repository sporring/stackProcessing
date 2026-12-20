// SPDX-License-Identifier: MPL-2.0
// The Gorpho/pygorpho coefficient table retains its MIT notice. See THIRD_PARTY_NOTICES.md.
module StackBinaryMorphology

open System
open System.Threading.Tasks
open FSharp.Control
open SlimPipeline
open StackCore

let private chunkZonohedralLineStage operatorName batchSize lineIndex (pass:ChunkProcessing.BinaryPass) =
    let support = pass.Before + 1 + pass.After
    let suffix = if batchSize = 1 then "" else $".parallel{batchSize}"
    let name = $"chunkBinary{operatorName}Zonohedral{suffix}.line{lineIndex}"
    let memoryNeed n = n * (uint64 support + 2UL * uint64 batchSize - 1UL)
    let profile = Window(uint support + uint batchSize, 1u, 0u, 0u, uint batchSize)

    let apply _debug (input:AsyncSeq<Chunk<byte>>) = asyncSeq {
        let queue = ResizeArray<Chunk<byte>>()
        let mutable first = 0UL
        let mutable next = 0UL
        let mutable depth = 0UL
        let mutable shape = (0UL,0UL)
        let descriptors = Array.init batchSize (fun _ -> Array.zeroCreate<ChunkProcessing.Plane> support)

        // The queue owns every input until all workers have returned. Each
        // worker borrows its own descriptor table, never a packed halo.
        let processBatch count =
            let outputs = Array.zeroCreate<Chunk<byte>> count
            let run i =
                let z = next + uint64 i
                let struct (start,length) = pass.InputRange(depth,z)
                let planes = descriptors[i]
                let index = int (start - first)
                try
                    for j = 0 to length - 1 do
                        let c = queue[index+j]
                        planes[j] <- ChunkProcessing.Plane(start + uint64 j, c.Bytes, c.ByteLength)
                    outputs[i] <- KernelBackend.binaryLine pass depth z planes length shape
                finally
                    Array.Clear(planes,0,length)
            try
                if count = 1 then run 0
                else Parallel.For(0,count,Action<int> run) |> ignore
                next <- next + uint64 count
                let drop = int (next - first) - pass.Before
                if drop > 0 then
                    for i = 0 to drop - 1 do Chunk.decRef queue[i]
                    queue.RemoveRange(0,drop)
                    first <- first + uint64 drop
                outputs
            with _ ->
                for c in outputs do
                    if not (isNull (box c)) then Chunk.decRef c
                reraise()

        let emit count = seq {
            let outputs = processBatch count
            let mutable i = 0
            try
                while i < count do
                    let c = outputs[i]
                    i <- i + 1
                    yield c
            finally
                for j = i to count - 1 do Chunk.decRef outputs[j]
        }

        try
            for c in input do
                queue.Add c
                let w,h,d = c.Size
                if depth = 0UL then shape <- (w,h)
                if d <> 1UL || w = 0UL || h = 0UL || (w,h) <> shape then
                    invalidArg "chunk" $"{name} requires equally sized nonempty XY slices, got {c.Size}."
                depth <- depth + 1UL
                // Until EOF observed depth is sufficient only for complete right halos.
                if depth - next >= uint64 batchSize + uint64 pass.After then
                    for output in emit batchSize do yield output
            while next < depth do
                for output in emit (int (min (uint64 batchSize) (depth-next))) do yield output
        finally
            for c in queue do Chunk.decRef c
    }

    Stage.fromAsyncSeqWithPipeProfile name apply profile (ProfileTransition.create Streaming Streaming)
        (StageMemoryModel.fromSinglePeak Map memoryNeed) id

[<Runtime.CompilerServices.MethodImpl(Runtime.CompilerServices.MethodImplOptions.NoInlining)>]
let private binaryPasses erode radius workers =
    let op = if erode then ChunkProcessing.BinaryFilter.Erode else ChunkProcessing.BinaryFilter.Dilate
    let name = if erode then "Erode" else "Dilate"
    ChunkProcessing.Native.BinaryPlan(op,radius)
    |> Array.mapi (chunkZonohedralLineStage name workers)
    |> Array.reduce Stage.compose

let private binaryStage erode radius workers : Stage<Chunk<byte>,Chunk<byte>> =
    if radius > 32u then invalidArg "radius" "Binary morphology supports radii 0 through 32."
    if radius = 0u then
        Stage.map "chunkBinaryZonohedral.identity" (fun _ chunk -> chunk) id id
    else
        KernelBackend.require "binary morphology" true
        binaryPasses erode radius (max 1 workers)

let binaryDilateZonohedral radius = binaryStage false radius 1
let binaryDilateZonohedralParallel radius windowSize = binaryStage false radius windowSize
let binaryErodeZonohedral radius = binaryStage true radius 1
let binaryErodeZonohedralParallel radius windowSize = binaryStage true radius windowSize

let binaryOpeningZonohedral radius : Stage<Chunk<uint8>, Chunk<uint8>> =
    Stage.compose (binaryErodeZonohedral radius) (binaryDilateZonohedral radius)

let binaryOpeningZonohedralParallel radius windowSize : Stage<Chunk<uint8>, Chunk<uint8>> =
    Stage.compose (binaryErodeZonohedralParallel radius windowSize) (binaryDilateZonohedralParallel radius windowSize)

let binaryClosingZonohedral radius : Stage<Chunk<uint8>, Chunk<uint8>> =
    Stage.compose (binaryDilateZonohedral radius) (binaryErodeZonohedral radius)

let binaryClosingZonohedralParallel radius windowSize : Stage<Chunk<uint8>, Chunk<uint8>> =
    Stage.compose (binaryDilateZonohedralParallel radius windowSize) (binaryErodeZonohedralParallel radius windowSize)

let private binaryDifferenceStage name : Stage<Chunk<uint8> * Chunk<uint8>, Chunk<uint8>> =
    KernelBackend.require name true
    let mapper _debug ((a, b): Chunk<uint8> * Chunk<uint8>) =
        try
            if a.Size <> b.Size then
                invalidArg "b" $"{name} expects paired chunks with identical sizes, got {a.Size} and {b.Size}."

            if a.ByteLength > 0 then KernelBackend.logic KernelBackend.Difference a b
            else Chunk.create<uint8> a.Size

        finally
            Chunk.decRef a
            Chunk.decRef b

    Stage.map name mapper (fun n -> 3UL * n) id

let binaryWhiteTopHatZonohedral radius : Stage<Chunk<uint8>, Chunk<uint8>> =
    forkChunk (Stage.map "chunkBinaryWhiteTopHatZonohedral.input" (fun _ chunk -> chunk) id id, binaryOpeningZonohedral radius)
    --> binaryDifferenceStage "chunkBinaryWhiteTopHatZonohedral"

let binaryWhiteTopHatZonohedralParallel radius windowSize : Stage<Chunk<uint8>, Chunk<uint8>> =
    forkChunk (Stage.map $"chunkBinaryWhiteTopHatZonohedral.parallel{windowSize}.input" (fun _ chunk -> chunk) id id, binaryOpeningZonohedralParallel radius windowSize)
    --> binaryDifferenceStage $"chunkBinaryWhiteTopHatZonohedral.parallel{windowSize}"

let binaryBlackTopHatZonohedral radius : Stage<Chunk<uint8>, Chunk<uint8>> =
    forkChunk (binaryClosingZonohedral radius, Stage.map "chunkBinaryBlackTopHatZonohedral.input" (fun _ chunk -> chunk) id id)
    --> binaryDifferenceStage "chunkBinaryBlackTopHatZonohedral"

let binaryBlackTopHatZonohedralParallel radius windowSize : Stage<Chunk<uint8>, Chunk<uint8>> =
    forkChunk (binaryClosingZonohedralParallel radius windowSize, Stage.map $"chunkBinaryBlackTopHatZonohedral.parallel{windowSize}.input" (fun _ chunk -> chunk) id id)
    --> binaryDifferenceStage $"chunkBinaryBlackTopHatZonohedral.parallel{windowSize}"

let binaryGradientZonohedral radius : Stage<Chunk<uint8>, Chunk<uint8>> =
    forkChunk (binaryDilateZonohedral radius, binaryErodeZonohedral radius)
    --> binaryDifferenceStage "chunkBinaryGradientZonohedral"

let binaryGradientZonohedralParallel radius windowSize : Stage<Chunk<uint8>, Chunk<uint8>> =
    forkChunk (binaryDilateZonohedralParallel radius windowSize, binaryErodeZonohedralParallel radius windowSize)
    --> binaryDifferenceStage $"chunkBinaryGradientZonohedral.parallel{windowSize}"

let binaryContourZonohedral (_fullyConnected: bool) : Stage<Chunk<uint8>, Chunk<uint8>> =
    forkChunk (Stage.map "chunkBinaryContourZonohedral.input" (fun _ chunk -> chunk) id id, binaryErodeZonohedral 1u)
    --> binaryDifferenceStage "chunkBinaryContourZonohedral"

let binaryContourZonohedralParallel (_fullyConnected: bool) windowSize : Stage<Chunk<uint8>, Chunk<uint8>> =
    forkChunk (Stage.map $"chunkBinaryContourZonohedral.parallel{windowSize}.input" (fun _ chunk -> chunk) id id, binaryErodeZonohedralParallel 1u windowSize)
    --> binaryDifferenceStage $"chunkBinaryContourZonohedral.parallel{windowSize}"
