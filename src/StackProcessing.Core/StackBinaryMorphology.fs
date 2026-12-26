// SPDX-License-Identifier: MPL-2.0
// The Gorpho/pygorpho coefficient table retains its MIT notice. See THIRD_PARTY_NOTICES.md.
module StackBinaryMorphology

open System
open System.Threading.Tasks
open FSharp.Control
open SlimPipeline
open StackCore

let private chunkZonohedralLineStage (storage:'Mask -> Chunk<'T>) (size:'Mask -> uint64*uint64*uint64)
                                    bytesPerPixel applyLine operatorName batchSize lineIndex (pass:ChunkProcessing.BinaryPass) =
    let support = pass.Before + 1 + pass.After
    let suffix = if batchSize = 1 then "" else $".parallel{batchSize}"
    let name = $"chunkBinary{operatorName}Zonohedral{suffix}.line{lineIndex}"
    let memoryNeed n = n * bytesPerPixel * (uint64 support + 2UL * uint64 batchSize - 1UL)
    let profile = Window(uint support + uint batchSize, 1u, 0u, 0u, uint batchSize)

    let release = storage >> Chunk.decRef
    let apply _debug (input:AsyncSeq<'Mask>) = asyncSeq {
        let queue = ResizeArray<'Mask>()
        let mutable first = 0UL
        let mutable next = 0UL
        let mutable depth = 0UL
        let mutable shape = (0UL,0UL)
        let descriptors = Array.init batchSize (fun _ -> Array.zeroCreate<ChunkProcessing.Plane> support)

        // The queue owns every input until all workers have returned. Each
        // worker borrows its own descriptor table, never a packed halo.
        let processBatch count =
            let outputs = Array.zeroCreate<'Mask> count
            let run i =
                let z = next + uint64 i
                let struct (start,length) = pass.InputRange(depth,z)
                let planes = descriptors[i]
                let index = int (start - first)
                try
                    for j = 0 to length - 1 do
                        planes[j] <- ChunkCore.NativeKernels.borrowPlane (start + uint64 j) (storage queue[index+j])
                    outputs[i] <- applyLine pass depth z planes length shape (storage queue[int (z-first)])
                finally
                    Array.Clear(planes,0,length)
            try
                if count = 1 then run 0
                else Parallel.For(0,count,Action<int> run) |> ignore
                next <- next + uint64 count
                let drop = int (next - first) - pass.Before
                if drop > 0 then
                    for i = 0 to drop - 1 do release queue[i]
                    queue.RemoveRange(0,drop)
                    first <- first + uint64 drop
                outputs
            with _ ->
                for c in outputs do
                    if not (isNull (box c)) then release c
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
                for j = i to count - 1 do release outputs[j]
        }

        try
            for c in input do
                queue.Add c
                let w,h,d = size c
                if depth = 0UL then shape <- (w,h)
                if d <> 1UL || w = 0UL || h = 0UL || (w,h) <> shape then
                    invalidArg "chunk" $"{name} requires equally sized nonempty XY slices, got {size c}."
                depth <- depth + 1UL
                // Until EOF observed depth is sufficient only for complete right halos.
                if depth - next >= uint64 batchSize + uint64 pass.After then
                    for output in emit batchSize do yield output
            while next < depth do
                for output in emit (int (min (uint64 batchSize) (depth-next))) do yield output
        finally
            for c in queue do release c
    }

    Stage.fromAsyncSeqWithPipeProfile name apply profile (ProfileTransition.create Streaming Streaming)
        (StageMemoryModel.fromSinglePeak Map memoryNeed) id

[<Runtime.CompilerServices.MethodImpl(Runtime.CompilerServices.MethodImplOptions.NoInlining)>]
let private binaryPasses erode radius workers =
    let op = if erode then ChunkProcessing.BinaryFilter.Erode else ChunkProcessing.BinaryFilter.Dilate
    let name = if erode then "Erode" else "Dilate"
    ChunkProcessing.Native.BinaryPlan(op,radius)
    |> Array.mapi (chunkZonohedralLineStage id (fun c -> c.Size) 1UL KernelBackend.binaryLine name workers)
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

let internal binaryDifferenceStage name : Stage<Chunk<uint8> * Chunk<uint8>, Chunk<uint8>> =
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

#if CHUNKPROCESSING_PACKED
module Packed =
    open ChunkProcessing
    open ChunkCore.NativeKernels

    let private storage (mask:PackedMask) = mask.Words
    let private release = storage >> Chunk.decRef
    let private read (c:Chunk<'T>) = samples<'T> c.Bytes c.ByteLength
    let private words mask = read (storage mask)
    let private width (mask:PackedMask) = let w,_,_ = mask.Size in w

    // Counts are logical pixels. The planner doesn't know the row width;
    // a one-pixel row still occupies one full word.
    let private packedBytes n = 8UL * n
    let private output w (src:Chunk<'T>) run =
        let _,h,d = src.Size
        if w = 0UL || h = 0UL || d = 0UL then invalidArg "src" "Packed masks require nonempty rows."
        let dst = compute ((w+63UL)/64UL,h,d) run
        new PackedMask(w,Chunk.withSameIndex src dst)

    let private admit name bytes write =
        let map _ (src:Chunk<'T>) =
            try
                let w,_,_ = src.Size
                output w src (fun dst -> write w src dst)
            finally Chunk.decRef src
        Stage.map name map (fun n -> bytes*n + packedBytes n) id |> KernelBackend.checkedStage

    let pack : Stage<Chunk<byte>,PackedMask> =
        admit "packed.pack" 1UL (fun w src dst -> Native.PackMaskInto(read src,w,Chunk.span dst))

    let threshold level : Stage<Chunk<uint16>,PackedMask> =
        let t = thresholdLevelUInt16 level
        admit $"packed.threshold.{t}" 2UL (fun w src dst -> Native.ThresholdPackedInto(read src,t,w,Chunk.span dst))

    let unpack : Stage<PackedMask,Chunk<byte>> =
        let map _ (mask:PackedMask) =
            try
                compute mask.Size (fun dst -> Native.UnpackMaskInto(words mask,width mask,Chunk.span dst))
                |> Chunk.withSameIndex mask.Words
            finally release mask
        Stage.map "packed.unpack" map (fun n -> packedBytes n + n) id |> KernelBackend.checkedStage

    let private pair name size storage inputBytes write =
        let map _ (a,b) =
            let x,y = storage a,storage b
            try
                let w,_,_ = size a
                if size a <> size b then invalidArg "b" "Mask operations require matching logical dimensions."
                output w x (fun dst -> write w x y dst)
            finally
                Chunk.decRef x
                Chunk.decRef y
        Stage.map name map (fun n -> 2UL*inputBytes n + packedBytes n) id |> KernelBackend.checkedStage

    let private comparePair op : Stage<Chunk<uint16>*Chunk<uint16>,PackedMask> =
        pair $"packed.{op}" (fun (c:Chunk<uint16>) -> c.Size) id ((*) 2UL)
            (fun w a b dst -> Native.ComparePackedInto(op,read a,read b,w,Chunk.span dst))

    let equal = comparePair Relation.Equal
    let notEqual = comparePair Relation.NotEqual
    let greater = comparePair Relation.Greater
    let greaterEqual = comparePair Relation.GreaterEqual
    let less = comparePair Relation.Less
    let lessEqual = comparePair Relation.LessEqual

    let private logic op =
        pair $"packed.{op}" (fun (c:PackedMask) -> c.Size) storage packedBytes
            (fun w a b dst -> Native.LogicPackedInto(op,read a,read b,w,Chunk.span dst))

    let maskAnd = logic Logic.And
    let maskOr = logic Logic.Or
    let maskXor = logic Logic.Xor
    let difference = logic Logic.Difference
    let maskNot : Stage<PackedMask,PackedMask> =
        let map _ mask =
            try
                let w = width mask
                output w mask.Words (fun dst -> Native.NotPackedInto(words mask,w,Chunk.span dst))
            finally release mask
        Stage.map "packed.not" map (fun n -> 2UL*packedBytes n) id |> KernelBackend.checkedStage

    let private line (pass:BinaryPass) depth z (planes:Plane[]) count (w,h) center =
        output w center (fun dst ->
            pass.ApplyPackedInto(depth,h,w,z,ReadOnlySpan<Plane>(planes,0,count),Chunk.span dst))

    let private filter op radius workers =
        if radius > 32u then invalidArg "radius" "Binary morphology supports radii 0 through 32."
        KernelBackend.require "packed morphology" true
        match Native.BinaryPlan(op,radius) with
        | [||] -> Stage.map "packed.identity" (fun _ x -> x) packedBytes id
        | passes ->
            passes
            |> Array.mapi (chunkZonohedralLineStage storage (fun m -> m.Size) 8UL line $"Packed{op}" (max 1 workers))
            |> Array.reduce Stage.compose

    let dilateParallel = filter BinaryFilter.Dilate
    let erodeParallel = filter BinaryFilter.Erode
    let openingParallel = filter BinaryFilter.Open
    let closingParallel = filter BinaryFilter.Close
    let dilate radius = dilateParallel radius 1
    let erode radius = erodeParallel radius 1
    let opening radius = openingParallel radius 1
    let closing radius = closingParallel radius 1
    let private original : Stage<PackedMask,PackedMask> = Stage.map "packed.original" (fun _ x -> x) packedBytes id
    let whiteTopHatParallel radius workers = fork (original,openingParallel radius workers) --> difference
    let blackTopHatParallel radius workers = fork (closingParallel radius workers,original) --> difference
    let gradientParallel radius workers = fork (dilateParallel radius workers,erodeParallel radius workers) --> difference
    let whiteTopHat radius = whiteTopHatParallel radius 1
    let blackTopHat radius = blackTopHatParallel radius 1
    let gradient radius = gradientParallel radius 1
    let contour () = fork (original,erode 1u) --> difference

    let objectVolume xUnit yUnit zUnit =
        if xUnit <= 0. || yUnit <= 0. || zUnit <= 0. then invalidArg "units" "Voxel dimensions must be positive."
        let voxelVolume = xUnit*yUnit*zUnit
        let reduce _ (input:AsyncSeq<PackedMask>) = async {
            let mutable total = 0.
            for mask in input do
                try
                    let count = invoke (fun () -> Native.CountPacked(words mask,width mask))
                    total <- total + float count * voxelVolume
                finally release mask
            return total
        }
        Stage.reduce "packed.objectVolume" reduce Streaming packedBytes (fun _ -> 1UL)
#endif
