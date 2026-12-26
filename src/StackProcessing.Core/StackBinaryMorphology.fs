// SPDX-License-Identifier: MPL-2.0
// The Gorpho/pygorpho coefficient table retains its MIT notice. See THIRD_PARTY_NOTICES.md.
module StackBinaryMorphology

open System
open FSharp.Control
open SlimPipeline
open StackCore
open ChunkProcessing
open ChunkCore.NativeKernels

let private chunkZonohedralLineStage storage shape allocate bytesPerPixel applyLine operatorName batchSize lineIndex (pass:BinaryPass) =
    let support = pass.Before + 1 + pass.After
    let suffix = if batchSize = 1 then "" else $".parallel{batchSize}"
    let name = $"chunkBinary{operatorName}Zonohedral{suffix}.line{lineIndex}"
    let memoryNeed n = n * bytesPerPixel * (uint64 support + 2UL * uint64 batchSize - 1UL)
    let profile = Window(uint support + uint batchSize, 1u, 0u, 0u, uint batchSize)
    filterOwners name pass.Before pass.After batchSize profile memoryNeed storage shape allocate
        (fun depth z -> pass.InputRange(depth,z)) (applyLine pass)

let private byteLine (pass:BinaryPass) w (region:PlaneRegion) (planes:ArraySegment<Plane>) (dst:Chunk<byte>) local =
    let _,h,_ = dst.Size
    pass.ApplyInto(region.Depth,h,w,region.Z,ReadOnlySpan<Plane>.op_Implicit planes,planeSpan dst local)

let private bytePasses name workers (passes:BinaryPass[]) =
    if passes.Length = 0 then Stage.map "chunkBinaryZonohedral.identity" (fun _ chunk -> chunk) id id
    else
        passes
        |> Array.mapi (chunkZonohedralLineStage id (fun (c:Chunk<byte>) -> c.Size)
            (fun c -> Chunk.create<byte> c.Size |> Chunk.withSameIndex c) 1UL byteLine name workers)
        |> Array.reduce Stage.compose

[<Runtime.CompilerServices.MethodImpl(Runtime.CompilerServices.MethodImplOptions.NoInlining)>]
let private binaryPasses erode radius workers =
    let op = if erode then BinaryFilter.Erode else BinaryFilter.Dilate
    let name = if erode then "Erode" else "Dilate"
    Native.BinaryPlan(op,radius) |> bytePasses name workers

#if CHUNKPROCESSING_PACKED
let private xy op radius =
    if radius > 32u then invalidArg "radius" "Binary morphology supports radii 0 through 32."
    KernelBackend.require "XY morphology" true
    Native.BinaryPlanXY(op,radius) |> bytePasses $"{op}XY" 1

let binaryErodeXY radius = xy BinaryFilter.Erode radius
let binaryDilateXY radius = xy BinaryFilter.Dilate radius
let binaryOpeningXY radius = xy BinaryFilter.Open radius
let binaryClosingXY radius = xy BinaryFilter.Close radius
#endif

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
        KernelBackend.require "packed threshold" true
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
            (fun w a b dst -> Native.ComparePackedInto(KernelBackend.relationCode op,read a,read b,w,Chunk.span dst))

    let equal = comparePair KernelBackend.Equal
    let notEqual = comparePair KernelBackend.NotEqual
    let greater = comparePair KernelBackend.Greater
    let greaterEqual = comparePair KernelBackend.GreaterEqual
    let less = comparePair KernelBackend.Less
    let lessEqual = comparePair KernelBackend.LessEqual

    let private logic op =
        pair $"packed.{op}" (fun (c:PackedMask) -> c.Size) storage packedBytes
            (fun w a b dst -> Native.LogicPackedInto(KernelBackend.logicCode op,read a,read b,w,Chunk.span dst))

    let maskAnd = logic KernelBackend.And
    let maskOr = logic KernelBackend.Or
    let maskXor = logic KernelBackend.Xor
    let difference = logic KernelBackend.Difference
    let maskNot : Stage<PackedMask,PackedMask> =
        let map _ mask =
            try
                let w = width mask
                output w mask.Words (fun dst -> Native.NotPackedInto(words mask,w,Chunk.span dst))
            finally release mask
        Stage.map "packed.not" map (fun n -> 2UL*packedBytes n) id |> KernelBackend.checkedStage

    let private line (pass:BinaryPass) w (region:PlaneRegion) (planes:ArraySegment<Plane>) (dst:Chunk<uint64>) local =
        let _,h,_ = dst.Size
        pass.ApplyPackedInto(region.Depth,h,w,region.Z,ReadOnlySpan<Plane>.op_Implicit planes,
            Runtime.InteropServices.MemoryMarshal.Cast<byte,uint64>(planeSpan dst local))

    let private allocate (mask:PackedMask) =
        let dst = Chunk.create<uint64> mask.Words.Size |> Chunk.withSameIndex mask.Words
        new PackedMask(width mask,dst)

    // Do not resolve binding types during DSL initialization or for identity.
    type private Filter = Dilate | Erode | Open | Close

    [<Runtime.CompilerServices.MethodImpl(Runtime.CompilerServices.MethodImplOptions.NoInlining)>]
    let private passes xy filter radius workers =
        let op =
            match filter with
            | Dilate -> BinaryFilter.Dilate
            | Erode -> BinaryFilter.Erode
            | Open -> BinaryFilter.Open
            | Close -> BinaryFilter.Close
        let name = if xy then $"Packed{op}XY" else $"Packed{op}"
        (if xy then Native.BinaryPlanXY(op,radius) else Native.BinaryPlan(op,radius))
        |> Array.mapi (chunkZonohedralLineStage storage (fun m -> m.Size) allocate 8UL line name (max 1 workers))
        |> Array.reduce Stage.compose

    let private planned xy filter radius workers =
        if radius > 32u then invalidArg "radius" "Binary morphology supports radii 0 through 32."
        if radius = 0u then Stage.map "packed.identity" (fun _ x -> x) packedBytes id
        else
            KernelBackend.require "packed morphology" true
            passes xy filter radius workers

    let dilateXY radius = planned true Dilate radius 1
    let erodeXY radius = planned true Erode radius 1
    let openingXY radius = planned true Open radius 1
    let closingXY radius = planned true Close radius 1
    let dilateParallel = planned false Dilate
    let erodeParallel = planned false Erode
    let openingParallel = planned false Open
    let closingParallel = planned false Close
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
    let contourParallel workers = fork (original,erodeParallel 1u workers) --> difference
    let contour () = contourParallel 1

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
