// SPDX-License-Identifier: MPL-2.0
namespace ChunkCore

open System
open System.Collections.Generic
open System.Runtime.InteropServices
open Chunk

module ChunkFunctions =

    type DenseHistogram =
        | UInt8Counts of uint64[]
        | Int8Counts of uint64[]
        | UInt16Counts of uint64[]
        | Int16Counts of uint64[]

    type LeftEdgeHistogram =
        { LeftEdges: float[]
          Counts: uint64[] }

    type ResampleInterpolation =
        | NearestNeighbor
        | Linear

    module ResampleInterpolation =
        let parse (value: string) =
            match value.Trim().ToLowerInvariant().Replace("_", "").Replace("-", "").Replace(" ", "") with
            | "nearest"
            | "nearestneighbor"
            | "nearestneighbour"
            | "nn" -> NearestNeighbor
            | "linear" -> Linear
            | _ -> failwith $"Unknown chunk resampling interpolation '{value}'. Use NearestNeighbor, nearest neighbour, or Linear."

    let finiteDiffKernel1D order =
        // Convolution order: the first derivative is (next - previous) / 2.
        if order = 1u then [| 0.5f; 0.0f; -0.5f |]
        elif order = 2u then [| 1.0f; -2.0f; 1.0f |]
        elif order = 3u then [| 0.5f; -1.0f; 0.0f; 1.0f; -0.5f |]
        elif order = 4u then [| 1.0f; -4.0f; 6.0f; -4.0f; 1.0f |]
        elif order = 5u then [| 0.5f; -2.0f; 2.5f; 0.0f; -2.5f; 2.0f; -0.5f |]
        elif order = 6u then [| 1.0f; -6.0f; 15.0f; -20.0f; 15.0f; -6.0f; 1.0f |]
        else
            invalidArg "order" "Chunk finite-difference kernels are implemented for derivative order 1 <= order <= 6."

    let copyChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (chunk: Chunk<'T>) =
        ChunkLayoutOps.copyChunk<'T> chunk

    let padChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (lowerX: uint)
        (upperX: uint)
        (lowerY: uint)
        (upperY: uint)
        (lowerZ: uint)
        (upperZ: uint)
        (value: 'T)
        (chunk: Chunk<'T>)
        =
        ChunkLayoutOps.padChunk<'T> lowerX upperX lowerY upperY lowerZ upperZ value chunk

    let cropChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (lowerX: uint)
        (upperX: uint)
        (lowerY: uint)
        (upperY: uint)
        (lowerZ: uint)
        (upperZ: uint)
        (chunk: Chunk<'T>)
        =
        ChunkLayoutOps.cropChunk<'T> lowerX upperX lowerY upperY lowerZ upperZ chunk

    let squeezeChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (chunk: Chunk<'T>) =
        ChunkLayoutOps.squeezeChunk<'T> chunk

    let concatenateChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        axis
        (a: Chunk<'T>)
        (b: Chunk<'T>)
        =
        ChunkLayoutOps.concatenateChunk<'T> axis a b

    let permuteAxesChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (order: int[])
        (chunk: Chunk<'T>)
        =
        ChunkLayoutOps.permuteAxesChunk<'T> order chunk

    let fftXYFloat32ToComplex64InterleavedChunk (input:Chunk<float32>) =
        use plan = new ChunkFft.XY(false)
        plan.Forward input

    let invFftXYComplex64InterleavedToFloat32Chunk (input:Chunk<float32>) =
        use plan = new ChunkFft.XY(false)
        let sw,_,_ = input.Size
        ChunkFft.inverseBorrowed plan (Checked.int (sw/2UL)) input

    let fftRealXYFloat32ToHermitianPackedComplex64InterleavedChunk (input:Chunk<float32>) =
        use plan = new ChunkFft.XY(true)
        ChunkFft.packedPlane input.Size 1 (plan.Forward input)

    let invFftXYHermitianPackedComplex64InterleavedToFloat32Chunk (input:SpectralChunk) =
        ChunkFft.validatePacked 1UL input
        let w,_,_ = input.LogicalSize
        use plan = new ChunkFft.XY(true)
        ChunkFft.inverseBorrowed plan (int w) input.Chunk

    type FftXYAndZPlanCache() =
        let plan = new ChunkFft.Volume(false)
        member _.ForwardFloat32SlicesToComplex64Interleaved(input:IReadOnlyList<Chunk<float32>>) =
            plan.Forward(input,fun _ _ c -> c)
        interface IDisposable with member _.Dispose() = (plan :> IDisposable).Dispose()

    type FftRealXYAndZPlanCache() =
        let plan = new ChunkFft.Volume(true)
        member _.ForwardFloat32SlicesToComplex64Interleaved(input:IReadOnlyList<Chunk<float32>>) =
            plan.Forward(input,ChunkFft.packedPlane)
        interface IDisposable with member _.Dispose() = (plan :> IDisposable).Dispose()

    type InvFftRealXYAndZPlanCache() =
        let plan = new ChunkFft.Volume(true)
        member _.InverseHermitianPackedToFloat32Slices(input:IReadOnlyList<SpectralChunk>) =
            plan.Inverse input
        interface IDisposable with member _.Dispose() = (plan :> IDisposable).Dispose()

    let fftShiftXYComplex64InterleavedChunk (input: Chunk<float32>) =
        let interleavedWidth64, height64, depth64 = input.Size
        if depth64 <> 1UL then
            invalidArg "input" $"Chunk FFT shift XY expects 2D complex64-interleaved chunks with depth 1, got {input.Size}."
        if interleavedWidth64 % 2UL <> 0UL then
            invalidArg "input" $"Chunk FFT shift XY expects even interleaved width, got {input.Size}."
        if interleavedWidth64 > uint64 Int32.MaxValue || height64 > uint64 Int32.MaxValue then
            invalidArg "input" $"Chunk FFT shift XY slice dimensions must fit Int32, got {input.Size}."

        let logicalWidth = int (interleavedWidth64 / 2UL)
        let height = int height64
        let shiftX = logicalWidth / 2
        let shiftY = height / 2
        let output = create<float32> input.Size

        try
            let inputPixels = span<float32> input
            let outputPixels = span<float32> output

            for y in 0 .. height - 1 do
                let sourceY = (y - shiftY + height) % height
                for x in 0 .. logicalWidth - 1 do
                    let sourceX = (x - shiftX + logicalWidth) % logicalWidth
                    let source = 2 * (sourceY * logicalWidth + sourceX)
                    let target = 2 * (y * logicalWidth + x)
                    outputPixels[target] <- inputPixels[source]
                    outputPixels[target + 1] <- inputPixels[source + 1]

            output
        with
        | _ ->
            decRef output
            reraise()

    let validateSameSize name (a: Chunk<'T>) (b: Chunk<'U>) =
        if a.Size <> b.Size then
            invalidArg "b" $"ChunkFunctions.{name} expects chunks with identical sizes, got {a.Size} and {b.Size}."

    let map2Chunk<'T, 'U, 'V when 'T: equality and 'U: equality and 'V: equality
                                    and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType
                                    and 'U: (new: unit -> 'U) and 'U: struct and 'U :> ValueType
                                    and 'V: (new: unit -> 'V) and 'V: struct and 'V :> ValueType>
        name
        f
        (a: Chunk<'T>)
        (b: Chunk<'U>) =
        validateSameSize name a b
        let output = create<'V> a.Size
        try
            let aSpan = span<'T> a
            let bSpan = span<'U> b
            let outputSpan = span<'V> output
            let mutable i = 0
            while i < aSpan.Length do
                outputSpan[i] <- f aSpan[i] bSpan[i]
                i <- i + 1
            output
        with
        | _ ->
            decRef output
            reraise()

    let inline sum<'T when 'T: equality
                        and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType
                        and 'T: (static member ( + ) : 'T * 'T -> 'T)
                        and 'T: (static member Zero : 'T)> (chunk: Chunk<'T>) : 'T =
        fold (fun acc value -> acc + value) LanguagePrimitives.GenericZero chunk

    let inline prod<'T when 'T: equality
                         and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType
                         and 'T: (static member ( * ) : 'T * 'T -> 'T)
                         and 'T: (static member One : 'T)> (chunk: Chunk<'T>) : 'T =
        fold (fun acc value -> acc * value) LanguagePrimitives.GenericOne chunk

    let inline minMax<'T when 'T: equality and 'T: comparison
                           and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (chunk: Chunk<'T>) =
        let values = span<'T> chunk
        if values.Length = 0 then
            invalidArg "chunk" "ChunkFunctions.minMax cannot reduce an empty chunk."
        let mutable mn = values[0]
        let mutable mx = values[0]
        let mutable i = 1
        while i < values.Length do
            let value = values[i]
            if value < mn then mn <- value
            if value > mx then mx <- value
            i <- i + 1
        mn, mx

    type ChunkStats =
        { NumPixels: uint64
          Mean: float
          Std: float
          Min: float
          Max: float
          Sum: float
          Var: float }

    let zeroStats =
        { NumPixels = 0UL
          Mean = 0.0
          Std = 0.0
          Min = Double.PositiveInfinity
          Max = Double.NegativeInfinity
          Sum = 0.0
          Var = 0.0 }

    let addStats (a: ChunkStats) (b: ChunkStats) =
        if a.NumPixels = 0UL then
            b
        elif b.NumPixels = 0UL then
            a
        else
            let nA = float a.NumPixels
            let nB = float b.NumPixels
            let n = nA + nB
            let delta = b.Mean - a.Mean
            let mean = a.Mean + delta * nB / n
            let m2A = a.Var * max 0.0 (nA - 1.0)
            let m2B = b.Var * max 0.0 (nB - 1.0)
            let m2 = m2A + m2B + delta * delta * nA * nB / n
            let var = if n > 1.0 then m2 / (n - 1.0) else 0.0

            { NumPixels = a.NumPixels + b.NumPixels
              Mean = mean
              Std = sqrt var
              Min = min a.Min b.Min
              Max = max a.Max b.Max
              Sum = a.Sum + b.Sum
              Var = var }

    let private statsFromMoments count mean m2 minimum maximum sum =
        let var = if count > 1UL then m2 / float (count - 1UL) else 0.0
        { NumPixels = count
          Mean = mean
          Std = sqrt var
          Min = minimum
          Max = maximum
          Sum = sum
          Var = var }

    let computeStats<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (chunk: Chunk<'T>) =
        if NativeKernels.isScalar<'T> then
            let s = NativeKernels.statisticsOf chunk
            { NumPixels=s.Count; Mean=s.Mean; Std=s.StdDev; Min=s.Min; Max=s.Max; Sum=s.Sum; Var=s.Variance }
        else
            let values = span<'T> chunk
            if values.Length = 0 then zeroStats
            else
                let first = Convert.ToDouble(box values[0])
                let mutable count = 1UL
                let mutable mean = first
                let mutable m2 = 0.0
                let mutable minimum = first
                let mutable maximum = first
                let mutable sum = first
                let mutable i = 1
                while i < values.Length do
                    let value = Convert.ToDouble(box values[i])
                    count <- count + 1UL
                    let n = float count
                    let delta = value - mean
                    mean <- mean + delta / n
                    m2 <- m2 + delta * (value - mean)
                    if value < minimum then minimum <- value
                    if value > maximum then maximum <- value
                    sum <- sum + value
                    i <- i + 1
                statsFromMoments count mean m2 minimum maximum sum

    let castUInt8SpanToFloat32 (inputPixels: ReadOnlySpan<byte>) (outputPixels: Span<float32>) =
        if outputPixels.Length < inputPixels.Length then
            invalidArg "outputPixels" $"Output span length {outputPixels.Length} is too small for {inputPixels.Length} widened UInt8 values."

        if not inputPixels.IsEmpty then
            NativeKernels.widenBytes inputPixels (outputPixels.Slice(0,inputPixels.Length))

    let thresholdToUInt8Chunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (threshold: IConvertible) (chunk: Chunk<'T>) =
        NativeKernels.threshold<'T> threshold chunk


    let castChunk<'S, 'T when 'S: equality and 'S: (new: unit -> 'S) and 'S: struct and 'S :> ValueType
                            and 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (chunk: Chunk<'S>)
        =
        ChunkScalarOps.castChunk<'S,'T> chunk

    let castChunkToFloat32<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (chunk: Chunk<'T>) =
        castChunk<'T,float32> chunk

    let castFloat32ToChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (chunk: Chunk<float32>) =
        castChunk<float32,'T> chunk

    let resample2DNativeChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        interpolation
        outputWidth
        outputHeight
        spacingX
        spacingY
        (chunk: Chunk<'T>)
        =
        if outputWidth = 0u then invalidArg "outputWidth" "Chunk resample2D expects a positive output width."
        if outputHeight = 0u then invalidArg "outputHeight" "Chunk resample2D expects a positive output height."
        if spacingX <= 0.0 then invalidArg "spacingX" "Chunk resample2D expects positive X spacing."
        if spacingY <= 0.0 then invalidArg "spacingY" "Chunk resample2D expects positive Y spacing."

        NativeKernels.resample2D (interpolation = NearestNeighbor) outputWidth outputHeight spacingX spacingY chunk

    let resize3DPairSliceNativeChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        interpolation
        outputWidth
        outputHeight
        spacingX
        spacingY
        zFraction
        (lower: Chunk<'T>)
        (upper: Chunk<'T>)
        =
        if outputWidth = 0u then invalidArg "outputWidth" "Chunk resize3D expects a positive output width."
        if outputHeight = 0u then invalidArg "outputHeight" "Chunk resize3D expects a positive output height."
        if spacingX <= 0.0 then invalidArg "spacingX" "Chunk resize3D expects positive X spacing."
        if spacingY <= 0.0 then invalidArg "spacingY" "Chunk resize3D expects positive Y spacing."
        if zFraction < 0.0 || zFraction > 1.0 then
            invalidArg "zFraction" $"Chunk resize3D expects zFraction in [0, 1], got {zFraction}."

        NativeKernels.resizePair (interpolation = NearestNeighbor) outputWidth outputHeight spacingX spacingY zFraction lower upper

    let euler2DTransformNativeChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (centerX, centerY, angle)
        (dx, dy)
        (chunk: Chunk<'T>)
        =
        NativeKernels.euler2D true (centerX,centerY,angle) (dx,dy) chunk

    let euler2DRotateNativeChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (centerX, centerY)
        angle
        (chunk: Chunk<'T>)
        =
        NativeKernels.euler2D false (centerX,centerY,angle) (0.,0.) chunk

    let convolveNativeXUInt8 (kernel: float32[]) (chunk: Chunk<uint8>) =
        ChunkFilters.convolveNativeXUInt8 kernel chunk

    let convolveNativeYUInt8 (kernel: float32[]) (chunk: Chunk<uint8>) =
        ChunkFilters.convolveNativeYUInt8 kernel chunk

    let convolveNativeZUInt8 (kernel: float32[]) (window: Chunk<uint8>[]) =
        ChunkFilters.convolveNativeZUInt8 kernel window

    let convolveNativeX<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (kernel: float32[]) (chunk: Chunk<'T>) =
        ChunkFilters.convolveNativeX<'T> kernel chunk

    let convolveNativeY<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (kernel: float32[]) (chunk: Chunk<'T>) =
        ChunkFilters.convolveNativeY<'T> kernel chunk

    let convolveNativeZ<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (kernel: float32[]) (window: Chunk<'T>[]) =
        ChunkFilters.convolveNativeZ<'T> kernel window

    let convolveNativeXUInt8Specialized (kernel: float32[]) (chunk: Chunk<uint8>) =
        ChunkFilters.convolveNativeXUInt8Specialized kernel chunk

    let convolveNativeYUInt8Specialized (kernel: float32[]) (chunk: Chunk<uint8>) =
        ChunkFilters.convolveNativeYUInt8Specialized kernel chunk

    let convolveNativeZUInt8Specialized (kernel: float32[]) (window: Chunk<uint8>[]) =
        ChunkFilters.convolveNativeZUInt8Specialized kernel window

    let signedDistanceBandNativeUInt8 (bandRadius: uint) outputStart outputCount (window: Chunk<uint8>[]) =
        ChunkFilters.signedDistanceBandNativeUInt8 bandRadius outputStart outputCount window

    let gradientVectorFromSmoothedNative window =
        ChunkFilters.gradientVectorFromSmoothedNative window

    let hessianUpperFromSmoothedNative window =
        ChunkFilters.hessianUpperFromSmoothedNative window

    let laplacianFromSmoothedNative window =
        ChunkFilters.laplacianFromSmoothedNative window

    let sobelMagnitudeFromNativeFloat32 window =
        ChunkFilters.sobelMagnitudeFromNativeFloat32 window

    let addCountsInto (target: uint64[]) (source: uint64[]) =
        ChunkHistogram.addCountsInto target source

    let histogramDictionaryBytes<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (bytes: byte[])
        byteLength
        =
        ChunkHistogram.histogramDictionaryBytes<'T> bytes byteLength

    let addDictionaryInto<'T when 'T: equality> (target: Dictionary<'T, uint64>) (source: Dictionary<'T, uint64>) =
        ChunkHistogram.addDictionaryInto<'T> target source

    let dictionaryToMap<'T when 'T: comparison> (counts: Dictionary<'T, uint64>) =
        ChunkHistogram.dictionaryToMap<'T> counts

    let histogramBytes<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (bytes: byte[])
        byteLength
        =
        ChunkHistogram.histogramBytes<'T> bytes byteLength

    let private denseHistogramMap<'T when 'T: comparison> (counts: uint64[]) (keyOfIndex: int -> 'T) =
        let mutable histogram = Map.empty<'T, uint64>
        for index in 0 .. counts.Length - 1 do
            let count = counts[index]
            if count <> 0UL then
                histogram <- histogram.Add(keyOfIndex index, count)
        histogram

    let addDenseInto target source =
        match target, source with
        | UInt8Counts targetCounts, UInt8Counts sourceCounts
        | Int8Counts targetCounts, Int8Counts sourceCounts
        | UInt16Counts targetCounts, UInt16Counts sourceCounts
        | Int16Counts targetCounts, Int16Counts sourceCounts ->
            addCountsInto targetCounts sourceCounts
        | _ ->
            invalidArg "source" "Cannot add dense histograms with different integer domains."

    let emptyDenseCounts<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> () =
        let t = typeof<'T>
        if t = typeof<uint8> then
            UInt8Counts(Array.zeroCreate<uint64> 256)
        elif t = typeof<int8> then
            Int8Counts(Array.zeroCreate<uint64> 256)
        elif t = typeof<uint16> then
            UInt16Counts(Array.zeroCreate<uint64> 65536)
        elif t = typeof<int16> then
            Int16Counts(Array.zeroCreate<uint64> 65536)
        else
            invalidArg "T" $"ChunkFunctions.histogramDense supports only 8-bit and 16-bit integer chunks, but got {t.Name}. Use ChunkFunctions.histogram or a binned histogram instead."

    let private accumulateDenseBytes<'T> target bytes byteLength =
        match target with
        | UInt8Counts counts when typeof<'T> = typeof<uint8> -> NativeKernels.accumulateDense<uint8> bytes byteLength counts
        | Int8Counts counts when typeof<'T> = typeof<int8> -> NativeKernels.accumulateDense<int8> bytes byteLength counts
        | UInt16Counts counts when typeof<'T> = typeof<uint16> -> NativeKernels.accumulateDense<uint16> bytes byteLength counts
        | Int16Counts counts when typeof<'T> = typeof<int16> -> NativeKernels.accumulateDense<int16> bytes byteLength counts
        | _ -> invalidArg "target" $"Dense histogram accumulator does not match chunk pixel type {typeof<'T>.Name}."

    let addDenseChunkInto<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> target (chunk: Chunk<'T>) =
        accumulateDenseBytes<'T> target chunk.Bytes chunk.ByteLength

    let histogramDenseCountsBytes<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (bytes: byte[]) byteLength =
        let target = emptyDenseCounts<'T> ()
        accumulateDenseBytes<'T> target bytes byteLength
        target

    let denseToMap<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> dense =
        let t = typeof<'T>
        if t = typeof<uint8> then
            match dense with
            | UInt8Counts counts -> denseHistogramMap counts (fun index -> box (uint8 index) :?> 'T)
            | _ -> invalidArg "dense" $"Expected UInt8 dense histogram for {t.Name} map conversion."
        elif t = typeof<int8> then
            match dense with
            | Int8Counts counts ->
                let offset = -int SByte.MinValue
                denseHistogramMap counts (fun index -> box (int8 (index - offset)) :?> 'T)
            | _ -> invalidArg "dense" $"Expected Int8 dense histogram for {t.Name} map conversion."
        elif t = typeof<uint16> then
            match dense with
            | UInt16Counts counts -> denseHistogramMap counts (fun index -> box (uint16 index) :?> 'T)
            | _ -> invalidArg "dense" $"Expected UInt16 dense histogram for {t.Name} map conversion."
        elif t = typeof<int16> then
            match dense with
            | Int16Counts counts ->
                let offset = -int Int16.MinValue
                denseHistogramMap counts (fun index -> box (int16 (index - offset)) :?> 'T)
            | _ -> invalidArg "dense" $"Expected Int16 dense histogram for {t.Name} map conversion."
        else
            invalidArg "T" $"ChunkFunctions.denseToMap supports only 8-bit and 16-bit integer chunks, but got {t.Name}."

    let histogramDenseBytes<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (bytes: byte[])
        byteLength
        =
        histogramDenseCountsBytes<'T> bytes byteLength
        |> denseToMap<'T>

    let validateLeftEdges (leftEdges: float seq) =
        ChunkHistogram.validateLeftEdges leftEdges

    let histogramLeftEdgeCountsBytes<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (leftEdges: float seq)
        (bytes: byte[])
        byteLength
        =
        let edges = validateLeftEdges leftEdges
        let counts = Array.zeroCreate<uint64> edges.Length
        ChunkHistogram.accumulateLeftEdges<'T> edges counts bytes byteLength
        { LeftEdges = edges; Counts = counts }

    let private leftEdgesEqual (left: float[]) (right: float[]) =
        if left.Length <> right.Length then
            false
        else
            let mutable equal = true
            let mutable i = 0
            while equal && i < left.Length do
                equal <- left[i] = right[i]
                i <- i + 1
            equal

    let addLeftEdgesInto target source =
        if not (leftEdgesEqual target.LeftEdges source.LeftEdges) then
            invalidArg "source" "Cannot add left-edge histograms with different bin edges."
        addCountsInto target.Counts source.Counts

    let leftEdgesToMap leftEdgeHistogram =
        let mutable output = Map.empty<float, uint64>
        for i in 0 .. leftEdgeHistogram.LeftEdges.Length - 1 do
            output <- output.Add(leftEdgeHistogram.LeftEdges[i], leftEdgeHistogram.Counts[i])
        output

    let histogramLeftEdgesBytes<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (leftEdges: float seq)
        (bytes: byte[])
        byteLength
        =
        histogramLeftEdgeCountsBytes<'T> leftEdges bytes byteLength
        |> leftEdgesToMap

    let histogramDictionary<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (chunk: Chunk<'T>)
        =
        histogramDictionaryBytes<'T> chunk.Bytes chunk.ByteLength

    let addChunkIntoDictionary<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (counts: Dictionary<'T, uint64>)
        (chunk: Chunk<'T>)
        =
        ChunkHistogram.addChunkIntoDictionary<'T> counts chunk

    let histogram<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (chunk: Chunk<'T>)
        =
        histogramBytes<'T> chunk.Bytes chunk.ByteLength

    let histogramDenseCounts<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (chunk: Chunk<'T>)
        =
        histogramDenseCountsBytes<'T> chunk.Bytes chunk.ByteLength

    let histogramDense<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (chunk: Chunk<'T>)
        =
        histogramDenseBytes<'T> chunk.Bytes chunk.ByteLength

    let histogramLeftEdgeCounts<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        leftEdges
        (chunk: Chunk<'T>)
        =
        histogramLeftEdgeCountsBytes<'T> leftEdges chunk.Bytes chunk.ByteLength

    let histogramLeftEdges<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        leftEdges
        (chunk: Chunk<'T>)
        =
        histogramLeftEdgesBytes<'T> leftEdges chunk.Bytes chunk.ByteLength

    let internal denseCounts<'T> dense =
        match dense with
        | UInt8Counts c when typeof<'T> = typeof<byte> && c.Length = 256 -> c
        | Int8Counts c when typeof<'T> = typeof<sbyte> && c.Length = 256 -> c
        | UInt16Counts c when typeof<'T> = typeof<uint16> && c.Length = 65536 -> c
        | Int16Counts c when typeof<'T> = typeof<int16> && c.Length = 65536 -> c
        | _ -> invalidArg "dense" $"Expected a full dense histogram for {typeof<'T>.Name}."

    let histogramEqualizationDenseMapper<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        dense
        =
        ChunkReplay.prepareDense<'T> (denseCounts<'T> dense) ()

    let histogramEqualizationSparseMapper<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (counts: Map<'T,uint64>)
        =
        ChunkReplay.histogramEqualizationSparseMapper<'T> counts

    let histogramEqualizationLeftEdgesMapper<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        histogram
        =
        ChunkReplay.histogramEqualizationLeftEdgesMapper<'T> histogram.LeftEdges histogram.Counts
