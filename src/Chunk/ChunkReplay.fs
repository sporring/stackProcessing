// SPDX-License-Identifier: MPL-2.0
namespace ChunkCore

open System
open System.Collections.Generic
open System.Runtime.InteropServices
open Chunk

module internal ChunkReplay =

    // Avoid validating 65,536 bins per short plane. Use the checked prefix
    // and exactly the same rank representation as EqualizeDenseInto.
    let private shortDense16 (prefix:uint64[]) (rank:uint64[]) (src:Chunk<'T>) =
        let dst = Chunk.create<'T> src.Size
        try
            let x = MemoryMarshal.Cast<byte,uint16>(src.Bytes.AsSpan(0,src.ByteLength))
            let y = MemoryMarshal.Cast<byte,uint16>(dst.Bytes.AsSpan(0,dst.ByteLength))
            let sign = if typeof<'T> = typeof<int16> then 32768 else 0
            let low = float -sign
            let scale = 65535. / float prefix[65536]
            for i = 0 to x.Length - 1 do
                let bin = int x[i] ^^^ sign
                let first = prefix[bin]
                let count = prefix[bin+1] - first
                let mass =
                    if count = 0UL then float first
                    else
                        let r = rank[bin]
                        rank[bin] <- if r+1UL = count then 0UL else r+1UL
                        float (first+r) + 0.5
                y[i] <- uint16 (int (Math.Round(Math.FusedMultiplyAdd(mass, scale, low))))
            dst
        with _ ->
            Chunk.decRef dst
            reraise()

    let replayMapper (model: NativeKernels.Replay<'T>) counts =
        let prefix, rank = NativeKernels.prepareReplay counts
        fun (chunk: Chunk<'T>) ->
            match model with
            | _ when chunk.ByteLength = 0 -> Chunk.create<'T> chunk.Size
            | NativeKernels.Dense when counts.Length = 65536 && chunk.ByteLength < 8192 * 2 ->
                shortDense16 prefix rank chunk
            | _ -> NativeKernels.replay model counts prefix rank chunk
            |> Chunk.withSameIndex chunk

    // Sparse and left-edge helpers below retain the unbound Int64/UInt64 paths.
    let private totalCounts (counts: uint64[]) =
        counts |> Array.fold (fun acc count -> acc + count) 0UL

    type private ExactEqualizationModel<'T when 'T: comparison> =
        ('T * uint64)[] * Dictionary<'T, int> * uint64[] * uint64[] * float[] * float[] * float * float

    let private exactEqualizationModel<'T when 'T: comparison> (counts: Map<'T, uint64>) : ExactEqualizationModel<'T> =
        if counts.IsEmpty then
            invalidArg "histogram" "Histogram equalization needs at least one counted pixel."

        let ordered = counts |> Seq.map (fun pair -> pair.Key, pair.Value) |> Seq.sortBy fst |> Seq.toArray
        let total = ordered |> Array.sumBy snd
        if total = 0UL then
            invalidArg "histogram" "Histogram equalization needs at least one counted pixel."

        let minimum = ordered[0] |> fst |> box |> Convert.ToDouble
        let maximum = ordered[ordered.Length - 1] |> fst |> box |> Convert.ToDouble
        let scale =
            if maximum = minimum then
                0.0
            else
                (maximum - minimum) / float total

        let indexByValue = Dictionary<'T, int>()
        let cdfBefore = Array.zeroCreate<uint64> ordered.Length
        let keys = Array.zeroCreate<float> ordered.Length
        let representativeValues = Array.zeroCreate<float> ordered.Length
        let mutable cumulative = 0UL
        for index in 0 .. ordered.Length - 1 do
            let value, count = ordered[index]
            keys[index] <- Convert.ToDouble(value)
            cdfBefore[index] <- cumulative
            cumulative <- cumulative + count
            representativeValues[index] <- minimum + (float cdfBefore[index] + 0.5 * float count) * scale
            indexByValue[value] <- index
        ordered, indexByValue, cdfBefore, Array.zeroCreate<uint64> ordered.Length, keys, representativeValues, minimum, scale

    let private leftEdgeEqualizationModel (edges: float[]) (counts: uint64[]) =
        let total = totalCounts counts
        if total = 0UL then
            invalidArg "histogram" "Histogram equalization needs at least one counted pixel."

        let outputMinimum = edges[0]
        let outputMaximum = edges[edges.Length - 1]
        let scale =
            if outputMaximum = outputMinimum then
                0.0
            else
                (outputMaximum - outputMinimum) / float total
        let cdfBefore = Array.zeroCreate<uint64> edges.Length
        let cdfEnd = Array.zeroCreate<float> edges.Length
        let mutable cumulative = 0UL
        for i in 0 .. edges.Length - 1 do
            cdfBefore[i] <- cumulative
            cumulative <- cumulative + counts[i]
            cdfEnd[i] <- outputMinimum + float cumulative * scale
        edges, counts, cdfBefore, cdfEnd, Array.zeroCreate<uint64> edges.Length, outputMinimum, scale

    let inline private equalizedSubIntensity
        (counts: uint64[])
        (cdfBefore: uint64[])
        (cdfEnd: float[])
        (seen: uint64[])
        outputMinimum
        scale
        bin
        =
        let count = counts[bin]
        if count = 0UL then
            cdfEnd[bin]
        else
            let rank = seen[bin]
            seen[bin] <- rank + 1UL
            let subRank = float (rank % count) + 0.5
            outputMinimum + (float cdfBefore[bin] + subRank) * scale

    let inline private equalizeLeftEdgesTyped
        (edges: float[])
        (counts: uint64[])
        (cdfBefore: uint64[])
        (cdfEnd: float[])
        (seen: uint64[])
        outputMinimum
        scale
        (inputPixels: Span< ^T>)
        (outputPixels: Span< ^T>)
        (convert: float -> ^T)
        =
        let mutable i = 0
        while i < inputPixels.Length do
            let value = float inputPixels[i]
            if Double.IsNaN value || Double.IsInfinity value then
                outputPixels[i] <- inputPixels[i]
            else
                let bin = ChunkHistogram.leftEdgeBin edges value
                outputPixels[i] <- convert (equalizedSubIntensity counts cdfBefore cdfEnd seen outputMinimum scale bin)
            i <- i + 1

    let private convertEqualizedGeneric<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (value: float) =
        let t = typeof<'T>
        if t = typeof<int64> then
            box (ChunkScalarOps.clampRoundDoubleToInt64 value) :?> 'T
        elif t = typeof<uint64> then
            box (ChunkScalarOps.clampRoundDoubleToUInt64 value) :?> 'T
        else
            Convert.ChangeType(value, t) :?> 'T

    let private interpolateExactEqualization (keys: float[]) (representativeValues: float[]) value =
        if keys.Length = 0 then
            value
        elif value <= keys[0] then
            representativeValues[0]
        elif value >= keys[keys.Length - 1] then
            representativeValues[representativeValues.Length - 1]
        else
            let mutable lo = 0
            let mutable hi = keys.Length - 1
            while hi - lo > 1 do
                let mid = lo + (hi - lo) / 2
                if keys[mid] <= value then
                    lo <- mid
                else
                    hi <- mid

            let leftKey = keys[lo]
            let rightKey = keys[hi]
            if rightKey = leftKey then
                representativeValues[lo]
            else
                let t = (value - leftKey) / (rightKey - leftKey)
                representativeValues[lo] + t * (representativeValues[hi] - representativeValues[lo])

    let private histogramEqualizationSparseWithModel<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (model: ExactEqualizationModel<'T>)
        (chunk: Chunk<'T>)
        =
        let ordered, indexByValue, cdfBefore, seen, keys, representativeValues, outputMinimum, scale = model
        let output = create<'T> chunk.Size
        try
            let inputPixels = span<'T> chunk
            let outputPixels = span<'T> output
            for i in 0 .. inputPixels.Length - 1 do
                match indexByValue.TryGetValue inputPixels[i] with
                | true, index ->
                    let _, count = ordered[index]
                    let value =
                        if count = 0UL then
                            outputMinimum + float cdfBefore[index] * scale
                        else
                            let rank = seen[index]
                            seen[index] <- rank + 1UL
                            outputMinimum + (float cdfBefore[index] + float (rank % count) + 0.5) * scale
                    outputPixels[i] <- convertEqualizedGeneric<'T> value
                | false, _ ->
                    let value = Convert.ToDouble(inputPixels[i])
                    if Double.IsNaN value || Double.IsInfinity value then
                        outputPixels[i] <- inputPixels[i]
                    else
                        outputPixels[i] <- convertEqualizedGeneric<'T> (interpolateExactEqualization keys representativeValues value)
            output
        with
        | _ ->
            decRef output
            reraise()

    let histogramEqualizationSparseMapper<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (counts: Map<'T,uint64>)
        =
        if NativeKernels.isScalar<'T> then
            let keys = Array.zeroCreate<'T> counts.Count
            let masses = Array.zeroCreate<uint64> counts.Count
            let mutable i = 0
            for KeyValue(key, count) in counts do
                keys[i] <- key
                masses[i] <- count
                i <- i + 1
            replayMapper (NativeKernels.Keys keys) masses
        else
            histogramEqualizationSparseWithModel<'T> (exactEqualizationModel counts)

    let private histogramEqualizationLeftEdgesWithModel<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        model
        (chunk: Chunk<'T>)
        =
        let edges, counts, cdfBefore, cdfEnd, seen, outputMinimum, scale = model
        let output = create<'T> chunk.Size
        try
            let t = typeof<'T>
            if t = typeof<int64> then
                equalizeLeftEdgesTyped edges counts cdfBefore cdfEnd seen outputMinimum scale (MemoryMarshal.Cast<byte, int64>(chunk.Bytes.AsSpan(0, chunk.ByteLength))) (MemoryMarshal.Cast<byte, int64>(output.Bytes.AsSpan(0, output.ByteLength))) ChunkScalarOps.clampRoundDoubleToInt64
            elif t = typeof<uint64> then
                equalizeLeftEdgesTyped edges counts cdfBefore cdfEnd seen outputMinimum scale (MemoryMarshal.Cast<byte, uint64>(chunk.Bytes.AsSpan(0, chunk.ByteLength))) (MemoryMarshal.Cast<byte, uint64>(output.Bytes.AsSpan(0, output.ByteLength))) ChunkScalarOps.clampRoundDoubleToUInt64
            else
                invalidArg "T" $"Left-edge histogram equalization supports real numeric chunks, got {t.Name}."
            output
        with
        | _ ->
            decRef output
            reraise()

    let histogramEqualizationLeftEdgesMapper<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (leftEdges: float[]) (counts: uint64[]) =
        let edges = ChunkHistogram.validateLeftEdges leftEdges
        if counts.Length <> edges.Length then invalidArg "histogram" "Edge and count lengths differ."
        if NativeKernels.isScalar<'T> then
            replayMapper (NativeKernels.Bins edges : NativeKernels.Replay<'T>) counts
        else
            histogramEqualizationLeftEdgesWithModel<'T> (leftEdgeEqualizationModel edges counts)
