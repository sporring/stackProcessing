// SPDX-License-Identifier: MPL-2.0
namespace ChunkCore

open System
open System.Runtime.InteropServices
open Chunk

module internal ChunkReplay =

    // Only the checked immutable prefix is shared between enumerations.
    let prepareDense<'T when 'T:equality> counts =
        let prefix,initial = NativeKernels.prepareReplay counts
        let mutable first = initial
        fun () ->
            // Preparation already zeroed one cursor. Transfer it exactly once.
            let rank =
                match Threading.Interlocked.Exchange(&first,null) with
                | null -> Array.zeroCreate<uint64> (prefix.Length-1)
                | cursor -> cursor
            fun (chunk:Chunk<'T>) ->
                NativeKernels.preparedDense prefix rank chunk |> Chunk.withSameIndex chunk

    let replayMapper (model: NativeKernels.Replay<'T>) counts =
        let prefix, rank = NativeKernels.prepareReplay counts
        fun (chunk: Chunk<'T>) ->
            (if chunk.ByteLength = 0 then Chunk.create<'T> chunk.Size
             else NativeKernels.replay model counts prefix rank chunk)
            |> Chunk.withSameIndex chunk

    // Only the wide left-edge path still uses host arithmetic.
    let private totalCounts (counts: uint64[]) =
        counts |> Array.fold (fun acc count -> acc + count) 0UL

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

    let histogramEqualizationSparseMapper<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (counts: Map<'T,uint64>)
        =
        let keys = Array.zeroCreate<'T> counts.Count
        let masses = Array.zeroCreate<uint64> counts.Count
        let mutable i = 0
        for KeyValue(key, count) in counts do
            keys[i] <- key
            masses[i] <- count
            i <- i + 1
        replayMapper (NativeKernels.Keys keys) masses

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
