// SPDX-License-Identifier: MPL-2.0
namespace ChunkCore

open System
open System.Collections.Generic
open System.Numerics
open System.Runtime.InteropServices
open Chunk

module internal ChunkHistogram =

    let addCountsInto (target: uint64[]) (source: uint64[]) =
        if target.Length <> source.Length then
            invalidArg "source" $"Cannot add count arrays with different lengths: target has {target.Length}, source has {source.Length}."

        let width = Vector<uint64>.Count
        let vectorEnd = target.Length - (target.Length % width)
        let mutable i = 0
        while i < vectorEnd do
            let targetVector = Vector<uint64>(target.AsSpan(i, width))
            let sourceVector = Vector<uint64>(source.AsSpan(i, width))
            (targetVector + sourceVector).CopyTo(target.AsSpan(i, width))
            i <- i + width
        while i < target.Length do
            target[i] <- target[i] + source[i]
            i <- i + 1

    let private countInto (counts: Dictionary<'T, uint64>) (values: Span<'T>) =
        let mutable i = 0
        while i < values.Length do
            let mutable exists = false
            let count = &CollectionsMarshal.GetValueRefOrAddDefault(counts, values[i], &exists)
            count <- count + 1UL
            i <- i + 1

    let histogramDictionaryBytes<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (bytes: byte[])
        byteLength
        =
        let values = MemoryMarshal.Cast<byte, 'T>(bytes.AsSpan(0, byteLength))
        let counts = Dictionary<'T, uint64>()
        countInto counts values
        counts

    let addDictionaryInto<'T when 'T: equality> (target: Dictionary<'T, uint64>) (source: Dictionary<'T, uint64>) =
        for pair in source do
            let mutable exists = false
            let count = &CollectionsMarshal.GetValueRefOrAddDefault(target, pair.Key, &exists)
            count <- count + pair.Value

    let dictionaryToMap<'T when 'T: comparison> (counts: Dictionary<'T, uint64>) =
        counts
        |> Seq.map (fun pair -> pair.Key, pair.Value)
        |> Map.ofSeq

    let histogramBytes<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (bytes: byte[])
        byteLength
        =
        histogramDictionaryBytes<'T> bytes byteLength
        |> dictionaryToMap

    let leftEdgeBin (edges: float[]) value =
        let search = Array.BinarySearch(edges, value)
        if search >= 0 then
            search
        else
            let insertion = ~~~search
            if insertion = 0 then 0
            elif insertion >= edges.Length then edges.Length - 1
                else insertion - 1

    let validateLeftEdges (leftEdges: float seq) =
        let edges = leftEdges |> Seq.toArray
        if edges.Length = 0 then
            invalidArg "leftEdges" "Histogram left edges must contain at least one edge."

        for i in 0 .. edges.Length - 1 do
            if Double.IsNaN edges[i] || Double.IsInfinity edges[i] then
                invalidArg "leftEdges" "Histogram left edges must be finite values."
            if i > 0 && edges[i] <= edges[i - 1] then
                invalidArg "leftEdges" "Histogram left edges must be strictly increasing."
        edges

    let internal accumulateLeftEdges<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (edges: float[]) (counts: uint64[]) (bytes: byte[]) byteLength =
        if NativeKernels.isScalar<'T> then
            NativeKernels.accumulateBinned<'T> bytes byteLength edges counts
        else
            let values = MemoryMarshal.Cast<byte, 'T>(bytes.AsSpan(0, byteLength))
            for i = 0 to values.Length - 1 do
                let value = Convert.ToDouble(box values[i])
                if Double.IsFinite value then
                    let bin = leftEdgeBin edges value
                    counts[bin] <- counts[bin] + 1UL

    let addChunkIntoDictionary<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (counts: Dictionary<'T, uint64>)
        (chunk: Chunk<'T>)
        =
        let values = MemoryMarshal.Cast<byte, 'T>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
        countInto counts values
