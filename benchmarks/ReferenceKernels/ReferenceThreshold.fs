// SPDX-License-Identifier: MPL-2.0
module ReferenceThreshold

open System
open System.Numerics
open System.Runtime.InteropServices
open SlimPipeline
open StackCore

let private thresholdUInt8Vector (threshold: byte) (inputPixels: Span<byte>) (outputPixels: Span<byte>) =
    let width = Vector<byte>.Count
    let vectorEnd = inputPixels.Length - inputPixels.Length % width
    let thresholdVector = Vector<byte>(threshold)
    let oneVector = Vector<byte>(1uy)
    let mutable i = 0

    while i < vectorEnd do
        let values = Vector<byte>(inputPixels.Slice(i, width))
        let mask = Vector.GreaterThanOrEqual(values, thresholdVector)
        let selected: Vector<byte> = Vector.BitwiseAnd(mask, oneVector)
        let mutable lane = 0
        while lane < width do
            outputPixels[i + lane] <- selected[lane]
            lane <- lane + 1
        i <- i + width

    while i < inputPixels.Length do
        outputPixels[i] <- if inputPixels[i] >= threshold then 1uy else 0uy
        i <- i + 1

let private thresholdUInt16Vector (threshold: uint16) (inputPixels: Span<uint16>) (outputPixels: Span<uint16>) =
    let width = Vector<uint16>.Count
    let vectorEnd = inputPixels.Length - inputPixels.Length % width
    let thresholdVector = Vector<uint16>(threshold)
    let oneVector = Vector<uint16>(1us)
    let mutable i = 0

    while i < vectorEnd do
        let values = Vector<uint16>(inputPixels.Slice(i, width))
        let mask = Vector.GreaterThanOrEqual(values, thresholdVector)
        Vector.BitwiseAnd(mask, oneVector).CopyTo(outputPixels.Slice(i, width))
        i <- i + width

    while i < inputPixels.Length do
        outputPixels[i] <- if inputPixels[i] >= threshold then 1us else 0us
        i <- i + 1

let private thresholdFloat32Vector (threshold: float32) (inputPixels: Span<float32>) (outputPixels: Span<float32>) =
    let width = Vector<float32>.Count
    let vectorEnd = inputPixels.Length - inputPixels.Length % width
    let thresholdVector = Vector<float32>(threshold)
    let oneVector = Vector<float32>(1.0f)
    let zeroVector = Vector<float32>.Zero
    let mutable i = 0

    while i < vectorEnd do
        let values = Vector<float32>(inputPixels.Slice(i, width))
        let mask = Vector.GreaterThanOrEqual(values, thresholdVector)
        Vector.ConditionalSelect(mask, oneVector, zeroVector).CopyTo(outputPixels.Slice(i, width))
        i <- i + width

    while i < inputPixels.Length do
        outputPixels[i] <- if inputPixels[i] >= threshold then 1.0f else 0.0f
        i <- i + 1

let thresholdNativeChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (threshold: double) (chunk: Chunk<'T>) =
    let output = Chunk.create<'T> chunk.Size
    try
        let t = typeof<'T>
        if t = typeof<uint8> then
            let threshold = byte (Math.Clamp(Math.Ceiling(threshold), 0.0, 255.0))
            let inputPixels = chunk.Bytes.AsSpan(0, chunk.ByteLength)
            let outputPixels = output.Bytes.AsSpan(0, output.ByteLength)
            thresholdUInt8Vector threshold inputPixels outputPixels
        elif t = typeof<int8> then
            let threshold = sbyte (Math.Clamp(Math.Ceiling(threshold), float SByte.MinValue, float SByte.MaxValue))
            let inputPixels = MemoryMarshal.Cast<byte, sbyte>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            let outputPixels = MemoryMarshal.Cast<byte, sbyte>(output.Bytes.AsSpan(0, output.ByteLength))
            let mutable i = 0
            while i < inputPixels.Length do
                outputPixels[i] <- if inputPixels[i] >= threshold then 1y else 0y
                i <- i + 1
        elif t = typeof<uint16> then
            let threshold = uint16 (Math.Clamp(Math.Ceiling(threshold), 0.0, float UInt16.MaxValue))
            let inputPixels = MemoryMarshal.Cast<byte, uint16>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            let outputPixels = MemoryMarshal.Cast<byte, uint16>(output.Bytes.AsSpan(0, output.ByteLength))
            thresholdUInt16Vector threshold inputPixels outputPixels
        elif t = typeof<int16> then
            let threshold = int16 (Math.Clamp(Math.Ceiling(threshold), float Int16.MinValue, float Int16.MaxValue))
            let inputPixels = MemoryMarshal.Cast<byte, int16>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            let outputPixels = MemoryMarshal.Cast<byte, int16>(output.Bytes.AsSpan(0, output.ByteLength))
            let mutable i = 0
            while i < inputPixels.Length do
                outputPixels[i] <- if inputPixels[i] >= threshold then 1s else 0s
                i <- i + 1
        elif t = typeof<int32> then
            let threshold = int32 (Math.Clamp(Math.Ceiling(threshold), float Int32.MinValue, float Int32.MaxValue))
            let inputPixels = MemoryMarshal.Cast<byte, int32>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            let outputPixels = MemoryMarshal.Cast<byte, int32>(output.Bytes.AsSpan(0, output.ByteLength))
            let mutable i = 0
            while i < inputPixels.Length do
                outputPixels[i] <- if inputPixels[i] >= threshold then 1 else 0
                i <- i + 1
        elif t = typeof<float32> then
            let threshold = float32 threshold
            let inputPixels = MemoryMarshal.Cast<byte, float32>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            let outputPixels = MemoryMarshal.Cast<byte, float32>(output.Bytes.AsSpan(0, output.ByteLength))
            thresholdFloat32Vector threshold inputPixels outputPixels
        else
            invalidArg "T" $"ChunkFunctions.thresholdNative supports Int8, UInt8, Int16, UInt16, Int32, and Float32 chunks, got {t.Name}."
        output
    with
    | _ ->
        Chunk.decRef output
        reraise()

let thresholdBinary (threshold: uint8) : Stage<Chunk<uint8>, Chunk<uint8>> =
    let mapper _debug chunk =
        try
            Chunk.map (fun value -> if value >= threshold then 1uy else 0uy) chunk
        finally
            Chunk.decRef chunk

    Stage.map $"chunkThresholdBinary.{threshold}" mapper id id

let thresholdNative<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (threshold: double)
    : Stage<Chunk<'T>, Chunk<'T>> =
    let mapper _debug chunk =
        try
            thresholdNativeChunk threshold chunk
        finally
            Chunk.decRef chunk

    Stage.map $"chunkThresholdNative.{typeof<'T>.Name}.{threshold}" mapper id id
let thresholdNativeParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (threshold: double)
    (workers: int)
    : Stage<Chunk<'T>, Chunk<'T>> =
    if workers < 1 then
        invalidArg "workers" $"StackChunk.thresholdNativeParallelCollect expects at least one worker, got {workers}."

    let mapper _debug (window: Window<Chunk<'T>>) =
        match window.Items with
        | [ chunk ] ->
            try
                [ thresholdNativeChunk threshold chunk ]
            finally
                Chunk.decRef chunk
        | items ->
            for chunk in items do
                Chunk.decRef chunk
            invalidArg "window" $"StackChunk.thresholdNativeParallelCollect expects singleton windows, got {items.Length} items."

    parallelCollectWithResourceWindow
        $"chunkThresholdNative.parallelCollect.{typeof<'T>.Name}.{threshold}.workers{workers}"
        1
        workers
        1
        0
        (fun _ chunk -> chunk)
        mapper
        id
        id
