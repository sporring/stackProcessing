// SPDX-License-Identifier: MPL-2.0
module ReferencePointwise

open System
open System.Numerics
open Chunk

let mapFloat32Vector name (scalarOp: float32 -> float32) (vectorOp: Vector<float32> -> Vector<float32>) (chunk: Chunk<float32>) =
    let output = create<float32> chunk.Size
    try
        let input = span<float32> chunk
        let outputSpan = span<float32> output
        let width = Vector<float32>.Count
        let vectorEnd = input.Length - (input.Length % width)
        let mutable i = 0
        while i < vectorEnd do
            let result = vectorOp (Vector<float32>(input.Slice(i, width)))
            result.CopyTo(outputSpan.Slice(i, width))
            i <- i + width
        while i < input.Length do
            outputSpan[i] <- scalarOp input[i]
            i <- i + 1
        output
    with
    | _ ->
        decRef output
        reraise()

let map2Float32Vector name (scalarOp: float32 -> float32 -> float32) (vectorOp: Vector<float32> -> Vector<float32> -> Vector<float32>) (a: Chunk<float32>) (b: Chunk<float32>) =
    if a.Size <> b.Size then
        invalidArg "b" $"ChunkFunctions.{name} expects chunks with identical sizes, got {a.Size} and {b.Size}."
    let output = create<float32> a.Size
    try
        let aSpan = span<float32> a
        let bSpan = span<float32> b
        let outputSpan = span<float32> output
        let width = Vector<float32>.Count
        let vectorEnd = aSpan.Length - (aSpan.Length % width)
        let mutable i = 0
        while i < vectorEnd do
            let result = vectorOp (Vector<float32>(aSpan.Slice(i, width))) (Vector<float32>(bSpan.Slice(i, width)))
            result.CopyTo(outputSpan.Slice(i, width))
            i <- i + width
        while i < aSpan.Length do
            outputSpan[i] <- scalarOp aSpan[i] bSpan[i]
            i <- i + 1
        output
    with
    | _ ->
        decRef output
        reraise()
