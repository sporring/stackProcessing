// SPDX-License-Identifier: MPL-2.0
namespace ChunkCore

open System
open Chunk

module internal ChunkLayoutOps =

    let private checkedIntDimension name value =
        if value > uint64 Int32.MaxValue then
            invalidArg name $"Chunk dimension must fit in Int32 for managed indexing, got {value}."
        int value

    let private checkedUIntToInt name value =
        if value > uint Int32.MaxValue then
            invalidArg name $"Chunk extent must fit in Int32 for managed indexing, got {value}."
        int value

    let private axisSize axis (width, height, depth) =
        match axis with
        | 0 -> width
        | 1 -> height
        | 2 -> depth
        | _ -> invalidArg "axis" $"Chunk axis must be 0, 1, or 2, got {axis}."

    let private setAxisSize axis value (width, height, depth) =
        match axis with
        | 0 -> value, height, depth
        | 1 -> width, value, depth
        | 2 -> width, height, value
        | _ -> invalidArg "axis" $"Chunk axis must be 0, 1, or 2, got {axis}."

    let private validatePermutation (order: int[]) =
        if isNull order then
            nullArg "order"
        if order.Length <> 3 then
            invalidArg "order" $"Chunk axis permutation expects exactly three axes, got {order.Length}."
        let seen = Array.zeroCreate<bool> 3
        for axis in order do
            if axis < 0 || axis > 2 then
                invalidArg "order" $"Chunk axis permutation entries must be 0, 1, or 2, got {axis}."
            if seen[axis] then
                let orderText = String.Join(", ", order)
                invalidArg "order" $"Chunk axis permutation must contain each axis exactly once, got [{orderText}]."
            seen[axis] <- true

    let private chunkDimensionsInt<'T when 'T: equality> (chunk: Chunk<'T>) =
        let width, height, depth = chunk.Size
        checkedIntDimension "width" width,
        checkedIntDimension "height" height,
        checkedIntDimension "depth" depth

    let private fillSpan value (span: Span<'T>) =
        for i in 0 .. span.Length - 1 do
            span[i] <- value

    let copyChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (chunk: Chunk<'T>) =
        let output = create<'T> chunk.Size
        try
            chunk.Bytes.AsSpan(0, chunk.ByteLength).CopyTo(output.Bytes.AsSpan(0, output.ByteLength))
            output
        with
        | _ ->
            decRef output
            reraise()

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
        let width, height, depth = chunkDimensionsInt chunk
        let lx = checkedUIntToInt "lowerX" lowerX
        let ly = checkedUIntToInt "lowerY" lowerY
        let lz = checkedUIntToInt "lowerZ" lowerZ
        let ux = checkedUIntToInt "upperX" upperX
        let uy = checkedUIntToInt "upperY" upperY
        let uz = checkedUIntToInt "upperZ" upperZ
        let outputWidth = width + lx + ux
        let outputHeight = height + ly + uy
        let outputDepth = depth + lz + uz
        let output = create<'T> (uint64 outputWidth, uint64 outputHeight, uint64 outputDepth)
        try
            let inputPixels = span<'T> chunk
            let outputPixels = span<'T> output
            fillSpan value outputPixels

            for z in 0 .. depth - 1 do
                for y in 0 .. height - 1 do
                    for x in 0 .. width - 1 do
                        let inputIndex = Chunk.toIndex width height x y z
                        let outputIndex = Chunk.toIndex outputWidth outputHeight (x + lx) (y + ly) (z + lz)
                        outputPixels[outputIndex] <- inputPixels[inputIndex]

            output
        with
        | _ ->
            decRef output
            reraise()

    let cropChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (lowerX: uint)
        (upperX: uint)
        (lowerY: uint)
        (upperY: uint)
        (lowerZ: uint)
        (upperZ: uint)
        (chunk: Chunk<'T>)
        =
        let width, height, depth = chunkDimensionsInt chunk
        let lx = checkedUIntToInt "lowerX" lowerX
        let ly = checkedUIntToInt "lowerY" lowerY
        let lz = checkedUIntToInt "lowerZ" lowerZ
        let ux = checkedUIntToInt "upperX" upperX
        let uy = checkedUIntToInt "upperY" upperY
        let uz = checkedUIntToInt "upperZ" upperZ
        if lx + ux >= width then
            invalidArg "lowerX/upperX" $"Chunk crop removes the full X axis: lower={lowerX}, upper={upperX}, width={width}."
        if ly + uy >= height then
            invalidArg "lowerY/upperY" $"Chunk crop removes the full Y axis: lower={lowerY}, upper={upperY}, height={height}."
        if lz + uz >= depth then
            invalidArg "lowerZ/upperZ" $"Chunk crop removes the full Z axis: lower={lowerZ}, upper={upperZ}, depth={depth}."

        let outputWidth = width - lx - ux
        let outputHeight = height - ly - uy
        let outputDepth = depth - lz - uz
        let output = create<'T> (uint64 outputWidth, uint64 outputHeight, uint64 outputDepth)
        try
            let inputPixels = span<'T> chunk
            let outputPixels = span<'T> output

            for z in 0 .. outputDepth - 1 do
                for y in 0 .. outputHeight - 1 do
                    for x in 0 .. outputWidth - 1 do
                        let inputIndex = Chunk.toIndex width height (x + lx) (y + ly) (z + lz)
                        let outputIndex = Chunk.toIndex outputWidth outputHeight x y z
                        outputPixels[outputIndex] <- inputPixels[inputIndex]

            output
        with
        | _ ->
            decRef output
            reraise()

    let squeezeChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (chunk: Chunk<'T>) =
        let width, height, depth = chunk.Size
        let compacted = ResizeArray<uint64>(3)
        if width <> 1UL then compacted.Add width
        if height <> 1UL then compacted.Add height
        if depth <> 1UL then compacted.Add depth
        while compacted.Count < 3 do
            compacted.Add 1UL
        let outputSize = compacted[0], compacted[1], compacted[2]
        let output = create<'T> outputSize
        try
            chunk.Bytes.AsSpan(0, chunk.ByteLength).CopyTo(output.Bytes.AsSpan(0, output.ByteLength))
            output
        with
        | _ ->
            decRef output
            reraise()

    let concatenateChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        axis
        (a: Chunk<'T>)
        (b: Chunk<'T>)
        =
        let aWidth, aHeight, aDepth = chunkDimensionsInt a
        let bWidth, bHeight, bDepth = chunkDimensionsInt b
        let aSize = aWidth, aHeight, aDepth
        let bSize = bWidth, bHeight, bDepth

        for checkAxis in 0 .. 2 do
            if checkAxis <> axis && axisSize checkAxis aSize <> axisSize checkAxis bSize then
                invalidArg "b" $"Chunk concatenate along axis {axis} expects equal non-concatenated dimensions, got {a.Size} and {b.Size}."

        let outputAxisSize = axisSize axis aSize + axisSize axis bSize
        let outputWidth, outputHeight, outputDepth = setAxisSize axis outputAxisSize aSize
        let output = create<'T> (uint64 outputWidth, uint64 outputHeight, uint64 outputDepth)
        try
            let aPixels = span<'T> a
            let bPixels = span<'T> b
            let outputPixels = span<'T> output
            let aAxisSize = axisSize axis aSize

            for z in 0 .. outputDepth - 1 do
                for y in 0 .. outputHeight - 1 do
                    for x in 0 .. outputWidth - 1 do
                        let outputIndex = Chunk.toIndex outputWidth outputHeight x y z
                        let coordinate = [| x; y; z |]
                        if coordinate[axis] < aAxisSize then
                            let inputIndex = Chunk.toIndex aWidth aHeight coordinate[0] coordinate[1] coordinate[2]
                            outputPixels[outputIndex] <- aPixels[inputIndex]
                        else
                            coordinate[axis] <- coordinate[axis] - aAxisSize
                            let inputIndex = Chunk.toIndex bWidth bHeight coordinate[0] coordinate[1] coordinate[2]
                            outputPixels[outputIndex] <- bPixels[inputIndex]

            output
        with
        | _ ->
            decRef output
            reraise()

    let permuteAxesChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (order: int[])
        (chunk: Chunk<'T>)
        =
        validatePermutation order
        let inputWidth, inputHeight, inputDepth = chunkDimensionsInt chunk
        let inputSize = [| inputWidth; inputHeight; inputDepth |]
        let outputWidth = inputSize[order[0]]
        let outputHeight = inputSize[order[1]]
        let outputDepth = inputSize[order[2]]
        let output = create<'T> (uint64 outputWidth, uint64 outputHeight, uint64 outputDepth)
        try
            let inputPixels = span<'T> chunk
            let outputPixels = span<'T> output

            for z in 0 .. outputDepth - 1 do
                for y in 0 .. outputHeight - 1 do
                    for x in 0 .. outputWidth - 1 do
                        let outputCoord = [| x; y; z |]
                        let inputCoord = Array.zeroCreate<int> 3
                        for outputAxis in 0 .. 2 do
                            inputCoord[order[outputAxis]] <- outputCoord[outputAxis]
                        let inputIndex = Chunk.toIndex inputWidth inputHeight inputCoord[0] inputCoord[1] inputCoord[2]
                        let outputIndex = Chunk.toIndex outputWidth outputHeight x y z
                        outputPixels[outputIndex] <- inputPixels[inputIndex]

            output
        with
        | _ ->
            decRef output
            reraise()
