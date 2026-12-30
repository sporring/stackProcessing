// SPDX-License-Identifier: MPL-2.0
module ReferenceConvolve

open System
open System.Collections.Generic
open System.Numerics
open System.Runtime.InteropServices
open SlimPipeline
open StackCore

type private TypedChunkSlice<'T when 'T: equality> =
    { Index: int
      Chunk: Chunk<'T> }

type private KernelTap =
    { WindowZ: int
      Dx: int
      Dy: int
      Weight: float32 }

type private KernelPlan =
    { Width: int
      Height: int
      Depth: int
      PadX: int
      PadY: int
      PadZ: int
      Taps: KernelTap[]
      UniformDivisor: int option }

let private zeroChunkTyped<'T when 'T: equality> width height =
    let chunk = Chunk.create<'T> (uint64 width, uint64 height, 1UL)
    chunk.Bytes.AsSpan(0, chunk.ByteLength).Clear()
    chunk

let private validateTypedSliceChunk<'T when 'T: equality> operatorName width height (chunk: Chunk<'T>) =
    let chunkWidth, chunkHeight, chunkDepth = chunk.Size
    if chunkDepth <> 1UL then
        invalidArg "chunk" $"Chunk {operatorName} expects 2D slice chunks with depth 1, got {chunk.Size}."
    if chunkWidth <> uint64 width || chunkHeight <> uint64 height then
        invalidArg "chunk" $"Chunk {operatorName} expects chunks of size {width}x{height}x1, got {chunk.Size}."

let private createKernelPlan (kernel: float32[,,]) =
    let width = kernel.GetLength(0)
    let height = kernel.GetLength(1)
    let depth = kernel.GetLength(2)
    if width < 1 || height < 1 || depth < 1 then
        invalidArg "kernel" "Chunk convolution expects a non-empty kernel."
    if width % 2 = 0 || height % 2 = 0 || depth % 2 = 0 then
        invalidArg "kernel" $"Chunk convolution expects odd kernel dimensions, got {width}x{height}x{depth}."

    let padX = width / 2
    let padY = height / 2
    let padZ = depth / 2
    let taps = ResizeArray<KernelTap>(width * height * depth)

    for z in 0 .. depth - 1 do
        for y in 0 .. height - 1 do
            for x in 0 .. width - 1 do
                let weight = kernel[width-1-x, height-1-y, depth-1-z]
                if weight <> 0.0f then
                    taps.Add(
                        { WindowZ = z
                          Dx = x - padX
                          Dy = y - padY
                          Weight = weight }
                    )

    let uniformDivisor =
        let expectedCount = width * height * depth
        if taps.Count = expectedCount then
            let expectedWeight = 1.0f / float32 expectedCount
            let mutable equal = true
            let mutable i = 0
            while equal && i < taps.Count do
                equal <- abs (taps[i].Weight - expectedWeight) <= Single.Epsilon
                i <- i + 1
            if equal then Some expectedCount else None
        else
            None

    { Width = width
      Height = height
      Depth = depth
      PadX = padX
      PadY = padY
      PadZ = padZ
      Taps = taps.ToArray()
      UniformDivisor = uniformDivisor }

let inline private clampRoundToByte (value: float32) =
    if Single.IsNaN value || value <= 0.0f then
        0uy
    elif value >= 255.0f then
        255uy
    else
        uint8 (MathF.Round value)

let inline private clampRoundToUInt16 (value: float32) =
    if Single.IsNaN value || value <= 0.0f then
        0us
    elif value >= 65535.0f then
        65535us
    else
        uint16 (MathF.Round value)

let inline private clampRoundToInt32 (value: float32) =
    if Single.IsNaN value then
        0
    elif value <= float32 Int32.MinValue then
        Int32.MinValue
    elif value >= float32 Int32.MaxValue then
        Int32.MaxValue
    else
        int32 (MathF.Round value)

let private convolvePixelFloat32 width height (plan: KernelPlan) (window: TypedChunkSlice<'T>[]) x y =
    let mutable acc = 0.0f
    for tap in plan.Taps do
        let sy = y + tap.Dy
        let sx = x + tap.Dx
        if sx >= 0 && sx < width && sy >= 0 && sy < height then
            let source = MemoryMarshal.Cast<byte, float32>(window[tap.WindowZ].Chunk.Bytes.AsSpan(0, window[tap.WindowZ].Chunk.ByteLength))
            acc <- acc + source[sy * width + sx] * tap.Weight
    acc

let private convolveFloat32Slice width height (plan: KernelPlan) (window: TypedChunkSlice<'T>[]) (output: Chunk<'T>) =
    let outputPixels = MemoryMarshal.Cast<byte, float32>(output.Bytes.AsSpan(0, output.ByteLength))
    let vectorWidth = Vector<float32>.Count
    let vectorEnd = width - plan.PadX - vectorWidth

    for y in 0 .. height - 1 do
        let mutable x = 0
        while x < width do
            if x >= plan.PadX && x <= vectorEnd then
                let mutable acc = Vector<float32>.Zero
                for tap in plan.Taps do
                    let sy = y + tap.Dy
                    if sy >= 0 && sy < height then
                        let source = MemoryMarshal.Cast<byte, float32>(window[tap.WindowZ].Chunk.Bytes.AsSpan(0, window[tap.WindowZ].Chunk.ByteLength))
                        let sourceIndex = sy * width + x + tap.Dx
                        let mutable sourcePart = source.Slice(sourceIndex, vectorWidth)
                        let sourceSlice = MemoryMarshal.CreateReadOnlySpan(&MemoryMarshal.GetReference(sourcePart), vectorWidth)
                        acc <- acc + Vector<float32>(sourceSlice) * Vector<float32>(tap.Weight)
                acc.CopyTo(outputPixels.Slice(y * width + x, vectorWidth))
                x <- x + vectorWidth
            else
                outputPixels[y * width + x] <- convolvePixelFloat32 width height plan window x y
                x <- x + 1

let private convolveUInt8Slice width height (plan: KernelPlan) (window: TypedChunkSlice<'T>[]) (output: Chunk<'T>) =
    let outputPixels = MemoryMarshal.Cast<byte, uint8>(output.Bytes.AsSpan(0, output.ByteLength))
    let scalarPixel x y =
        let mutable acc = 0.0f
        for tap in plan.Taps do
            let sy = y + tap.Dy
            let sx = x + tap.Dx
            if sx >= 0 && sx < width && sy >= 0 && sy < height then
                let source = window[tap.WindowZ].Chunk.Bytes.AsSpan(0, window[tap.WindowZ].Chunk.ByteLength)
                acc <- acc + float32 source[sy * width + sx] * tap.Weight
        clampRoundToByte acc

    match plan.UniformDivisor with
    | Some divisor when plan.Taps.Length * 255 <= int UInt16.MaxValue ->
        let byteVectorWidth = Vector<byte>.Count
        let halfVectorWidth = Vector<uint16>.Count
        let vectorEnd = width - plan.PadX - byteVectorWidth
        let loBuffer: uint16[] = Array.zeroCreate halfVectorWidth
        let hiBuffer: uint16[] = Array.zeroCreate halfVectorWidth
        let divisorF = float32 divisor

        for y in 0 .. height - 1 do
            let mutable x = 0
            while x < width do
                if x >= plan.PadX && x <= vectorEnd then
                    let mutable loAcc = Vector<uint16>.Zero
                    let mutable hiAcc = Vector<uint16>.Zero

                    for tap in plan.Taps do
                        let sy = y + tap.Dy
                        if sy >= 0 && sy < height then
                            let source = window[tap.WindowZ].Chunk.Bytes.AsSpan(0, window[tap.WindowZ].Chunk.ByteLength)
                            let sourceIndex = sy * width + x + tap.Dx
                            let sourceVector = Vector<byte>(source.Slice(sourceIndex, byteVectorWidth))
                            let mutable lo = Vector<uint16>.Zero
                            let mutable hi = Vector<uint16>.Zero
                            Vector.Widen(sourceVector, &lo, &hi)
                            loAcc <- loAcc + lo
                            hiAcc <- hiAcc + hi

                    loAcc.CopyTo(loBuffer)
                    hiAcc.CopyTo(hiBuffer)

                    let rowOffset = y * width + x
                    for i in 0 .. halfVectorWidth - 1 do
                        outputPixels[rowOffset + i] <- clampRoundToByte (float32 loBuffer[i] / divisorF)
                        outputPixels[rowOffset + halfVectorWidth + i] <- clampRoundToByte (float32 hiBuffer[i] / divisorF)

                    x <- x + byteVectorWidth
                else
                    outputPixels[y * width + x] <- scalarPixel x y
                    x <- x + 1
    | _ ->
        for y in 0 .. height - 1 do
            for x in 0 .. width - 1 do
                outputPixels[y * width + x] <- scalarPixel x y

let private convolveUInt16Slice width height (plan: KernelPlan) (window: TypedChunkSlice<'T>[]) (output: Chunk<'T>) =
    let outputPixels = MemoryMarshal.Cast<byte, uint16>(output.Bytes.AsSpan(0, output.ByteLength))
    for y in 0 .. height - 1 do
        for x in 0 .. width - 1 do
            let mutable acc = 0.0f
            for tap in plan.Taps do
                let sy = y + tap.Dy
                let sx = x + tap.Dx
                if sx >= 0 && sx < width && sy >= 0 && sy < height then
                    let source = MemoryMarshal.Cast<byte, uint16>(window[tap.WindowZ].Chunk.Bytes.AsSpan(0, window[tap.WindowZ].Chunk.ByteLength))
                    acc <- acc + float32 source[sy * width + sx] * tap.Weight
            outputPixels[y * width + x] <- clampRoundToUInt16 acc

let private convolveInt32Slice width height (plan: KernelPlan) (window: TypedChunkSlice<'T>[]) (output: Chunk<'T>) =
    let outputPixels = MemoryMarshal.Cast<byte, int32>(output.Bytes.AsSpan(0, output.ByteLength))
    for y in 0 .. height - 1 do
        for x in 0 .. width - 1 do
            let mutable acc = 0.0f
            for tap in plan.Taps do
                let sy = y + tap.Dy
                let sx = x + tap.Dx
                if sx >= 0 && sx < width && sy >= 0 && sy < height then
                    let source = MemoryMarshal.Cast<byte, int32>(window[tap.WindowZ].Chunk.Bytes.AsSpan(0, window[tap.WindowZ].Chunk.ByteLength))
                    acc <- acc + float32 source[sy * width + sx] * tap.Weight
            outputPixels[y * width + x] <- clampRoundToInt32 acc

let private convolveFixedKernelSlice<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    width
    height
    (plan: KernelPlan)
    (window: TypedChunkSlice<'T>[])
    =
    let output = Chunk.create<'T> (uint64 width, uint64 height, 1UL)
    try
        output.Bytes.AsSpan(0, output.ByteLength).Clear()
        let t = typeof<'T>
        if t = typeof<float32> then
            convolveFloat32Slice width height plan window output
        elif t = typeof<uint8> then
            convolveUInt8Slice width height plan window output
        elif t = typeof<uint16> then
            convolveUInt16Slice width height plan window output
        elif t = typeof<int32> then
            convolveInt32Slice width height plan window output
        else
            invalidArg "T" $"Chunk convolution currently supports UInt8, UInt16, Int32, and Float32 chunks, got {t.Name}."
        output
    with
    | _ ->
        Chunk.decRef output
        reraise()

let private chunkConvolveFixedKernelStage<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (kernel: float32[,,])
    batchSize
    =
    if batchSize < 1 then
        invalidArg "batchSize" $"Chunk convolution expects a positive batch size, got {batchSize}."

    let plan = createKernelPlan kernel
    let windowLength = plan.Depth
    let memoryNeed nPixels =
        uint64 (windowLength + batchSize) * nPixels * uint64 (Marshal.SizeOf<'T>())
    let suffix = if batchSize = 1 then "" else $".parallel{batchSize}"
    let stageName = $"chunkConvolveFixedKernel{suffix}.{typeof<'T>.Name}.{plan.Width}x{plan.Height}x{plan.Depth}"

    let zeroMaker _index (source: Chunk<'T>) =
        let width, height, depth = source.Size
        if depth <> 1UL then
            invalidArg "source" $"Chunk convolution expects 2D slice chunks with depth 1, got {source.Size}."
        zeroChunkTyped<'T> (int width) (int height)

    let releaseConsumed (window: Window<Chunk<'T>>) =
        let _emitStart, emitCount = window.EmitRange
        if emitCount = 0u then
            window.Items |> List.iter Chunk.decRef
        else
            window.Items
            |> List.truncate (int window.ReleaseCount)
            |> List.iter Chunk.decRef

    let convolveWindow (retained: Window<Chunk<'T>>) =
        let _emitStart, emitCount = retained.EmitRange
        if emitCount = 0u then
            []
        else
            let chunks = retained.Items |> List.toArray
            if chunks.Length <> windowLength then
                invalidArg "window" $"Chunk convolution expected window length {windowLength}, got {chunks.Length}."

            let first = chunks[0]
            let chunkWidth, chunkHeight, chunkDepth = first.Size
            if chunkDepth <> 1UL then
                invalidArg "window" $"Chunk convolution expects 2D slice chunks with depth 1, got {first.Size}."

            let width = int chunkWidth
            let height = int chunkHeight
            if width <= 0 || height <= 0 then
                invalidArg "window" $"Chunk convolution expects positive slice dimensions, got {first.Size}."

            let items =
                Array.init chunks.Length (fun i ->
                    validateTypedSliceChunk "convolution" width height chunks[i]
                    { Index = i; Chunk = chunks[i] })

            [ convolveFixedKernelSlice width height plan items ]

    let convolveAndRelease debug window =
        try
            convolveWindow window
        finally
            releaseConsumed window

    parallelCollectWithResourceWindow
        $"{stageName}.parallelCollect"
        windowLength
        batchSize
        1
        (int plan.PadZ)
        zeroMaker
        convolveAndRelease
        memoryNeed
        id

let convolveFixedKernel<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    kernel
    : Stage<Chunk<'T>, Chunk<'T>> =
    chunkConvolveFixedKernelStage<'T> kernel 1

let convolveFixedKernelParallel<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    kernel
    windowSize
    : Stage<Chunk<'T>, Chunk<'T>> =
    if windowSize <= 1 then
        convolveFixedKernel<'T> kernel
    else
        chunkConvolveFixedKernelStage<'T> kernel windowSize
