// SPDX-License-Identifier: MPL-2.0
module StackConvolve

open System
open System.Collections.Generic
open System.Numerics
open System.Runtime.InteropServices
open SlimPipeline
open StackCore

module ChunkKernel = ChunkCore.ChunkFunctions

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

let private validateSliceChunk width height (chunk: Chunk<uint8>) =
    let chunkWidth, chunkHeight, chunkDepth = chunk.Size
    if chunkDepth <> 1UL then
        invalidArg "chunk" $"Chunk binary dilation expects 2D slice chunks with depth 1, got {chunk.Size}."
    if chunkWidth <> uint64 width || chunkHeight <> uint64 height then
        invalidArg "chunk" $"Chunk binary dilation expects chunks of size {width}x{height}x1, got {chunk.Size}."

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
                let weight = kernel[x, y, z]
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

let inline private clampRoundToSByte (value: float32) =
    if Single.IsNaN value then
        0y
    elif value <= float32 SByte.MinValue then
        SByte.MinValue
    elif value >= float32 SByte.MaxValue then
        SByte.MaxValue
    else
        int8 (MathF.Round value)

let inline private clampRoundToUInt16 (value: float32) =
    if Single.IsNaN value || value <= 0.0f then
        0us
    elif value >= 65535.0f then
        65535us
    else
        uint16 (MathF.Round value)

let inline private clampRoundToInt16 (value: float32) =
    if Single.IsNaN value then
        0s
    elif value <= float32 Int16.MinValue then
        Int16.MinValue
    elif value >= float32 Int16.MaxValue then
        Int16.MaxValue
    else
        int16 (MathF.Round value)

let inline private clampRoundToInt32 (value: float32) =
    if Single.IsNaN value then
        0
    elif value <= float32 Int32.MinValue then
        Int32.MinValue
    elif value >= float32 Int32.MaxValue then
        Int32.MaxValue
    else
        int32 (MathF.Round value)

let private byteVectorToSingleVectors (source: ReadOnlySpan<byte>) =
    let bytes = MemoryMarshal.Read<Vector<byte>>(source)
    let mutable lo16 = Vector<uint16>.Zero
    let mutable hi16 = Vector<uint16>.Zero
    Vector.Widen(bytes, &lo16, &hi16)
    let mutable loLo32 = Vector<uint32>.Zero
    let mutable loHi32 = Vector<uint32>.Zero
    let mutable hiLo32 = Vector<uint32>.Zero
    let mutable hiHi32 = Vector<uint32>.Zero
    Vector.Widen(lo16, &loLo32, &loHi32)
    Vector.Widen(hi16, &hiLo32, &hiHi32)
    Vector.ConvertToSingle(loLo32), Vector.ConvertToSingle(loHi32), Vector.ConvertToSingle(hiLo32), Vector.ConvertToSingle(hiHi32)

let private uint16VectorToSingleVectors (source: ReadOnlySpan<uint16>) =
    let values = Vector<uint16>(source)
    let mutable lo32 = Vector<uint32>.Zero
    let mutable hi32 = Vector<uint32>.Zero
    Vector.Widen(values, &lo32, &hi32)
    Vector.ConvertToSingle(lo32), Vector.ConvertToSingle(hi32)

let private int8VectorToSingleVectors (source: ReadOnlySpan<sbyte>) =
    let values = Vector<sbyte>(source)
    let mutable lo16 = Vector<int16>.Zero
    let mutable hi16 = Vector<int16>.Zero
    Vector.Widen(values, &lo16, &hi16)
    let mutable loLo32 = Vector<int32>.Zero
    let mutable loHi32 = Vector<int32>.Zero
    let mutable hiLo32 = Vector<int32>.Zero
    let mutable hiHi32 = Vector<int32>.Zero
    Vector.Widen(lo16, &loLo32, &loHi32)
    Vector.Widen(hi16, &hiLo32, &hiHi32)
    Vector.ConvertToSingle(loLo32), Vector.ConvertToSingle(loHi32), Vector.ConvertToSingle(hiLo32), Vector.ConvertToSingle(hiHi32)

let private int16VectorToSingleVectors (source: ReadOnlySpan<int16>) =
    let values = Vector<int16>(source)
    let mutable lo32 = Vector<int32>.Zero
    let mutable hi32 = Vector<int32>.Zero
    Vector.Widen(values, &lo32, &hi32)
    Vector.ConvertToSingle(lo32), Vector.ConvertToSingle(hi32)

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

let private flattenKernelForNative (kernel: float32[,,]) =
    let width = kernel.GetLength(0)
    let height = kernel.GetLength(1)
    let depth = kernel.GetLength(2)
    let values = Array.zeroCreate<float32> (width * height * depth)
    let mutable i = 0
    for z in 0 .. depth - 1 do
        for y in 0 .. height - 1 do
            for x in 0 .. width - 1 do
                values[i] <- kernel[x, y, z]
                i <- i + 1
    values

let private convolveNativeFloat32Slices width height (plan: KernelPlan) (nativeKernel: float32[]) outputStart outputCount (window: Chunk<float32>[]) =
    ChunkKernel.LowLevelNative.ensureAvailable ()

    let outputs =
        Array.init outputCount (fun _ -> Chunk.create<float32> (uint64 width, uint64 height, 1UL))

    let inputHandles = Array.zeroCreate<GCHandle> window.Length
    let outputHandles = Array.zeroCreate<GCHandle> outputs.Length
    let mutable retainedInputHandles = 0
    let mutable retainedOutputHandles = 0
    let mutable inputPointerHandle = Unchecked.defaultof<GCHandle>
    let mutable inputPointersPinned = false
    let mutable outputPointerHandle = Unchecked.defaultof<GCHandle>
    let mutable outputPointersPinned = false
    let mutable kernelHandle = Unchecked.defaultof<GCHandle>
    let mutable kernelPinned = false

    try
        try
            let inputPointers = Array.zeroCreate<nativeint> window.Length
            for i in 0 .. window.Length - 1 do
                inputHandles[i] <- GCHandle.Alloc(window[i].Bytes, GCHandleType.Pinned)
                retainedInputHandles <- retainedInputHandles + 1
                inputPointers[i] <- inputHandles[i].AddrOfPinnedObject()

            let outputPointers = Array.zeroCreate<nativeint> outputs.Length
            for i in 0 .. outputs.Length - 1 do
                outputHandles[i] <- GCHandle.Alloc(outputs[i].Bytes, GCHandleType.Pinned)
                retainedOutputHandles <- retainedOutputHandles + 1
                outputPointers[i] <- outputHandles[i].AddrOfPinnedObject()

            inputPointerHandle <- GCHandle.Alloc(inputPointers, GCHandleType.Pinned)
            inputPointersPinned <- true
            outputPointerHandle <- GCHandle.Alloc(outputPointers, GCHandleType.Pinned)
            outputPointersPinned <- true
            kernelHandle <- GCHandle.Alloc(nativeKernel, GCHandleType.Pinned)
            kernelPinned <- true

            ChunkKernel.LowLevelNative.convolveFloat32Slices(
                inputPointerHandle.AddrOfPinnedObject(),
                outputPointerHandle.AddrOfPinnedObject(),
                kernelHandle.AddrOfPinnedObject(),
                width,
                height,
                window.Length,
                plan.Width,
                plan.Height,
                plan.Depth,
                outputStart,
                outputCount)

            outputs |> Array.toList
        with
        | _ ->
            outputs |> Array.iter Chunk.decRef
            reraise()
    finally
        if kernelPinned then
            kernelHandle.Free()
        if outputPointersPinned then
            outputPointerHandle.Free()
        if inputPointersPinned then
            inputPointerHandle.Free()
        for i in 0 .. retainedOutputHandles - 1 do
            outputHandles[i].Free()
        for i in 0 .. retainedInputHandles - 1 do
            inputHandles[i].Free()

let private convolveNativeUInt8Slices width height (plan: KernelPlan) (nativeKernel: float32[]) outputStart outputCount (window: Chunk<uint8>[]) =
    ChunkKernel.LowLevelNative.ensureAvailable ()

    let outputs =
        Array.init outputCount (fun _ -> Chunk.create<uint8> (uint64 width, uint64 height, 1UL))

    let inputHandles = Array.zeroCreate<GCHandle> window.Length
    let outputHandles = Array.zeroCreate<GCHandle> outputs.Length
    let mutable retainedInputHandles = 0
    let mutable retainedOutputHandles = 0
    let mutable inputPointerHandle = Unchecked.defaultof<GCHandle>
    let mutable inputPointersPinned = false
    let mutable outputPointerHandle = Unchecked.defaultof<GCHandle>
    let mutable outputPointersPinned = false
    let mutable kernelHandle = Unchecked.defaultof<GCHandle>
    let mutable kernelPinned = false

    try
        try
            let inputPointers = Array.zeroCreate<nativeint> window.Length
            for i in 0 .. window.Length - 1 do
                inputHandles[i] <- GCHandle.Alloc(window[i].Bytes, GCHandleType.Pinned)
                retainedInputHandles <- retainedInputHandles + 1
                inputPointers[i] <- inputHandles[i].AddrOfPinnedObject()

            let outputPointers = Array.zeroCreate<nativeint> outputs.Length
            for i in 0 .. outputs.Length - 1 do
                outputHandles[i] <- GCHandle.Alloc(outputs[i].Bytes, GCHandleType.Pinned)
                retainedOutputHandles <- retainedOutputHandles + 1
                outputPointers[i] <- outputHandles[i].AddrOfPinnedObject()

            inputPointerHandle <- GCHandle.Alloc(inputPointers, GCHandleType.Pinned)
            inputPointersPinned <- true
            outputPointerHandle <- GCHandle.Alloc(outputPointers, GCHandleType.Pinned)
            outputPointersPinned <- true
            kernelHandle <- GCHandle.Alloc(nativeKernel, GCHandleType.Pinned)
            kernelPinned <- true

            ChunkKernel.LowLevelNative.convolveUInt8Slices(
                inputPointerHandle.AddrOfPinnedObject(),
                outputPointerHandle.AddrOfPinnedObject(),
                kernelHandle.AddrOfPinnedObject(),
                width,
                height,
                window.Length,
                plan.Width,
                plan.Height,
                plan.Depth,
                outputStart,
                outputCount)

            outputs |> Array.toList
        with
        | _ ->
            outputs |> Array.iter Chunk.decRef
            reraise()
    finally
        if kernelPinned then
            kernelHandle.Free()
        if outputPointersPinned then
            outputPointerHandle.Free()
        if inputPointersPinned then
            inputPointerHandle.Free()
        for i in 0 .. retainedOutputHandles - 1 do
            outputHandles[i].Free()
        for i in 0 .. retainedInputHandles - 1 do
            inputHandles[i].Free()

let private invokeNativeFixedKernelSlices<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    slices
    outputs
    kernel
    width
    height
    windowLength
    kernelWidth
    kernelHeight
    kernelDepth
    outputStart
    outputCount
    =
    let t = typeof<'T>
    if t = typeof<uint8> then
        ChunkKernel.LowLevelNative.convolveUInt8Slices(slices, outputs, kernel, width, height, windowLength, kernelWidth, kernelHeight, kernelDepth, outputStart, outputCount)
    elif t = typeof<int8> then
        ChunkKernel.LowLevelNative.convolveInt8Slices(slices, outputs, kernel, width, height, windowLength, kernelWidth, kernelHeight, kernelDepth, outputStart, outputCount)
    elif t = typeof<uint16> then
        ChunkKernel.LowLevelNative.convolveUInt16Slices(slices, outputs, kernel, width, height, windowLength, kernelWidth, kernelHeight, kernelDepth, outputStart, outputCount)
    elif t = typeof<int16> then
        ChunkKernel.LowLevelNative.convolveInt16Slices(slices, outputs, kernel, width, height, windowLength, kernelWidth, kernelHeight, kernelDepth, outputStart, outputCount)
    elif t = typeof<int32> then
        ChunkKernel.LowLevelNative.convolveInt32Slices(slices, outputs, kernel, width, height, windowLength, kernelWidth, kernelHeight, kernelDepth, outputStart, outputCount)
    elif t = typeof<float32> then
        ChunkKernel.LowLevelNative.convolveFloat32Slices(slices, outputs, kernel, width, height, windowLength, kernelWidth, kernelHeight, kernelDepth, outputStart, outputCount)
    else
        invalidArg "T" $"Native fixed-kernel chunk convolution supports UInt8, Int8, UInt16, Int16, Int32, and Float32 chunks, got {t.Name}."

let private convolveNativeFixedKernelSlices<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    width
    height
    (plan: KernelPlan)
    (nativeKernel: float32[])
    outputStart
    outputCount
    (window: Chunk<'T>[])
    =
    ChunkKernel.LowLevelNative.ensureAvailable ()

    let outputs =
        Array.init outputCount (fun _ -> Chunk.create<'T> (uint64 width, uint64 height, 1UL))

    let inputHandles = Array.zeroCreate<GCHandle> window.Length
    let outputHandles = Array.zeroCreate<GCHandle> outputs.Length
    let mutable retainedInputHandles = 0
    let mutable retainedOutputHandles = 0
    let mutable inputPointerHandle = Unchecked.defaultof<GCHandle>
    let mutable inputPointersPinned = false
    let mutable outputPointerHandle = Unchecked.defaultof<GCHandle>
    let mutable outputPointersPinned = false
    let mutable kernelHandle = Unchecked.defaultof<GCHandle>
    let mutable kernelPinned = false

    try
        try
            let inputPointers = Array.zeroCreate<nativeint> window.Length
            for i in 0 .. window.Length - 1 do
                inputHandles[i] <- GCHandle.Alloc(window[i].Bytes, GCHandleType.Pinned)
                retainedInputHandles <- retainedInputHandles + 1
                inputPointers[i] <- inputHandles[i].AddrOfPinnedObject()

            let outputPointers = Array.zeroCreate<nativeint> outputs.Length
            for i in 0 .. outputs.Length - 1 do
                outputHandles[i] <- GCHandle.Alloc(outputs[i].Bytes, GCHandleType.Pinned)
                retainedOutputHandles <- retainedOutputHandles + 1
                outputPointers[i] <- outputHandles[i].AddrOfPinnedObject()

            inputPointerHandle <- GCHandle.Alloc(inputPointers, GCHandleType.Pinned)
            inputPointersPinned <- true
            outputPointerHandle <- GCHandle.Alloc(outputPointers, GCHandleType.Pinned)
            outputPointersPinned <- true
            kernelHandle <- GCHandle.Alloc(nativeKernel, GCHandleType.Pinned)
            kernelPinned <- true

            invokeNativeFixedKernelSlices<'T>
                (inputPointerHandle.AddrOfPinnedObject())
                (outputPointerHandle.AddrOfPinnedObject())
                (kernelHandle.AddrOfPinnedObject())
                width
                height
                window.Length
                plan.Width
                plan.Height
                plan.Depth
                outputStart
                outputCount

            outputs |> Array.toList
        with
        | _ ->
            outputs |> Array.iter Chunk.decRef
            reraise()
    finally
        if kernelPinned then
            kernelHandle.Free()
        if outputPointersPinned then
            outputPointerHandle.Free()
        if inputPointersPinned then
            inputPointerHandle.Free()
        for i in 0 .. retainedOutputHandles - 1 do
            outputHandles[i].Free()
        for i in 0 .. retainedInputHandles - 1 do
            inputHandles[i].Free()

// The Rust UInt16 kernel fuses each multiply-add. The C++ compiler may not:
// 7 * float32(1/7) - 0.5 rounds to 1 when fused, otherwise to 0.
let private verifiedAxisTarget =
    OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture = Architecture.Arm64

let private hasReferenceLibrary = lazy (
    let mutable handle = 0n
    let found = NativeLibrary.TryLoad(ChunkKernel.LowLevelNative.LibraryPath, typeof<Chunk<uint16>>.Assembly,
                                      Nullable DllImportSearchPath.AssemblyDirectory, &handle)
    if found then NativeLibrary.Free handle
    found)

let private checkContraction () =
    let taps = [|-0.5f; 1.f/7.f; 0.f|]
    let plan = createKernelPlan (Array3D.init 3 1 1 (fun x _ _ -> taps[x]))
    let planes = Array.init 3 (fun _ -> Chunk.create<uint16> (3UL,3UL,1UL))
    let check (c:Chunk<uint16>) =
        try (Chunk.span c)[4] = 1us
        finally Chunk.decRef c
    try
        (Chunk.span planes[0]).Fill 1us
        (Chunk.span planes[1]).Fill 10us
        (Chunk.span planes[2]).Fill 10us
        (Chunk.span planes[1])[1] <- 1us
        (Chunk.span planes[1])[3] <- 1us
        (Chunk.span planes[1])[4] <- 7us
        let fixedOutput = convolveNativeFixedKernelSlices 3 3 plan taps 0 1 [|planes[1]|]
        check fixedOutput.Head &&
        check (ChunkKernel.convolveNativeX taps planes[1]) &&
        check (ChunkKernel.convolveNativeY taps planes[1]) &&
        check (ChunkKernel.convolveNativeZ taps planes)
    finally
        Array.iter Chunk.decRef planes

// Without lowlevel, use only a previously verified target profile.
let private uint16Contraction = lazy (
    if hasReferenceLibrary.Value then checkContraction () else verifiedAxisTarget)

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

let private chunkConvolveFixedKernelNativeStage<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (kernel: float32[,,])
    batchSize
    =
    if batchSize < 1 then
        invalidArg "batchSize" $"Native chunk convolution expects a positive batch size, got {batchSize}."

    let plan = createKernelPlan kernel
    let nativeKernel = flattenKernelForNative kernel
    let operation = $"convolve {typeof<'T>.Name} {plan.Width}x{plan.Height}x{plan.Depth}"
    let run =
        if typeof<'T> = typeof<float32> || typeof<'T> = typeof<uint16> then
            if KernelBackend.selectConvolution<'T> operation
                    (plan.Depth <= 11 && Array.forall Single.IsFinite nativeKernel) uint16Contraction then
                Some (KernelBackend.convolve plan.Width plan.Height plan.Depth nativeKernel)
            else None
        elif KernelBackend.select operation (plan.Depth = 1 && KernelBackend.exactIntegerXY<'T> nativeKernel) then
            Some (fun (items:Chunk<'T>[]) -> KernelBackend.correlateXY plan.Width plan.Height nativeKernel items[0])
        else None
    let outputBatchSize = batchSize
    let windowLength = plan.Depth
    let elementSize = uint64 (Marshal.SizeOf<'T>())
    let memoryNeed nPixels =
        uint64 (plan.Depth + outputBatchSize - 1 + outputBatchSize) * nPixels * elementSize
    let suffix = if batchSize = 1 then "" else $".parallel{batchSize}"
    let stageName = $"chunkConvolveFixedKernelNative{suffix}.{typeof<'T>.Name}.{plan.Width}x{plan.Height}x{plan.Depth}"

    let zeroMaker _index (source: Chunk<'T>) =
        let width, height, depth = source.Size
        if depth <> 1UL then
            invalidArg "source" $"Native chunk convolution expects 2D slice chunks with depth 1, got {source.Size}."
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
        let emitStart, emitCount = retained.EmitRange
        if emitCount = 0u then
            []
        else
            let chunks = retained.Items |> List.toArray
            if chunks.Length < int emitStart + int emitCount then
                invalidArg "window" $"Native chunk convolution expected enough slices for emit range {retained.EmitRange}, got {chunks.Length}."

            let first = chunks[0]
            let chunkWidth, chunkHeight, chunkDepth = first.Size
            if chunkDepth <> 1UL then
                invalidArg "window" $"Native chunk convolution expects 2D slice chunks with depth 1, got {first.Size}."

            let width = int chunkWidth
            let height = int chunkHeight
            if width <= 0 || height <= 0 then
                invalidArg "window" $"Native chunk convolution expects positive slice dimensions, got {first.Size}."

            for chunk in chunks do
                validateTypedSliceChunk "native convolution" width height chunk

            match run with
            | Some compute ->
                if emitStart <> uint plan.PadZ || emitCount <> 1u || chunks.Length <> plan.Depth then
                    invalidOp "Expected one centered output from a full convolution window."
                [ compute chunks ]
            | None ->
                convolveNativeFixedKernelSlices<'T> width height plan nativeKernel (int emitStart) (int emitCount) chunks

    let convolveAndRelease _debug (window: Window<Chunk<'T>>) =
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

type ConvolveAxis =
    | X
    | Y
    | Z

let gaussianKernel sigma radius =
    if sigma <= 0.0 then
        invalidArg "sigma" $"Chunk Gaussian filter expects positive sigma, got {sigma}."
    if radius < 0 then
        invalidArg "radius" $"Chunk Gaussian filter expects a non-negative radius, got {radius}."
    let kernel =
        Array.init (2 * radius + 1) (fun i ->
            let x = float (i - radius)
            float32 (Math.Exp(-(x * x) / (2.0 * sigma * sigma))))
    let sum = kernel |> Array.sum
    kernel |> Array.map (fun value -> value / sum)

type private AxisRoute = Original | FixedPlane | Dedicated | IntegerXY

let private mixedAxisRounding = lazy (
    let taps = gaussianKernel 1. 3
    let check w h values expected run =
        let src = Chunk.create<uint16> (w,h,1UL)
        try
            (Array.map uint16 values).AsSpan().CopyTo(Chunk.span src)
            let dst = run taps src
            try (Chunk.span dst)[3] = expected
            finally Chunk.decRef dst
        finally Chunk.decRef src
    verifiedAxisTarget && (not hasReferenceLibrary.Value ||
        (uint16Contraction.Value &&
         check 7UL 1UL [|12070;64950;5757;24685;29366;62365;49555|] 25500us ChunkKernel.convolveNativeX &&
         check 1UL 7UL [|41578;18487;40871;38259;12279;44097;27252|] 31817us ChunkKernel.convolveNativeY)))

let internal floatAxes name supported : ChunkKernel.FloatAxes =
    if KernelBackend.selectAxis<float32> name supported mixedAxisRounding then
        let single axis taps src =
            KernelBackend.axisPass axis taps [|src|] |> Chunk.withSameIndex src
        { X = single KernelBackend.AlongX
          Y = single KernelBackend.AlongY
          Z = fun taps items ->
              KernelBackend.axisPass KernelBackend.AlongZ taps items
              |> Chunk.withSameIndex items[items.Length/2] }
    else ChunkKernel.nativeAxes

let private validateAxisKernel (kernel: float32[]) =
    if isNull kernel then
        nullArg "kernel"
    if kernel.Length = 0 || kernel.Length % 2 = 0 then
        invalidArg "kernel" $"Chunk axis convolution expects a non-empty odd-length kernel, got {kernel.Length}."
    kernel.Length / 2

let private convolveNativeAxisChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    axis
    kernel
    (items: Chunk<'T>[])
    =
    match axis with
    | X ->
        if items.Length <> 1 then
            invalidArg "items" $"Chunk native convolveX expects one slice, got {items.Length}."
        ChunkKernel.convolveNativeX<'T> kernel items[0]
    | Y ->
        if items.Length <> 1 then
            invalidArg "items" $"Chunk native convolveY expects one slice, got {items.Length}."
        ChunkKernel.convolveNativeY<'T> kernel items[0]
    | Z ->
        if items.Length <> kernel.Length then
            invalidArg "items" $"Chunk native convolveZ expects {kernel.Length} slices, got {items.Length}."
        ChunkKernel.convolveNativeZ<'T> kernel items

let private convolveAxisStage<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    route
    axis
    (kernel: float32[])
    workers
    : Stage<Chunk<'T>, Chunk<'T>> =
    let radius = validateAxisKernel kernel
    if workers < 1 then
        invalidArg "workers" $"Chunk native axis convolution expects at least one worker, got {workers}."

    let windowLength, padding =
        match axis with
        | X
        | Y -> 1, 0
        | Z -> kernel.Length, radius

    let axisName =
        match axis with
        | X -> "X"
        | Y -> "Y"
        | Z -> "Z"

    let memoryNeed nPixels =
        uint64 (windowLength + workers) * nPixels * uint64 (Marshal.SizeOf<'T>())

    let zeroMaker _index (source: Chunk<'T>) =
        let width, height, depth = source.Size
        if depth <> 1UL then
            invalidArg "source" $"Chunk native convolve{axisName} expects 2D slice chunks with depth 1, got {source.Size}."
        zeroChunkTyped<'T> (int width) (int height)

    let releaseConsumed (window: Window<Chunk<'T>>) =
        let _emitStart, emitCount = window.EmitRange
        if emitCount = 0u then
            window.Items |> List.iter Chunk.decRef
        else
            window.Items
            |> List.truncate (int window.ReleaseCount)
            |> List.iter Chunk.decRef

    let compute =
        if route <> Original then
            let run =
                match axis with
                | _ when route = IntegerXY ->
                    let kx,ky = if axis = Y then 1,kernel.Length else kernel.Length,1
                    fun (items:Chunk<'T>[]) -> KernelBackend.correlateXY kx ky kernel items[0]
                | X when route = FixedPlane -> KernelBackend.convolve kernel.Length 1 1 kernel
                | Y when route = FixedPlane -> KernelBackend.convolve 1 kernel.Length 1 kernel
                | Z when route = FixedPlane -> KernelBackend.convolve 1 1 kernel.Length kernel
                | X -> KernelBackend.axisPass KernelBackend.AlongX kernel
                | Y -> KernelBackend.axisPass KernelBackend.AlongY kernel
                | Z -> KernelBackend.axisPass KernelBackend.AlongZ kernel
            fun (items: Chunk<'T>[]) ->
                let width,height,_ = items[0].Size
                for item in items do
                    validateTypedSliceChunk "axis convolution" (int width) (int height) item
                run items |> Chunk.withSameIndex items[padding]
        else
            convolveNativeAxisChunk<'T> axis kernel

    let singletonMapper _debug (window: Window<Chunk<'T>>) =
        let items = window.Items |> List.toArray
        try
            [ compute items ]
        finally
            items |> Array.iter Chunk.decRef

    let overlappingMapper _debug (window: Window<Chunk<'T>>) =
        let _emitStart, emitCount = window.EmitRange
        let items = window.Items |> List.toArray
        try
            if emitCount = 0u then
                []
            else
                if items.Length <> windowLength then
                    invalidArg "window" $"Chunk native convolve{axisName} expected {windowLength} slices for emitting window {window.EmitRange}, got {items.Length}."
                [ compute items ]
        finally
            releaseConsumed window

    match axis with
    | X
    | Y ->
        parallelCollectWithResourceWindow
            $"chunkConvolveNative{axisName}.parallelCollect.{typeof<'T>.Name}.k{kernel.Length}.workers{workers}"
            windowLength
            workers
            1
            padding
            zeroMaker
            singletonMapper
            memoryNeed
            id
    | Z ->
        parallelCollectWithResourceWindow
            $"chunkConvolveNativeZ.parallelCollect.{typeof<'T>.Name}.k{kernel.Length}.workers{workers}"
            windowLength
            workers
            1
            padding
            zeroMaker
            overlappingMapper
            memoryNeed
            id

let convolveNativeAxisParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> axis kernel workers =
    validateAxisKernel kernel |> ignore
    let name = $"convolve{axis} {typeof<'T>.Name}"
    if typeof<'T> = typeof<byte> || typeof<'T> = typeof<sbyte> then
        let taps = Array.copy kernel
        let supported = (axis <> Z || taps.Length = 1) && KernelBackend.exactIntegerXY<'T> taps
        if KernelBackend.select name supported then convolveAxisStage<'T> IntegerXY axis taps workers
        else convolveAxisStage<'T> Original axis kernel workers
    else
        let eligible = kernel.Length <= 63 && Array.forall Single.IsFinite kernel
        let route = if KernelBackend.selectAxis<'T> name eligible mixedAxisRounding then Dedicated else Original
        convolveAxisStage<'T> route axis kernel workers

let convolveNativeXParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> kernel workers =
    convolveNativeAxisParallelCollect<'T> X kernel workers

let convolveNativeYParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> kernel workers =
    convolveNativeAxisParallelCollect<'T> Y kernel workers

let convolveNativeZParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> kernel workers =
    convolveNativeAxisParallelCollect<'T> Z kernel workers

let finiteDiffKernel1D order =
    ChunkKernel.finiteDiffKernel1D order

let finiteDiffNativeXParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> order workers =
    convolveNativeXParallelCollect<'T> (finiteDiffKernel1D order) workers

let finiteDiffNativeYParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> order workers =
    convolveNativeYParallelCollect<'T> (finiteDiffKernel1D order) workers

let finiteDiffNativeZParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> order workers =
    convolveNativeZParallelCollect<'T> (finiteDiffKernel1D order) workers

let separableConvolveNativeParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    xKernel
    yKernel
    zKernel
    workers
    : Stage<Chunk<'T>, Chunk<'T>> =
    convolveNativeXParallelCollect<'T> xKernel workers
    |> fun stage -> Stage.compose stage (convolveNativeYParallelCollect<'T> yKernel workers)
    |> fun stage -> Stage.compose stage (convolveNativeZParallelCollect<'T> zKernel workers)

let boxKernel radius =
    if radius < 0 then
        invalidArg "radius" $"Chunk box filter expects a non-negative radius, got {radius}."
    let length = 2 * radius + 1
    let weight = 1.0f / float32 length
    Array.create length weight

let defaultGaussianRadius sigma =
    if sigma <= 0.0 then
        invalidArg "sigma" $"Chunk Gaussian filter expects positive sigma, got {sigma}."
    max 1 (int (Math.Ceiling(3.0 * sigma)))

let boxFilterNativeParallelCollectXYZ<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    radiusX
    radiusY
    radiusZ
    workers
    : Stage<Chunk<'T>, Chunk<'T>> =
    let xKernel = boxKernel radiusX
    let yKernel = boxKernel radiusY
    let zKernel = boxKernel radiusZ
    separableConvolveNativeParallelCollect<'T> xKernel yKernel zKernel workers

let boxFilterNativeParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    radius
    workers
    : Stage<Chunk<'T>, Chunk<'T>> =
    boxFilterNativeParallelCollectXYZ<'T> radius radius radius workers

let internal gaussianWidth radius =
    if radius < 0 || radius > Int32.MaxValue / 2 then
        invalidArg "radius" "Gaussian radius must describe a positive Int32 width."
    Some (uint (2 * radius + 1))

// Only the original backend needs to resolve defaults locally.
let private originalGaussianAxis sigma width =
    if not (Double.IsFinite sigma) || sigma < 0. then
        invalidArg "sigma" "Expected a finite non-negative Gaussian sigma."
    let length =
        match width with
        | Some n -> n
        | None ->
            let n = Math.Ceiling(2. * sigma + 1.)
            if n > float Int32.MaxValue then invalidArg "sigma" "Gaussian width is too large."
            uint n ||| 1u
    if length > uint Int32.MaxValue || length % 2u = 0u then
        invalidArg "windowSize" "Expected a positive odd Gaussian width within Int32."
    if sigma = 0. then None else Some (gaussianKernel sigma (int length / 2))

let internal gaussianPlanner () =
    if KernelBackend.select "Gaussian planning" true then KernelBackend.planGaussianAxis
    else originalGaussianAxis

let gaussianFilterWindowedXYZ<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    sigmaX widthX sigmaY widthY sigmaZ widthZ workers : Stage<Chunk<'T>, Chunk<'T>> =
    let plan = gaussianPlanner ()
    let passes =
        [ X, plan sigmaX widthX; Y, plan sigmaY widthY; Z, plan sigmaZ widthZ ]
        |> List.choose (fun (axis,taps) -> taps |> Option.map (fun k -> axis,k))
    match passes with
    | [] -> identityStage "chunkGaussian.identity"
    | _ ->
        let name = $"Gaussian {typeof<'T>.Name}"
        let finite = passes |> List.forall (snd >> Array.forall Single.IsFinite)
        let route =
            if typeof<'T> = typeof<float32> && passes |> List.forall (fun (a,k) -> a <> Z || k.Length <= 11) then
                if KernelBackend.select name finite then FixedPlane else Original
            elif KernelBackend.selectAxis<'T> name
                    (finite && passes |> List.forall (fun (_,k) -> k.Length <= 63)) mixedAxisRounding then Dedicated
            else Original
        passes
        |> List.map (fun (axis,k) -> convolveAxisStage<'T> route axis k workers)
        |> List.reduce Stage.compose

let gaussianFilterNativeParallelCollectXYZ<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    sigmaX radiusX sigmaY radiusY sigmaZ radiusZ workers =
    gaussianFilterWindowedXYZ<'T> sigmaX (gaussianWidth radiusX) sigmaY (gaussianWidth radiusY) sigmaZ (gaussianWidth radiusZ) workers

let gaussianFilterNativeParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    sigma
    radius
    workers
    : Stage<Chunk<'T>, Chunk<'T>> =
    gaussianFilterNativeParallelCollectXYZ<'T> sigma radius sigma radius sigma radius workers

let sobelXNativeParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    workers
    : Stage<Chunk<'T>, Chunk<'T>> =
    let derivative = [| -1.0f; 0.0f; 1.0f |]
    let smooth = [| 0.25f; 0.5f; 0.25f |]
    separableConvolveNativeParallelCollect<'T> derivative smooth smooth workers

let sobelYNativeParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    workers
    : Stage<Chunk<'T>, Chunk<'T>> =
    let derivative = [| -1.0f; 0.0f; 1.0f |]
    let smooth = [| 0.25f; 0.5f; 0.25f |]
    separableConvolveNativeParallelCollect<'T> smooth derivative smooth workers

let sobelZNativeParallelCollect<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    workers
    : Stage<Chunk<'T>, Chunk<'T>> =
    let derivative = [| -1.0f; 0.0f; 1.0f |]
    let smooth = [| 0.25f; 0.5f; 0.25f |]
    separableConvolveNativeParallelCollect<'T> smooth smooth derivative workers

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

let convolveFixedKernelNativeFloat32
    kernel
    : Stage<Chunk<float32>, Chunk<float32>> =
    chunkConvolveFixedKernelNativeStage<float32> kernel 1

let convolveFixedKernelNativeFloat32Parallel
    kernel
    windowSize
    : Stage<Chunk<float32>, Chunk<float32>> =
    if windowSize <= 1 then
        convolveFixedKernelNativeFloat32 kernel
    else
        chunkConvolveFixedKernelNativeStage<float32> kernel windowSize

let convolveFixedKernelNativeUInt8
    kernel
    : Stage<Chunk<uint8>, Chunk<uint8>> =
    chunkConvolveFixedKernelNativeStage<uint8> kernel 1

let convolveFixedKernelNativeUInt8Parallel
    kernel
    windowSize
    : Stage<Chunk<uint8>, Chunk<uint8>> =
    if windowSize <= 1 then
        convolveFixedKernelNativeUInt8 kernel
    else
        chunkConvolveFixedKernelNativeStage<uint8> kernel windowSize

let convolveFixedKernelNative<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    kernel
    : Stage<Chunk<'T>, Chunk<'T>> =
    chunkConvolveFixedKernelNativeStage<'T> kernel 1

let convolveFixedKernelNativeParallel<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    kernel
    windowSize
    : Stage<Chunk<'T>, Chunk<'T>> =
    if windowSize <= 1 then
        convolveFixedKernelNative<'T> kernel
    else
        chunkConvolveFixedKernelNativeStage<'T> kernel windowSize
