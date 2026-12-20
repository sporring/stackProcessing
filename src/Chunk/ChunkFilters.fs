// SPDX-License-Identifier: MPL-2.0
namespace ChunkCore

open System
open Chunk

module internal ChunkFilters =

    let private validateOddKernel name (kernel: float32[]) =
        if isNull kernel then
            nullArg name
        if kernel.Length = 0 || kernel.Length % 2 = 0 then
            invalidArg name $"Chunk convolution expects a non-empty odd-length kernel, got {kernel.Length}."
        kernel.Length / 2

    let private flattenKernel (kernel: float32[,,]) =
        let width = kernel.GetLength(0)
        let height = kernel.GetLength(1)
        let depth = kernel.GetLength(2)
        if width < 1 || height < 1 || depth < 1 then
            invalidArg "kernel" $"Chunk convolution expects a non-empty kernel, got {width}x{height}x{depth}."
        let values = Array.zeroCreate<float32> (width * height * depth)
        let mutable i = 0
        for z in 0 .. depth - 1 do
            for y in 0 .. height - 1 do
                for x in 0 .. width - 1 do
                    values[i] <- kernel[x, y, z]
                    i <- i + 1
        width, height, depth, values

    let private convolveNativeUInt8Kernel (kernel: float32[,,]) outputStart outputCount (window: Chunk<uint8>[]) =
        if outputStart < 0 then
            invalidArg "outputStart" $"Chunk native convolution expects non-negative outputStart, got {outputStart}."
        if outputCount < 1 then
            invalidArg "outputCount" $"Chunk native convolution expects positive outputCount, got {outputCount}."

        if isNull window || outputStart > window.Length - outputCount then
            invalidArg "window" "The convolution output range must lie inside the supplied window."
        let kx,ky,kz,taps = flattenKernel kernel
        if kx%2=0 || ky%2=0 || kz%2=0 then invalidArg "kernel" "Expected odd kernel extents."
        let outputs = ResizeArray<Chunk<byte>>(outputCount)
        try
            for z = outputStart to outputStart+outputCount-1 do
                let first = max 0 (z-kz/2)
                let last = min (window.Length-1) (z+kz/2)
                let region : NativeKernels.PlaneRegion = {Depth=uint64 window.Length; Z=uint64 z; First=uint64 first}
                let items = if last-first+1=window.Length then window else window[first..last]
                outputs.Add(NativeKernels.convolve kx ky kz taps region items)
            List.ofSeq outputs
        with _ ->
            Seq.iter decRef outputs
            reraise()

    let private kernelX (kernel: float32[]) =
        let values = Array3D.zeroCreate<float32> kernel.Length 1 1
        for i in 0 .. kernel.Length - 1 do
            values[i, 0, 0] <- kernel.[i]
        values

    let private kernelY (kernel: float32[]) =
        let values = Array3D.zeroCreate<float32> 1 kernel.Length 1
        for i in 0 .. kernel.Length - 1 do
            values[0, i, 0] <- kernel.[i]
        values

    let private kernelZ (kernel: float32[]) =
        let values = Array3D.zeroCreate<float32> 1 1 kernel.Length
        for i in 0 .. kernel.Length - 1 do
            values[0, 0, i] <- kernel.[i]
        values

    let convolveNativeXUInt8 (kernel: float32[]) (chunk: Chunk<uint8>) =
        validateOddKernel "kernel" kernel |> ignore
        match convolveNativeUInt8Kernel (kernelX kernel) 0 1 [| chunk |] with
        | [ output ] -> output
        | outputs ->
            outputs |> List.iter decRef
            invalidOp $"Native X convolution unexpectedly returned {outputs.Length} outputs."

    let convolveNativeYUInt8 (kernel: float32[]) (chunk: Chunk<uint8>) =
        validateOddKernel "kernel" kernel |> ignore
        match convolveNativeUInt8Kernel (kernelY kernel) 0 1 [| chunk |] with
        | [ output ] -> output
        | outputs ->
            outputs |> List.iter decRef
            invalidOp $"Native Y convolution unexpectedly returned {outputs.Length} outputs."

    let convolveNativeZUInt8 (kernel: float32[]) (window: Chunk<uint8>[]) =
        let radius = validateOddKernel "kernel" kernel
        if window.Length <> kernel.Length then
            invalidArg "window" $"Native Z convolution expects one window slice per kernel tap, got {window.Length} slices and {kernel.Length} taps."
        match convolveNativeUInt8Kernel (kernelZ kernel) radius 1 window with
        | [ output ] -> output
        | outputs ->
            outputs |> List.iter decRef
            invalidOp $"Native Z convolution unexpectedly returned {outputs.Length} outputs."

    let private singlePlane : NativeKernels.PlaneRegion = {Depth=1UL; Z=0UL; First=0UL}

    let convolveNativeX<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (kernel: float32[]) (chunk: Chunk<'T>) =
        validateOddKernel "kernel" kernel |> ignore
        NativeKernels.axisPass NativeKernels.AlongX kernel singlePlane [|chunk|]

    let convolveNativeY<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (kernel: float32[]) (chunk: Chunk<'T>) =
        validateOddKernel "kernel" kernel |> ignore
        NativeKernels.axisPass NativeKernels.AlongY kernel singlePlane [|chunk|]

    let convolveNativeZ<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (kernel: float32[]) (window: Chunk<'T>[]) =
        let radius = validateOddKernel "kernel" kernel
        if window.Length <> kernel.Length then
            invalidArg "window" $"Native specialized Z convolution expects one window slice per kernel tap, got {window.Length} slices and {kernel.Length} taps."
        let region = {singlePlane with Depth=uint64 window.Length; Z=uint64 radius}
        NativeKernels.axisPass NativeKernels.AlongZ kernel region window

    let convolveNativeXUInt8Specialized (kernel: float32[]) (chunk: Chunk<uint8>) =
        convolveNativeX<uint8> kernel chunk

    let convolveNativeYUInt8Specialized (kernel: float32[]) (chunk: Chunk<uint8>) =
        convolveNativeY<uint8> kernel chunk

    let convolveNativeZUInt8Specialized (kernel: float32[]) (window: Chunk<uint8>[]) =
        convolveNativeZ<uint8> kernel window

    let private validateVectorSliceFloat32 name (vector: VectorChunk<float32>) =
        let components = vectorComponentCount vector
        if components = 0u then
            invalidArg name "Native vector-component convolution expects at least one vector component."
        if components > uint32 Int32.MaxValue then
            invalidArg name $"Native vector-component convolution component count must fit Int32, got {components}."
        let width, height, depth = vector.SpatialSize
        if depth <> 1UL then
            invalidArg name $"Native vector-component convolution expects 2D vector slices with depth 1, got {vector.SpatialSize}."
        if width > uint64 Int32.MaxValue || height > uint64 Int32.MaxValue then
            invalidArg name $"Native vector-component convolution dimensions must fit Int32, got {vector.SpatialSize}."
        vector.Components
        |> Array.iteri (fun i chunk ->
            if chunk.Size <> vector.SpatialSize then
                invalidArg name $"Native vector-component convolution component {i} size {chunk.Size} does not match spatial size {vector.SpatialSize}.")
        int width, int height, int components

    let private validateVectorWindowFloat32 name (window: VectorChunk<float32>[]) =
        if isNull window then
            nullArg name
        if window.Length = 0 then
            invalidArg name "Native vector-component convolution expects at least one input slice."

        let width, height, components = validateVectorSliceFloat32 $"{name}[0]" window[0]
        let spatialSize = window[0].SpatialSize
        let componentCount = vectorComponentCount window[0]
        for i in 1 .. window.Length - 1 do
            let otherWidth, otherHeight, otherComponents = validateVectorSliceFloat32 $"{name}[{i}]" window[i]
            if otherWidth <> width || otherHeight <> height || otherComponents <> components ||
               window[i].SpatialSize <> spatialSize || vectorComponentCount window[i] <> componentCount then
                invalidArg name $"Native vector-component convolution expects matching vector slice sizes and component counts, got {window[i].SpatialSize} with {vectorComponentCount window[i]} components at index {i}."
        width, height, components

    type internal FloatAxes =
        { X: float32[] -> Chunk<float32> -> Chunk<float32>
          Y: float32[] -> Chunk<float32> -> Chunk<float32>
          Z: float32[] -> Chunk<float32>[] -> Chunk<float32> }

    let internal convolveVectorComponentsWith (axes: FloatAxes)
        axis
        (kernel: float32[])
        outputStart
        outputCount
        (window: VectorChunk<float32>[])
        =
        validateOddKernel "kernel" kernel |> ignore
        if outputStart < 0 then
            invalidArg "outputStart" $"Native vector-component convolution expects non-negative outputStart, got {outputStart}."
        if outputCount < 1 then
            invalidArg "outputCount" $"Native vector-component convolution expects positive outputCount, got {outputCount}."
        if axis < 0 || axis > 2 then
            invalidArg "axis" $"Native vector-component convolution axis must be 0, 1, or 2, got {axis}."

        let _width, _height, components = validateVectorWindowFloat32 "window" window
        let spatialSize = window[0].SpatialSize
        let componentOutputs =
            Array.init outputCount (fun _ -> Array.zeroCreate<Chunk<float32>> components)

        try
            match axis with
            | 0 ->
                if window.Length <> 1 || outputStart <> 0 || outputCount <> 1 then
                    invalidArg "window" "Vector component X convolution expects one input slice and one output slice."
                for c in 0 .. components - 1 do
                    componentOutputs[0][c] <- axes.X kernel window[0].Components[c]
            | 1 ->
                if window.Length <> 1 || outputStart <> 0 || outputCount <> 1 then
                    invalidArg "window" "Vector component Y convolution expects one input slice and one output slice."
                for c in 0 .. components - 1 do
                    componentOutputs[0][c] <- axes.Y kernel window[0].Components[c]
            | 2 ->
                for c in 0 .. components - 1 do
                    let componentWindow = Array.init window.Length (fun i -> window[i].Components[c])
                    if outputStart <> kernel.Length/2 || outputCount <> 1 then
                        invalidArg "outputStart" "Expected one centered vector slice."
                    let result = axes.Z kernel componentWindow
                    componentOutputs[0][c] <- { result with Index=None; SourceDepth=None }
            | _ ->
                invalidArg "axis" $"Native vector-component convolution axis must be 0, 1, or 2, got {axis}."

            componentOutputs
            |> Array.map (fun chunks ->
                { SpatialSize = spatialSize
                  Components = chunks })
            |> Array.toList
        with
        | _ ->
            componentOutputs
            |> Array.iter (fun chunks ->
                chunks
                |> Array.iter (fun chunk ->
                    if not (isNull (box chunk)) then
                        decRef chunk))
            reraise()

    let signedDistanceBandNativeUInt8 (bandRadius: uint) outputStart outputCount (window: Chunk<uint8>[]) =
        if bandRadius = 0u then
            invalidArg "bandRadius" "Chunk signed distance band requires a positive band radius."
        if isNull window || window.Length = 0 then
            invalidArg "window" "Chunk signed distance band requires a non-empty window."
        if outputStart < 0 || outputCount < 0 || outputStart > window.Length - outputCount then
            invalidArg "outputStart" $"Chunk signed distance band emit range ({outputStart}, {outputCount}) exceeds window length {window.Length}."

        if outputCount = 0 then []
        else NativeKernels.distanceSlab bandRadius outputStart outputCount window

    let private stencil run (window:Chunk<float32>[]) =
        if window.Length <> 3 then invalidArg "window" "Expected a three-slice derivative window."
        run {singlePlane with Depth=3UL; Z=1UL} window

    let gradientVectorFromSmoothedNative window =
        stencil (NativeKernels.vectorStencilAt NativeKernels.Gradient) window

    let hessianUpperFromSmoothedNative window =
        stencil (NativeKernels.vectorStencilAt NativeKernels.Hessian) window

    let laplacianFromSmoothedNative window =
        stencil (NativeKernels.scalarStencilAt NativeKernels.Laplacian) window

    let sobelMagnitudeFromNativeFloat32 window =
        stencil (NativeKernels.scalarStencilAt NativeKernels.SobelMagnitude) window
