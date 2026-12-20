// SPDX-License-Identifier: MPL-2.0
namespace ChunkCore

open System
open System.Buffers
open System.Collections.Generic
open System.Numerics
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
        // Coefficients mirror ImageFunctions.finiteDiffFilter*.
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

    let fftXYFloat32ToComplex64InterleavedChunk (input: Chunk<float32>) =
        let width64, height64, depth64 = input.Size
        if depth64 <> 1UL then
            invalidArg "input" $"Chunk FFT XY expects 2D slice chunks with depth 1, got {input.Size}."
        if width64 > uint64 Int32.MaxValue || height64 > uint64 Int32.MaxValue then
            invalidArg "input" $"Chunk FFT XY slice dimensions must fit Int32, got {input.Size}."

        let width = int width64
        let height = int height64
        let output = create<float32> (2UL * width64, height64, 1UL)

        try
            let inputSpan = span<float32> input
            let outputSpan = span<float32> output
            let mutable i = 0
            let mutable j = 0
            while i < inputSpan.Length do
                outputSpan[j] <- inputSpan[i]
                outputSpan[j + 1] <- 0.0f
                i <- i + 1
                j <- j + 2

            NativeSp.ensureAvailable ()
            let mutable outputHandle = Unchecked.defaultof<GCHandle>
            let mutable outputPinned = false
            try
                outputHandle <- GCHandle.Alloc(output.Bytes, GCHandleType.Pinned)
                outputPinned <- true
                NativeSp.fftwfComplexXYInplace(outputHandle.AddrOfPinnedObject(), width, height, 0)
                |> NativeSp.checkStatus "fftwf xy complex"
            finally
                if outputPinned then
                    outputHandle.Free()

            output
        with
        | _ ->
            decRef output
            reraise()

    let invFftXYComplex64InterleavedToFloat32Chunk (input: Chunk<float32>) =
        let width64, height64, depth64 = input.Size
        if depth64 <> 1UL then
            invalidArg "input" $"Chunk inverse FFT XY expects 2D complex64-interleaved chunks with depth 1, got {input.Size}."
        if width64 % 2UL <> 0UL then
            invalidArg "input" $"Chunk inverse FFT XY expects even interleaved width, got {input.Size}."
        if width64 > uint64 Int32.MaxValue || height64 > uint64 Int32.MaxValue then
            invalidArg "input" $"Chunk inverse FFT XY slice dimensions must fit Int32, got {input.Size}."

        let logicalWidth64 = width64 / 2UL
        let logicalWidth = int logicalWidth64
        let height = int height64
        let scratch = create<float32> input.Size
        let output = create<float32> (logicalWidth64, height64, 1UL)

        try
            try
                input.Bytes.AsSpan(0, input.ByteLength).CopyTo(scratch.Bytes.AsSpan(0, scratch.ByteLength))

                NativeSp.ensureAvailable ()
                let mutable scratchHandle = Unchecked.defaultof<GCHandle>
                let mutable scratchPinned = false
                try
                    scratchHandle <- GCHandle.Alloc(scratch.Bytes, GCHandleType.Pinned)
                    scratchPinned <- true
                    NativeSp.invFftwfComplexXYInplace(scratchHandle.AddrOfPinnedObject(), logicalWidth, height)
                    |> NativeSp.checkStatus "inverse fftwf xy complex"
                finally
                    if scratchPinned then
                        scratchHandle.Free()

                let scratchSpan = span<float32> scratch
                let outputSpan = span<float32> output
                let mutable j = 0
                for i in 0 .. outputSpan.Length - 1 do
                    outputSpan[i] <- scratchSpan[j]
                    j <- j + 2

                output
            with
            | _ ->
                decRef output
                reraise()
        finally
            decRef scratch

    let fftRealXYFloat32ToHermitianPackedComplex64InterleavedChunk (input: Chunk<float32>) =
        let width64, height64, depth64 = input.Size
        if depth64 <> 1UL then
            invalidArg "input" $"Chunk real FFT XY expects 2D slice chunks with depth 1, got {input.Size}."
        if width64 > uint64 Int32.MaxValue || height64 > uint64 Int32.MaxValue then
            invalidArg "input" $"Chunk real FFT XY slice dimensions must fit Int32, got {input.Size}."

        let width = int width64
        let height = int height64
        let packedComplexWidth64 = width64 / 2UL + 1UL
        let output = create<float32> (2UL * packedComplexWidth64, height64, 1UL)
        try
            NativeSp.ensureAvailable ()
            let mutable inputHandle = Unchecked.defaultof<GCHandle>
            let mutable outputHandle = Unchecked.defaultof<GCHandle>
            try
                inputHandle <- GCHandle.Alloc(input.Bytes, GCHandleType.Pinned)
                outputHandle <- GCHandle.Alloc(output.Bytes, GCHandleType.Pinned)
                NativeSp.fftwfRealXYToComplex(inputHandle.AddrOfPinnedObject(), outputHandle.AddrOfPinnedObject(), width, height)
                |> NativeSp.checkStatus "fftwf real xy to compact complex"
            finally
                if outputHandle.IsAllocated then
                    outputHandle.Free()
                if inputHandle.IsAllocated then
                    inputHandle.Free()

            { LogicalSize = (width64, height64, 1UL)
              Layout = HermitianPackedComplex64Interleaved(0, width64)
              Chunk = output }
        with
        | _ ->
            decRef output
            reraise()

    let invFftXYHermitianPackedComplex64InterleavedToFloat32Chunk (input: SpectralChunk) =
        let width64, height64, depth64 = input.LogicalSize
        if depth64 <> 1UL then
            invalidArg "input" $"Chunk inverse real FFT XY expects per-slice spectral chunks with logical depth 1, got {input.LogicalSize}."
        if width64 > uint64 Int32.MaxValue || height64 > uint64 Int32.MaxValue then
            invalidArg "input" $"Chunk inverse real FFT XY slice dimensions must fit Int32, got {input.LogicalSize}."
        match input.Layout with
        | HermitianPackedComplex64Interleaved(0, realSize) when realSize = width64 -> ()
        | layout -> invalidArg "input" $"Chunk inverse real FFT XY expects HermitianPackedComplex64Interleaved(0, {width64}), got {layout}."

        let width = int width64
        let height = int height64
        let packedComplexWidth64 = width64 / 2UL + 1UL
        let expectedPackedSize = (2UL * packedComplexWidth64, height64, 1UL)
        if input.Chunk.Size <> expectedPackedSize then
            invalidArg "input" $"Chunk inverse real FFT XY expects packed chunk size {expectedPackedSize}, got {input.Chunk.Size}."

        let output = create<float32> (width64, height64, 1UL)
        try
            NativeSp.ensureAvailable ()
            let mutable inputHandle = Unchecked.defaultof<GCHandle>
            let mutable outputHandle = Unchecked.defaultof<GCHandle>
            let mutable plan = nativeint 0
            try
                inputHandle <- GCHandle.Alloc(input.Chunk.Bytes, GCHandleType.Pinned)
                outputHandle <- GCHandle.Alloc(output.Bytes, GCHandleType.Pinned)
                plan <- NativeSp.fftwfComplexXYToRealPlanCreate(inputHandle.AddrOfPinnedObject(), outputHandle.AddrOfPinnedObject(), width, height)
                if plan = nativeint 0 then
                    invalidOp "fftwf compact complex xy to real plan creation failed in native helper."
                NativeSp.fftwfComplexXYToRealPlanExecute(plan, inputHandle.AddrOfPinnedObject(), outputHandle.AddrOfPinnedObject())
                |> NativeSp.checkStatus "inverse fftwf compact complex xy to real"
            finally
                if plan <> nativeint 0 then
                    NativeSp.fftwfComplexXYToRealPlanDestroy(plan)
                if outputHandle.IsAllocated then
                    outputHandle.Free()
                if inputHandle.IsAllocated then
                    inputHandle.Free()

            output
        with
        | _ ->
            decRef output
            reraise()

    type FftXYAndZPlanCache() =
        let mutable xyPlan = nativeint 0
        let mutable zPlan = nativeint 0
        let mutable width = 0
        let mutable height = 0
        let mutable depth = 0
        let mutable buffer: float32[] = Array.empty
        let mutable bufferLength = 0
        let mutable handle = Unchecked.defaultof<GCHandle>
        let mutable disposed = false

        let destroyPlans () =
            if zPlan <> nativeint 0 then
                NativeSp.fftwfComplexZPlanDestroy(zPlan)
                zPlan <- nativeint 0
            if xyPlan <> nativeint 0 then
                NativeSp.fftwfComplexXYPlanDestroy(xyPlan)
                xyPlan <- nativeint 0

        let releaseBuffer () =
            if handle.IsAllocated then
                handle.Free()
            if bufferLength > 0 then
                ArrayPool<float32>.Shared.Return(buffer)
            buffer <- Array.empty
            bufferLength <- 0

        let ensureNotDisposed () =
            if disposed then
                invalidOp "FFT XY+Z plan cache has been disposed."

        member private _.Ensure(logicalWidth: int, logicalHeight: int, logicalDepth: int) =
            ensureNotDisposed()
            if logicalWidth <= 0 || logicalHeight <= 0 || logicalDepth <= 0 then
                invalidArg "size" $"FFT XY+Z plan cache expects positive dimensions, got {logicalWidth}x{logicalHeight}x{logicalDepth}."

            let required = 2 * logicalWidth * logicalHeight * logicalDepth
            if logicalWidth <> width || logicalHeight <> height || logicalDepth <> depth || required > bufferLength then
                destroyPlans()
                releaseBuffer()

                buffer <- ArrayPool<float32>.Shared.Rent(required)
                bufferLength <- required
                handle <- GCHandle.Alloc(buffer, GCHandleType.Pinned)
                let basePointer = handle.AddrOfPinnedObject()

                NativeSp.ensureAvailable()
                xyPlan <- NativeSp.fftwfComplexXYPlanCreate(basePointer, logicalWidth, logicalHeight, 0)
                if xyPlan = nativeint 0 then
                    releaseBuffer()
                    invalidOp "fftwf xy complex plan creation failed in native helper."

                zPlan <- NativeSp.fftwfComplexZPlanCreate(basePointer, logicalWidth, logicalHeight, logicalDepth, 0)
                if zPlan = nativeint 0 then
                    destroyPlans()
                    releaseBuffer()
                    invalidOp "fftwf z complex plan creation failed in native helper."

                width <- logicalWidth
                height <- logicalHeight
                depth <- logicalDepth

        member this.ForwardFloat32SlicesToComplex64Interleaved(input: IReadOnlyList<Chunk<float32>>) =
            ensureNotDisposed()
            if isNull input then
                nullArg "input"
            if input.Count = 0 then
                [||]
            else
                let width64, height64, depth64 = input[0].Size
                if depth64 <> 1UL then
                    invalidArg "input" $"FFT XY+Z expects 2D slice chunks with depth 1, got {input[0].Size}."
                if width64 > uint64 Int32.MaxValue || height64 > uint64 Int32.MaxValue || input.Count > Int32.MaxValue then
                    invalidArg "input" $"FFT XY+Z dimensions must fit Int32, got {width64}x{height64}x{input.Count}."

                let logicalWidth = int width64
                let logicalHeight = int height64
                let logicalDepth = input.Count
                let planeValues = 2 * logicalWidth * logicalHeight
                let outputs = Array.zeroCreate<Chunk<float32>> logicalDepth

                try
                    for z in 0 .. logicalDepth - 1 do
                        let chunk = input[z]
                        if chunk.Size <> (width64, height64, 1UL) then
                            invalidArg "input" $"FFT XY+Z expects all slices to have size {(width64, height64, 1UL)}, got {chunk.Size} at z={z}."

                    this.Ensure(logicalWidth, logicalHeight, logicalDepth)

                    for z in 0 .. logicalDepth - 1 do
                        let inputPixels = span<float32> input[z]
                        let baseOffset = z * planeValues
                        let mutable src = 0
                        let mutable dst = baseOffset
                        while src < inputPixels.Length do
                            buffer[dst] <- inputPixels[src]
                            buffer[dst + 1] <- 0.0f
                            src <- src + 1
                            dst <- dst + 2

                    let basePointer = handle.AddrOfPinnedObject()
                    for z in 0 .. logicalDepth - 1 do
                        let planePointer = IntPtr.Add(basePointer, z * planeValues * sizeof<float32>)
                        NativeSp.fftwfComplexXYPlanExecute(xyPlan, planePointer)
                        |> NativeSp.checkStatus "fftwf xy complex planned"

                    NativeSp.fftwfComplexZPlanExecute(zPlan, basePointer)
                    |> NativeSp.checkStatus "fftwf z complex planned"

                    for z in 0 .. logicalDepth - 1 do
                        let output = create<float32> (2UL * width64, height64, 1UL)
                        outputs[z] <- output
                        buffer.AsSpan(z * planeValues, planeValues).CopyTo(span<float32> output)

                    outputs
                with
                | _ ->
                    for output in outputs do
                        if not (isNull (box output)) then
                            decRef output
                    reraise()

        interface IDisposable with
            member _.Dispose() =
                if not disposed then
                    disposed <- true
                    destroyPlans()
                    releaseBuffer()

    type FftRealXYAndZPlanCache() =
        let mutable realXYPlan = nativeint 0
        let mutable zPlan = nativeint 0
        let mutable width = 0
        let mutable height = 0
        let mutable depth = 0
        let mutable complexWidth = 0
        let mutable buffer: float32[] = Array.empty
        let mutable bufferLength = 0
        let mutable handle = Unchecked.defaultof<GCHandle>
        let mutable disposed = false

        let destroyPlans () =
            if zPlan <> nativeint 0 then
                NativeSp.fftwfComplexZPlanDestroy(zPlan)
                zPlan <- nativeint 0
            if realXYPlan <> nativeint 0 then
                NativeSp.fftwfRealXYPlanDestroy(realXYPlan)
                realXYPlan <- nativeint 0

        let releaseBuffer () =
            if handle.IsAllocated then
                handle.Free()
            if bufferLength > 0 then
                ArrayPool<float32>.Shared.Return(buffer)
            buffer <- Array.empty
            bufferLength <- 0

        let ensureNotDisposed () =
            if disposed then
                invalidOp "FFT real-XY+Z plan cache has been disposed."

        member private _.Ensure(logicalWidth: int, logicalHeight: int, logicalDepth: int, sampleRealPointer: nativeint) =
            ensureNotDisposed()
            if logicalWidth <= 0 || logicalHeight <= 0 || logicalDepth <= 0 then
                invalidArg "size" $"FFT real-XY+Z plan cache expects positive dimensions, got {logicalWidth}x{logicalHeight}x{logicalDepth}."
            if sampleRealPointer = nativeint 0 then
                invalidArg "sampleRealPointer" "FFT real-XY+Z plan cache expects a non-null sample real pointer."

            let logicalComplexWidth = logicalWidth / 2 + 1
            let required = 2 * logicalComplexWidth * logicalHeight * logicalDepth
            if logicalWidth <> width || logicalHeight <> height || logicalDepth <> depth || required > bufferLength then
                destroyPlans()
                releaseBuffer()

                buffer <- ArrayPool<float32>.Shared.Rent(required)
                bufferLength <- required
                handle <- GCHandle.Alloc(buffer, GCHandleType.Pinned)
                let basePointer = handle.AddrOfPinnedObject()

                NativeSp.ensureAvailable()
                realXYPlan <- NativeSp.fftwfRealXYPlanCreate(sampleRealPointer, basePointer, logicalWidth, logicalHeight)
                if realXYPlan = nativeint 0 then
                    releaseBuffer()
                    invalidOp "fftwf real xy plan creation failed in native helper."

                zPlan <- NativeSp.fftwfComplexZPlanCreate(basePointer, logicalComplexWidth, logicalHeight, logicalDepth, 0)
                if zPlan = nativeint 0 then
                    destroyPlans()
                    releaseBuffer()
                    invalidOp "fftwf z complex plan creation failed in native helper."

                width <- logicalWidth
                height <- logicalHeight
                depth <- logicalDepth
                complexWidth <- logicalComplexWidth

        member this.ForwardFloat32SlicesToComplex64Interleaved(input: IReadOnlyList<Chunk<float32>>) =
            ensureNotDisposed()
            if isNull input then
                nullArg "input"
            if input.Count = 0 then
                [||]
            else
                let width64, height64, depth64 = input[0].Size
                if depth64 <> 1UL then
                    invalidArg "input" $"FFT real-XY+Z expects 2D slice chunks with depth 1, got {input[0].Size}."
                if width64 > uint64 Int32.MaxValue || height64 > uint64 Int32.MaxValue || input.Count > Int32.MaxValue then
                    invalidArg "input" $"FFT real-XY+Z dimensions must fit Int32, got {width64}x{height64}x{input.Count}."

                let logicalWidth = int width64
                let logicalHeight = int height64
                let logicalDepth = input.Count
                let logicalComplexWidth = logicalWidth / 2 + 1
                let planeValues = 2 * logicalComplexWidth * logicalHeight
                let outputs = Array.zeroCreate<SpectralChunk> logicalDepth
                let mutable firstHandle = Unchecked.defaultof<GCHandle>

                try
                    for z in 0 .. logicalDepth - 1 do
                        let chunk = input[z]
                        if chunk.Size <> (width64, height64, 1UL) then
                            invalidArg "input" $"FFT real-XY+Z expects all slices to have size {(width64, height64, 1UL)}, got {chunk.Size} at z={z}."

                    firstHandle <- GCHandle.Alloc(input[0].Bytes, GCHandleType.Pinned)
                    this.Ensure(logicalWidth, logicalHeight, logicalDepth, firstHandle.AddrOfPinnedObject())

                    let basePointer = handle.AddrOfPinnedObject()
                    for z in 0 .. logicalDepth - 1 do
                        let mutable inputHandle = Unchecked.defaultof<GCHandle>
                        try
                            inputHandle <- if z = 0 then firstHandle else GCHandle.Alloc(input[z].Bytes, GCHandleType.Pinned)
                            let outputPointer = IntPtr.Add(basePointer, z * planeValues * sizeof<float32>)
                            NativeSp.fftwfRealXYPlanExecute(realXYPlan, inputHandle.AddrOfPinnedObject(), outputPointer)
                            |> NativeSp.checkStatus "fftwf real xy planned"
                        finally
                            if z <> 0 && inputHandle.IsAllocated then
                                inputHandle.Free()

                    if firstHandle.IsAllocated then
                        firstHandle.Free()

                    NativeSp.fftwfComplexZPlanExecute(zPlan, basePointer)
                    |> NativeSp.checkStatus "fftwf z complex planned after real xy"

                    for z in 0 .. logicalDepth - 1 do
                        let output = create<float32> (uint64 (2 * logicalComplexWidth), height64, 1UL)
                        outputs[z] <-
                            { LogicalSize = (width64, height64, uint64 logicalDepth)
                              Layout = HermitianPackedComplex64Interleaved(0, width64)
                              Chunk = output }
                        buffer.AsSpan(z * planeValues, planeValues).CopyTo(span<float32> output)

                    outputs
                with
                | _ ->
                    if firstHandle.IsAllocated then
                        firstHandle.Free()
                    for output in outputs do
                        if not (isNull (box output)) then
                            decRef output.Chunk
                    reraise()

        interface IDisposable with
            member _.Dispose() =
                if not disposed then
                    disposed <- true
                    destroyPlans()
                    releaseBuffer()

    type InvFftRealXYAndZPlanCache() =
        let mutable c2rXYPlan = nativeint 0
        let mutable zPlan = nativeint 0
        let mutable width = 0
        let mutable height = 0
        let mutable depth = 0
        let mutable complexWidth = 0
        let mutable buffer: float32[] = Array.empty
        let mutable bufferLength = 0
        let mutable sampleReal: float32[] = Array.empty
        let mutable sampleRealLength = 0
        let mutable handle = Unchecked.defaultof<GCHandle>
        let mutable sampleRealHandle = Unchecked.defaultof<GCHandle>
        let mutable disposed = false

        let destroyPlans () =
            if zPlan <> nativeint 0 then
                NativeSp.fftwfComplexZPlanDestroy(zPlan)
                zPlan <- nativeint 0
            if c2rXYPlan <> nativeint 0 then
                NativeSp.fftwfComplexXYToRealPlanDestroy(c2rXYPlan)
                c2rXYPlan <- nativeint 0

        let releaseBuffers () =
            if handle.IsAllocated then
                handle.Free()
            if sampleRealHandle.IsAllocated then
                sampleRealHandle.Free()
            if bufferLength > 0 then
                ArrayPool<float32>.Shared.Return(buffer)
            if sampleRealLength > 0 then
                ArrayPool<float32>.Shared.Return(sampleReal)
            buffer <- Array.empty
            sampleReal <- Array.empty
            bufferLength <- 0
            sampleRealLength <- 0

        let ensureNotDisposed () =
            if disposed then
                invalidOp "Inverse FFT real-XY+Z plan cache has been disposed."

        member private _.Ensure(logicalWidth: int, logicalHeight: int, logicalDepth: int) =
            ensureNotDisposed()
            if logicalWidth <= 0 || logicalHeight <= 0 || logicalDepth <= 0 then
                invalidArg "size" $"Inverse FFT real-XY+Z plan cache expects positive dimensions, got {logicalWidth}x{logicalHeight}x{logicalDepth}."

            let logicalComplexWidth = logicalWidth / 2 + 1
            let required = 2 * logicalComplexWidth * logicalHeight * logicalDepth
            let requiredReal = logicalWidth * logicalHeight
            if logicalWidth <> width || logicalHeight <> height || logicalDepth <> depth || required > bufferLength || requiredReal > sampleRealLength then
                destroyPlans()
                releaseBuffers()

                buffer <- ArrayPool<float32>.Shared.Rent(required)
                bufferLength <- required
                handle <- GCHandle.Alloc(buffer, GCHandleType.Pinned)

                sampleReal <- ArrayPool<float32>.Shared.Rent(requiredReal)
                sampleRealLength <- requiredReal
                sampleRealHandle <- GCHandle.Alloc(sampleReal, GCHandleType.Pinned)

                let basePointer = handle.AddrOfPinnedObject()
                NativeSp.ensureAvailable()
                zPlan <- NativeSp.fftwfComplexZPlanCreate(basePointer, logicalComplexWidth, logicalHeight, logicalDepth, 1)
                if zPlan = nativeint 0 then
                    releaseBuffers()
                    invalidOp "inverse fftwf z complex plan creation failed in native helper."

                c2rXYPlan <- NativeSp.fftwfComplexXYToRealPlanCreate(basePointer, sampleRealHandle.AddrOfPinnedObject(), logicalWidth, logicalHeight)
                if c2rXYPlan = nativeint 0 then
                    destroyPlans()
                    releaseBuffers()
                    invalidOp "inverse fftwf xy complex-to-real plan creation failed in native helper."

                width <- logicalWidth
                height <- logicalHeight
                depth <- logicalDepth
                complexWidth <- logicalComplexWidth

        member this.InverseHermitianPackedToFloat32Slices(input: IReadOnlyList<SpectralChunk>) =
            ensureNotDisposed()
            if isNull input then
                nullArg "input"
            if input.Count = 0 then
                [||]
            else
                let first = input[0]
                let width64, height64, logicalDepth64 = first.LogicalSize
                if logicalDepth64 <> uint64 input.Count then
                    invalidArg "input" $"Inverse FFT real-XY+Z expects LogicalSize depth to match window length, got {logicalDepth64} and {input.Count}."
                if width64 > uint64 Int32.MaxValue || height64 > uint64 Int32.MaxValue || input.Count > Int32.MaxValue then
                    invalidArg "input" $"Inverse FFT real-XY+Z dimensions must fit Int32, got {width64}x{height64}x{input.Count}."
                match first.Layout with
                | HermitianPackedComplex64Interleaved(0, realSize) when realSize = width64 -> ()
                | layout -> invalidArg "input" $"Inverse FFT real-XY+Z expects HermitianPackedComplex64Interleaved(0, {width64}), got {layout}."

                let logicalWidth = int width64
                let logicalHeight = int height64
                let logicalDepth = input.Count
                let logicalComplexWidth = logicalWidth / 2 + 1
                let packedSize = (uint64 (2 * logicalComplexWidth), height64, 1UL)
                let planeValues = 2 * logicalComplexWidth * logicalHeight
                let outputs = Array.zeroCreate<Chunk<float32>> logicalDepth

                try
                    for z in 0 .. logicalDepth - 1 do
                        let spectral = input[z]
                        if spectral.LogicalSize <> (width64, height64, uint64 logicalDepth) then
                            invalidArg "input" $"Inverse FFT real-XY+Z expects matching logical sizes, got {spectral.LogicalSize} at z={z}."
                        if spectral.Layout <> first.Layout then
                            invalidArg "input" $"Inverse FFT real-XY+Z expects matching spectral layouts, got {spectral.Layout} at z={z}."
                        if spectral.Chunk.Size <> packedSize then
                            invalidArg "input" $"Inverse FFT real-XY+Z expects packed chunk size {packedSize}, got {spectral.Chunk.Size} at z={z}."

                    this.Ensure(logicalWidth, logicalHeight, logicalDepth)

                    for z in 0 .. logicalDepth - 1 do
                        let source = span<float32> input[z].Chunk
                        let target = buffer.AsSpan(z * planeValues, planeValues)
                        source.CopyTo(target)

                    let basePointer = handle.AddrOfPinnedObject()
                    NativeSp.fftwfComplexZPlanExecute(zPlan, basePointer)
                    |> NativeSp.checkStatus "inverse fftwf z complex planned before real xy"

                    for z in 0 .. logicalDepth - 1 do
                        let output = create<float32> (width64, height64, 1UL)
                        outputs[z] <- output
                        let planePointer = IntPtr.Add(basePointer, z * planeValues * sizeof<float32>)
                        let mutable outputHandle = Unchecked.defaultof<GCHandle>
                        try
                            outputHandle <- GCHandle.Alloc(output.Bytes, GCHandleType.Pinned)
                            NativeSp.fftwfComplexXYToRealPlanExecute(c2rXYPlan, planePointer, outputHandle.AddrOfPinnedObject())
                            |> NativeSp.checkStatus "inverse fftwf xy complex-to-real planned"
                        finally
                            if outputHandle.IsAllocated then
                                outputHandle.Free()

                    outputs
                with
                | _ ->
                    for output in outputs do
                        if not (isNull (box output)) then
                            decRef output
                    reraise()

        interface IDisposable with
            member _.Dispose() =
                if not disposed then
                    disposed <- true
                    destroyPlans()
                    releaseBuffers()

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

    let thresholdNativeChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (threshold: double) (chunk: Chunk<'T>) =
        ChunkScalarOps.thresholdNativeChunk<'T> threshold chunk

    let thresholdToUInt8Chunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (threshold: double) (chunk: Chunk<'T>) =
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
        ChunkReplay.replayMapper (NativeKernels.Dense : NativeKernels.Replay<'T>) (denseCounts<'T> dense)

    let histogramEqualizationSparseMapper<'T when 'T: equality and 'T: comparison and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (counts: Map<'T,uint64>)
        =
        ChunkReplay.histogramEqualizationSparseMapper<'T> counts

    let histogramEqualizationLeftEdgesMapper<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        histogram
        =
        ChunkReplay.histogramEqualizationLeftEdgesMapper<'T> histogram.LeftEdges histogram.Counts
