// SPDX-License-Identifier: MPL-2.0
module StackMedian

open System
open System.Runtime.InteropServices
open SlimPipeline
open StackCore
open ChunkCore

let private nativeMedian<'T when 'T:equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> name radius workers : Stage<Chunk<'T>,Chunk<'T>> =
    if radius < 0 then invalidArg "radius" $"{name} expects a non-negative radius, got {radius}."
    KernelBackend.require $"{name} radius {radius}" true
    let memoryNeed pixels =
        // Only the plane area is known to the estimator. Bound the scratch
        // conservatively; the actual rental uses the logical shape.
        let k,b = 2UL * uint64 radius + 1UL,uint64 workers
        let cap = uint64 Array.MaxLength
        let scratch = min cap (min cap (k*k) * k)
        let element = uint64 (Marshal.SizeOf<'T>())
        (k-1UL+2UL*b)*pixels*element + b*(scratch*element + NativeKernels.descriptorBudget k)
    parallelCollectPlanes $"{name}.chunk.radius{radius}.workers{workers}" radius workers
        Chunk.decRef Chunk.decRef (NativeKernels.median radius) memoryNeed

let medianNativeNthElementUInt8 radius : Stage<Chunk<uint8>, Chunk<uint8>> =
    nativeMedian "chunkMedianNativeNthElementUInt8" radius 1

let medianNativeNthElementUInt8ParallelCollect radius workers : Stage<Chunk<uint8>, Chunk<uint8>> =
    nativeMedian "chunkMedianNativeNthElementUInt8" radius workers

let medianNativeNthElementUInt16 radius : Stage<Chunk<uint16>, Chunk<uint16>> =
    nativeMedian "chunkMedianNativeNthElementUInt16" radius 1

let medianNativeNthElementUInt16ParallelCollect radius workers : Stage<Chunk<uint16>, Chunk<uint16>> =
    nativeMedian "chunkMedianNativeNthElementUInt16" radius workers

let medianNativeNthElementInt32 radius : Stage<Chunk<int32>, Chunk<int32>> =
    nativeMedian "chunkMedianNativeNthElementInt32" radius 1

let medianNativeNthElementInt32ParallelCollect radius workers : Stage<Chunk<int32>, Chunk<int32>> =
    nativeMedian "chunkMedianNativeNthElementInt32" radius workers

let medianNativeNthElementFloat32 radius : Stage<Chunk<float32>, Chunk<float32>> =
    nativeMedian "chunkMedianNativeNthElementFloat32" radius 1

let medianNativeNthElementFloat32ParallelCollect radius workers : Stage<Chunk<float32>, Chunk<float32>> =
    nativeMedian "chunkMedianNativeNthElementFloat32" radius workers
