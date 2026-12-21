// SPDX-License-Identifier: MPL-2.0
module StackMedian

open System
open System.Runtime.InteropServices
open SlimPipeline
open StackCore
open ChunkCore

let median<'T when 'T:equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> radius workers : Stage<Chunk<'T>,Chunk<'T>> =
    let t = typeof<'T>
    let name = $"chunkMedian.{t.Name}"
    if radius < 0 then invalidArg "radius" $"{name} expects a non-negative radius, got {radius}."
    KernelBackend.require $"{name} radius {radius}"
        (t = typeof<byte> || t = typeof<uint16> || t = typeof<int32> ||
         t = typeof<float32> || NativeKernels.isWideInteger<'T>)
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

let extrema<'T when 'T:equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> minimum workers : Stage<Chunk<'T>,Chunk<'T>> =
    let operation = if minimum then "minimumFilter3D" else "maximumFilter3D"
    let name = $"{operation}.{typeof<'T>.Name}.workers{workers}"
    KernelBackend.require name NativeKernels.isWideInteger<'T>
    let memoryNeed pixels = (2UL + 2UL * uint64 workers) * pixels * 8UL
    parallelCollectPlanes name 1 workers Chunk.decRef Chunk.decRef (NativeKernels.extrema minimum) memoryNeed
