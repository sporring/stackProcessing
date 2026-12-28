// SPDX-License-Identifier: MPL-2.0
module StackMedian

open System
open System.Runtime.InteropServices
open SlimPipeline
open StackCore
open ChunkCore
open Microsoft.FSharp.Core.Operators.Checked

// Keep binding types out of the methods that check runtime availability.
[<Runtime.CompilerServices.MethodImpl(Runtime.CompilerServices.MethodImplOptions.NoInlining)>]
let private medianStage name radius workers memoryNeed =
    filterChunks name radius workers false (NativeKernels.medianPlane radius) memoryNeed

[<Runtime.CompilerServices.MethodImpl(Runtime.CompilerServices.MethodImplOptions.NoInlining)>]
let private extremaStage name minimum workers memoryNeed =
    filterChunks name 1 workers false (NativeKernels.extremaPlane minimum) memoryNeed

let median<'T when 'T:equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> radius workers : Stage<Chunk<'T>,Chunk<'T>> =
    let name = $"chunkMedian.{typeof<'T>.Name}"
    if radius < 0 then invalidArg "radius" $"{name} expects a non-negative radius, got {radius}."
    KernelBackend.require $"{name} radius {radius}"
        (NativeKernels.isScalar<'T> || NativeKernels.isWideInteger<'T>)
    let scratch = NativeKernels.medianScratchCapacity<'T> radius
    let k,b = 2UL * uint64 radius + 1UL,uint64 workers
    let element = uint64 (Marshal.SizeOf<'T>())
    let perWorker = scratch*element + NativeKernels.medianBudget<'T> k
    let memoryNeed pixels =
        (k-1UL+2UL*b)*pixels*element + b*perWorker
    medianStage $"{name}.chunk.radius{radius}.workers{workers}" radius workers memoryNeed

let extrema<'T when 'T:equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> minimum workers : Stage<Chunk<'T>,Chunk<'T>> =
    let operation = if minimum then "minimumFilter3D" else "maximumFilter3D"
    let name = $"{operation}.{typeof<'T>.Name}.workers{workers}"
    KernelBackend.require name (NativeKernels.isScalar<'T> || NativeKernels.isWideInteger<'T>)
    let bytes = uint64 (Marshal.SizeOf<'T>())
    let perWorker = NativeKernels.extremaBudget<'T> minimum
    let memoryNeed pixels = (2UL + 2UL * uint64 workers) * pixels * bytes + uint64 workers * perWorker
    extremaStage name minimum workers memoryNeed
