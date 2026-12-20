// SPDX-License-Identifier: MPL-2.0
module internal KernelBackend

open System
open System.Threading
open System.Runtime.InteropServices
open StackCore
#if CHUNKPROCESSING
open ChunkProcessing
#endif

type Counters =
    { Calls: int64
      Unsupported: int64
      Unavailable: int64
      Errors: int64 }

let mutable private calls = 0L
let mutable private unsupported = 0L
let mutable private unavailable = 0L
let mutable private errors = 0L

let snapshot () =
    { Calls = Interlocked.Read(&calls)
      Unsupported = Interlocked.Read(&unsupported)
      Unavailable = Interlocked.Read(&unavailable)
      Errors = Interlocked.Read(&errors) }

[<Runtime.CompilerServices.MethodImpl(Runtime.CompilerServices.MethodImplOptions.NoInlining)>]
let private probe () =
#if CHUNKPROCESSING
    Native.IsAvailable
#else
    false
#endif

let private available () =
    try probe ()
    with
    | :? IO.FileNotFoundException | :? IO.FileLoadException | :? BadImageFormatException -> false

// Resolve at construction, before taking ownership of any stream elements.
let private selectChecked operation supported compatible =
    match Environment.GetEnvironmentVariable("STACKPROCESSING_BACKEND") with
    | null | "" | "stack" -> false
    | ("chunk" | "require") as mode ->
        if not supported then
            Interlocked.Increment(&unsupported) |> ignore
            let reason = $"ChunkProcessing does not support {operation}."
            if mode = "require" then raise (NotSupportedException reason)
            eprintfn "%s Using StackProcessing." reason
            false
        elif not (available ()) then
            Interlocked.Increment(&unavailable) |> ignore
            let reason = $"ChunkProcessing binding or native ABI v1 unavailable for {operation}."
            if mode = "require" then raise (PlatformNotSupportedException reason)
            eprintfn "%s Using StackProcessing." reason
            false
        elif not (compatible ()) then
            Interlocked.Increment(&unsupported) |> ignore
            let reason = $"Incompatible UInt16 multiply-add rounding for {operation}."
            if mode = "require" then raise (NotSupportedException reason)
            eprintfn "%s Using StackProcessing." reason
            false
        else true
    | value -> invalidArg "STACKPROCESSING_BACKEND" $"Expected stack, chunk or require, got '{value}'."

let select operation supported = selectChecked operation supported (fun () -> true)

let selectConvolution<'T> operation supported (uint16Compatible:Lazy<bool>) =
    selectChecked operation
        (supported && (typeof<'T> = typeof<float32> || typeof<'T> = typeof<uint16>))
        (fun () -> typeof<'T> <> typeof<uint16> || uint16Compatible.Value)

let reportPartialGaussian () =
    let reason = "UInt16 Gaussian X/Y passes wider than three taps require StackProcessing rounding."
    Interlocked.Increment(&unsupported) |> ignore
    if Environment.GetEnvironmentVariable("STACKPROCESSING_BACKEND") = "require" then
        raise (NotSupportedException reason)
    eprintfn "%s Using ChunkProcessing for the remaining axes." reason

let thresholdInto (level:uint16) (src:Chunk<'T>) (dst:Chunk<byte>) : unit =
#if CHUNKPROCESSING
    let pixels = MemoryMarshal.Cast<byte,uint16>(src.Bytes.AsSpan(0,src.ByteLength))
    Native.ThresholdInto(Span<uint16>.op_Implicit pixels, level, Chunk.span dst)
#else
    invalidOp "No ChunkProcessing binding."
#endif

let convolveInto (kx:int) (ky:int) (kz:int) (weights:float32[]) (items:Chunk<'T>[]) (dst:Chunk<'T>) : unit =
#if CHUNKPROCESSING
    let w,h,_ = dst.Size
    // The host window already includes physical zero planes. Rebase locally;
    // source indices may be sparse, absent or relative to a different stream.
    let planes = Array.init items.Length (fun i ->
        let c = items[i]
        Plane(uint64 i, c.Bytes, c.ByteLength))
    let active = dst.Bytes.AsSpan(0,dst.ByteLength)
    if typeof<'T> = typeof<uint16> then
        Native.ConvolvePlaneInto(uint64 kz,h,w,uint64 (kz/2), ReadOnlySpan<Plane>(planes),
            uint64 kz,uint64 ky,uint64 kx, ReadOnlySpan<float32>(weights),
            MemoryMarshal.Cast<byte,uint16>(active))
    elif typeof<'T> = typeof<float32> then
        Native.ConvolvePlaneInto(uint64 kz,h,w,uint64 (kz/2), ReadOnlySpan<Plane>(planes),
            uint64 kz,uint64 ky,uint64 kx, ReadOnlySpan<float32>(weights),
            MemoryMarshal.Cast<byte,float32>(active))
    else invalidArg "dst" "Expected a UInt16 or Float32 destination."
#else
    invalidOp "No ChunkProcessing binding."
#endif

let inline private compute size run =
    let dst = Chunk.create size
    try
        run dst
        Interlocked.Increment(&calls) |> ignore
        dst
    with _ ->
        Interlocked.Increment(&errors) |> ignore
        Chunk.decRef dst
        reraise()

let threshold level (src:Chunk<'T>) =
    compute src.Size (thresholdInto level src)

let convolve kx ky kz weights (items:Chunk<'T>[]) =
    compute items[0].Size (convolveInto kx ky kz weights items)
