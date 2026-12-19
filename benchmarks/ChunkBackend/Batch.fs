// SPDX-License-Identifier: MPL-2.0
module Batch

open System
open System.Diagnostics
open System.Runtime.InteropServices

// Isolate call granularity on the one backend that supports multiple outputs.
// Fixtures are resident, independent planes; pin only during a call.
let private measure width height depth k =
    let random = Random(42)
    let values n = Array.init n (fun _ -> random.NextSingle() - 0.5f)
    let taps = values (k*k*k)
    let r = k/2
    let planes = Array.init (depth+k-1) (fun i ->
        if i < r || i >= depth+r then Array.zeroCreate (width*height)
        else values (width*height))
    let dst = Array.init depth (fun _ -> Array.zeroCreate<float32> (width*height))
    let call z count =
        let n = k+count-1
        let handles = Array.zeroCreate<GCHandle> (n+count+3)
        let mutable used = 0
        let pin (a: obj) =
            let h = GCHandle.Alloc(a,GCHandleType.Pinned)
            handles[used] <- h
            used <- used+1
            h.AddrOfPinnedObject()
        try
            let inputs = Array.init n (fun i -> pin planes[z+i])
            let outputs = Array.init count (fun i -> pin dst[z+i])
            ChunkCore.ChunkFunctions.LowLevelNative.convolveFloat32Slices(
                pin inputs, pin outputs, pin taps, width, height, n, k, k, k, r, count)
        finally
            for i = 0 to used-1 do handles[i].Free()
    let run batch =
        for z in 0..batch..depth-1 do call z (min batch (depth-z))
    run 1
    let expected = Array.map Array.copy dst
    for b in [1;4;8] do
        for plane in dst do Array.Fill(plane, Single.NaN)
        run b
        if dst <> expected then failwith "Batched output differs"
        let samples = Array.init 7 (fun _ ->
            let start = Stopwatch.GetTimestamp()
            run b
            Stopwatch.GetElapsedTime(start).TotalMilliseconds)
        Array.sortInPlace samples
        let calls = (depth+b-1)/b
        let pins = 2*depth+calls*(k-1)
        let bytes = (k-1+2*b)*width*height*4
        printfn "%dx%dx%d k=%d B=%d calls=%d planePins=%d maxPinnedBytes=%d medianMs=%.4f"
            depth height width k b calls pins bytes samples[3]

let run () =
    measure 48 32 65 3
    measure 128 96 65 5
    0
