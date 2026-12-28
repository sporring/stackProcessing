// SPDX-License-Identifier: MPL-2.0
// Isolate call granularity. Neither arm includes I/O, pool rental or AsyncSeq.
open System
open System.Diagnostics
open System.Globalization
open System.Runtime.InteropServices
open System.Threading.Tasks
open ChunkProcessing

CultureInfo.CurrentCulture <- CultureInfo.InvariantCulture

let compareCalls width height workers axis =
    let depth, thick = 35, 8
    let pixels = width * height
    let bytes = 4 * pixels
    let d,h,w = uint64 depth,uint64 height,uint64 width
    let shape = Shape3(d,h,w)
    let rng = Random 87123
    let radius = if axis then 3 else 1
    let weights = Array.init (if axis then 7 else 27) (fun _ -> rng.NextSingle() - 0.5f)
    let starts = [|0..thick..depth-1|]
    let size z = min thick (depth-z)
    let slabs = starts |> Array.map (fun z ->
        let length = size z * bytes
        let a = Array.create (length+16) 0xCDuy
        let input = MemoryMarshal.Cast<byte,single>(a.AsSpan(8,length))
        for i = 0 to input.Length-1 do input[i] <- rng.NextSingle()
        Plane(uint64 z,a,8,length))
    let planes = Array.init depth (fun z ->
        Plane(uint64 z,slabs[z/thick].Storage,8+(z%thick)*bytes,bytes))
    let output () = starts |> Array.map (fun z -> Array.create (pixels*size z) Single.NaN)
    let reference,candidate = output(),output()
    let scratch = max (Native.WindowWorkspaceBytes slabs.Length) (Native.PlaneWorkspaceBytes (2*radius+1))
    let workspace = Array.init workers (fun _ -> Array.zeroCreate<byte> scratch)
    let run batch =
        for i = 0 to starts.Length-1 do
            let origin = starts[i]
            let n = size origin
            let active = min n workers
            let work id =
                let taps = ReadOnlySpan<single>(weights)
                let loan = workspace[id].AsSpan()
                if batch then
                    // A worker never writes across an output owner boundary.
                    let lo,hi = id*n/active,(id+1)*n/active
                    let first = max 0 (origin+lo-radius) / thick
                    let last = min (depth-1) (origin+hi-1+radius) / thick
                    let src = ReadOnlySpan<Plane>(slabs,first,last-first+1)
                    let dst = candidate[i].AsSpan(lo*pixels,(hi-lo)*pixels)
                    let z = uint64 (origin+lo)
                    if axis then Native.ConvolveAxisWindowInto<single,single>(shape,src,z,Axis.Z,taps,dst,loan)
                    else Native.ConvolveWindowInto<single,single>(shape,src,z,Shape3(3UL,3UL,3UL),taps,dst,loan)
                else
                    for j in id..active..n-1 do
                        let z = origin+j
                        let first,last = max 0 (z-radius),min (depth-1) (z+radius)
                        let src = ReadOnlySpan<Plane>(planes,first,last-first+1)
                        let dst = reference[i].AsSpan(j*pixels,pixels)
                        if axis then Native.ConvolveAxisPlaneInto(d,h,w,uint64 z,src,Axis.Z,taps,dst,loan)
                        else Native.ConvolvePlaneInto(d,h,w,uint64 z,src,3UL,3UL,3UL,taps,dst,loan)
            if active = 1 then work 0
            else Parallel.For(0,active,Action<int> work) |> ignore
    let verify () =
        for i = 0 to starts.Length-1 do
            let a = MemoryMarshal.AsBytes(ReadOnlySpan<single>(reference[i]))
            let b = MemoryMarshal.AsBytes(ReadOnlySpan<single>(candidate[i]))
            if not (a.SequenceEqual b) || Array.exists Single.IsNaN reference[i] then
                failwithf "Output mismatch: axis=%b, width=%d, workers=%d, owner=%d" axis width workers i
    run false
    run true
    verify ()
    let repeats = if width < 128 then 8 else 1
    let time batch =
        let t = Stopwatch.GetTimestamp()
        for _ = 1 to repeats do run batch
        Stopwatch.GetElapsedTime(t).TotalMilliseconds / float repeats
    let calls = starts |> Array.sumBy (size >> min workers)
    let op = if axis then "Z7" else "3x3x3"
    for trial = 1 to 9 do
        let first = trial%2 = 0
        let a = time first
        let b = time (not first)
        verify ()
        let singleMs,batchMs = if first then b,a else a,b
        printfn "%s,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f" op width height depth workers depth calls scratch trial singleMs batchMs

printfn "kernel,width,height,depth,workers,plane_calls,range_calls,scratch_per_worker,trial,plane_ms,range_ms"
for w,h in [64,64;256,256;512,384] do
    for axis in [false;true] do
        for workers in [1;3] do compareCalls w h workers axis
