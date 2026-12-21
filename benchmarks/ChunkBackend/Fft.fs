// SPDX-License-Identifier: MPL-2.0
module Fft

open System
open System.Diagnostics
open System.IO
open System.Runtime.InteropServices
open FSharp.Control
open StackCore

let private apply (s:Stage<'T,'U>) input = (s.Build()).Apply false input
let private consume f stream = stream |> AsyncSeq.iter f |> Async.RunSynchronously
let private median (a:float[]) = (Array.sort a)[a.Length/2]

[<DllImport("libSystem.dylib")>]
extern int private getrusage(int who, [<Out>] int64[] usage)

let private peakRss () =
    if OperatingSystem.IsMacOS() then
        // Darwin: ru_maxrss is in bytes, following two 64-bit timeval pairs.
        let usage = Array.zeroCreate<int64> 32
        if getrusage(0,usage) <> 0 then failwith "getrusage failed"
        usage[4]
    else
        use p = Process.GetCurrentProcess()
        p.PeakWorkingSet64

let run (args:string[]) =
    let w,h,d = int args[1],int args[2],int args[3]
    let mode = args[4]
    let backend = args[5]
    let rounds = int args[6]
    let select value = Environment.SetEnvironmentVariable("STACKPROCESSING_FFT",value)
    let k = w/2+1
    let rng = Random 1234
    let data = Array.init d (fun _ -> Array.init (w*h) (fun _ -> rng.NextSingle()-0.5f))
    let sourcePlanes () =
        AsyncSeq.init (int64 d) (fun z ->
            let c = Chunk.create<float32> (uint64 w,uint64 h,1UL)
            data[int z].AsSpan().CopyTo(Chunk.span c)
            c)
    let full = mode = "full-xy"
    let xy = mode = "xy" || full
    let zarr = mode = "zarr"
    if not (xy || zarr || mode="3d") then invalidArg "mode" "Expected full-xy, xy, 3d or zarr."
    if rounds < 1 || rounds%2=0 then invalidArg "rounds" "Use a positive odd number of repetitions."
    let forward = if xy then StackProcessing.fftRealXY else StackProcessing.fft3DRealXY d
    let inverse = if xy then StackProcessing.invFftRealXY else StackProcessing.invFft3DRealXY d
    let spectrum () = sourcePlanes() |> apply forward
    let frequencies () =
        if full then sourcePlanes() |> apply StackProcessing.fft
        else spectrum() |> AsyncSeq.map (fun s -> s.Chunk)
    let roundtrip () =
        if full then frequencies() |> apply StackProcessing.invFft
        else spectrum() |> apply inverse
    let root = Directory.CreateTempSubdirectory("stack-fft-bench-")
    let at name = Path.Combine(root.FullName,name)
    let transform f src dst =
        f (at src) (at dst) dst (uint k) (uint h) (uint d) 32u 32u 4u 1. 1. 1. 0
    let read name =
        source (1UL <<< 30)
        |> StackProcessing.readZarrComplexHermitianTiledRange 0u 1 (uint d-1u) (at name) 0 0 0 0 1
        |> SlimPipeline.Plan.drainList name
    let zTimes = ResizeArray<float>()
    let disk label =
        let a,b,c = label+"-xy",label+"-z",label+"-inv"
        sourcePlanes() |> apply StackProcessing.fftRealXY
        |> AsyncSeq.map (fun s -> { s with LogicalSize=(uint64 w,uint64 h,uint64 d) })
        |> apply (StackProcessing.writeZarrComplexHermitianTiled (at a) a (uint w) (uint h) (uint d) 32u 32u 4u 1. 1. 1. 0)
        |> consume ignore
        let timer = Stopwatch.StartNew()
        transform StackIO.fftZComplex64InterleavedZarrSubchunks a b
        transform StackIO.invFftZComplex64InterleavedZarrSubchunks b c
        if label<>"cold" && label<>"verify" then zTimes.Add timer.Elapsed.TotalMilliseconds
        // Stream the final Zarr read; do not materialize the volume in the timed path.
        source (1UL <<< 30)
        |> StackProcessing.readZarrComplexHermitianTiledRange 0u 1 (uint d-1u) (at c) 0 0 0 0 1
        >=> SlimPipeline.Stage.map "slice" (fun _ (s:SpectralChunk) -> { s with LogicalSize=(uint64 w,uint64 h,1UL) }) id id
        >=> StackProcessing.invFftRealXY
    let verify (expected:float32[][]) (actual:float32[][]) =
        let mutable error,total = 0.,0.
        Array.iter2 (fun (a:float32[]) (b:float32[]) ->
            if a.Length<>b.Length then failwith "Width mismatch"
            for i = 0 to a.Length-1 do
                let v = float a[i]
                let diff = float b[i]-v
                error <- error + diff*diff
                total <- total + v*v) expected actual
        let ratio = sqrt (if total=0. then error else error/total)
        if not (ratio<2.e-5) then failwith $"Relative L2 {ratio}"
        ratio
    let extract (c:Chunk<float32>) =
        try (Chunk.span c).ToArray()
        finally Chunk.decRef c
    let capture stream = stream |> AsyncSeq.map extract |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
    let measure label action =
        Chunk.resetStats()
        let calls = (KernelBackend.snapshot()).Calls
        let allocations = GC.GetTotalAllocatedBytes(true)
        let timer = Stopwatch.StartNew()
        action label
        timer.Stop()
        let allocated = GC.GetTotalAllocatedBytes(true)-allocations
        let stats = Chunk.stats()
        if stats.Live<>0L || stats.Created<>stats.Released then failwith (Chunk.formatStats stats)
        let count = (KernelBackend.snapshot()).Calls-calls
        let expected = if backend="rust" then 2*d else 0
        let zCalls =
            if xy || backend="fftw" then 0
            elif zarr then 2*((k+31)/32)*((h+31)/32)
            else 2
        if count<>int64 (expected+zCalls) then failwith $"Wrong dispatch {count}"
        timer.Elapsed.TotalMilliseconds,float allocated,stats.PeakLiveBytes,stats.Created,count
    try
        select backend
        let timed label =
            if zarr then disk label >=> SlimPipeline.Stage.map "drop" (fun _ c -> Chunk.decRef c) id id |> sink
            else roundtrip() |> consume Chunk.decRef
        let cold,_,_,_,_ = measure "cold" timed
        let warm = Array.init rounds (fun i -> measure (string i) timed)
        let rss = peakRss()
        let elapsed = warm |> Array.map (fun (t,_,_,_,_) -> t) |> median
        let allocated = warm |> Array.map (fun (_,a,_,_,_) -> a) |> median
        let _,_,peak,rents,calls = warm[0]
        // Verify outside timings and after recording high-water RSS.
        let restored =
            if zarr then disk "verify" |> SlimPipeline.Plan.drainList "back" |> List.map extract |> List.toArray
            else roundtrip() |> capture
        let reconstruction = verify data restored
        let actual =
            if zarr then read "verify-z" |> List.map (fun s -> extract s.Chunk) |> List.toArray
            else frequencies() |> capture
        select "fftw"
        let reference = frequencies() |> capture
        let discrepancy = verify reference actual
        if (Chunk.stats()).Live<>0L then failwith "Verification leak"
        printfn "%s %s %dx%dx%d cold=%.3f ms=%.3f alloc=%.0f peak=%d rss=%d rents=%d calls=%d freq=%.3g back=%.3g zarrZms=%.3f"
            backend mode w h d cold elapsed allocated peak rss rents calls discrepancy reconstruction
            (if zarr then median (zTimes.ToArray()) else 0.)
    finally root.Delete(true)
