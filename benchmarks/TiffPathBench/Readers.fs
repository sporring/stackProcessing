// SPDX-License-Identifier: MPL-2.0
module Readers

open System
open System.Diagnostics
open System.IO
open System.Runtime.InteropServices
open System.Security.Cryptography
open SlimPipeline
open StackProcessing
module Chunk = StackCore.Chunk

[<DllImport("sp_tiff_probe", CallingConvention=CallingConvention.Cdecl)>]
extern nativeint private probe_new()
[<DllImport("sp_tiff_probe", CallingConvention=CallingConvention.Cdecl)>]
extern void private probe_drop(nativeint reader)
[<DllImport("sp_tiff_probe", CallingConvention=CallingConvention.Cdecl)>]
extern int private probe_open(nativeint reader, [<MarshalAs(UnmanagedType.LPUTF8Str)>] string path, int mapped, [<Out>] uint32[] layout)
[<DllImport("sp_tiff_probe", CallingConvention=CallingConvention.Cdecl)>]
extern int private probe_read(nativeint reader, uint32 page, uint32 w, uint32 h, nativeint dst, uint32 length, uint64& held)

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

let private init count bytes mapper =
    let stage = Stage.init "probe" (uint count) mapper
                    (ProfileTransition.create Unit Streaming) (fun _ -> bytes) (fun _ -> bytes)
    Plan.createWithOptimizer (Some stage) (1UL <<< 40) bytes bytes (uint64 count) false false

let private files path =
    Directory.EnumerateFiles path
    |> Seq.filter (fun f ->
        let ext = Path.GetExtension(f).ToLowerInvariant()
        ext = ".tiff" || ext = ".tif")
    |> Seq.sort |> Seq.toArray

let private rust<'T when 'T:equality> reader mapped path volume group (order:int[]) (scratch:uint64 ref) =
    let paths = if volume then [|path|] else files path
    let shape = Array.zeroCreate<uint32> 4
    let openFile i =
        if probe_open(reader,paths[i],mapped,shape) <> 0 then failwith $"Cannot open {paths[i]}"
        if not volume && shape[3] <> 1u then failwith "Use volume mode for multipage TIFF."
    openFile 0
    let w,h = shape[0],shape[1]
    if int shape[2] <> sizeof<'T> then failwith "Pixel type mismatch"
    let bytes = Checked.(*) (Checked.(*) (int w) (int h)) (sizeof<'T>)
    let depth = if volume then Checked.int shape[3] else paths.Length
    let count = if order.Length > 0 then order.Length else depth
    let load i =
        let first = i*group
        let n = min group (count-first)
        let index k = if order.Length > 0 then order[k] else k
        let c = Chunk.create<'T> (uint64 w,uint64 h,uint64 n)
        try
            for j in 0..n-1 do
                let z = index (first+j)
                if not volume && (first+j <> 0 || z <> 0) then openFile z
                let page = if volume then uint z else 0u
                let mutable held = 0UL
                let pin = GCHandle.Alloc(c.Bytes,GCHandleType.Pinned)
                try
                    let dst = pin.AddrOfPinnedObject() + nativeint (j*bytes)
                    if probe_read(reader,page,w,h,dst,uint bytes,&held) <> 0 then
                        failwith $"Read failed at Z={z}"
                finally pin.Free()
                scratch.Value <- max scratch.Value held
            if group > 1 then c
            else c |> Chunk.withIndex (0,0,index first) |> Chunk.withSourceDepth (uint depth)
        with _ ->
            Chunk.decRef c
            reraise()
    init (1+(count-1)/group) (uint64 bytes * uint64 group) load

let private sourceFor<'T when 'T:equality and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType>
    backend reader path mode group scratch =
    let order =
        if mode = "random" then
            let indices = Array.init (files path).Length id
            Random(42).Shuffle(indices)
            indices
        else [||]
    if backend <> "bitmiracle" then
        rust<'T> reader (if backend = "mapped" then 1 else 0) path (mode = "volume") group order scratch
    else
        let src = sourceWithOptimizer false (1UL <<< 40)
        match mode with
        | "volume" -> src |> readVolume<'T> path
        | "random" -> init order.Length 4UL (fun i -> uint order[i]) >=> readAtIndices<'T> path ".tiff"
        | _ when group > 1 -> src |> readThick<'T> (uint group) path ".tiff"
        | _ -> src |> read<'T> path ".tiff"

// Hash outside timing. The last output of a write pipeline is read back
// independently by the production source, including the final short group.
let private digest (plan:Plan<unit,Chunk<'T>>) =
    use hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
    let mutable bytes = 0L
    let consume (c:Chunk<'T>) =
        try
            hash.AppendData(c.Bytes,0,c.ByteLength)
            bytes <- bytes + int64 c.ByteLength
        finally Chunk.decRef c
    plan >=> Stage.ignore consume |> StackCore.sinkOp
    if bytes = 0L then failwith "Empty stream"
    Convert.ToHexStringLower(hash.GetHashAndReset()),bytes

let run<'T when 'T:equality and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType>
    backend mode path repeat groupSize =
    if not (List.contains backend ["mapped";"file";"bitmiracle"]) then invalidArg "backend" backend
    if repeat < 1 || repeat % 2 = 0 then invalidArg "repeat" "Expected a positive odd repeat count"
    if groupSize < 1 then invalidArg "group" "Expected a positive group size"
    let group = if mode = "thick" || mode = "thick-copy" then groupSize else 1
    let writes = List.contains mode ["copy";"thick-copy";"threshold";"gaussian"]
    if not writes && not (List.contains mode ["read";"random";"thick";"volume"]) then invalidArg "mode" mode
    let temp = if writes then Directory.CreateTempSubdirectory("sp-tiff-").FullName else ""
    let scratch = ref 0UL
    let withInput consume =
        let reader = if backend = "bitmiracle" then 0n else probe_new()
        try sourceFor<'T> backend reader path mode group scratch |> consume
        finally if reader <> 0n then probe_drop reader
    let measure () =
        if writes then
            for file in Directory.EnumerateFiles temp do File.Delete file
        Chunk.resetStats()
        let allocated = GC.GetTotalAllocatedBytes true
        let timer = Stopwatch.StartNew()
        withInput (fun src ->
            match mode with
            | "copy" -> src >=> write temp ".tiff" |> sink
            | "thick-copy" -> src >=> writeThick temp ".tiff" |> sink
            | "threshold" -> src >=> threshold 128.0 >=> write temp ".tiff" |> sink
            | "gaussian" -> src >=> gaussianFilter 1.0 (Some 7u) >=> write temp ".tiff" |> sink
            | _ -> src |> sink)
        timer.Stop()
        let allocation = GC.GetTotalAllocatedBytes(true) - allocated
        let stats = Chunk.stats()
        if stats.Live <> 0L || stats.Created <> stats.Released then failwith "Unbalanced chunk pool"
        timer.Elapsed.TotalMilliseconds, allocation, stats
    try
        let first,_,_ = measure()
        let warm = Array.init repeat (fun _ -> measure())
        let peak = peakRss()
        let workspace = scratch.Value
        let ms,allocated,stats = (warm |> Array.sortBy (fun (t,_,_) -> t))[repeat/2]
        let hash,bytes =
            if not writes then withInput digest
            elif mode = "threshold" then source (1UL <<< 40) |> read<byte> temp ".tiff" |> digest
            else source (1UL <<< 40) |> read<'T> temp ".tiff" |> digest
        if (Chunk.stats()).Live <> 0L then failwith "Validation leaked chunks"
        let copied = if backend = "file" then bytes * (if mode = "threshold" then int64 sizeof<'T> else 1L) else 0L
        let inputBytes = if mode = "threshold" then bytes * int64 sizeof<'T> else bytes
        let result =
            {| reader=backend; mode=mode; bytes=inputBytes; digest=hash; cold_ms=first; ms=ms
               warm_ms=warm |> Array.map (fun (t,_,_) -> t); allocated=allocated; rss=peak
               rentals=stats.Created; peak_chunks=stats.PeakLive; peak_bytes=stats.PeakLiveBytes
               scratch=workspace; copied=copied |}
        printfn "%s" (System.Text.Json.JsonSerializer.Serialize result)
    finally
        if writes then Directory.Delete(temp,true)
