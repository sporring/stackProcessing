// SPDX-License-Identifier: MPL-2.0
module ChunkBackend

open System
open System.Diagnostics
open System.IO
open System.Text.Json
open FSharp.Control
open StackProcessing
module C = StackCore.Chunk

let private apply (stage: Stage<'T,'U>) input = (stage.Build()).Apply false input

let private readStack<'T when 'T:equality and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType>
    scope path depth =
    let src = source (2UL <<< 30)
    match scope with
    | "tiff" -> src |> read<'T> path ".tiff"
    | "zarr" -> src |> readZarrRange<'T> 0u 1 (uint depth-1u) path 0 0 0 0 1
    | _ -> invalidArg "scope" scope

let private writer scope path d : Stage<Chunk<'T>,unit> =
    if scope="tiff" then write path ".tiff"
    else writeZarr path "image" (uint d) 64u 64u 4u 1. 1. 1. 1

let private measure<'T,'U when 'T:equality and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType
                           and 'U:equality and 'U:struct and 'U:(new:unit -> 'U) and 'U :> ValueType>
    dir scope w h d passes (makeStage:unit -> Stage<Chunk<'T>,Chunk<'U>>) =
    let mode = Environment.GetEnvironmentVariable "STACKPROCESSING_BACKEND"
    let mixed = mode="chunk" && passes=3 && typeof<'T> = typeof<uint16>
    if mode <> "stack" && mode <> "require" && not mixed then failwith "Specify stack or require"
    let path name = Path.Combine(dir,name)
    let resident = scope="memory"
    let input =
        use f = File.OpenRead(path "src")
        Array.init d (fun _ ->
            let c = C.create<'T> (uint64 w,uint64 h,1UL)
            f.ReadExactly(c.Bytes,0,c.ByteLength)
            c)
    let stream () = input |> AsyncSeq.ofSeq |> AsyncSeq.map C.incRef
    let consume f s = s |> AsyncSeq.iter f |> Async.RunSynchronously
    if not resident then
        stream() |> apply (writer scope (path "input") d) |> consume ignore
        Array.iter C.decRef input

    let checkCalls (before:KernelBackend.Counters) =
        let counters = KernelBackend.snapshot()
        let expected = if mixed then int64 d elif mode="require" then int64 (passes*d) else 0L
        let fallback = if mixed then 1L else 0L
        if counters.Calls-before.Calls <> expected || counters.Unsupported-before.Unsupported <> fallback ||
           counters.Unavailable+counters.Errors <> 0L then
            failwithf "Expected %d Rust calls per trial: %A" expected counters

    let mutable peak = 0L
    let times = ResizeArray<float>()
    let allocations = ResizeArray<int64>()
    let mutable rentals = 0L
    let mutable returns = 0L
    let mutable calls = 0L
    let mutable last = ""
    // Exclude fixture preparation, but keep the resident input live in the counters.
    if not resident then C.resetStats()
    for i = 0 to 9 do
        let initial = C.stats()
        let before = KernelBackend.snapshot()
        let allocated = GC.GetTotalAllocatedBytes(true)
        let start = Stopwatch.GetTimestamp()
        let stage = makeStage()
        if resident then
            stream() |> apply stage |> consume C.decRef
        else
            last <- path $"out{i}"
            readStack<'T> scope (path "input") d >=> stage >=> writer scope last d |> sink
        let ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds
        allocations.Add(GC.GetTotalAllocatedBytes(true)-allocated)
        times.Add ms
        checkCalls before
        let s = C.stats()
        if s.Live<>initial.Live || s.LiveBytes<>initial.LiveBytes then failwithf "Unbalanced rentals: %A" s
        peak <- max peak s.PeakLiveBytes
        rentals <- s.Created - initial.Created
        returns <- s.Released - initial.Released
        calls <- (KernelBackend.snapshot()).Calls-before.Calls

    let rss = Process.GetCurrentProcess().PeakWorkingSet64
    use output = File.Create(path "result")
    let save (c:Chunk<'U>) =
        try output.Write(c.Bytes,0,c.ByteLength)
        finally C.decRef c
    if resident then
        let before = KernelBackend.snapshot()
        stream() |> apply (makeStage()) |> consume save
        checkCalls before
        for c in input do
            if c.RefCount.Value<>1 then failwith "Input still retained"
            C.decRef c
    else
        let plan = readStack<'U> scope last d
        plan >=> SlimPipeline.Stage.map "verify" (fun _ -> save) id id |> sink
    if (C.stats()).Live <> 0L then failwith "Verification leaked chunks"
    let report =
        {| samples = times.ToArray(); allocations = allocations.ToArray()
           peak = peak; rss = rss; rentals = rentals; returns = returns; calls = calls |}
    printfn "%s" (JsonSerializer.Serialize report)

let private paired (args: string[]) =
    let dir,scope,op = args[0],args[1],args[2]
    let w,h,d,k = int args[3],int args[4],int args[5],int args[6]
    setWorkers (int args[7])
    match op with
    | "threshold" -> measure<uint16,byte> dir scope w h d 1 (fun () -> threshold 32767.2)
    | "gaussian" -> measure<float32,float32> dir scope w h d 3 (fun () -> gaussianFilter 1. (Some (uint k)))
    | "gaussian16" -> measure<uint16,uint16> dir scope w h d 3 (fun () -> gaussianFilter 1. (Some (uint k)))
    | "convolve" | "convolve16" ->
        use f = new BinaryReader(File.OpenRead(Path.Combine(dir,"weights")))
        let weights = Array.init (k*k*k) (fun _ -> f.ReadSingle())
        let kernel = Array3D.init k k k (fun x y z -> weights[(z*k+y)*k+x])
        if op="convolve16" then measure<uint16,uint16> dir scope w h d 1 (fun () -> convolve kernel)
        else measure<float32,float32> dir scope w h d 1 (fun () -> convolve kernel)
    | _ -> invalidArg "operation" op
    0

[<EntryPoint>]
let main args =
    if args = [|"batch"|] then Batch.run () else paired args
