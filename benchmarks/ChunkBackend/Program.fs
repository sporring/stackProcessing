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
    let path name = Path.Combine(dir,name)
    let resident = scope="memory"
    let input =
        use f = File.OpenRead(path "src")
        Array.init d (fun _ ->
            let c = C.create<'T> (uint64 w,uint64 h,1UL)
            f.ReadExactly(c.Bytes,0,c.ByteLength)
            c)
    let capacity = input[0].Bytes.Length
    let stream () = input |> AsyncSeq.ofSeq |> AsyncSeq.map C.incRef
    let consume f s = s |> AsyncSeq.iter f |> Async.RunSynchronously
    if not resident then
        stream() |> apply (writer scope (path "input") d) |> consume ignore
        Array.iter C.decRef input

    let checkCalls (before:KernelBackend.Counters) =
        let counters = KernelBackend.snapshot()
        let expected = int64 (passes*d)
        if counters.Calls-before.Calls <> expected || counters.Unsupported <> before.Unsupported ||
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

    let peakRented = (C.stats()).PeakRentedBytes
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
           peak = peak; peakRented = peakRented; peakChunks = (C.stats()).PeakLive; planeCapacity = capacity
           rss = rss; rentals = rentals; returns = returns; calls = calls |}
    printfn "%s" (JsonSerializer.Serialize report)

// Outside the timed process, match plane tap order and typed stores.
let private oracle dir (op:string) w h d k =
    let path name = Path.Combine(dir,name)
    let integer = op.EndsWith("16")
    let n = w*h*d
    use src = new BinaryReader(File.OpenRead(path "src"))
    let mutable data = Array.init n (fun _ -> if integer then float32 (src.ReadUInt16()) else src.ReadSingle())
    let pass nx ny nz (taps:float32[]) =
        data <- Array.init n (fun i ->
            let x,y,z = i%w,i/w%h,i/(w*h)
            let mutable sum = 0.f
            for iz = max 0 (nz/2-z) to min (nz-1) (nz/2+d-1-z) do
                for iy = max 0 (ny/2-y) to min (ny-1) (ny/2+h-1-y) do
                    let row = ((z+iz-nz/2)*h+y+iy-ny/2)*w+x-nx/2
                    for ix = max 0 (nx/2-x) to min (nx-1) (nx/2+w-1-x) do
                        // Mathematical convolution reverses all three kernel axes, not the input traversal.
                        let tap = taps.Length - 1 - ((iz*ny+iy)*nx+ix)
                        sum <- MathF.FusedMultiplyAdd(data[row+ix],taps[tap],sum)
            if integer then Math.Clamp(MathF.Round sum,0.f,65535.f) else sum)
    if op.StartsWith("gaussian") then
        let taps = StackConvolve.gaussianKernel 1. (k/2)
        pass k 1 1 taps
        pass 1 k 1 taps
        pass 1 1 k taps
    else
        use weights = new BinaryReader(File.OpenRead(path "weights"))
        pass k k k (Array.init (k*k*k) (fun _ -> weights.ReadSingle()))
    use dst = new BinaryWriter(File.Create(path "result"))
    for v in data do
        if integer then dst.Write(uint16 v) else dst.Write v
    printfn "{}"

let private kernels (args: string[]) =
    let dir,scope,op = args[0],args[1],args[2]
    let w,h,d,k = int args[3],int args[4],int args[5],int args[6]
    setWorkers (int args[7])
    match op with
    | _ when scope="oracle" -> oracle dir op w h d k
    | "median16" -> measure<uint16,uint16> dir scope w h d 1 (fun () -> median (k/2))
    | "threshold" -> measure<uint16,byte> dir scope w h d 1 (fun () -> StackChunk.threshold 32767.2)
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
    match args with
    | [|"planar"|] ->
        PlanarTrial.benchmark ()
        0
    | [|"packed";w;h;d;workers;op;radius;route;rounds|] ->
        PackedTrial.execute (int w) (int h) (int d) (int workers) op (uint radius) route (int rounds)
        0
    | [|"cpu";op;side;depth;workers;radius|] ->
        OperatorsAudit.run op (int side) (int depth) (int workers) (uint radius)
        0
    | [|"wide"|] -> Batched.wide(); 0
    | [|"batched"|] -> Batched.run(); 0
    | [|"fft";_;_;_;_;_|] -> Fft.run args; 0
    | _ when args.Length>0 && args[0]="fft" -> invalidArg "args" "Expected fft W H D (full-xy|xy|3d|zarr) rounds."
    | _ -> kernels args
