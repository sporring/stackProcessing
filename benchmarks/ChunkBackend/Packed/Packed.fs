// SPDX-License-Identifier: MPL-2.0
module PackedTrial

open System
open System.Diagnostics
open System.Runtime.InteropServices
open System.Security.Cryptography
open System.Text.Json
open FSharp.Control
open SlimPipeline
open StackCore
module C = StackCore.Chunk
module M = StackBinaryMorphology
module P = StackBinaryMorphology.Packed

// An identity branch needs no second producer. Match by stream position,
// holding each original only until its partner arrives or the sink stops.
let private retainOriginal (stage:Stage<Chunk<byte>,Chunk<byte>>) =
    let apply debug input = asyncSeq {
        let originals = Collections.Generic.Queue<Chunk<byte>>()
        let retain c =
            originals.Enqueue(C.incRef c)
            c
        try
            for filtered in (stage.Build()).Apply debug (AsyncSeq.map retain input) do
                yield originals.Dequeue(), filtered
            if originals.Count<>0 then failwith "Short filter output"
        finally
            for c in originals do C.decRef c
    }
    Stage.fromAsyncSeqWithPipeProfile "trial.retain" apply (stage.Build()).Profile stage.Transition
        stage.CostModel.Memory id

let private filters name radius workers =
    match name with
    | "dilate" -> M.binaryDilateZonohedralParallel radius workers, P.dilateParallel radius workers
    | "erode" -> M.binaryErodeZonohedralParallel radius workers, P.erodeParallel radius workers
    | "open" | "retained" -> M.binaryOpeningZonohedralParallel radius workers, P.openingParallel radius workers
    | "close" -> M.binaryClosingZonohedralParallel radius workers, P.closingParallel radius workers
    | "fork" -> M.binaryWhiteTopHatZonohedralParallel radius workers, P.whiteTopHatParallel radius workers
    | _ -> invalidArg "name" name

let private operation workers name radius packed =
    let bytes,bits = filters name radius workers
    let masks = if packed then P.pack --> bits --> P.unpack else bytes
    if name="retained" then
        retainOriginal masks --> M.binaryDifferenceStage "trial.retainedWhiteTopHat"
    else masks

let private fixture w h depth threshold =
    let mutable state = 0x45678912u
    Array.init (min depth 32) (fun z ->
        let bytes = Array.zeroCreate<byte> (w*h*(if threshold then 2 else 1))
        let words = MemoryMarshal.Cast<byte,uint16>(bytes.AsSpan())
        for i=0 to w*h-1 do
            state <- state * 1664525u + 1013904223u
            let inside = ((i%w+z)/31+(i/w+z)/27+z/13)%2=0
            let v =
                if state%257u=0u then 31001us
                else (if inside then 31001us else 0us) + uint16 ((state >>> 16)%31001u)
            if threshold then words[i] <- v
            else bytes[i] <- if v>=31001us then 1uy else 0uy
        bytes)

let private run (data:byte[][]) w h depth (stage:Stage<Chunk<'T>,Chunk<byte>>) rounds =
    let source () = AsyncSeq.init (int64 depth) (fun z ->
        let src = C.create<'T> (w,h,1UL)
        data[int z % data.Length].AsSpan().CopyTo(src.Bytes.AsSpan(0,src.ByteLength))
        src)
    let trial stop (digest:IncrementalHash option) =
        let pipe = stage.Build()
        C.resetStats()
        let mutable length = 0
        let alloc = GC.GetTotalAllocatedBytes(true)
        let clock = Stopwatch.GetTimestamp()
        let result = pipe.Apply false (source())
        let input = if stop=1 then result |> AsyncSeq.take 1 else result
        let consume (c:Chunk<byte>) =
            try
                length <- length+1
                if c.Size<>(w,h,1UL) || uint64 c.ByteLength<>w*h then failwith "Incorrect byte shape"
                match digest with
                | Some d ->
                    if (C.span c).IndexOfAnyExcept(0uy,1uy)>=0 then failwith "Noncanonical mask"
                    d.AppendData(c.Bytes,0,c.ByteLength)
                | None -> ()
            finally C.decRef c
        if stop=2 then
            use cts = new Threading.CancellationTokenSource()
            let work = input |> AsyncSeq.iter (fun c ->
                consume c
                cts.Cancel())
            try
                Async.RunSynchronously(work,cancellationToken=cts.Token)
                failwith "Cancellation not observed"
            with :? OperationCanceledException when cts.IsCancellationRequested -> ()
        else input |> AsyncSeq.iter consume |> Async.RunSynchronously
        let elapsed = Stopwatch.GetElapsedTime(clock).TotalMilliseconds
        let allocated = GC.GetTotalAllocatedBytes(true)-alloc
        let s = C.stats()
        if length<>(if stop<>0 then 1 else depth) || s.Live<>0L || s.LiveBytes<>0L ||
           s.Created<>s.Released || s.Created+s.IncRef<>s.DecRef then
            failwithf "Output length %d, unbalanced stream %A" length s
        {| ms=elapsed; managed=allocated; peak=s.PeakLiveBytes; reserved=s.PeakRentedBytes
           chunks=s.PeakLive; rentals=s.Created; returns=s.Released |}
    let samples = Array.init rounds (fun _ -> trial 0 None)
    use hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
    let check = trial 0 (Some hash)
    let early = if rounds=0 then Some (trial 1 None) else None
    let cancel = if rounds=0 then Some (trial 2 None) else None
    printfn "%s" (JsonSerializer.Serialize
        {| sha256=Convert.ToHexString(hash.GetHashAndReset()); samples=samples; check=check; early=early; cancel=cancel |})

let execute width height depth workers name radius route rounds =
    if width<1 || height<1 || depth<1 || workers<1 || rounds<0 then invalidArg "dimensions" "Invalid trial"
    let w,h = uint64 width,uint64 height
    let threshold = route="threshold" || route="blocked"
    let data = fixture width height depth threshold
    match route with
    | "byte" | "packed" ->
        run data w h depth (operation workers name radius (route="packed")) rounds
    | "threshold" ->
        run data w h depth (StackChunk.threshold<uint16> 31001. --> operation workers name radius false) rounds
    | "blocked" ->
        let _,bits = filters name radius workers
        run data w h depth (P.threshold 31001. --> bits --> P.unpack) rounds
    | _ -> invalidArg "route" route
