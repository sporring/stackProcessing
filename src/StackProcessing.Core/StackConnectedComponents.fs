// SPDX-License-Identifier: MPL-2.0
module StackConnectedComponents

open System
open System.Buffers
open System.IO
open System.Collections.Generic
open System.Threading.Tasks
open FSharp.Control
open SlimPipeline
open StackCore
open ChunkProcessing
open ChunkCore.NativeKernels

type private ConnectedComponentChunkWindow =
    { LabelChunks: Chunk<uint32> list
      ObjectCount: int }

let private validateConnectedComponentsSlice width height (chunk: Chunk<uint8>) =
    let chunkWidth, chunkHeight, chunkDepth = chunk.Size
    if chunkDepth <> 1UL then
        invalidArg "chunk" $"Chunk connected components expects 2D slice chunks with depth 1, got {chunk.Size}."
    if chunkWidth <> uint64 width || chunkHeight <> uint64 height then
        invalidArg "chunk" $"Chunk connected components expects chunks of size {width}x{height}x1, got {chunk.Size}."

// The same rental becomes the lookup table after compaction. Only the
// active prefix, including background, may be merged or compacted.
type private LabelParents(capacity: int) =
    let pool = ArrayPool<uint32>.Shared
    let mutable buffer = pool.Rent(capacity)
    let mutable used = 0
    do buffer[0] <- 0u

    let ensure count =
        if count >= buffer.Length then
            let larger = pool.Rent(Checked.(+) count 1)
            buffer.AsSpan(0, used + 1).CopyTo(larger.AsSpan())
            pool.Return(buffer)
            buffer <- larger

    member _.Scan(shape, input: Chunk<byte>, previous: Chunk<uint32> option, output: Chunk<uint32>) =
        let scan () =
            invoke (fun () ->
                let prev =
                    match previous with
                    | None -> ReadOnlySpan<uint32>.Empty
                    | Some p -> Span<uint32>.op_Implicit (Chunk.span p)
                let mutable count = 0
                let ok = Native.TryLabelPlaneInto(shape, ReadOnlySpan<byte>(input.Bytes,0,input.ByteLength),
                                                  prev, used, buffer.AsSpan(), Chunk.span output, &count)
                struct (ok, count))
        match scan () with
        | struct (true, count) -> used <- count
        | struct (false, required) ->
            // Insufficient capacity leaves both planes and the old prefix untouched.
            ensure required
            let struct (ok, count) = scan ()
            if not ok then invalidOp "Inconsistent ChunkProcessing label workspace requirement."
            used <- count

    member _.Append(previous: Chunk<uint32> list, previousOffset: int, slab: ConnectedComponentChunkWindow) =
        let offset = used
        let total = Checked.(+) used slab.ObjectCount
        ensure total
        buffer.AsSpan(used + 1, total - used).Clear()
        used <- total
        if not previous.IsEmpty then
            let last, first = List.last previous, slab.LabelChunks.Head
            if last.Size <> first.Size then
                invalidArg "chunk" "Connected components requires slices of the same size."
            invoke (fun () ->
                Native.MergeLabelFaces(Span<uint32>.op_Implicit (Chunk.span last), previousOffset,
                                       Span<uint32>.op_Implicit (Chunk.span first), offset, buffer.AsSpan(0, used+1)))
        offset

    member _.Compact() =
        let count = invoke (fun () -> Native.CompactLabels(buffer.AsSpan(0, used+1)))
        ReadOnlyMemory<uint32>(buffer,0,used+1), count

    interface IDisposable with
        member _.Dispose() = pool.Return(buffer)

let private remapLabels (mapping: ReadOnlyMemory<uint32>) offset (chunk: Chunk<uint32>) =
    invoke (fun () -> Native.RemapLabels(Chunk.span chunk, mapping.Span, offset))

let private labelConnectedComponentChunkWindow (inputChunks: Chunk<byte> list) =
    let w,h,_ = inputChunks.Head.Size
    let shape = Shape2(h,w)
    let width, height = Checked.int w, Checked.int h
    // Reserve enough for one plane, not a checkerboard spanning the entire slab.
    use parents = new LabelParents(invoke (fun () -> Native.LabelParentLength(Shape3(1UL,h,w))))
    let labels = ResizeArray<Chunk<uint32>>(inputChunks.Length)
    let mutable previous = None
    try
        for input in inputChunks do
            validateConnectedComponentsSlice width height input
            let output = Chunk.create<uint32> input.Size
            labels.Add output
            parents.Scan(shape, input, previous, output)
            previous <- Some output
        let mapping, count = parents.Compact()
        for c in labels do remapLabels mapping 0 c
        { LabelChunks = List.ofSeq labels; ObjectCount = count }
    with _ ->
        for c in labels do Chunk.decRef c
        reraise()

let private initialJoinCapacity = 1024

let private stitchConnectedComponentChunkWindows (windows: ConnectedComponentChunkWindow[]) =
    use stitcher = new LabelParents(initialJoinCapacity)
    let offsets = Array.zeroCreate<int> windows.Length
    for i in 0 .. windows.Length - 1 do
        offsets[i] <-
            if i = 0 then stitcher.Append([], 0, windows[i])
            else stitcher.Append(windows[i-1].LabelChunks, offsets[i-1], windows[i])
    let mapping, count = stitcher.Compact()
    for i in 0 .. windows.Length - 1 do
        for c in windows[i].LabelChunks do remapLabels mapping offsets[i] c
    count

let private splitChunkWindow workers (inputChunks: Chunk<uint8> list) =
    let count = inputChunks.Length
    let partitions = min workers count
    let baseSize = count / partitions
    let remainder = count % partitions
    let pieces = ResizeArray<Chunk<uint8> list>(partitions)
    let mutable remaining = inputChunks

    for partition in 0 .. partitions - 1 do
        let size = baseSize + if partition < remainder then 1 else 0
        let piece = remaining |> List.take size
        pieces.Add piece
        remaining <- remaining |> List.skip size

    pieces

let private releaseConnectedComponentChunkWindow (window: ConnectedComponentChunkWindow) =
    for chunk in window.LabelChunks do
        Chunk.decRef chunk

let private labelConnectedComponentChunkWindowParallel workers (inputChunks: Chunk<uint8> list) =
    if workers <= 1 || inputChunks.Length <= 1 then
        labelConnectedComponentChunkWindow inputChunks
    else
        let pieces = splitChunkWindow workers inputChunks
        let results = Array.zeroCreate<ConnectedComponentChunkWindow> pieces.Count

        try
            Parallel.For(
                0,
                pieces.Count,
                fun i ->
                    results[i] <- labelConnectedComponentChunkWindow pieces[i])
            |> ignore

            let objectCount = stitchConnectedComponentChunkWindows results
            let labels =
                results
                |> Seq.collect (fun window -> window.LabelChunks)
                |> Seq.toList

            { LabelChunks = labels
              ObjectCount = objectCount }
        with
        | _ ->
            for window in results do
                if not (isNull (box window)) then
                    releaseConnectedComponentChunkWindow window
            reraise()

let private openLabelFile () =
    let options = FileStreamOptions(Mode=FileMode.CreateNew, Access=FileAccess.ReadWrite,
                                    Share=FileShare.None, BufferSize=65536,
                                    Options=(FileOptions.DeleteOnClose ||| FileOptions.SequentialScan))
    if not (OperatingSystem.IsWindows()) then
        options.UnixCreateMode <- Nullable(UnixFileMode.UserRead ||| UnixFileMode.UserWrite)
    new FileStream(Path.Combine(Path.GetTempPath(), Path.GetRandomFileName()), options)

let private readLabels (file: FileStream) size mapping offset =
    let chunk = Chunk.create<uint32> size
    try
        file.ReadExactly(chunk.Bytes, 0, chunk.ByteLength)
        remapLabels mapping offset chunk
        chunk
    with _ ->
        Chunk.decRef chunk
        reraise()

let private labelStage name windowSize workers : Stage<Chunk<uint8>, Chunk<uint32>> =
    let apply _debug (input: AsyncSeq<Chunk<uint8>>) =
        asyncSeq {
            let pending = ResizeArray<Chunk<uint8>>()
            use stitcher = new LabelParents(initialJoinCapacity)
            let offsets = ResizeArray<int>()
            let mutable retained : Chunk<uint32> list = []
            let mutable offset = 0
            let mutable spool : FileStream option = None

            let releasePending () =
                for c in pending do Chunk.decRef c
                pending.Clear()

            // Workers borrow inputs. The stage also owns inputs of jobs that never started.
            let finishSlab () =
                let slab =
                    try labelConnectedComponentChunkWindowParallel workers (Seq.toList pending)
                    finally releasePending ()
                try
                    let nextOffset = stitcher.Append(retained, offset, slab)
                    if not retained.IsEmpty then
                        // A late bridge may change any earlier ID. Spool full slabs only;
                        // a single slab needs neither a temp file nor a second remap.
                        if spool.IsNone then spool <- Some (openLabelFile ())
                        let file = spool.Value
                        for c in retained do file.Write(c.Bytes, 0, c.ByteLength)
                        offsets.Add offset
                        for c in retained do Chunk.decRef c
                    retained <- slab.LabelChunks
                    offset <- nextOffset
                with _ ->
                    releaseConnectedComponentChunkWindow slab
                    reraise()

            try
                for c in input do
                    pending.Add c
                    if pending.Count = windowSize then finishSlab ()
                if pending.Count > 0 then finishSlab ()

                match spool with
                | Some file ->
                    let mapping, _ = stitcher.Compact()
                    let size = retained.Head.Size
                    file.Position <- 0L
                    for baseOffset in offsets do
                        for _ in 1 .. windowSize do
                            yield readLabels file size mapping baseOffset
                    for c in retained do remapLabels mapping offset c
                | None -> ()

                while not retained.IsEmpty do
                    let c = retained.Head
                    retained <- retained.Tail
                    yield c
            finally
                releasePending ()
                for c in retained do Chunk.decRef c
                spool |> Option.iter (fun file -> file.Dispose())
        }

    // The global table overlaps either the workers or their join. Further
    // parent growth depends on fragmentation, not just the window depth.
    let memoryNeed nPixels =
        let starts = (nPixels + 1UL) / 2UL
        let slots = Numerics.BitOperations.RoundUpToPowerOf2(max 16UL (starts + 1UL))
        let active = min workers windowSize
        let join = uint64 initialJoinCapacity
        let local = max (slots * uint64 active) (if active > 1 then join else 0UL)
        nPixels * uint64 windowSize * 9UL + (join + local) * uint64 sizeof<uint32>
    let profile = Window(uint windowSize, uint windowSize, 0u, 0u, uint windowSize)
    Stage.fromAsyncSeqWithPipeProfile name apply profile (ProfileTransition.create Streaming Streaming)
        (StageMemoryModel.fromSinglePeak Reduce memoryNeed) id
    |> Stage.withSliceCardinality (SlimPipeline.Domain SlimPipeline.SliceDomain.preserve)
    |> KernelBackend.checkedStage

let connectedComponentsSauf3DUInt8UInt32 () : Stage<Chunk<uint8>, Chunk<uint32>> =
    labelStage "chunkConnectedComponentsSauf3DUInt8UInt32" 8 1

let connectedComponentsSauf3DUInt8UInt32ParallelCollect windowSize workers : Stage<Chunk<uint8>, Chunk<uint32>> =
    if windowSize < 1 then
        invalidArg "windowSize" $"Chunk connected components parallelCollect expects positive window size, got {windowSize}."
    if workers < 1 then
        invalidArg "workers" $"Chunk connected components parallelCollect expects at least one worker, got {workers}."

    let name = $"chunkConnectedComponentsSauf3DUInt8UInt32.slabWindow.window{windowSize}.workers{workers}"

    labelStage name windowSize workers

let connectedComponentsSauf3DUInt8 () : Stage<Chunk<uint8>, Chunk<uint64>> =
    connectedComponentsSauf3DUInt8UInt32 ()
    --> Stage.map
            "chunkConnectedComponentsSauf3DUInt8.widenUInt64"
            (fun _ chunk ->
                try
                    Chunk.map uint64 chunk
                finally
                    Chunk.decRef chunk)
            (fun nPixels -> nPixels * uint64 sizeof<uint64>)
            id
    |> Stage.withSliceCardinality (SlimPipeline.Domain SlimPipeline.SliceDomain.preserve)

