// SPDX-License-Identifier: MPL-2.0
module StackConnectedComponents

open System
open System.IO
open System.Collections.Generic
open System.Threading.Tasks
open FSharp.Control
open SlimPipeline
open StackCore

type private ConnectedComponentChunkWindow =
    { LabelChunks: Chunk<uint32> list
      ObjectCount: uint32 }

let private binaryBackground = 0uy
let private binaryForeground = 1uy

let private validateConnectedComponentsSlice width height (chunk: Chunk<uint8>) =
    let chunkWidth, chunkHeight, chunkDepth = chunk.Size
    if chunkDepth <> 1UL then
        invalidArg "chunk" $"Chunk connected components expects 2D slice chunks with depth 1, got {chunk.Size}."
    if chunkWidth <> uint64 width || chunkHeight <> uint64 height then
        invalidArg "chunk" $"Chunk connected components expects chunks of size {width}x{height}x1, got {chunk.Size}."

let private labelConnectedComponentsSliceSauf3DArrayUf width height (unionFind: DenseUInt32UnionFind) nextLabel (previousLabels: Chunk<uint32> option) (inputChunk: Chunk<uint8>) =
    let outputChunk = Chunk.create<uint32> inputChunk.Size
    try
        let inputSpan = Chunk.span<uint8> inputChunk
        let outputSpan = Chunk.span<uint32> outputChunk
        let mutable nextLabel = nextLabel

        let inline mergeCandidate candidate selected =
            if candidate = 0u then
                selected
            elif selected = 0u then
                candidate
            else
                if selected <> candidate then
                    unionFind.UnionWithoutCompression(selected, candidate)
                selected

        match previousLabels with
        | Some previousChunk ->
            let previousSpan = Chunk.span<uint32> previousChunk
            let mutable y = 0
            while y < height do
                let row = y * width
                let mutable x = 0
                while x < width do
                    let i = row + x
                    if inputSpan[i] <> binaryBackground then
                        let mutable selected = 0u
                        if x > 0 then selected <- mergeCandidate outputSpan[i - 1] selected
                        if y > 0 then selected <- mergeCandidate outputSpan[i - width] selected
                        selected <- mergeCandidate previousSpan[i] selected
                        if selected = 0u then
                            selected <- nextLabel
                            unionFind.Add selected
                            if nextLabel = UInt32.MaxValue then
                                invalidOp "Chunk connected components exhausted UInt32 labels."
                            nextLabel <- nextLabel + 1u
                        outputSpan[i] <- selected
                    else
                        outputSpan[i] <- 0u
                    x <- x + 1
                y <- y + 1
        | None ->
            let mutable y = 0
            while y < height do
                let row = y * width
                let mutable x = 0
                while x < width do
                    let i = row + x
                    if inputSpan[i] <> binaryBackground then
                        let mutable selected = 0u
                        if x > 0 then selected <- mergeCandidate outputSpan[i - 1] selected
                        if y > 0 then selected <- mergeCandidate outputSpan[i - width] selected
                        if selected = 0u then
                            selected <- nextLabel
                            unionFind.Add selected
                            if nextLabel = UInt32.MaxValue then
                                invalidOp "Chunk connected components exhausted UInt32 labels."
                            nextLabel <- nextLabel + 1u
                        outputSpan[i] <- selected
                    else
                        outputSpan[i] <- 0u
                    x <- x + 1
                y <- y + 1

        outputChunk, nextLabel
    with
    | _ ->
        Chunk.decRef outputChunk
        reraise()

let private compactLabelMap (unionFind: DenseUInt32UnionFind) nextLabel =
    if nextLabel > uint32 Int32.MaxValue then
        invalidOp $"Chunk connected components compact relabel requires provisional labels to fit in Int32; got {nextLabel - 1u}."

    let rootCompacts = Array.zeroCreate<uint32> (int nextLabel)
    let labelCompacts = Array.zeroCreate<uint32> (int nextLabel)
    let mutable nextCompact = 1u

    let mutable label = 1u
    while label < nextLabel do
        let root = unionFind.Find label
        let rootIndex = int root
        let mutable compact = rootCompacts[rootIndex]
        if compact = 0u then
            compact <- nextCompact
            rootCompacts[rootIndex] <- compact
            if nextCompact = UInt32.MaxValue then
                invalidOp "Chunk connected components exhausted compact UInt32 labels."
            nextCompact <- nextCompact + 1u
        labelCompacts[int label] <- compact
        label <- label + 1u

    labelCompacts, nextCompact - 1u

let private remapLabels (mapping: uint32[]) offset (chunk: Chunk<uint32>) =
    let labels = Chunk.span<uint32> chunk
    let mutable i = 0
    while i < labels.Length do
        let label = labels[i]
        if label <> 0u then
            labels[i] <- mapping[int (offset + label)]
        i <- i + 1

// Slab-local IDs follow scan order. Only adjacent faces can join two slabs.
type private SlabStitcher() =
    let unionFind = DenseUInt32UnionFind(1024)
    let mutable nextLabel = 1u

    member _.Append(previous: Chunk<uint32> list, previousOffset, slab: ConnectedComponentChunkWindow) =
        if slab.ObjectCount > uint32 Int32.MaxValue - nextLabel then
            invalidOp "Chunk connected components requires global labels to fit in Int32."
        let offset = nextLabel - 1u
        nextLabel <- nextLabel + slab.ObjectCount
        if not previous.IsEmpty then
            let last = List.last previous
            let first = slab.LabelChunks.Head
            if last.Size <> first.Size then
                invalidArg "chunk" "Connected components requires slices of the same size."
            let a = Chunk.span<uint32> last
            let b = Chunk.span<uint32> first
            let mutable i = 0
            while i < a.Length do
                if a[i] <> 0u && b[i] <> 0u then
                    unionFind.UnionWithoutCompression(previousOffset + a[i], offset + b[i])
                i <- i + 1
        offset

    member _.Compact() = compactLabelMap unionFind nextLabel

let private labelConnectedComponentChunkWindow (inputChunks: Chunk<uint8> list) =
    let labels = ResizeArray<Chunk<uint32>>()
    let unionFind = DenseUInt32UnionFind(1024)
    let mutable previousLabels : Chunk<uint32> option = None
    let w, h, _ = inputChunks.Head.Size
    if w > uint64 Int32.MaxValue || h > uint64 Int32.MaxValue then
        invalidArg "chunk" "Chunk connected components dimensions must fit in Int32."
    let width, height = int w, int h
    let mutable nextLabel = 1u

    try
        for inputChunk in inputChunks do
            validateConnectedComponentsSlice width height inputChunk
            let outputChunk, updatedNextLabel =
                labelConnectedComponentsSliceSauf3DArrayUf width height unionFind nextLabel previousLabels inputChunk
            nextLabel <- updatedNextLabel
            labels.Add outputChunk
            previousLabels <- Some outputChunk

        let mapping, objectCount = compactLabelMap unionFind nextLabel
        for c in labels do remapLabels mapping 0u c
        { LabelChunks = labels |> Seq.toList
          ObjectCount = objectCount }
    with
    | _ ->
        for c in labels do Chunk.decRef c
        reraise()

let private stitchConnectedComponentChunkWindows (windows: ConnectedComponentChunkWindow[]) =
    let stitcher = SlabStitcher()
    let offsets = Array.zeroCreate<uint32> windows.Length
    for i in 0 .. windows.Length - 1 do
        offsets[i] <-
            if i = 0 then stitcher.Append([], 0u, windows[i])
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
            let stitcher = SlabStitcher()
            let offsets = ResizeArray<uint32>()
            let mutable retained : Chunk<uint32> list = []
            let mutable offset = 0u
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

    // One byte input slab and two UInt32 slabs at the handoff, excluding
    // data-dependent union-find tables and the file stream buffer.
    let memoryNeed nPixels = nPixels * uint64 windowSize * 9UL
    let profile = Window(uint windowSize, uint windowSize, 0u, 0u, uint windowSize)
    Stage.fromAsyncSeqWithPipeProfile name apply profile (ProfileTransition.create Streaming Streaming)
        (StageMemoryModel.fromSinglePeak Reduce memoryNeed) id
    |> Stage.withSliceCardinality (SlimPipeline.Domain SlimPipeline.SliceDomain.preserve)

let connectedComponentsSauf3DUInt8UInt32ArrayUf () : Stage<Chunk<uint8>, Chunk<uint32>> =
    labelStage "chunkConnectedComponentsSauf3DUInt8UInt32ArrayUf" 8 1

let connectedComponentsSauf3DUInt8UInt32 () : Stage<Chunk<uint8>, Chunk<uint32>> =
    connectedComponentsSauf3DUInt8UInt32ArrayUf ()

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

