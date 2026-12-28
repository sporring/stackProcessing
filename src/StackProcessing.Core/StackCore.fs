// SPDX-License-Identifier: MPL-2.0
module StackCore

open SlimPipeline
open System
open System.Collections.Generic
open FSharp.Control
open System.Runtime.InteropServices

module ChunkPrimitive = Chunk

type Stage<'S,'T> = SlimPipeline.Stage<'S,'T>
type Profile = SlimPipeline.Profile
type ProfileTransition = SlimPipeline.ProfileTransition
type ResourceOps<'T> = SlimPipeline.ResourceOps<'T>
type Window<'T> = SlimPipeline.Window<'T>

type ChunkLayout = ChunkPrimitive.ChunkLayout
type ChunkIndex = ChunkPrimitive.ChunkIndex
type Chunk<'T when 'T: equality> = ChunkPrimitive.Chunk<'T>
/// Logical pixel dimensions are distinct from the pooled storage's row pitch.
type PackedMask internal (width:uint64, words:Chunk<uint64>) =
    member internal _.Words = words
    member _.Size = let _,h,d = words.Size in width,h,d
    member _.Index = words.Index
    member _.SourceDepth = words.SourceDepth
    member _.ByteLength = words.ByteLength
    interface IDisposable with member _.Dispose() = ChunkPrimitive.decRef words
type LocatedChunk<'T when 'T: equality> = ChunkPrimitive.LocatedChunk<'T>
type EncodedLocatedChunk = ChunkPrimitive.EncodedLocatedChunk
type VectorChunk<'T when 'T: equality> = ChunkPrimitive.VectorChunk<'T>
type SpectralLayout = ChunkPrimitive.SpectralLayout
type SpectralChunk = ChunkPrimitive.SpectralChunk
type ChunkStats = ChunkPrimitive.ChunkStats

type HistogramBinning =
    | FixedEdges of firstLeftEdge: float * lastLeftEdge: float * bins: uint32

type internal IHistogramCounts =
    abstract CountsMap: obj

type Histogram<'T when 'T: comparison> =
    { Counts: Map<'T, uint64>
      Binning: HistogramBinning option }
    interface IHistogramCounts with
        member h.CountsMap = box h.Counts

type VectorizedMatrix =
    { Rows: uint
      Columns: uint
      Values: float list }

type ImageStats =
    { NumPixels: uint64
      Mean: float
      Std: float
      Min: float
      Max: float
      Sum: float
      Var: float }

type NumberStats<'T when 'T: comparison> =
    { Count: uint64
      Mean: float
      Variance: float
      Minimum: 'T
      Maximum: 'T }

module Histogram =
    let ofMap counts =
        { Counts = counts
          Binning = None }

    let withFixedEdges firstLeftEdge lastLeftEdge bins counts =
        { Counts = counts
          Binning = Some(FixedEdges(firstLeftEdge, lastLeftEdge, bins)) }

let histogram<'T when 'T: equality and 'T: comparison> () : Stage<'T list, Histogram<'T>> =
    let addToHistogram (counts: Dictionary<'T, uint64>) value =
        match counts.TryGetValue value with
        | true, count -> counts[value] <- count + 1UL
        | false, _ -> counts[value] <- 1UL

    let addListInto counts values =
        values |> List.iter (addToHistogram counts)
        counts

    let reducer (_debug: bool) (input: AsyncSeq<'T list>) =
        async {
            let counts = Dictionary<'T, uint64>()
            for values in input do
                addListInto counts values |> ignore

            let map =
                counts
                |> Seq.map (fun pair -> pair.Key, pair.Value)
                |> Map.ofSeq

            return Histogram.ofMap map
        }

    Stage.reduce "histogram" reducer Streaming (fun _ -> 0UL) (fun _ -> 1UL)

let histogramDense () : Stage<uint8 list, Histogram<uint8>> =
    let toMap (counts: uint64 array) =
        seq {
            for index in 0 .. counts.Length - 1 do
                let count = counts[index]
                if count <> 0UL then
                    uint8 index, count
        }
        |> Map.ofSeq

    let reducer (_debug: bool) (input: AsyncSeq<uint8 list>) =
        async {
            let counts = Array.zeroCreate<uint64> 256
            for values in input do
                for value in values do
                    counts[int value] <- counts[int value] + 1UL
            return Histogram.ofMap (toMap counts)
        }

    Stage.reduce "histogramDense" reducer Streaming (fun _ -> 0UL) (fun _ -> 1UL)

let private zeroNumberStats<'T when 'T: comparison> =
    { Count = 0UL
      Mean = 0.0
      Variance = 0.0
      Minimum = Unchecked.defaultof<'T>
      Maximum = Unchecked.defaultof<'T> }

let private addNumberToStats (count, mean, m2, minimum: 'T option, maximum: 'T option) (value: 'T) =
    let count' = count + 1UL
    let x = Convert.ToDouble value
    let delta = x - mean
    let mean' = mean + delta / float count'
    let delta2 = x - mean'
    let minimum' =
        match minimum with
        | Some current -> min current value
        | None -> value
    let maximum' =
        match maximum with
        | Some current -> max current value
        | None -> value
    count', mean', m2 + delta * delta2, Some minimum', Some maximum'

let stats<'T when 'T: comparison> () : Stage<'T list, NumberStats<'T>> =
    let reducer (_debug: bool) (input: AsyncSeq<'T list>) =
        async {
            let! count, mean, m2, minimum, maximum =
                input
                |> AsyncSeq.fold
                    (fun state values -> values |> List.fold addNumberToStats state)
                    (0UL, 0.0, 0.0, None, None)

            if count = 0UL then
                return zeroNumberStats<'T>
            else
                return
                    { Count = count
                      Mean = mean
                      Variance = if count > 1UL then m2 / float (count - 1UL) else 0.0
                      Minimum = minimum.Value
                      Maximum = maximum.Value }
        }

    Stage.reduce "stats" reducer Streaming (fun _ -> 0UL) (fun _ -> 1UL)

module Chunk =
    let create<'T when 'T: equality> = ChunkPrimitive.create<'T>
    let withIndex = ChunkPrimitive.withIndex
    let withSourceDepth = ChunkPrimitive.withSourceDepth
    let withIndexOption = ChunkPrimitive.withIndexOption
    let withSameIndex = ChunkPrimitive.withSameIndex
    let setDebugLevel = ChunkPrimitive.ChunkStats.setDebugLevel
    let resetStats = ChunkPrimitive.ChunkStats.reset
    let stats = ChunkPrimitive.ChunkStats.snapshot
    let formatStats = ChunkPrimitive.ChunkStats.format
    let span<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (chunk: Chunk<'T>) =
        ChunkPrimitive.span<'T> chunk
    let incRef = ChunkPrimitive.incRef
    let decRef = ChunkPrimitive.decRef
    let incRefVector = ChunkPrimitive.incRefVector
    let decRefVector = ChunkPrimitive.decRefVector
    let vectorComponentCount = ChunkPrimitive.vectorComponentCount
    let toChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> = ChunkPrimitive.toChunk<'T>
    let ofChunk = ChunkPrimitive.ofChunk
    let toVectorImage<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> = ChunkPrimitive.toVectorImage<'T>
    let vectorElement<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> = ChunkPrimitive.vectorElement<'T>
    let appendVectorElement<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> = ChunkPrimitive.appendVectorElement<'T>
    let mapVectorElements = ChunkPrimitive.mapVectorElements
    let vectorDot = ChunkPrimitive.vectorDot
    let vectorMagnitude = ChunkPrimitive.vectorMagnitude
    let vectorCross3D = ChunkCore.NativeKernels.cross3D
    let vectorAngleTo = ChunkPrimitive.vectorAngleTo
    let mapVectorElementsFloat32 = ChunkPrimitive.mapVectorElementsFloat32
    let vectorDotFloat32 = ChunkPrimitive.vectorDotFloat32
    let vectorMagnitudeFloat32 = ChunkPrimitive.vectorMagnitudeFloat32
    let vectorMagnitudeSquaredFloat32 = ChunkPrimitive.vectorMagnitudeSquaredFloat32
    let vectorAngleToFloat32 = ChunkPrimitive.vectorAngleToFloat32
    let inline toIndex width height x y z = ChunkPrimitive.toIndex width height x y z
    let inline ofIndex width height index = ChunkPrimitive.ofIndex width height index
    let iter f chunk = ChunkPrimitive.iter f chunk
    let iteri f chunk = ChunkPrimitive.iteri f chunk
    let mapInto f input output = ChunkPrimitive.mapInto f input output
    let map f chunk = ChunkPrimitive.map f chunk
    let mapi f chunk = ChunkPrimitive.mapi f chunk
    let fold folder state chunk = ChunkPrimitive.fold folder state chunk
    let foldi folder state chunk = ChunkPrimitive.foldi folder state chunk

type Point2D =
    { X: float
      Y: float }

type Polygon2D = Point2D list

let (>=>) = Plan.(>=>)
let (-->) = Stage.(-->)
let (>>=>) = Plan.(>>=>)
let (>>=>>) = Plan.(>>=>>)
let teeFst = Stage.teeFst
let teeSnd = Stage.teeSnd

let identityStage name =
    Stage.map name (fun _ value -> value) id id

let map f = Stage.map "map" f id id
let flattenList () = Stage.flatten "flatten"

let mapWindow (name: string) (f: bool -> Window<'T> -> 'S) memoryNeed elementTransformation =
    Stage.map name (fun debug (window: Window<'T>) -> f debug window) memoryNeed elementTransformation

let mapWindowItems (name: string) (f: bool -> 'T list -> 'S) memoryNeed elementTransformation =
    Stage.map name (fun debug (window: Window<'T>) -> f debug window.Items) memoryNeed elementTransformation

let windowSkipTakeMReleaseAfterWithMemory outputStart outputCount releaseItem memoryNeed : Stage<Window<'T>, 'T list> =
    let mapper (_debug: bool) (window: Window<'T>) =
        let emitStart, emitCount = window.EmitRange
        let requestedEnd = outputStart + outputCount
        let emitEnd = emitStart + emitCount
        let effectiveStart = max outputStart emitStart
        let effectiveEnd = min requestedEnd emitEnd
        let effectiveCount = if effectiveEnd > effectiveStart then effectiveEnd - effectiveStart else 0u

        if effectiveCount = 0u || int effectiveStart >= window.Items.Length then
            window.Items |> List.iter releaseItem
            []
        else
            let selected =
                window.Items
                |> List.skip (int effectiveStart)
                |> List.take (min (int effectiveCount) (max 0 (window.Items.Length - int effectiveStart)))

            window.Items
            |> List.filter (fun item ->
                selected
                |> List.exists (fun selectedItem -> Object.ReferenceEquals(box selectedItem, box item))
                |> not)
            |> List.iter releaseItem

            selected

    Stage.map "windowSkipTakeM" mapper memoryNeed id

let windowSkipTakeMReleaseAfter outputStart outputCount releaseItem : Stage<Window<'T>, 'T list> =
    let memoryNeed nElements = nElements * uint64 (max 1u outputCount)
    windowSkipTakeMReleaseAfterWithMemory outputStart outputCount releaseItem memoryNeed

let windowSkipTakeM outputStart outputCount : Stage<Window<'T>, 'T list> =
    windowSkipTakeMReleaseAfter outputStart outputCount ignore

let windowItems () : Stage<Window<'T>, 'T list> =
    Stage.map "windowItems" (fun _ (window: Window<'T>) -> window.Items) id id

let zeroMaker (_index: int) (_example: 'T) : 'T =
    Unchecked.defaultof<'T>

let inline flatIndex2 width x y =
    y * width + x

let inline flatIndex3 width height x y z =
    (z * height + y) * width + x

let window windowSize pad stride =
    Stage.window "window" windowSize pad zeroMaker stride

let flatten () = Stage.flattenWindow "flatten"

let chunkResourceOps<'T when 'T: equality> : ResourceOps<Chunk<'T>> =
    { Retain = fun chunk -> Chunk.incRef chunk |> ignore
      Release = Chunk.decRef
      MemoryOf = fun chunk -> Some(uint64 chunk.ByteLength) }

let private unsupportedFanoutResource value =
    let typeName =
        if isNull value then
            "<null>"
        else
            value.GetType().FullName

    invalidOp $"StackProcessing fan-out does not know how to retain/release resource value of type {typeName}."

let private chunkResourceOpsBoxed<'S> : ResourceOps<'S> =
    let retain (value: 'S) =
        match box value with
        | :? Chunk<bool> as chunk -> Chunk.incRef chunk |> ignore
        | :? Chunk<byte> as chunk -> Chunk.incRef chunk |> ignore
        | :? Chunk<sbyte> as chunk -> Chunk.incRef chunk |> ignore
        | :? Chunk<uint16> as chunk -> Chunk.incRef chunk |> ignore
        | :? Chunk<int16> as chunk -> Chunk.incRef chunk |> ignore
        | :? Chunk<uint32> as chunk -> Chunk.incRef chunk |> ignore
        | :? Chunk<int32> as chunk -> Chunk.incRef chunk |> ignore
        | :? Chunk<uint64> as chunk -> Chunk.incRef chunk |> ignore
        | :? Chunk<int64> as chunk -> Chunk.incRef chunk |> ignore
        | :? Chunk<float32> as chunk -> Chunk.incRef chunk |> ignore
        | :? Chunk<float> as chunk -> Chunk.incRef chunk |> ignore
        | value -> unsupportedFanoutResource value

    let release (value: 'S) =
        match box value with
        | :? Chunk<bool> as chunk -> Chunk.decRef chunk
        | :? Chunk<byte> as chunk -> Chunk.decRef chunk
        | :? Chunk<sbyte> as chunk -> Chunk.decRef chunk
        | :? Chunk<uint16> as chunk -> Chunk.decRef chunk
        | :? Chunk<int16> as chunk -> Chunk.decRef chunk
        | :? Chunk<uint32> as chunk -> Chunk.decRef chunk
        | :? Chunk<int32> as chunk -> Chunk.decRef chunk
        | :? Chunk<uint64> as chunk -> Chunk.decRef chunk
        | :? Chunk<int64> as chunk -> Chunk.decRef chunk
        | :? Chunk<float32> as chunk -> Chunk.decRef chunk
        | :? Chunk<float> as chunk -> Chunk.decRef chunk
        | value -> unsupportedFanoutResource value

    let memoryOf (value: 'S) =
        match box value with
        | :? Chunk<bool> as chunk -> Some(uint64 chunk.ByteLength)
        | :? Chunk<byte> as chunk -> Some(uint64 chunk.ByteLength)
        | :? Chunk<sbyte> as chunk -> Some(uint64 chunk.ByteLength)
        | :? Chunk<uint16> as chunk -> Some(uint64 chunk.ByteLength)
        | :? Chunk<int16> as chunk -> Some(uint64 chunk.ByteLength)
        | :? Chunk<uint32> as chunk -> Some(uint64 chunk.ByteLength)
        | :? Chunk<int32> as chunk -> Some(uint64 chunk.ByteLength)
        | :? Chunk<uint64> as chunk -> Some(uint64 chunk.ByteLength)
        | :? Chunk<int64> as chunk -> Some(uint64 chunk.ByteLength)
        | :? Chunk<float32> as chunk -> Some(uint64 chunk.ByteLength)
        | :? Chunk<float> as chunk -> Some(uint64 chunk.ByteLength)
        | value -> unsupportedFanoutResource value

    { Retain = retain
      Release = release
      MemoryOf = memoryOf }

let private vectorChunkResourceOpsBoxed<'S> : ResourceOps<'S> =
    let retain (value: 'S) =
        match box value with
        | :? VectorChunk<bool> as vector -> Chunk.incRefVector vector |> ignore
        | :? VectorChunk<byte> as vector -> Chunk.incRefVector vector |> ignore
        | :? VectorChunk<sbyte> as vector -> Chunk.incRefVector vector |> ignore
        | :? VectorChunk<uint16> as vector -> Chunk.incRefVector vector |> ignore
        | :? VectorChunk<int16> as vector -> Chunk.incRefVector vector |> ignore
        | :? VectorChunk<uint32> as vector -> Chunk.incRefVector vector |> ignore
        | :? VectorChunk<int32> as vector -> Chunk.incRefVector vector |> ignore
        | :? VectorChunk<uint64> as vector -> Chunk.incRefVector vector |> ignore
        | :? VectorChunk<int64> as vector -> Chunk.incRefVector vector |> ignore
        | :? VectorChunk<float32> as vector -> Chunk.incRefVector vector |> ignore
        | :? VectorChunk<float> as vector -> Chunk.incRefVector vector |> ignore
        | value -> unsupportedFanoutResource value

    let release (value: 'S) =
        match box value with
        | :? VectorChunk<bool> as vector -> Chunk.decRefVector vector
        | :? VectorChunk<byte> as vector -> Chunk.decRefVector vector
        | :? VectorChunk<sbyte> as vector -> Chunk.decRefVector vector
        | :? VectorChunk<uint16> as vector -> Chunk.decRefVector vector
        | :? VectorChunk<int16> as vector -> Chunk.decRefVector vector
        | :? VectorChunk<uint32> as vector -> Chunk.decRefVector vector
        | :? VectorChunk<int32> as vector -> Chunk.decRefVector vector
        | :? VectorChunk<uint64> as vector -> Chunk.decRefVector vector
        | :? VectorChunk<int64> as vector -> Chunk.decRefVector vector
        | :? VectorChunk<float32> as vector -> Chunk.decRefVector vector
        | :? VectorChunk<float> as vector -> Chunk.decRefVector vector
        | value -> unsupportedFanoutResource value

    let memoryOf (value: 'S) =
        match box value with
        | :? VectorChunk<bool> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | :? VectorChunk<byte> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | :? VectorChunk<sbyte> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | :? VectorChunk<uint16> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | :? VectorChunk<int16> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | :? VectorChunk<uint32> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | :? VectorChunk<int32> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | :? VectorChunk<uint64> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | :? VectorChunk<int64> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | :? VectorChunk<float32> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | :? VectorChunk<float> as vector -> Some(vector.Components |> Array.sumBy (fun chunk -> uint64 chunk.ByteLength))
        | value -> unsupportedFanoutResource value

    { Retain = retain
      Release = release
      MemoryOf = memoryOf }

let private fanoutResourceOps<'S> () : ResourceOps<'S> option =
    let valueType = typeof<'S>

    if valueType = typeof<PackedMask> then
        let words (x:'S) = (unbox<PackedMask> (box x)).Words
        Some { Retain = fun x -> Chunk.incRef (words x) |> ignore
               Release = words >> Chunk.decRef
               MemoryOf = fun x -> Some (uint64 (words x).ByteLength) }
    else
    if valueType.IsGenericType then
        let genericType = valueType.GetGenericTypeDefinition()

        if genericType = typedefof<Chunk<_>> then
            Some chunkResourceOpsBoxed<'S>
        elif genericType = typedefof<VectorChunk<_>> then
            Some vectorChunkResourceOpsBoxed<'S>
        else
            None
    else
        None

// Coordinates belong to this stream, not to the source file's possibly sparse Index.
type internal PlaneRegion = ChunkCore.NativeKernels.PlaneRegion

// Work in logical Z, but retain and publish whole owners. A worker only
// borrows the active intervals needed for one invocation, never a slab copy.
let internal filterOwners name before after workers profile memoryNeed
    (storage:'S -> Chunk<'T>) (shape:'S -> uint64*uint64*uint64)
    (allocate:'S -> 'S) range
    (write:uint64 -> PlaneRegion -> ArraySegment<ChunkProcessing.Plane> -> Chunk<'T> -> int -> unit) =
    if workers < 1 then invalidArg "workers" "Expected positive worker count."
    let release = storage >> Chunk.decRef
    let apply debug (input:AsyncSeq<'S>) = asyncSeq {
        let pending = ResizeArray<struct(uint64*uint64*'S)>()
        let mutable cursor = 0
        let mutable received = 0UL
        let mutable width = 0UL
        let mutable height = 0UL
        let mutable length = 0
        let results = Array.zeroCreate<'S> workers
        let mutable allocated = 0
        let mutable handedOff = 0
        let tables = Array.init workers (fun _ -> Array.empty<ChunkProcessing.Plane>)

        let processBatch count planes =
            let struct (start,_,_) = pending[cursor]
            let active = min workers planes
            let run worker =
                let mutable owner = cursor
                let mutable firstInput = 0
                let mutable table = tables[worker]
                let mutable used = 0
                try
                    for i in worker .. active .. planes-1 do
                        let z = start + uint64 i
                        while (let struct (_,stop,_) = pending[owner] in stop <= z) do owner <- owner+1
                        let struct (origin,_,_) = pending[owner]
                        let struct (first,n) = range received z
                        while (let struct (_,stop,_) = pending[firstInput] in stop <= first) do firstInput <- firstInput+1
                        if table.Length < n then
                            let capacity = min (uint64 before + 1UL + uint64 after) received
                            table <- Array.zeroCreate (int capacity)
                            tables[worker] <- table
                        used <- max used n
                        let mutable source = firstInput
                        for j = 0 to n-1 do
                            let plane = first + uint64 j
                            let struct (_,stop,_) = pending[source]
                            if stop <= plane then source <- source+1
                            let struct (baseZ,_,item) = pending[source]
                            table[j] <- ChunkCore.NativeKernels.borrowAt plane (storage item) length (plane-baseZ)
                        let dst = storage results[owner-cursor]
                        let region : PlaneRegion = {Depth=received; Z=z; First=first}
                        ChunkCore.NativeKernels.invoke (fun () ->
                            write width region (ArraySegment(table,0,n)) dst (int (z-origin)))
                finally Array.Clear(table,0,used)
            handedOff <- 0
            for i = 0 to count-1 do
                let struct (_,_,item) = pending[cursor+i]
                results[i] <- allocate item
                allocated <- allocated+1
            if active = 1 then run 0
            else System.Threading.Tasks.Parallel.For(0,active,Action<int> run) |> ignore
            cursor <- cursor + count

        let admit item =
            try
                let w,h,d = shape item
                let bytes = ChunkCore.NativeKernels.planeBytes (storage item)
                if received=0UL then
                    width <- w
                    height <- h
                    length <- bytes
                if w<>width || h<>height || bytes<>length || d=0UL then
                    invalidArg "chunk" $"{name} requires matching XY planes."
                let stop = Checked.(+) received d
                pending.Add(struct(received,stop,item))
                received <- stop
            with _ ->
                release item
                reraise()

        // Keep the batch scans synchronous. Running these loops as asyncSeq
        // steps allocates a continuation for every queue and halo operation.
        let emit eof = seq {
            let mutable ready = true
            while ready && cursor < pending.Count do
                let struct (start,_,_) = pending[cursor]
                let mutable count = 0
                let mutable stop = start
                while cursor+count < pending.Count && stop-start < uint64 workers do
                    let struct (_,finish,_) = pending[cursor+count]
                    stop <- finish
                    count <- count+1
                ready <- eof || (stop-start >= uint64 workers && received-stop >= uint64 after)
                if ready then
                    if debug && DebugLevel.current() >= 3u then
                        printfn $"[{name}] Processing {stop-start} planes from {count} owners"
                    processBatch count (Checked.int (stop-start))
                    let keep = if eof && stop=received then stop else stop - min stop (uint64 before)
                    let mutable drop = 0
                    while drop < cursor && (let struct (_,finish,_) = pending[drop] in finish <= keep) do
                        let struct (_,_,item) = pending[drop]
                        release item
                        drop <- drop+1
                    pending.RemoveRange(0,drop)
                    cursor <- cursor-drop
                    for i = 0 to count-1 do
                        let item = results[i]
                        results[i] <- Unchecked.defaultof<'S>
                        handedOff <- i+1
                        yield item
                    allocated <- 0
        }

        try
            for item in input do
                admit item
                let struct (start,_,_) = pending[cursor]
                if received-start >= uint64 workers + uint64 after then
                    for output in emit false do yield output
            for output in emit true do yield output
        finally
            for i = handedOff to allocated-1 do release results[i]
            for struct (_,_,item) in pending do release item
    }
    Stage.fromAsyncSeqWithPipeProfile name apply profile (ProfileTransition.create Streaming Streaming)
        (StageMemoryModel.fromSinglePeak Map memoryNeed) id

let internal filterChunks name radius workers indexed write memoryNeed =
    if radius < 0 then invalidArg "radius" "Expected non-negative radius."
    let range depth z =
        let first = z - min z (uint64 radius)
        let stop = z + min (depth-z) (uint64 radius+1UL)
        struct(first,Checked.int (stop-first))
    let allocate (c:Chunk<'T>) =
        let dst = Chunk.create<'T> c.Size
        if indexed then Chunk.withSameIndex c dst else dst
    // At most workers owners for the batch, then radius more for the right halo.
    let profile = Window(uint workers + uint radius,1u,0u,0u,uint workers)
    filterOwners name radius radius workers profile memoryNeed id (fun c -> c.Size)
        allocate range (fun _ -> write)


// Workers borrow from one queue. No worker releases an input; after the join
// the queue drops precisely the prefix that the next batch cannot reference.
let internal parallelCollectPlanes name (radius:int) (workers:int)
    (releaseInput:'S -> unit) (releaseOutput:'T -> unit)
    (compute:PlaneRegion -> 'S[] -> 'T) memoryNeed : Stage<'S,'T> =
    if radius < 0 || workers < 1 then invalidArg "workers" "Invalid radius or worker count."
    let r = uint64 radius
    let apply debug (input:AsyncSeq<'S>) = asyncSeq {
        let arrivals = AsyncSeq.append (AsyncSeq.map ValueSome input) (AsyncSeq.singleton ValueNone)
        let pending = ResizeArray<'S>()
        let mutable first = 0UL
        let mutable next = 0UL
        let mutable received = 0UL
        let results = Array.zeroCreate<'T> workers
        let ready = Array.zeroCreate<bool> workers
        try
            for arrival in arrivals do
                match arrival with
                | ValueSome item ->
                    pending.Add item
                    received <- Checked.(+) received 1UL
                | ValueNone -> ()
                // The sentinel flushes the remaining partial windows after EOF.
                while next < received && (ValueOption.isNone arrival || received-next >= uint64 workers+r) do
                    let count = int (min (uint64 workers) (received-next))

                    if debug && DebugLevel.current() >= 3u then
                        printfn $"[{name}] Processing batch of {count} clipped windows"
                    let run i =
                        let z = next + uint64 i
                        let start = max z r - r
                        // Before EOF the received prefix includes the complete right halo.
                        let stop = z + min (received-z) (r+1UL)
                        let items = Array.init (int (stop-start)) (fun j -> pending[int (start-first)+j])
                        results[i] <- compute ({Depth=received; Z=z; First=start}:PlaneRegion) items
                        ready[i] <- true
                    if count = 1 then run 0
                    else System.Threading.Tasks.Parallel.For(0,count,Action<int> run) |> ignore
                    next <- next + uint64 count
                    let expired =
                        if ValueOption.isNone arrival && next = received then pending.Count
                        else int (max next r - r - first)
                    for i = 0 to expired-1 do releaseInput pending[i]
                    pending.RemoveRange(0,expired)
                    first <- first + uint64 expired
                    for i = 0 to count-1 do
                        let output = results[i]
                        results[i] <- Unchecked.defaultof<'T>
                        ready[i] <- false
                        yield output
        finally
            for i = 0 to workers-1 do
                if ready[i] then releaseOutput results[i]
            for item in pending do releaseInput item
    }
    Stage.fromAsyncSeq name apply (ProfileTransition.create Streaming Streaming)
        (StageMemoryModel.fromSinglePeak Map memoryNeed) id

let parallelCollectWithResourceWindow<'S, 'T>
    name
    windowSize
    batchSize
    stride
    pad
    zeroMaker
    mapper
    memoryNeed
    elementTransformation
    : Stage<'S, 'T> =
    match fanoutResourceOps<'S>() with
    | None ->
        Stage.parallelCollect name windowSize batchSize stride pad zeroMaker mapper memoryNeed elementTransformation
    | Some ops ->
        if windowSize < 1 || batchSize < 1 || stride < 1 || pad < 0 then
            invalidArg "windowSize" "Expected positive window, batch and stride and nonnegative padding."
        let releaseOutput =
            match fanoutResourceOps<'T>() with
            | Some outputs -> outputs.Release
            | None -> ignore

        let processBatch debug (pending: ResizeArray<'S>) (batch: Window<'S>[]) =
            if debug && batchSize > 1 && DebugLevel.current() >= 3u then
                printfn $"[{name}] Processing batch of {batch.Length} windows"

            // Mappers own their release prefixes. Reserve each shared prefix
            // once before starting workers, independent of execution order.
            let consumed = batch |> Array.sumBy (fun w -> min w.Items.Length (int w.ReleaseCount))
            let firstShared =
                if batch.Length > 1 && windowSize > stride then min stride consumed else consumed
            let results = Array.create batch.Length []
            let started = Array.zeroCreate<bool> batch.Length
            let run i =
                started[i] <- true
                results[i] <- mapper debug batch[i]

            try
                for j = firstShared to consumed - 1 do ops.Retain pending[j]
                try
                    if batch.Length = 1 then run 0
                    else System.Threading.Tasks.Parallel.For(0,batch.Length,Action<int> run) |> ignore
                finally
                    // Parallel.For may skip workers after the first error.
                    for i = 0 to batch.Length - 1 do
                        if not started[i] then
                            batch[i].Items |> List.truncate (int batch[i].ReleaseCount) |> List.iter ops.Release
                    for j = firstShared to consumed - 1 do ops.Release pending[j]
                    pending.RemoveRange(0,consumed)
                results
            with _ ->
                for items in results do List.iter releaseOutput items
                reraise()

        let apply debug input = asyncSeq {
            // Track arrivals, including an incomplete window if upstream stops.
            let pending = ResizeArray<'S>()
            let track item =
                pending.Add item
                item
            let padding index source =
                let item = zeroMaker index source
                // splitAt can read ahead. Left padding always precedes real input.
                if index < 0 then pending.Insert(index + pad, item)
                else pending.Add item
                item

            let windows = Stage.window name (uint windowSize) (uint pad) padding (uint stride)
            let stream = (windows.Build()).Apply debug (AsyncSeq.map track input)
            try
                for batch in AsyncSeq.chunkBySize batchSize stream do
                    let results = processBatch debug pending batch
                    try
                        for i = 0 to results.Length - 1 do
                            while not results[i].IsEmpty do
                                let item = results[i].Head
                                results[i] <- results[i].Tail
                                yield item
                    finally
                        for items in results do List.iter releaseOutput items
            finally
                for item in pending do ops.Release item
        }

        Stage.fromAsyncSeq name apply (ProfileTransition.create Streaming Streaming)
            (StageMemoryModel.fromSinglePeak Map memoryNeed) elementTransformation

// Single-worker window mappers borrow the whole window. The same queue as
// parallelCollect owns the overlap and any prefetched inputs on disposal.
let internal mapChunkWindow name size pad stride padding compute =
    let mapper _ (window:Window<Chunk<'T>>) =
        try [compute window]
        finally
            window.Items |> List.truncate (int window.ReleaseCount) |> List.iter Chunk.decRef
    let memory n = n * uint64 size * uint64 (Marshal.SizeOf<'T>())
    let stage = parallelCollectWithResourceWindow name size 1 stride pad padding mapper memory id
    // Keep the same lead as Stage.window --> mapWindow for synchronized branches.
    let build () =
        { stage.Build() with Profile = Window(uint size, uint stride, uint pad, 0u, uint size) }
    { stage with Build = build }

let internal indexUnlocatedSlices () =
    Stage.mapi "indexUnlocatedSlices" (fun _ z (chunk:Chunk<'T>) ->
        match chunk.Index with
        | Some _ -> chunk
        | None -> Chunk.withIndex (0,0,int z) chunk) id id

let skip count : Stage<'S, 'S> =
    let releaseDropped =
        match fanoutResourceOps<'S>() with
        | Some ops -> ops.Release
        | None -> ignore
    Stage.skipWithRelease $"skip.{count}" count releaseDropped

let take count : Stage<'S, 'S> =
    Stage.take $"take.{count}" count

let trim before after : Stage<'S, 'S> =
    let releaseDropped =
        match fanoutResourceOps<'S>() with
        | Some ops -> ops.Release
        | None -> ignore
    Stage.trim $"trim.{before}.{after}" before after releaseDropped

let private releaseOutput<'T> () =
    match fanoutResourceOps<'T>() with
    | Some ops -> ops.Release
    | None -> ignore

let fork (stage1: Stage<'S, 'U>, stage2: Stage<'S, 'V>) : Stage<'S, 'U * 'V> =
    let joined = Stage.forkWithRelease (releaseOutput<'U>()) (releaseOutput<'V>()) false (stage1, stage2)
    match fanoutResourceOps<'S>() with
    | Some ops -> Stage.retainWith "fork.retain" ops --> joined
    | None -> joined

let forkChunk<'T, 'U, 'V when 'T: equality> (stage1: Stage<Chunk<'T>, 'U>, stage2: Stage<Chunk<'T>, 'V>) : Stage<Chunk<'T>, 'U * 'V> =
    Stage.retainWith "forkChunk.retain" chunkResourceOps<'T>
    --> Stage.forkWithRelease (releaseOutput<'U>()) (releaseOutput<'V>()) false (stage1, stage2)

let (-->>) (stage: Stage<'S, 'T>) (stage1: Stage<'T, 'U>, stage2: Stage<'T, 'V>) : Stage<'S, 'U * 'V> =
    stage --> fork (stage1, stage2)

let (>=>>) (pl: Plan<'In, 'S>) (stage1: Stage<'S, 'U>, stage2: Stage<'S, 'V>) : Plan<'In, 'U * 'V> =
    let input =
        match fanoutResourceOps<'S>() with
        | Some ops -> pl >=> Stage.retainWith "fanout.retain" ops
        | None -> pl
    Plan.forkWithRelease (releaseOutput<'U>()) (releaseOutput<'V>()) input (stage1, stage2)

let ignoreSingles () : Stage<'S, unit> =
    let release =
        match fanoutResourceOps<'S>() with
        | Some ops -> ops.Release
        | None -> ignore
    Stage.ignore release

let ignorePairs () : Stage<'S * 'T, unit> =
    let releaseLeft =
        match fanoutResourceOps<'S>() with
        | Some ops -> ops.Release
        | None -> ignore
    let releaseRight =
        match fanoutResourceOps<'T>() with
        | Some ops -> ops.Release
        | None -> ignore
    Stage.ignorePairs (releaseLeft, releaseRight)

let sinkOp (pl: Plan<unit,unit>) : unit =
    Plan.sink pl
    if pl.debug && pl.debugLevel >= 2u then
        printfn $"[chunkStats] {Chunk.stats() |> Chunk.formatStats}"

let sink (pl: Plan<unit,'T>) : unit =
    let pl = pl >=> ignoreSingles ()
    Plan.sink pl
    if pl.debug && pl.debugLevel >= 2u then
        printfn $"[chunkStats] {Chunk.stats() |> Chunk.formatStats}"

let sinkList (plLst: Plan<unit,unit> list) : unit = Plan.sinkList plLst
let drain pl = Plan.drainSingle "drainSingle" pl

let private tryParseBool value =
    match value |> string |> fun v -> v.Trim().ToLowerInvariant() with
    | "1" | "true" | "yes" | "y" | "on" -> Some true
    | "0" | "false" | "no" | "n" | "off" -> Some false
    | _ -> None

let optimizerEnabled () =
    match Environment.GetEnvironmentVariable "STACKPROCESSING_OPTIMIZE" with
    | null | "" -> true
    | value ->
        tryParseBool value
        |> Option.defaultWith (fun () ->
            failwith $"STACKPROCESSING_OPTIMIZE must be true/false, 1/0, yes/no, or on/off; got '{value}'")

let sourceWithOptimizer optimize availableMemory =
    Chunk.setDebugLevel 0u
    Plan.sourceWithOptimizer optimize availableMemory

let source availableMemory =
    sourceWithOptimizer (optimizerEnabled ()) availableMemory

let debug level optimize availableMemory =
    let level = max 1u level
    Chunk.setDebugLevel level
    if level >= 2u then
        Chunk.resetStats()
    Plan.debug level optimize availableMemory

let debugDefault level availableMemory =
    debug level (optimizerEnabled ()) availableMemory

let commandLineSource availableMemory (args: string array) =
    let rec parse debugLevel optimize costDiscrepancies costFlags costModel remaining kept =
        match remaining with
        | [] -> debugLevel, optimize, costDiscrepancies, costFlags, costModel, kept |> List.rev |> List.toArray
        | "-d" :: value :: rest
        | "--debug-level" :: value :: rest ->
            match UInt32.TryParse value with
            | true, level -> parse (Some level) optimize costDiscrepancies costFlags costModel rest kept
            | false, _ -> failwith $"Expected unsigned integer debug level after -d, got '{value}'"
        | ("--no-optimize" | "--no-optimizer") :: rest ->
            parse debugLevel false costDiscrepancies costFlags costModel rest kept
        | "--optimize" :: value :: rest
        | "--optimizer" :: value :: rest ->
            match tryParseBool value with
            | Some enabled -> parse debugLevel enabled costDiscrepancies costFlags costModel rest kept
            | None -> failwith $"Expected boolean optimizer value after --optimize, got '{value}'"
        | ("--cost-discrepancies" | "--cost-discrepancy-report") :: rest ->
            parse (debugLevel |> Option.orElse (Some 1u)) optimize true costFlags costModel rest kept
        | ("--no-cost-discrepancies" | "--no-cost-discrepancy-report") :: rest ->
            parse debugLevel optimize false costFlags costModel rest kept
        | ("--cost-flags" | "--cost-discrepancy-path" | "--cost-discrepancy-file") :: value :: rest ->
            parse (debugLevel |> Option.orElse (Some 1u)) optimize true (Some value) costModel rest kept
        | "--cost-model" :: value :: rest ->
            parse debugLevel optimize costDiscrepancies costFlags (Some value) rest kept
        | arg :: rest ->
            parse debugLevel optimize costDiscrepancies costFlags costModel rest (arg :: kept)

    let debugLevel, optimize, costDiscrepancies, costFlags, costModel, rest =
        parse None (optimizerEnabled ()) false None None (args |> Array.toList) []

    match costModel with
    | Some path -> StackProcessingCost.Fitting.OperatorCostRuntime.load path |> ignore
    | None -> StackProcessingCost.Fitting.OperatorCostRuntime.ensureLoaded ()

    let plan =
        match debugLevel with
        | Some level -> debug level optimize availableMemory
        | None -> sourceWithOptimizer optimize availableMemory

    let plan =
        match costFlags with
        | Some path -> plan |> Plan.withCostDiscrepancyReporting true |> Plan.withCostDiscrepancyFlagPath path
        | None -> plan |> Plan.withCostDiscrepancyReporting costDiscrepancies

    plan, rest

let zip = Plan.zip

let memNeeded<'T> nTimes nElems =
    nElems * nTimes * uint64 (Marshal.SizeOf(typeof<'T>))

let failTypeMismatch<'T> name supportedTypes =
    let t = typeof<'T>
    if supportedTypes |> List.exists ((=) t) |> not then
        let names = List.map (fun (t: Type) -> t.Name) supportedTypes
        failwith $"[{name}] wrong type. Type {t} must be one of {names}"

let isInteractiveProcess () =
    AppDomain.CurrentDomain.FriendlyName.IndexOf("fsi", StringComparison.OrdinalIgnoreCase) >= 0
    || Environment.GetCommandLineArgs()
       |> Array.exists (fun arg -> arg.IndexOf("fsi", StringComparison.OrdinalIgnoreCase) >= 0)

let stopWithConfigurationError message =
    if isInteractiveProcess () then
        invalidOp message
    else
        Console.Error.WriteLine(message)
        Environment.ExitCode <- 2
        Environment.Exit 2
        failwith message

let trd (_, _, c) = c
