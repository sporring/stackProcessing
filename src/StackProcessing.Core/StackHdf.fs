// SPDX-License-Identifier: MPL-2.0
module StackHdf

open System
open System.Buffers
open FSharp.Control
open SlimPipeline
open StackCore
open ChunkProcessing

// With a singleton frame extent, only the relative order of X and Y matters.
let private transpose width height (src: Span<'T>) (dst: Span<'T>) =
    for row in 0 .. height - 1 do
        for col in 0 .. width - 1 do
            dst[col * height + row] <- src[row * width + col]

let private inFileOrder f y x zSize ySize xSize =
    let dims = Array.zeroCreate<uint64> 3
    dims[f] <- zSize
    dims[y] <- ySize
    dims[x] <- xSize
    dims

let private readTyped<'S,'T when 'S:equality and 'S:unmanaged and 'S:struct and 'S:(new:unit -> 'S) and 'S :> ValueType and 'T:equality and 'T:unmanaged and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType>
    path dataset f y x (shape:uint64[]) (indices:int[] option) (pl:Plan<unit,unit>) =
    let width, height, depth = Checked.int shape[x], Checked.int shape[y], Checked.int shape[f]
    let pixels = Checked.(*) width height
    let bytes = uint64 (Checked.(*) pixels sizeof<'S>)
    let length = match indices with Some a -> a.Length | None -> depth
    let readPage (reader:Hdf5Reader) (origin:uint64[]) (count:uint64[]) z =
        let chunk =
            Chunk.create<'S>(shape[x],shape[y],1UL)
            |> Chunk.withIndex (0,0,z)
            |> Chunk.withSourceDepth (uint depth)
        try
            origin[f] <- uint64 z
            if y < x then
                reader.ReadInto<'S>(origin,count,Chunk.span chunk)
            else
                let temp = ArrayPool<'S>.Shared.Rent pixels
                try
                    reader.ReadInto<'S>(origin,count,temp.AsSpan(0,pixels))
                    transpose height width (temp.AsSpan(0,pixels)) (Chunk.span chunk)
                finally ArrayPool<'S>.Shared.Return temp
            chunk
        with _ ->
            Chunk.decRef chunk
            reraise()
    let apply _ _ = asyncSeq {
        use reader = new Hdf5Reader(path,dataset)
        if reader.DataType <> typeof<'S> || reader.Shape.ToArray() <> shape then
            invalidOp "HDF5 dataset changed after planning."
        let count = inFileOrder f y x 1UL shape[y] shape[x]
        let origin = Array.zeroCreate<uint64> 3
        for i in 0 .. length - 1 do
            let z = match indices with Some a -> a[i] | None -> i
            yield readPage reader origin count z
    }
    let peak = if y < x then bytes else 2UL * bytes
    let stage =
        Stage.fromAsyncSeqWithPipeProfile "readNexus" apply Unit (ProfileTransition.create Unit Streaming)
            (StageMemoryModel.fromSinglePeak Source (fun _ -> peak)) (fun _ -> uint64 pixels)
    let src =
        Plan.createWithOptimizer (Some stage) pl.memAvail peak (uint64 pixels) (uint64 length) pl.debug pl.optimize
        |> Plan.withRuntimeOptionsFrom pl
    if typeof<'S> = typeof<'T> then unbox<Plan<unit,Chunk<'T>>> (box src)
    else src >=> StackIO.castChunkStage<'S,'T>

let private read<'T when 'T:equality and 'T:unmanaged and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType> select path dataset f y x pl =
    StackIO.validateHdfAxes 3 f y x
    use reader = new Hdf5Reader(path,dataset)
    let shape = reader.Shape.ToArray()
    if shape.Length <> 3 || Array.contains 0UL shape then invalidArg "dataset" "Expected a positive rank-3 HDF5 dataset."
    let indices = select (Checked.int shape[f])
    let dtype = reader.DataType
    if dtype = typeof<byte> then readTyped<byte,'T> path dataset f y x shape indices pl
    elif dtype = typeof<sbyte> then readTyped<sbyte,'T> path dataset f y x shape indices pl
    elif dtype = typeof<uint16> then readTyped<uint16,'T> path dataset f y x shape indices pl
    elif dtype = typeof<int16> then readTyped<int16,'T> path dataset f y x shape indices pl
    elif dtype = typeof<uint32> then readTyped<uint32,'T> path dataset f y x shape indices pl
    elif dtype = typeof<int32> then readTyped<int32,'T> path dataset f y x shape indices pl
    elif dtype = typeof<uint64> then readTyped<uint64,'T> path dataset f y x shape indices pl
    elif dtype = typeof<int64> then readTyped<int64,'T> path dataset f y x shape indices pl
    elif dtype = typeof<float32> then readTyped<float32,'T> path dataset f y x shape indices pl
    elif dtype = typeof<float> then readTyped<float,'T> path dataset f y x shape indices pl
    else invalidOp $"Unsupported HDF5 type {dtype}."

let readNexusSlab<'T when 'T:equality and 'T:unmanaged and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType> path dataset f y x pl =
    read<'T> (fun _ -> None) path dataset f y x pl

let readNexusRange<'T when 'T:equality and 'T:unmanaged and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType> first step last path dataset f y x pl =
    read<'T> (StackIO.rangeIndices first step last >> Some) path dataset f y x pl

let readNexusRandom<'T when 'T:equality and 'T:unmanaged and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType> (n:uint) path dataset f y x pl =
    read<'T> (StackIO.randomIndices n >> Some) path dataset f y x pl

let writeNexus<'T when 'T:equality and 'T:unmanaged and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType> path dataset (depth:uint) (cx:uint) (cy:uint) (cz:uint) f y x : Stage<Chunk<'T>,unit> =
    StackIO.validateHdfAxes 3 f y x
    if min (min cx cy) (min cz depth) = 0u then invalidArg "depth" "Positive depth and chunk sizes required."
    let reduce _ (input:AsyncSeq<Chunk<'T>>) = async {
        let mutable writer : Hdf5Writer option = None
        let mutable width, height, written = 0UL, 0UL, 0UL
        let origin = Array.zeroCreate<uint64> 3
        let count = Array.zeroCreate<uint64> 3
        let write (chunk:Chunk<'T>) =
            let w,h,d = chunk.Size
            if d = 0UL || d > uint64 depth - written then invalidOp "Unexpected HDF5 output depth."
            let target =
                match writer with
                | Some handle ->
                    if w <> width || h <> height then invalidOp "Inconsistent HDF5 plane dimensions."
                    handle
                | None ->
                    width <- w
                    height <- h
                    let shape = inFileOrder f y x (uint64 depth) h w
                    let chunks = inFileOrder f y x (uint64 (min cz depth)) (min h (uint64 cy)) (min w (uint64 cx))
                    let handle = Hdf5Writer.Create<'T>(path,dataset,shape,chunks)
                    writer <- Some handle
                    handle
            count[y] <- h
            count[x] <- w
            origin[f] <- written
            let pixels = Chunk.span chunk
            if f = 0 && y = 1 then
                count[f] <- d
                target.Write<'T>(origin,count,Span.op_Implicit pixels)
            else
                count[f] <- 1UL
                let n = Checked.int (w*h)
                for i in 0 .. int d - 1 do
                    origin[f] <- written + uint64 i
                    let plane = pixels.Slice(i*n,n)
                    if y < x then target.Write<'T>(origin,count,Span.op_Implicit plane)
                    else
                        let temp = ArrayPool<'T>.Shared.Rent n
                        try
                            transpose (int w) (int h) plane (temp.AsSpan(0,n))
                            target.Write<'T>(origin,count,ReadOnlySpan<'T>(temp,0,n))
                        finally ArrayPool<'T>.Shared.Return temp
            written <- written + d
        try
            for chunk in input do
                try write chunk
                finally Chunk.decRef chunk
            if written <> uint64 depth then invalidOp $"Expected {depth} HDF5 frames, received {written}."
            writer.Value.Finish()
        finally
            writer |> Option.iter (fun handle -> handle.Dispose())
    }
    Stage.reduce "writeNexus" reduce Streaming (fun n -> n * uint64 sizeof<'T> * (if y < x then 1UL else 2UL)) id
