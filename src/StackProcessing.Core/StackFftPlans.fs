// SPDX-License-Identifier: MPL-2.0
module internal StackFftPlans

open System
open System.Runtime.InteropServices
open FSharp.Control
open StackCore
open ChunkCore.ChunkFft

// Transfers the caller's reference on success. A fan-out may still need the spectrum.
let exclusive (c:Chunk<float32>) =
    if lock c.RefCount (fun () -> c.RefCount.Value = 1) then c
    else
        let result = ChunkCore.ChunkFunctions.copyChunk c
        Chunk.decRef c
        result

// The IO layer supplies one active, full-depth tile, even for clipped edges.
type TileTransform(depth:int) =
    let z = new Z()
    member _.Run(inverse:bool,w:int,h:int,owner:Array) =
        let n = Checked.(*) (Checked.(*) w h) (Checked.(*) 2 depth)
        ChunkCore.NativeKernels.invoke (fun () ->
            match owner with
            | :? (float32[]) as values -> z.Tile(inverse,depth,values.AsSpan(0,n))
            | :? (byte[]) as bytes ->
                z.Tile(inverse,depth,MemoryMarshal.Cast<byte,float32>(bytes.AsSpan(0,Checked.(*) 4 n)))
            | _ -> invalidArg "owner" "Expected Float32 or byte tile storage.")

    interface IDisposable with member _.Dispose() = (z :> IDisposable).Dispose()

let forward packed (length:int) wrap (input:AsyncSeq<Chunk<float32>>) = asyncSeq {
    use xy = new XY(packed)
    use z = new Z()
    let planes = ResizeArray<Chunk<float32>>(length)
    let mutable size = (0UL,0UL,0UL)
    let flush () = asyncSeq {
        let n = planes.Count
        z.Slabs(false,planes)
        for i = 0 to n-1 do
            let result = wrap size n planes[i]
            planes[i] <- Unchecked.defaultof<_>
            yield result
        planes.Clear()
    }
    let accept (c:Chunk<float32>) =
        try
            if planes.Count=0 then size <- c.Size
            elif c.Size<>size then invalidArg "input" "Mixed FFT plane sizes."
            planes.Add(xy.Forward c)
        finally Chunk.decRef c
    try
        for c in input do
            accept c
            if planes.Count=length then yield! flush()
        if planes.Count>0 then yield! flush()
    finally
        for c in planes do if not (isNull (box c)) then Chunk.decRef c
}

let inverse (length:int) (input:AsyncSeq<SpectralChunk>) = asyncSeq {
    use xy = new XY(true)
    use z = new Z()
    let planes = ResizeArray<Chunk<float32>>(length)
    let mutable first = Unchecked.defaultof<SpectralChunk>
    let flush () = asyncSeq {
        let w,_,d = first.LogicalSize
        if d<>uint64 planes.Count then invalidArg "input" "Logical depth differs from FFT window."
        for i = 0 to planes.Count-1 do planes[i] <- exclusive planes[i]
        z.Slabs(true,planes)
        for i = 0 to planes.Count-1 do
            let c = planes[i]
            let result = xy.Inverse(int w,c)
            planes[i] <- Unchecked.defaultof<_>
            Chunk.decRef c
            yield result
        planes.Clear()
    }
    try
        for s in input do
            planes.Add s.Chunk
            if planes.Count=1 then first <- s
            if s.LogicalSize<>first.LogicalSize then invalidArg "input" "Mixed logical FFT shapes."
            let _,_,d = first.LogicalSize
            validatePacked d s
            if planes.Count=length then yield! flush()
        if planes.Count>0 then yield! flush()
    finally
        for c in planes do if not (isNull (box c)) then Chunk.decRef c
}
