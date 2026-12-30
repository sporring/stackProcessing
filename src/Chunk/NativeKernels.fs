// SPDX-License-Identifier: MPL-2.0
module internal ChunkCore.NativeKernels

open System
open System.Threading
open System.Runtime.InteropServices
open Chunk
open ChunkProcessing

// Logical stream coordinates, independent of file indices and chunk ownership.
[<Struct>]
type PlaneRegion = { Depth:uint64; Z:uint64; First:uint64 }

let mutable private calls = 0L
let mutable private errors = 0L
let callCount () = Interlocked.Read(&calls)
let errorCount () = Interlocked.Read(&errors)

let invoke f =
    try
        let result = f ()
        Interlocked.Increment(&calls) |> ignore
        result
    with _ ->
        Interlocked.Increment(&errors) |> ignore
        reraise()

let compute size run =
    let dst = Chunk.create size
    try
        run dst
        Interlocked.Increment(&calls) |> ignore
        dst
    with _ ->
        Interlocked.Increment(&errors) |> ignore
        Chunk.decRef dst
        reraise()

let samples<'T when 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType>
    (bytes:byte[]) length =
    MemoryMarshal.Cast<byte,'T>(ReadOnlySpan<byte>(bytes,0,length))

let isScalar<'T> =
    let t = typeof<'T>
    t = typeof<byte> || t = typeof<sbyte> || t = typeof<uint16> || t = typeof<int16> ||
    t = typeof<uint32> || t = typeof<int32> || t = typeof<float32> || t = typeof<double>

// Wide support is operation-specific, not a widening of isScalar.
let isWideInteger<'T> = typeof<'T> = typeof<int64> || typeof<'T> = typeof<uint64>

type Noise =
    | Normal of mean:double * stddev:double
    | Poisson of lambda:double
    | SaltPepper of probability:double * pepper:double * salt:double

let noise op (seed:uint64) (first:uint64) (src:Chunk<'T>) : Chunk<'T> =
    compute src.Size (fun dst ->
        if typeof<'T> = typeof<byte> then
            let x = samples<byte> src.Bytes src.ByteLength
            let y = dst.Bytes.AsSpan(0,dst.ByteLength)
            match op with
            | Normal(mean,stddev) -> Native.AddNormalInto(x,mean,stddev,seed,first,y)
            | Poisson lambda -> Native.AddPoissonInto(x,lambda,seed,first,y)
            | SaltPepper(p,pepper,salt) -> Native.SaltAndPepperInto(x,p,pepper,salt,seed,first,y)
        elif typeof<'T> = typeof<sbyte> then
            let x = samples<sbyte> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,sbyte>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Normal(mean,stddev) -> Native.AddNormalInto(x,mean,stddev,seed,first,y)
            | Poisson lambda -> Native.AddPoissonInto(x,lambda,seed,first,y)
            | SaltPepper(p,pepper,salt) -> Native.SaltAndPepperInto(x,p,pepper,salt,seed,first,y)
        elif typeof<'T> = typeof<uint16> then
            let x = samples<uint16> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,uint16>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Normal(mean,stddev) -> Native.AddNormalInto(x,mean,stddev,seed,first,y)
            | Poisson lambda -> Native.AddPoissonInto(x,lambda,seed,first,y)
            | SaltPepper(p,pepper,salt) -> Native.SaltAndPepperInto(x,p,pepper,salt,seed,first,y)
        elif typeof<'T> = typeof<int16> then
            let x = samples<int16> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,int16>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Normal(mean,stddev) -> Native.AddNormalInto(x,mean,stddev,seed,first,y)
            | Poisson lambda -> Native.AddPoissonInto(x,lambda,seed,first,y)
            | SaltPepper(p,pepper,salt) -> Native.SaltAndPepperInto(x,p,pepper,salt,seed,first,y)
        elif typeof<'T> = typeof<uint32> then
            let x = samples<uint32> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,uint32>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Normal(mean,stddev) -> Native.AddNormalInto(x,mean,stddev,seed,first,y)
            | Poisson lambda -> Native.AddPoissonInto(x,lambda,seed,first,y)
            | SaltPepper(p,pepper,salt) -> Native.SaltAndPepperInto(x,p,pepper,salt,seed,first,y)
        elif typeof<'T> = typeof<int32> then
            let x = samples<int32> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,int32>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Normal(mean,stddev) -> Native.AddNormalInto(x,mean,stddev,seed,first,y)
            | Poisson lambda -> Native.AddPoissonInto(x,lambda,seed,first,y)
            | SaltPepper(p,pepper,salt) -> Native.SaltAndPepperInto(x,p,pepper,salt,seed,first,y)
        elif typeof<'T> = typeof<float32> then
            let x = samples<float32> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,float32>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Normal(mean,stddev) -> Native.AddNormalInto(x,mean,stddev,seed,first,y)
            | Poisson lambda -> Native.AddPoissonInto(x,lambda,seed,first,y)
            | SaltPepper(p,pepper,salt) -> Native.SaltAndPepperInto(x,p,pepper,salt,seed,first,y)
        elif typeof<'T> = typeof<double> then
            let x = samples<double> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,double>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Normal(mean,stddev) -> Native.AddNormalInto(x,mean,stddev,seed,first,y)
            | Poisson lambda -> Native.AddPoissonInto(x,lambda,seed,first,y)
            | SaltPepper(p,pepper,salt) -> Native.SaltAndPepperInto(x,p,pepper,salt,seed,first,y)
        else invalidArg "src" "Unsupported noise input.")

type Replay<'T> =
    | Keys of 'T[]
    | Bins of double[]

let prepareReplay (counts:uint64[]) =
    let prefix = Array.zeroCreate<uint64> (counts.Length + 1)
    let rank = Array.zeroCreate<uint64> counts.Length
    invoke (fun () -> Native.PrepareEqualization(ReadOnlySpan<uint64>(counts),prefix.AsSpan(),rank.AsSpan()))
    prefix,rank

let preparedDense (prefix:uint64[]) (rank:uint64[]) (src:Chunk<'T>) : Chunk<'T> =
    compute src.Size (fun dst ->
        let p = ReadOnlySpan<uint64>(prefix)
        let r = rank.AsSpan()
        let y = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'T> = typeof<byte> then
            Native.EqualizePreparedDenseInto(samples<byte> src.Bytes src.ByteLength,p,r,y)
        elif typeof<'T> = typeof<sbyte> then
            Native.EqualizePreparedDenseInto(samples<sbyte> src.Bytes src.ByteLength,p,r,MemoryMarshal.Cast<byte,sbyte>(y))
        elif typeof<'T> = typeof<uint16> then
            Native.EqualizePreparedDenseInto(samples<uint16> src.Bytes src.ByteLength,p,r,MemoryMarshal.Cast<byte,uint16>(y))
        elif typeof<'T> = typeof<int16> then
            Native.EqualizePreparedDenseInto(samples<int16> src.Bytes src.ByteLength,p,r,MemoryMarshal.Cast<byte,int16>(y))
        else invalidArg "src" "Dense equalization requires 8/16-bit pixels.")

let replay (op:Replay<'T>) (counts:uint64[]) (prefix:uint64[]) (rank:uint64[]) (src:Chunk<'T>) : Chunk<'T> =
    compute src.Size (fun dst ->
        let c = ReadOnlySpan<uint64>(counts)
        let p = ReadOnlySpan<uint64>(prefix)
        let r = rank.AsSpan()
        if typeof<'T> = typeof<byte> then
            let x = samples<byte> src.Bytes src.ByteLength
            let y = dst.Bytes.AsSpan(0,dst.ByteLength)
            match op with
            | Keys keys -> Native.EqualizeKeysInto(x,ReadOnlySpan<byte>(unbox<byte[]> (box keys)),c,p,r,y)
            | Bins edges -> Native.EqualizeBinsInto(x,ReadOnlySpan<double>(edges),c,p,r,y)
        elif typeof<'T> = typeof<sbyte> then
            let x = samples<sbyte> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,sbyte>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Keys keys -> Native.EqualizeKeysInto(x,ReadOnlySpan<sbyte>(unbox<sbyte[]> (box keys)),c,p,r,y)
            | Bins edges -> Native.EqualizeBinsInto(x,ReadOnlySpan<double>(edges),c,p,r,y)
        elif typeof<'T> = typeof<uint16> then
            let x = samples<uint16> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,uint16>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Keys keys -> Native.EqualizeKeysInto(x,ReadOnlySpan<uint16>(unbox<uint16[]> (box keys)),c,p,r,y)
            | Bins edges -> Native.EqualizeBinsInto(x,ReadOnlySpan<double>(edges),c,p,r,y)
        elif typeof<'T> = typeof<int16> then
            let x = samples<int16> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,int16>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Keys keys -> Native.EqualizeKeysInto(x,ReadOnlySpan<int16>(unbox<int16[]> (box keys)),c,p,r,y)
            | Bins edges -> Native.EqualizeBinsInto(x,ReadOnlySpan<double>(edges),c,p,r,y)
        elif typeof<'T> = typeof<uint32> then
            let x = samples<uint32> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,uint32>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Keys keys -> Native.EqualizeKeysInto(x,ReadOnlySpan<uint32>(unbox<uint32[]> (box keys)),c,p,r,y)
            | Bins edges -> Native.EqualizeBinsInto(x,ReadOnlySpan<double>(edges),c,p,r,y)
        elif typeof<'T> = typeof<int32> then
            let x = samples<int32> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,int32>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Keys keys -> Native.EqualizeKeysInto(x,ReadOnlySpan<int32>(unbox<int32[]> (box keys)),c,p,r,y)
            | Bins edges -> Native.EqualizeBinsInto(x,ReadOnlySpan<double>(edges),c,p,r,y)
        elif typeof<'T> = typeof<float32> then
            let x = samples<float32> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,float32>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Keys keys -> Native.EqualizeKeysInto(x,ReadOnlySpan<float32>(unbox<float32[]> (box keys)),c,p,r,y)
            | Bins edges -> Native.EqualizeBinsInto(x,ReadOnlySpan<double>(edges),c,p,r,y)
        elif typeof<'T> = typeof<double> then
            let x = samples<double> src.Bytes src.ByteLength
            let y = MemoryMarshal.Cast<byte,double>(dst.Bytes.AsSpan(0,dst.ByteLength))
            match op with
            | Keys keys -> Native.EqualizeKeysInto(x,ReadOnlySpan<double>(unbox<double[]> (box keys)),c,p,r,y)
            | Bins edges -> Native.EqualizeBinsInto(x,ReadOnlySpan<double>(edges),c,p,r,y)
        elif isWideInteger<'T> then
            match op with
            | Keys keys when typeof<'T> = typeof<int64> ->
                Native.EqualizeKeysInto(samples<int64> src.Bytes src.ByteLength,
                    ReadOnlySpan<int64>(unbox<int64[]> (box keys)),c,p,r,
                    MemoryMarshal.Cast<byte,int64>(dst.Bytes.AsSpan(0,dst.ByteLength)))
            | Keys keys ->
                Native.EqualizeKeysInto(samples<uint64> src.Bytes src.ByteLength,
                    ReadOnlySpan<uint64>(unbox<uint64[]> (box keys)),c,p,r,
                    MemoryMarshal.Cast<byte,uint64>(dst.Bytes.AsSpan(0,dst.ByteLength)))
            | Bins _ -> invalidArg "op" "64-bit integer replay requires exact keys."
        else invalidArg "src" "Unsupported equalization input.")

let statisticsOf (src:Chunk<'T>) =
    invoke (fun () ->
        if typeof<'T> = typeof<byte> then Native.StatisticsOf(samples<byte> src.Bytes src.ByteLength)
        elif typeof<'T> = typeof<sbyte> then Native.StatisticsOf(samples<sbyte> src.Bytes src.ByteLength)
        elif typeof<'T> = typeof<uint16> then Native.StatisticsOf(samples<uint16> src.Bytes src.ByteLength)
        elif typeof<'T> = typeof<int16> then Native.StatisticsOf(samples<int16> src.Bytes src.ByteLength)
        elif typeof<'T> = typeof<uint32> then Native.StatisticsOf(samples<uint32> src.Bytes src.ByteLength)
        elif typeof<'T> = typeof<int32> then Native.StatisticsOf(samples<int32> src.Bytes src.ByteLength)
        elif typeof<'T> = typeof<float32> then Native.StatisticsOf(samples<float32> src.Bytes src.ByteLength)
        elif typeof<'T> = typeof<float> then Native.StatisticsOf(samples<float> src.Bytes src.ByteLength)
        else invalidArg "src" "Unsupported statistics input.")

let accumulateProjection (op:Projection) (src:Chunk<'T>) (dst:Chunk<float32>) =
    invoke (fun () ->
        let sum = Chunk.span dst
        if typeof<'T> = typeof<byte> then Native.AccumulateProjection(samples<byte> src.Bytes src.ByteLength,op,sum)
        elif typeof<'T> = typeof<sbyte> then Native.AccumulateProjection(samples<sbyte> src.Bytes src.ByteLength,op,sum)
        elif typeof<'T> = typeof<uint16> then Native.AccumulateProjection(samples<uint16> src.Bytes src.ByteLength,op,sum)
        elif typeof<'T> = typeof<int16> then Native.AccumulateProjection(samples<int16> src.Bytes src.ByteLength,op,sum)
        elif typeof<'T> = typeof<uint32> then Native.AccumulateProjection(samples<uint32> src.Bytes src.ByteLength,op,sum)
        elif typeof<'T> = typeof<int32> then Native.AccumulateProjection(samples<int32> src.Bytes src.ByteLength,op,sum)
        elif typeof<'T> = typeof<float32> then Native.AccumulateProjection(samples<float32> src.Bytes src.ByteLength,op,sum)
        elif typeof<'T> = typeof<float> then Native.AccumulateProjection(samples<float> src.Bytes src.ByteLength,op,sum)
        else invalidArg "src" "Unsupported projection input.")

let accumulateDense<'T> (bytes:byte[]) length (counts:uint64[]) : unit =
    invoke (fun () ->
        if typeof<'T> = typeof<byte> then
            Native.AccumulateHistogramInto(samples<byte> bytes length,counts.AsSpan())
        elif typeof<'T> = typeof<sbyte> then
            Native.AccumulateHistogramInto(samples<sbyte> bytes length,counts.AsSpan())
        elif typeof<'T> = typeof<uint16> then
            Native.AccumulateHistogramInto(samples<uint16> bytes length,counts.AsSpan())
        elif typeof<'T> = typeof<int16> then
            Native.AccumulateHistogramInto(samples<int16> bytes length,counts.AsSpan())
        else invalidArg "src" "Expected 8-bit or 16-bit integers.")

let accumulateBinned<'T> (bytes:byte[]) length (edges:double[]) (counts:uint64[]) =
    invoke (fun () ->
        let bins = counts.AsSpan()
        let left = ReadOnlySpan<double>(edges)
        if typeof<'T> = typeof<byte> then Native.AccumulateBinnedInto(samples<byte> bytes length,left,bins)
        elif typeof<'T> = typeof<sbyte> then Native.AccumulateBinnedInto(samples<sbyte> bytes length,left,bins)
        elif typeof<'T> = typeof<uint16> then Native.AccumulateBinnedInto(samples<uint16> bytes length,left,bins)
        elif typeof<'T> = typeof<int16> then Native.AccumulateBinnedInto(samples<int16> bytes length,left,bins)
        elif typeof<'T> = typeof<uint32> then Native.AccumulateBinnedInto(samples<uint32> bytes length,left,bins)
        elif typeof<'T> = typeof<int32> then Native.AccumulateBinnedInto(samples<int32> bytes length,left,bins)
        elif typeof<'T> = typeof<float32> then Native.AccumulateBinnedInto(samples<float32> bytes length,left,bins)
        elif typeof<'T> = typeof<float> then Native.AccumulateBinnedInto(samples<float> bytes length,left,bins)
        else invalidArg "bytes" "Unsupported binned histogram input.")

// The binding exposes concrete span overloads. Dispatch per chunk, as for cast.
let stretch (lo:double) (hi:double) (start:double) (finish:double) (src:Chunk<'S>) : Chunk<'D> =
    if src.ByteLength = 0 then Chunk.create src.Size |> Chunk.withSameIndex src
    else
        compute src.Size (fun (dst:Chunk<'D>) ->
            let output = dst.Bytes.AsSpan(0,dst.ByteLength)
            if typeof<'S> = typeof<byte> then
                let input = samples<byte> src.Bytes src.ByteLength
                if typeof<'D> = typeof<byte> then Native.StretchInto(input,lo,hi,start,finish,output)
                elif typeof<'D> = typeof<sbyte> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,sbyte>(output))
                elif typeof<'D> = typeof<uint16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint16>(output))
                elif typeof<'D> = typeof<int16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int16>(output))
                elif typeof<'D> = typeof<uint32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint32>(output))
                elif typeof<'D> = typeof<int32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int32>(output))
                elif typeof<'D> = typeof<float32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,float32>(output))
                elif typeof<'D> = typeof<double> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,double>(output))
                else invalidArg "dst" "Unsupported stretch destination."
            elif typeof<'S> = typeof<sbyte> then
                let input = samples<sbyte> src.Bytes src.ByteLength
                if typeof<'D> = typeof<byte> then Native.StretchInto(input,lo,hi,start,finish,output)
                elif typeof<'D> = typeof<sbyte> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,sbyte>(output))
                elif typeof<'D> = typeof<uint16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint16>(output))
                elif typeof<'D> = typeof<int16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int16>(output))
                elif typeof<'D> = typeof<uint32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint32>(output))
                elif typeof<'D> = typeof<int32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int32>(output))
                elif typeof<'D> = typeof<float32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,float32>(output))
                elif typeof<'D> = typeof<double> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,double>(output))
                else invalidArg "dst" "Unsupported stretch destination."
            elif typeof<'S> = typeof<uint16> then
                let input = samples<uint16> src.Bytes src.ByteLength
                if typeof<'D> = typeof<byte> then Native.StretchInto(input,lo,hi,start,finish,output)
                elif typeof<'D> = typeof<sbyte> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,sbyte>(output))
                elif typeof<'D> = typeof<uint16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint16>(output))
                elif typeof<'D> = typeof<int16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int16>(output))
                elif typeof<'D> = typeof<uint32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint32>(output))
                elif typeof<'D> = typeof<int32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int32>(output))
                elif typeof<'D> = typeof<float32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,float32>(output))
                elif typeof<'D> = typeof<double> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,double>(output))
                else invalidArg "dst" "Unsupported stretch destination."
            elif typeof<'S> = typeof<int16> then
                let input = samples<int16> src.Bytes src.ByteLength
                if typeof<'D> = typeof<byte> then Native.StretchInto(input,lo,hi,start,finish,output)
                elif typeof<'D> = typeof<sbyte> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,sbyte>(output))
                elif typeof<'D> = typeof<uint16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint16>(output))
                elif typeof<'D> = typeof<int16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int16>(output))
                elif typeof<'D> = typeof<uint32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint32>(output))
                elif typeof<'D> = typeof<int32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int32>(output))
                elif typeof<'D> = typeof<float32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,float32>(output))
                elif typeof<'D> = typeof<double> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,double>(output))
                else invalidArg "dst" "Unsupported stretch destination."
            elif typeof<'S> = typeof<uint32> then
                let input = samples<uint32> src.Bytes src.ByteLength
                if typeof<'D> = typeof<byte> then Native.StretchInto(input,lo,hi,start,finish,output)
                elif typeof<'D> = typeof<sbyte> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,sbyte>(output))
                elif typeof<'D> = typeof<uint16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint16>(output))
                elif typeof<'D> = typeof<int16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int16>(output))
                elif typeof<'D> = typeof<uint32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint32>(output))
                elif typeof<'D> = typeof<int32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int32>(output))
                elif typeof<'D> = typeof<float32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,float32>(output))
                elif typeof<'D> = typeof<double> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,double>(output))
                else invalidArg "dst" "Unsupported stretch destination."
            elif typeof<'S> = typeof<int32> then
                let input = samples<int32> src.Bytes src.ByteLength
                if typeof<'D> = typeof<byte> then Native.StretchInto(input,lo,hi,start,finish,output)
                elif typeof<'D> = typeof<sbyte> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,sbyte>(output))
                elif typeof<'D> = typeof<uint16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint16>(output))
                elif typeof<'D> = typeof<int16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int16>(output))
                elif typeof<'D> = typeof<uint32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint32>(output))
                elif typeof<'D> = typeof<int32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int32>(output))
                elif typeof<'D> = typeof<float32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,float32>(output))
                elif typeof<'D> = typeof<double> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,double>(output))
                else invalidArg "dst" "Unsupported stretch destination."
            elif typeof<'S> = typeof<float32> then
                let input = samples<float32> src.Bytes src.ByteLength
                if typeof<'D> = typeof<byte> then Native.StretchInto(input,lo,hi,start,finish,output)
                elif typeof<'D> = typeof<sbyte> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,sbyte>(output))
                elif typeof<'D> = typeof<uint16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint16>(output))
                elif typeof<'D> = typeof<int16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int16>(output))
                elif typeof<'D> = typeof<uint32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint32>(output))
                elif typeof<'D> = typeof<int32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int32>(output))
                elif typeof<'D> = typeof<float32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,float32>(output))
                elif typeof<'D> = typeof<double> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,double>(output))
                else invalidArg "dst" "Unsupported stretch destination."
            elif typeof<'S> = typeof<double> then
                let input = samples<double> src.Bytes src.ByteLength
                if typeof<'D> = typeof<byte> then Native.StretchInto(input,lo,hi,start,finish,output)
                elif typeof<'D> = typeof<sbyte> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,sbyte>(output))
                elif typeof<'D> = typeof<uint16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint16>(output))
                elif typeof<'D> = typeof<int16> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int16>(output))
                elif typeof<'D> = typeof<uint32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,uint32>(output))
                elif typeof<'D> = typeof<int32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,int32>(output))
                elif typeof<'D> = typeof<float32> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,float32>(output))
                elif typeof<'D> = typeof<double> then Native.StretchInto(input,lo,hi,start,finish,MemoryMarshal.Cast<byte,double>(output))
                else invalidArg "dst" "Unsupported stretch destination."
            else invalidArg "src" "Unsupported stretch source.")
        |> Chunk.withSameIndex src

let private readComponent<'S,'T when 'T:equality and 'S:struct and 'S:(new:unit -> 'S) and 'S :> ValueType>
    (c:Chunk<'T>) = samples<'S> c.Bytes c.ByteLength

let private writeComponent<'S,'T when 'T:equality and 'S:struct and 'S:(new:unit -> 'S) and 'S :> ValueType>
    (c:Chunk<'T>) = MemoryMarshal.Cast<byte,'S>(c.Bytes.AsSpan(0,c.ByteLength))

let cross3D (a:VectorChunk<'T>) (b:VectorChunk<'T>) =
    if typeof<'T> <> typeof<single> && typeof<'T> <> typeof<double> then
        invalidArg "T" "Cross products require Float32 or Float64."
    Chunk.ensureMatchingVectorChunks "vectorCross3D" a b
    if a.Components.Length <> 3 then invalidArg "a" "Cross products require three components."
    let x,y = a.Components,b.Components
    let dst = Array.zeroCreate<Chunk<'T>> 3
    let mutable created = 0
    try
        for i = 0 to 2 do
            dst[i] <- Chunk.create a.SpatialSize |> Chunk.withSameIndex x[i]
            created <- created+1
        invoke (fun () ->
            if typeof<'T> = typeof<single> then
                Native.Cross3Into(readComponent<single,_> x[0], readComponent<single,_> x[1], readComponent<single,_> x[2],
                                  readComponent<single,_> y[0], readComponent<single,_> y[1], readComponent<single,_> y[2],
                                  writeComponent<single,_> dst[0], writeComponent<single,_> dst[1], writeComponent<single,_> dst[2])
            else
                Native.Cross3Into(readComponent<double,_> x[0], readComponent<double,_> x[1], readComponent<double,_> x[2],
                                  readComponent<double,_> y[0], readComponent<double,_> y[1], readComponent<double,_> y[2],
                                  writeComponent<double,_> dst[0], writeComponent<double,_> dst[1], writeComponent<double,_> dst[2]))
        { SpatialSize=a.SpatialSize; Components=dst }
    with _ ->
        for i = 0 to created-1 do Chunk.decRef dst[i]
        reraise()

// TIFF decodes into a borrowed subrange, not a separately owned chunk.
let widenBytes (src:ReadOnlySpan<byte>) (dst:Span<float32>) =
    try
        Native.CastInto(src,dst)
        Interlocked.Increment(&calls) |> ignore
    with _ ->
        Interlocked.Increment(&errors) |> ignore
        reraise()

// Closed generic type checks keep overload selection out of the pixel loop.
// The binding has only concrete span overloads; do not convert via Float32.
let cast (src:Chunk<'S>) : Chunk<'U> =
    compute src.Size (fun dst ->
        let output = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'S> = typeof<byte> then
            let input = samples<byte> src.Bytes src.ByteLength
            if typeof<'U> = typeof<sbyte> then Native.CastInto(input, MemoryMarshal.Cast<byte,sbyte>(output))
            elif typeof<'U> = typeof<uint16> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint16>(output))
            elif typeof<'U> = typeof<int16> then Native.CastInto(input, MemoryMarshal.Cast<byte,int16>(output))
            elif typeof<'U> = typeof<uint32> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint32>(output))
            elif typeof<'U> = typeof<int32> then Native.CastInto(input, MemoryMarshal.Cast<byte,int32>(output))
            elif typeof<'U> = typeof<float32> then Native.CastInto(input, MemoryMarshal.Cast<byte,float32>(output))
            elif typeof<'U> = typeof<float> then Native.CastInto(input, MemoryMarshal.Cast<byte,float>(output))
            else invalidArg "dst" "Unsupported cast target."
        elif typeof<'S> = typeof<sbyte> then
            let input = samples<sbyte> src.Bytes src.ByteLength
            if typeof<'U> = typeof<byte> then Native.CastInto(input, output)
            elif typeof<'U> = typeof<uint16> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint16>(output))
            elif typeof<'U> = typeof<int16> then Native.CastInto(input, MemoryMarshal.Cast<byte,int16>(output))
            elif typeof<'U> = typeof<uint32> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint32>(output))
            elif typeof<'U> = typeof<int32> then Native.CastInto(input, MemoryMarshal.Cast<byte,int32>(output))
            elif typeof<'U> = typeof<float32> then Native.CastInto(input, MemoryMarshal.Cast<byte,float32>(output))
            elif typeof<'U> = typeof<float> then Native.CastInto(input, MemoryMarshal.Cast<byte,float>(output))
            else invalidArg "dst" "Unsupported cast target."
        elif typeof<'S> = typeof<uint16> then
            let input = samples<uint16> src.Bytes src.ByteLength
            if typeof<'U> = typeof<byte> then Native.CastInto(input, output)
            elif typeof<'U> = typeof<sbyte> then Native.CastInto(input, MemoryMarshal.Cast<byte,sbyte>(output))
            elif typeof<'U> = typeof<int16> then Native.CastInto(input, MemoryMarshal.Cast<byte,int16>(output))
            elif typeof<'U> = typeof<uint32> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint32>(output))
            elif typeof<'U> = typeof<int32> then Native.CastInto(input, MemoryMarshal.Cast<byte,int32>(output))
            elif typeof<'U> = typeof<float32> then Native.CastInto(input, MemoryMarshal.Cast<byte,float32>(output))
            elif typeof<'U> = typeof<float> then Native.CastInto(input, MemoryMarshal.Cast<byte,float>(output))
            else invalidArg "dst" "Unsupported cast target."
        elif typeof<'S> = typeof<int16> then
            let input = samples<int16> src.Bytes src.ByteLength
            if typeof<'U> = typeof<byte> then Native.CastInto(input, output)
            elif typeof<'U> = typeof<sbyte> then Native.CastInto(input, MemoryMarshal.Cast<byte,sbyte>(output))
            elif typeof<'U> = typeof<uint16> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint16>(output))
            elif typeof<'U> = typeof<uint32> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint32>(output))
            elif typeof<'U> = typeof<int32> then Native.CastInto(input, MemoryMarshal.Cast<byte,int32>(output))
            elif typeof<'U> = typeof<float32> then Native.CastInto(input, MemoryMarshal.Cast<byte,float32>(output))
            elif typeof<'U> = typeof<float> then Native.CastInto(input, MemoryMarshal.Cast<byte,float>(output))
            else invalidArg "dst" "Unsupported cast target."
        elif typeof<'S> = typeof<uint32> then
            let input = samples<uint32> src.Bytes src.ByteLength
            if typeof<'U> = typeof<byte> then Native.CastInto(input, output)
            elif typeof<'U> = typeof<sbyte> then Native.CastInto(input, MemoryMarshal.Cast<byte,sbyte>(output))
            elif typeof<'U> = typeof<uint16> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint16>(output))
            elif typeof<'U> = typeof<int16> then Native.CastInto(input, MemoryMarshal.Cast<byte,int16>(output))
            elif typeof<'U> = typeof<int32> then Native.CastInto(input, MemoryMarshal.Cast<byte,int32>(output))
            elif typeof<'U> = typeof<float32> then Native.CastInto(input, MemoryMarshal.Cast<byte,float32>(output))
            elif typeof<'U> = typeof<float> then Native.CastInto(input, MemoryMarshal.Cast<byte,float>(output))
            else invalidArg "dst" "Unsupported cast target."
        elif typeof<'S> = typeof<int32> then
            let input = samples<int32> src.Bytes src.ByteLength
            if typeof<'U> = typeof<byte> then Native.CastInto(input, output)
            elif typeof<'U> = typeof<sbyte> then Native.CastInto(input, MemoryMarshal.Cast<byte,sbyte>(output))
            elif typeof<'U> = typeof<uint16> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint16>(output))
            elif typeof<'U> = typeof<int16> then Native.CastInto(input, MemoryMarshal.Cast<byte,int16>(output))
            elif typeof<'U> = typeof<uint32> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint32>(output))
            elif typeof<'U> = typeof<float32> then Native.CastInto(input, MemoryMarshal.Cast<byte,float32>(output))
            elif typeof<'U> = typeof<float> then Native.CastInto(input, MemoryMarshal.Cast<byte,float>(output))
            else invalidArg "dst" "Unsupported cast target."
        elif typeof<'S> = typeof<float32> then
            let input = samples<float32> src.Bytes src.ByteLength
            if typeof<'U> = typeof<byte> then Native.CastInto(input, output)
            elif typeof<'U> = typeof<sbyte> then Native.CastInto(input, MemoryMarshal.Cast<byte,sbyte>(output))
            elif typeof<'U> = typeof<uint16> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint16>(output))
            elif typeof<'U> = typeof<int16> then Native.CastInto(input, MemoryMarshal.Cast<byte,int16>(output))
            elif typeof<'U> = typeof<uint32> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint32>(output))
            elif typeof<'U> = typeof<int32> then Native.CastInto(input, MemoryMarshal.Cast<byte,int32>(output))
            elif typeof<'U> = typeof<float> then Native.CastInto(input, MemoryMarshal.Cast<byte,float>(output))
            else invalidArg "dst" "Unsupported cast target."
        elif typeof<'S> = typeof<float> then
            let input = samples<float> src.Bytes src.ByteLength
            if typeof<'U> = typeof<byte> then Native.CastInto(input, output)
            elif typeof<'U> = typeof<sbyte> then Native.CastInto(input, MemoryMarshal.Cast<byte,sbyte>(output))
            elif typeof<'U> = typeof<uint16> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint16>(output))
            elif typeof<'U> = typeof<int16> then Native.CastInto(input, MemoryMarshal.Cast<byte,int16>(output))
            elif typeof<'U> = typeof<uint32> then Native.CastInto(input, MemoryMarshal.Cast<byte,uint32>(output))
            elif typeof<'U> = typeof<int32> then Native.CastInto(input, MemoryMarshal.Cast<byte,int32>(output))
            elif typeof<'U> = typeof<float32> then Native.CastInto(input, MemoryMarshal.Cast<byte,float32>(output))
            else invalidArg "dst" "Unsupported cast target."
        else invalidArg "src" "Unsupported cast source.")

// Resolve the overload and narrow the DSL level once, before the first chunk.
let private validateThreshold (level:IConvertible) =
    if isNull level then nullArg "level"
    match level with
    | :? byte | :? sbyte | :? int16 | :? uint16 | :? int32 | :? uint32
    | :? int64 | :? uint64 | :? float32 | :? double -> ()
    | _ -> invalidArg "level" "Expected an integer or floating-point threshold."
let thresholdLevelUInt16 (level:IConvertible) =
    validateThreshold level
    uint16 (Math.Clamp(Math.Ceiling(level.ToDouble(null)), 0., float UInt16.MaxValue))

let thresholdInto<'T when 'T:equality> (level:IConvertible) : Chunk<'T> -> Chunk<byte> -> unit =
    validateThreshold level
    let floating () = level.ToDouble(null)
    let integer lo hi = Math.Clamp(Math.Ceiling (floating()), lo, hi)
    if typeof<'T> = typeof<byte> then
        let t = byte (integer 0. 255.)
        fun src dst -> Native.ThresholdInto(samples<byte> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<sbyte> then
        let t = sbyte (integer (float SByte.MinValue) (float SByte.MaxValue))
        fun src dst -> Native.ThresholdInto(samples<sbyte> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<uint16> then
        let t = thresholdLevelUInt16 level
        fun src dst -> Native.ThresholdInto(samples<uint16> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<int16> then
        let t = int16 (integer (float Int16.MinValue) (float Int16.MaxValue))
        fun src dst -> Native.ThresholdInto(samples<int16> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<uint32> then
        let t = uint32 (integer 0. (float UInt32.MaxValue))
        fun src dst -> Native.ThresholdInto(samples<uint32> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<int32> then
        let t = int32 (integer (float Int32.MinValue) (float Int32.MaxValue))
        fun src dst -> Native.ThresholdInto(samples<int32> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<float32> then
        let t = float32 (floating())
        fun src dst -> Native.ThresholdInto(samples<float32> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<double> then
        let t = floating()
        fun src dst -> Native.ThresholdInto(samples<double> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<int64> then
        let t =
            match level with
            | :? int64 as n -> n
            | :? uint64 as n -> int64 (min n (uint64 Int64.MaxValue))
            | _ ->
                let n = integer (float Int64.MinValue) (float Int64.MaxValue)
                if n >= float Int64.MaxValue then Int64.MaxValue else int64 n
        fun src dst -> Native.ThresholdInto(samples<int64> src.Bytes src.ByteLength, t, Chunk.span dst)
    elif typeof<'T> = typeof<uint64> then
        let t =
            match level with
            | :? uint64 as n -> n
            | :? int64 as n -> uint64 (max n 0L)
            | _ ->
                let n = integer 0. (float UInt64.MaxValue)
                if n >= float UInt64.MaxValue then UInt64.MaxValue else uint64 n
        fun src dst -> Native.ThresholdInto(samples<uint64> src.Bytes src.ByteLength, t, Chunk.span dst)
    else invalidArg "T" "Unsupported threshold sample type."

let threshold<'T when 'T:equality> level =
    let run = thresholdInto<'T> level
    fun (src:Chunk<'T>) -> compute src.Size (run src)

type Direction = AlongX | AlongY | AlongZ
type private Filter = Fixed of int * int * int | Pass of Direction

// The binding uses a 24-byte descriptor plus an 8-byte pin above 64 inputs.
let descriptorBudget count = if count <= 64UL then 0UL else 32UL * count

// A descriptor never owns or pins storage. The caller owns the chunk until
// the synchronous native call returns, including on exceptional exits.
let borrowPlane z (c:Chunk<'T>) = Plane(z,c.Bytes,c.ByteLength)

let describePlanes (region:PlaneRegion) (items:Chunk<'T>[]) (table:Plane[]) =
    let size = items[0].Size
    let w,h,d = size
    if w=0UL || h=0UL || d<>1UL then invalidArg "items" "Expected nonempty XY slices."
    for i = 0 to items.Length-1 do
        let c = items[i]
        if c.Size <> size then invalidArg "items" "Inconsistent XY sizes."
        table[i] <- borrowPlane (region.First + uint64 i) c
    ArraySegment<Plane>(table,0,items.Length)

let inline private withBorrowedPlanes region (items:Chunk<'T>[]) run =
    let pool = Buffers.ArrayPool<Plane>.Shared
    let table = pool.Rent items.Length
    try
        run (describePlanes region items table)
    finally
        Array.Clear(table,0,items.Length)
        pool.Return table

let private checkRange region length first count =
    if region.First <> first || length <> count then invalidArg "items" "Incomplete plane coverage."

let inline private withLoan size run =
    if size = 0 then run Array.empty<byte> 0
    else
        let pool = Buffers.ArrayPool<byte>.Shared
        let buffer = pool.Rent size
        try run buffer size
        finally pool.Return buffer

// A borrowed plane is a view, not an owning Chunk. Validate against
// active storage (not the capacity of an oversized ArrayPool rental).
let planeBytes (c:Chunk<'T>) =
    let w,h,d = c.Size
    let bytes = Checked.(*) (Checked.(*) w h) (uint64 (Runtime.CompilerServices.Unsafe.SizeOf<'T>()))
    if bytes=0UL || d=0UL || c.ByteLength<0 || c.ByteLength>c.Bytes.Length ||
       Checked.(*) bytes d <> uint64 c.ByteLength then
        Interlocked.Increment(&errors) |> ignore
        invalidArg "chunk" "Chunk dimensions and active byte length disagree."
    int bytes

let borrowAt z (c:Chunk<'T>) planeBytes (local:uint64) =
    let offset = Checked.(*) local (uint64 planeBytes)
    if planeBytes <= 0 || c.ByteLength < planeBytes || offset > uint64 (c.ByteLength-planeBytes) then
        invalidArg "local" "Plane outside the active chunk."
    Plane(z,c.Bytes,int offset,planeBytes)

let planeSpan (dst:Chunk<'T>) (local:int) =
    let _,_,d = dst.Size
    let length = dst.ByteLength / int d
    dst.Bytes.AsSpan(Checked.(*) local length,length)

let private filterPlane filter (weights:float32[]) (region:PlaneRegion) (inputs:ArraySegment<Plane>) (dst:Chunk<'T>) local =
    let w,h,_ = dst.Size
    let axis,n =
        match filter with
        | Fixed (_,_,kz) -> Axis.Z,kz
        | Pass AlongX -> Axis.X,weights.Length
        | Pass AlongY -> Axis.Y,weights.Length
        | Pass AlongZ -> Axis.Z,weights.Length
    let struct (first,count) = Native.AxisInputRange(region.Depth,region.Z,axis,n)
    checkRange region inputs.Count first count
    let bytes =
        if typeof<'T> = typeof<uint32> then Native.WindowWorkspaceBytes inputs.Count
        else Native.PlaneWorkspaceBytes inputs.Count
    withLoan bytes (fun buffer length ->
        let workspace = buffer.AsSpan(0,length)
        let src = ReadOnlySpan<Plane>.op_Implicit inputs
        let taps = ReadOnlySpan<float32>(weights)
        let active = planeSpan dst local
        let depth,z = region.Depth,region.Z
        match filter with
        | Fixed (kx,ky,kz) ->
            let x,y,k = uint64 kx,uint64 ky,uint64 kz
            if typeof<'T> = typeof<byte> then
                Native.ConvolvePlaneInto(depth,h,w,z,src,k,y,x,taps,active,workspace)
            elif typeof<'T> = typeof<sbyte> then
                Native.ConvolvePlaneInto(depth,h,w,z,src,k,y,x,taps,MemoryMarshal.Cast<byte,sbyte>(active),workspace)
            elif typeof<'T> = typeof<uint16> then
                Native.ConvolvePlaneInto(depth,h,w,z,src,k,y,x,taps,MemoryMarshal.Cast<byte,uint16>(active),workspace)
            elif typeof<'T> = typeof<int16> then
                Native.ConvolvePlaneInto(depth,h,w,z,src,k,y,x,taps,MemoryMarshal.Cast<byte,int16>(active),workspace)
            elif typeof<'T> = typeof<int32> then
                Native.ConvolvePlaneInto(depth,h,w,z,src,k,y,x,taps,MemoryMarshal.Cast<byte,int32>(active),workspace)
            elif typeof<'T> = typeof<uint32> then
                Native.ConvolveWindowInto<uint32,single>(Shape3(depth,h,w),src,z,Shape3(k,y,x),taps,
                    MemoryMarshal.Cast<byte,uint32>(active),workspace)
            elif typeof<'T> = typeof<float32> then
                Native.ConvolvePlaneInto(depth,h,w,z,src,k,y,x,taps,MemoryMarshal.Cast<byte,float32>(active),workspace)
            else invalidArg "dst" "Unsupported convolution type."
        | Pass _ ->
            if typeof<'T> = typeof<byte> then
                Native.ConvolveAxisPlaneInto(depth,h,w,z,src,axis,taps,active,workspace)
            elif typeof<'T> = typeof<sbyte> then
                Native.ConvolveAxisPlaneInto(depth,h,w,z,src,axis,taps,MemoryMarshal.Cast<byte,sbyte>(active),workspace)
            elif typeof<'T> = typeof<uint16> then
                Native.ConvolveAxisPlaneInto(depth,h,w,z,src,axis,taps,MemoryMarshal.Cast<byte,uint16>(active),workspace)
            elif typeof<'T> = typeof<int16> then
                Native.ConvolveAxisPlaneInto(depth,h,w,z,src,axis,taps,MemoryMarshal.Cast<byte,int16>(active),workspace)
            elif typeof<'T> = typeof<int32> then
                Native.ConvolveAxisPlaneInto(depth,h,w,z,src,axis,taps,MemoryMarshal.Cast<byte,int32>(active),workspace)
            elif typeof<'T> = typeof<uint32> then
                Native.ConvolveAxisWindowInto<uint32,single>(Shape3(depth,h,w),src,z,axis,taps,
                    MemoryMarshal.Cast<byte,uint32>(active),workspace)
            elif typeof<'T> = typeof<float32> then
                Native.ConvolveAxisPlaneInto(depth,h,w,z,src,axis,taps,MemoryMarshal.Cast<byte,float32>(active),workspace)
            else invalidArg "dst" "Unsupported axis type.")


let fixedPlane kx ky kz weights = filterPlane (Fixed(kx,ky,kz)) weights
let axisPlane direction taps = filterPlane (Pass direction) taps

let private filterInto filter weights region (items:Chunk<'T>[]) (dst:Chunk<'T>) =
    withBorrowedPlanes region items (fun inputs -> filterPlane filter weights region inputs dst 0)

let convolveInto kx ky kz weights items dst =
    filterInto (Fixed(kx,ky,kz)) weights {Depth=uint64 kz;Z=uint64 (kz/2);First=0UL} items dst

let convolve kx ky kz weights region (items:Chunk<'T>[]) =
    compute items[0].Size (filterInto (Fixed(kx,ky,kz)) weights region items)

let axisPass direction taps region (items:Chunk<'T>[]) =
    let center = items[int (region.Z-region.First)]
    compute center.Size (filterInto (Pass direction) taps region items) |> Chunk.withSameIndex center

// Planning does not process a plane and must not inflate kernel call counts.
let planGaussianAxis (sigma:float) (width:uint option) : float32[] option =
    let pass = Native.PlanGaussianAxis(sigma, Option.toNullable width)
    if pass.IsIdentity then None else Some (pass.Taps.ToArray())

// Only stateless, per-call bounds are valid here. Loans are charged separately.
let private filterPayloads = lazy (
    use stream = typeof<Native>.Assembly.GetManifestResourceStream("ChunkProcessing.Memory.csv")
    if isNull stream then invalidOp "Missing ChunkProcessing memory table."
    use reader = new IO.StreamReader(stream)
    if reader.ReadLine() <> "operation,phase,quality,units,peak_bytes_per_unit,retained_bytes_per_unit,loan_query" then
        invalidOp "Unsupported ChunkProcessing memory table."
    dict [
        while not reader.EndOfStream do
            match reader.ReadLine().Split(',') with
            | [| name; "apply"; ("exact" | "upper"); "one"; peak; "0"; _ |] ->
                yield name, UInt64.Parse(peak, Globalization.CultureInfo.InvariantCulture)
            | _ -> () ])

let private filterBudget operation window count =
    let name = "Native." + operation + (if window then "WindowInto" else "PlaneInto")
    let bytes = if window then Native.WindowWorkspaceBytes count else Native.PlaneWorkspaceBytes count
    let rental = if bytes = 0 then 0UL else Numerics.BitOperations.RoundUpToPowerOf2(max 16UL (uint64 bytes))
    match filterPayloads.Value.TryGetValue name with
    | true, peak -> Checked.(+) rental peak
    | _ -> invalidOp $"Missing stateless memory bound for {name}."

let convolutionBudget<'T> axis count =
    if typeof<'T> = typeof<uint32> then
        filterBudget (if axis then "ConvolveAxis" else "Convolve") true count
    else descriptorBudget (uint64 count)

let extremaBudget<'T> minimum =
    let plane = isWideInteger<'T> || (not minimum && typeof<'T> = typeof<uint16>)
    filterBudget (if minimum then "Minimum" else "Maximum") (not plane) 3

let private extremaWindow<'T when 'T:unmanaged and 'T:struct and 'T:(new:unit -> 'T) and 'T :> ValueType>
    minimum shape z (inputs:ArraySegment<Plane>) (bytes:byte[]) offset length =
    withLoan (Native.WindowWorkspaceBytes inputs.Count) (fun buffer size ->
        let src = ReadOnlySpan<Plane>.op_Implicit inputs
        let output = MemoryMarshal.Cast<byte,'T>(bytes.AsSpan(offset,length))
        let loan = buffer.AsSpan(0,size)
        if minimum then Native.MinimumWindowInto<'T>(shape,src,z,output,loan)
        else Native.MaximumWindowInto<'T>(shape,src,z,output,loan))

let extremaPlane minimum (region:PlaneRegion) (inputs:ArraySegment<Plane>) (dst:Chunk<'T>) local =
    let w,h,_ = dst.Size
    let src = ReadOnlySpan<Plane>.op_Implicit inputs
    let active = planeSpan dst local
    if not minimum && typeof<'T> = typeof<uint16> then
        Native.MaximumPlaneInto(region.Depth,h,w,region.Z,src,MemoryMarshal.Cast<byte,uint16>(active))
    elif typeof<'T> = typeof<int64> then
        let output = MemoryMarshal.Cast<byte,int64>(active)
        if minimum then Native.MinimumPlaneInto(region.Depth,h,w,region.Z,src,output)
        else Native.MaximumPlaneInto(region.Depth,h,w,region.Z,src,output)
    elif typeof<'T> = typeof<uint64> then
        let output = MemoryMarshal.Cast<byte,uint64>(active)
        if minimum then Native.MinimumPlaneInto(region.Depth,h,w,region.Z,src,output)
        else Native.MaximumPlaneInto(region.Depth,h,w,region.Z,src,output)
    else
        let shape = Shape3(region.Depth,h,w)
        let length = active.Length
        let inline run (_:'S) =
            extremaWindow<'S> minimum shape region.Z inputs dst.Bytes (length*local) length
        if typeof<'T> = typeof<byte> then run 0uy
        elif typeof<'T> = typeof<sbyte> then run 0y
        elif typeof<'T> = typeof<uint16> then run 0us
        elif typeof<'T> = typeof<int16> then run 0s
        elif typeof<'T> = typeof<uint32> then run 0u
        elif typeof<'T> = typeof<int32> then run 0
        elif typeof<'T> = typeof<float32> then run 0.f
        elif typeof<'T> = typeof<double> then run 0.
        else invalidArg "items" "Unsupported extrema type."

let private medianScratchLength<'T> (shape:Shape3) r minimum =
    if typeof<'T> = typeof<byte> then Native.MedianPreferredScratchLength<byte>(shape,r)
    elif typeof<'T> = typeof<uint16> then Native.MedianPreferredScratchLength<uint16>(shape,r)
    else minimum

let medianScratchCapacity<'T> (radius:int) =
    // At planning time only the plane area is known. Assume three active
    // axes, without rejecting large radii that fit a lower-dimensional input.
    let k = 2UL * uint64 radius + 1UL
    let cap = uint64 Array.MaxLength
    let cube = min cap (k*k) * k
    if cube >= cap then cap
    else
        let n = medianScratchLength<'T> (Shape3(2UL,2UL,2UL)) (uint radius) (int cube)
        // Shared ArrayPool buckets start at 16 elements, not 16 bytes.
        min cap (Numerics.BitOperations.RoundUpToPowerOf2(max 16UL (uint64 n)))

let private windowMedian<'T> =
    typeof<'T> = typeof<sbyte> || typeof<'T> = typeof<int16> ||
    typeof<'T> = typeof<uint32> || typeof<'T> = typeof<double>

let medianBudget<'T> (count:uint64) =
    filterBudget "Median" windowMedian<'T> (Checked.int count)

let medianPlane (radius:int) (region:PlaneRegion) (inputs:ArraySegment<Plane>) (dst:Chunk<'T>) local =
    let w,h,_ = dst.Size
    let shape = Shape3(region.Depth,h,w)
    let z,r = region.Z,uint radius
    let struct (first,count,minimum) = Native.MedianRequirementsFor(shape,z,r)
    checkRange region inputs.Count first count
    // The active span opts into the kernel. Never expose the rental tail.
    let n = medianScratchLength<'T> shape r minimum
    let bytes =
        if windowMedian<'T> then Native.WindowWorkspaceBytes inputs.Count
        else Native.PlaneWorkspaceBytes inputs.Count
    withLoan bytes (fun buffer length ->
        let pool = Buffers.ArrayPool<'T>.Shared
        if n > Array.MaxLength then invalidArg "radius" "Median scratch exceeds managed array bounds."
        let scratch = pool.Rent n
        try
            let work = buffer.AsSpan(0,length)
            let src = ReadOnlySpan<Plane>.op_Implicit inputs
            let active = planeSpan dst local
            if typeof<'T> = typeof<byte> then
                Native.MedianPlaneInto(shape,z,src,r,active,
                    (unbox<byte[]> (box scratch)).AsSpan(0,n),work)
            elif typeof<'T> = typeof<uint16> then
                Native.MedianPlaneInto(shape,z,src,r,MemoryMarshal.Cast<byte,uint16>(active),
                    (unbox<uint16[]> (box scratch)).AsSpan(0,n),work)
            elif typeof<'T> = typeof<int32> then
                Native.MedianPlaneInto(shape,z,src,r,MemoryMarshal.Cast<byte,int32>(active),
                    (unbox<int32[]> (box scratch)).AsSpan(0,n),work)
            elif typeof<'T> = typeof<float32> then
                Native.MedianPlaneInto(shape,z,src,r,MemoryMarshal.Cast<byte,float32>(active),
                    (unbox<float32[]> (box scratch)).AsSpan(0,n),work)
            elif typeof<'T> = typeof<int64> then
                Native.MedianPlaneInto(shape,z,src,r,MemoryMarshal.Cast<byte,int64>(active),
                    (unbox<int64[]> (box scratch)).AsSpan(0,n),work)
            elif typeof<'T> = typeof<uint64> then
                Native.MedianPlaneInto(shape,z,src,r,MemoryMarshal.Cast<byte,uint64>(active),
                    (unbox<uint64[]> (box scratch)).AsSpan(0,n),work)
            elif typeof<'T> = typeof<sbyte> then
                Native.MedianWindowInto<sbyte>(shape,src,z,r,MemoryMarshal.Cast<byte,sbyte>(active),
                    (unbox<sbyte[]> (box scratch)).AsSpan(0,n),Boundary.Zero,work)
            elif typeof<'T> = typeof<int16> then
                Native.MedianWindowInto<int16>(shape,src,z,r,MemoryMarshal.Cast<byte,int16>(active),
                    (unbox<int16[]> (box scratch)).AsSpan(0,n),Boundary.Zero,work)
            elif typeof<'T> = typeof<uint32> then
                Native.MedianWindowInto<uint32>(shape,src,z,r,MemoryMarshal.Cast<byte,uint32>(active),
                    (unbox<uint32[]> (box scratch)).AsSpan(0,n),Boundary.Zero,work)
            elif typeof<'T> = typeof<double> then
                Native.MedianWindowInto<double>(shape,src,z,r,MemoryMarshal.Cast<byte,double>(active),
                    (unbox<double[]> (box scratch)).AsSpan(0,n),Boundary.Zero,work)
            else invalidArg "dst" "Unsupported median type."
        finally pool.Return scratch)

let private geometryShape (src:Chunk<'T>) =
    let w,h,d = src.Size
    if d <> 1UL || w = 0UL || h = 0UL || w > uint64 Int32.MaxValue || h > uint64 Int32.MaxValue then
        invalidArg "src" "Expected a nonempty XY plane."
    Shape2(h,w)

let private geometrySize (w:uint) (h:uint) =
    if w = 0u || h = 0u || w > uint Int32.MaxValue || h > uint Int32.MaxValue then
        invalidArg "size" "Expected positive output dimensions fitting Int32."
    uint64 w,uint64 h,1UL

let private sampling nearest = if nearest then Interpolation.Nearest else Interpolation.Linear

let resample2D nearest (width:uint) (height:uint) (sx:float) (sy:float) (src:Chunk<'T>) : Chunk<'T> =
    let input = geometryShape src
    let output = Shape2(uint64 height,uint64 width)
    let mode = sampling nearest
    compute (geometrySize width height) (fun dst ->
        let active = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'T> = typeof<byte> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<byte> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,byte>(active))
        elif typeof<'T> = typeof<sbyte> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<sbyte> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,sbyte>(active))
        elif typeof<'T> = typeof<uint16> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<uint16> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,uint16>(active))
        elif typeof<'T> = typeof<int16> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<int16> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,int16>(active))
        elif typeof<'T> = typeof<int32> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<int32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,int32>(active))
        elif typeof<'T> = typeof<uint32> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<uint32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,uint32>(active))
        elif typeof<'T> = typeof<float32> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<float32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,float32>(active))
        elif typeof<'T> = typeof<double> then
            Native.Resample2DInto(input,output,sx,sy,mode,samples<double> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,double>(active))
        else invalidArg "src" "Unsupported resampling type.")

let resizePair nearest (width:uint) (height:uint) (sx:float) (sy:float) (fraction:float)
               (lower:Chunk<'T>) (upper:Chunk<'T>) : Chunk<'T> =
    let input = geometryShape lower
    if lower.Size <> upper.Size then invalidArg "upper" "Expected equal source plane sizes."
    let output = Shape2(uint64 height,uint64 width)
    let mode = sampling nearest
    compute (geometrySize width height) (fun dst ->
        let active = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'T> = typeof<byte> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<byte> lower.Bytes lower.ByteLength,samples<byte> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,byte>(active))
        elif typeof<'T> = typeof<sbyte> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<sbyte> lower.Bytes lower.ByteLength,samples<sbyte> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,sbyte>(active))
        elif typeof<'T> = typeof<uint16> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<uint16> lower.Bytes lower.ByteLength,samples<uint16> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,uint16>(active))
        elif typeof<'T> = typeof<int16> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<int16> lower.Bytes lower.ByteLength,samples<int16> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,int16>(active))
        elif typeof<'T> = typeof<int32> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<int32> lower.Bytes lower.ByteLength,samples<int32> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,int32>(active))
        elif typeof<'T> = typeof<uint32> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<uint32> lower.Bytes lower.ByteLength,samples<uint32> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,uint32>(active))
        elif typeof<'T> = typeof<float32> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<float32> lower.Bytes lower.ByteLength,samples<float32> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,float32>(active))
        elif typeof<'T> = typeof<double> then
            Native.ResizePairInto(input,output,sx,sy,fraction,mode,
                samples<double> lower.Bytes lower.ByteLength,samples<double> upper.Bytes upper.ByteLength,MemoryMarshal.Cast<byte,double>(active))
        else invalidArg "lower" "Unsupported resize type.")

let euler2D (inverse:bool) (cx:float,cy:float,angle:float) (dx:float,dy:float) (src:Chunk<'T>) : Chunk<'T> =
    let shape = geometryShape src
    compute src.Size (fun dst ->
        let active = dst.Bytes.AsSpan(0,dst.ByteLength)
        if typeof<'T> = typeof<byte> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<byte> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,byte>(active))
        elif typeof<'T> = typeof<sbyte> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<sbyte> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,sbyte>(active))
        elif typeof<'T> = typeof<uint16> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<uint16> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,uint16>(active))
        elif typeof<'T> = typeof<int16> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<int16> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,int16>(active))
        elif typeof<'T> = typeof<int32> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<int32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,int32>(active))
        elif typeof<'T> = typeof<uint32> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<uint32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,uint32>(active))
        elif typeof<'T> = typeof<float32> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<float32> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,float32>(active))
        elif typeof<'T> = typeof<double> then
            Native.Euler2DInto(shape,cx,cy,angle,dx,dy,inverse,Interpolation.Linear,
                samples<double> src.Bytes src.ByteLength,MemoryMarshal.Cast<byte,double>(active))
        else invalidArg "src" "Unsupported Euler type.")

let distanceSlab (radius:uint) (start:int) (count:int) (items:Chunk<byte>[]) : Chunk<float32> list =
    // Drop only our empty padding markers. A complete interior halo puts
    // the local virtual background strictly outside the emitted band.
    let mutable first = 0
    let mutable last = items.Length
    while first < start && items[first].Size = (0UL,0UL,0UL) do first <- first+1
    while last > start+count && items[last-1].Size = (0UL,0UL,0UL) do last <- last-1
    let size = items[start].Size
    let w,h,d = size
    if d <> 1UL || w = 0UL || h = 0UL then invalidArg "items" "Expected nonempty mask planes."
    let masks = Array.init (last-first) (fun i ->
        let c = items[first+i]
        if c.Size <> size then invalidArg "items" "Expected equal mask plane sizes."
        borrowPlane (uint64 i) c)
    let shape = Shape3(uint64 masks.Length,h,w)
    let scratch = Native.DistanceScratchFor(shape,uint count,radius)
    let fieldPool = Buffers.ArrayPool<double>.Shared
    let linePool = Buffers.ArrayPool<byte>.Shared
    let outputs = Array.zeroCreate<Chunk<float32>> count
    let mutable rented = 0
    let run (field:double[]) (line:byte[]) =
        try
            let destinations = Array.init count (fun i ->
                let c = Chunk.create<float32> size
                outputs[i] <- c
                rented <- rented+1
                borrowPlane (uint64 (start-first+i)) c)
            invoke (fun () ->
                Native.SignedDistanceSlabInto(shape,radius,ReadOnlySpan<Plane>(masks),
                    ReadOnlySpan<Plane>(destinations),field.AsSpan(0,scratch.FieldLength),line.AsSpan(0,scratch.LineBytes)))
            Array.toList outputs
        with _ ->
            for i = 0 to rented-1 do Chunk.decRef outputs[i]
            reraise()
    let field = fieldPool.Rent scratch.FieldLength
    try
        let line = linePool.Rent scratch.LineBytes
        try run field line
        finally linePool.Return line
    finally
        fieldPool.Return field

type VectorStencil = Gradient | Hessian
type ScalarStencil = Laplacian | SobelMagnitude

type EigenResult = Values | Vector of int | System3

let eigen3 result (matrix:VectorChunk<float32>) =
    let a = matrix.Components
    if a.Length <> 6 || a |> Array.exists (fun c -> c.Size <> matrix.SpatialSize) then
        invalidArg "matrix" "Expected six equal XX, XY, XZ, YY, YZ, ZZ components."
    let dst = Array.zeroCreate<Chunk<float32>> (if result=System3 then 12 else 3)
    let mutable rented = 0
    try
        while rented < dst.Length do
            dst[rented] <- Chunk.create<float32> matrix.SpatialSize |> Chunk.withSameIndex a[0]
            rented <- rented+1
        invoke (fun () ->
            let xx = samples<float32> a[0].Bytes a[0].ByteLength
            let xy = samples<float32> a[1].Bytes a[1].ByteLength
            let xz = samples<float32> a[2].Bytes a[2].ByteLength
            let yy = samples<float32> a[3].Bytes a[3].ByteLength
            let yz = samples<float32> a[4].Bytes a[4].ByteLength
            let zz = samples<float32> a[5].Bytes a[5].ByteLength
            match result with
            | Values ->
                Native.SymmetricEigenvalues3Into(xx,xy,xz,yy,yz,zz,
                    Chunk.span dst[0],Chunk.span dst[1],Chunk.span dst[2])
            | Vector index ->
                Native.SymmetricEigenvector3Into(xx,xy,xz,yy,yz,zz,
                    index,Chunk.span dst[0],Chunk.span dst[1],Chunk.span dst[2])
            | System3 ->
                Native.SymmetricEigensystem3Into(xx,xy,xz,yy,yz,zz,
                    Chunk.span dst[0],Chunk.span dst[1],Chunk.span dst[2],Chunk.span dst[3],Chunk.span dst[4],Chunk.span dst[5],
                    Chunk.span dst[6],Chunk.span dst[7],Chunk.span dst[8],Chunk.span dst[9],Chunk.span dst[10],Chunk.span dst[11]))
        { SpatialSize=matrix.SpatialSize; Components=dst }
    with _ ->
        for i = 0 to rented-1 do Chunk.decRef dst[i]
        reraise()

let vectorStencilAt (op:VectorStencil) (region:PlaneRegion) (items:Chunk<float32>[]) : VectorChunk<float32> =
    let center = items[int (region.Z-region.First)]
    let w,h,_ = center.Size
    let shape = Shape3(region.Depth,h,w)

    let outputs = Array.zeroCreate<Chunk<float32>> (match op with Gradient -> 3 | Hessian -> 6)
    let mutable rented = 0
    try
        while rented < outputs.Length do
            outputs[rented] <- Chunk.create<float32> center.Size |> Chunk.withSameIndex center
            rented <- rented + 1
        invoke (fun () ->
            withBorrowedPlanes region items <| fun inputs ->
            let planes = ReadOnlySpan<Plane>.op_Implicit inputs
            match op with
            | Gradient ->
                Native.GradientPlaneInto(shape,region.Z,planes,
                    Chunk.span outputs[0],Chunk.span outputs[1],Chunk.span outputs[2])
            | Hessian ->
                Native.HessianPlaneInto(shape,region.Z,planes,
                    Chunk.span outputs[0],Chunk.span outputs[1],Chunk.span outputs[2],
                    Chunk.span outputs[3],Chunk.span outputs[4],Chunk.span outputs[5]))
        { SpatialSize = center.Size; Components = outputs }
    with _ ->
        for i = 0 to rented-1 do Chunk.decRef outputs[i]
        reraise()

let scalarStencilAt (op:ScalarStencil) (region:PlaneRegion) (items:Chunk<float32>[]) : Chunk<float32> =
    let w,h,_ = items[0].Size
    let shape = Shape3(region.Depth,h,w)
    compute items[0].Size (fun dst ->
        withBorrowedPlanes region items <| fun inputs ->
        let src = ReadOnlySpan<Plane>.op_Implicit inputs
        match op with
        | Laplacian -> Native.LaplacianPlaneInto(shape,region.Z,src,Chunk.span dst)
        | SobelMagnitude -> Native.SobelMagnitudePlaneInto(shape,region.Z,src,Chunk.span dst))
