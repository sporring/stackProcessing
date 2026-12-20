// SPDX-License-Identifier: MPL-2.0
namespace ChunkCore

open System
open System.Numerics
open System.Runtime.InteropServices
open Chunk

module internal ChunkScalarOps =

    let inline private clampRoundDoubleToSByte (value: double) =
        if Double.IsNaN value then
            0y
        elif value <= double SByte.MinValue then
            SByte.MinValue
        elif value >= double SByte.MaxValue then
            SByte.MaxValue
        else
            sbyte (Math.Round value)

    let inline private clampRoundDoubleToByte (value: double) =
        if Double.IsNaN value || value <= 0.0 then
            0uy
        elif value >= double Byte.MaxValue then
            Byte.MaxValue
        else
            byte (Math.Round value)

    let inline private clampRoundDoubleToInt16 (value: double) =
        if Double.IsNaN value then
            0s
        elif value <= double Int16.MinValue then
            Int16.MinValue
        elif value >= double Int16.MaxValue then
            Int16.MaxValue
        else
            int16 (Math.Round value)

    let inline private clampRoundDoubleToUInt16 (value: double) =
        if Double.IsNaN value || value <= 0.0 then
            0us
        elif value >= double UInt16.MaxValue then
            UInt16.MaxValue
        else
            uint16 (Math.Round value)

    let inline private clampRoundDoubleToInt32 (value: double) =
        if Double.IsNaN value then
            0
        elif value <= double Int32.MinValue then
            Int32.MinValue
        elif value >= double Int32.MaxValue then
            Int32.MaxValue
        else
            int32 (Math.Round value)

    let inline private clampRoundDoubleToUInt32 (value: double) =
        if Double.IsNaN value || value <= 0.0 then
            0u
        elif value >= double UInt32.MaxValue then
            UInt32.MaxValue
        else
            uint32 (Math.Round value)

    let inline clampRoundDoubleToInt64 (value: double) =
        if Double.IsNaN value then
            0L
        elif value <= double Int64.MinValue then
            Int64.MinValue
        elif value >= double Int64.MaxValue then
            Int64.MaxValue
        else
            int64 (Math.Round value)

    let inline clampRoundDoubleToUInt64 (value: double) =
        if Double.IsNaN value || value <= 0.0 then
            0UL
        elif value >= double UInt64.MaxValue then
            UInt64.MaxValue
        else
            uint64 (Math.Round value)

    let private thresholdUInt8Vector (threshold: byte) (inputPixels: Span<byte>) (outputPixels: Span<byte>) =
        let width = Vector<byte>.Count
        let vectorEnd = inputPixels.Length - inputPixels.Length % width
        let thresholdVector = Vector<byte>(threshold)
        let oneVector = Vector<byte>(1uy)
        let mutable i = 0

        while i < vectorEnd do
            let values = Vector<byte>(inputPixels.Slice(i, width))
            let mask = Vector.GreaterThanOrEqual(values, thresholdVector)
            let selected: Vector<byte> = Vector.BitwiseAnd(mask, oneVector)
            let mutable lane = 0
            while lane < width do
                outputPixels[i + lane] <- selected[lane]
                lane <- lane + 1
            i <- i + width

        while i < inputPixels.Length do
            outputPixels[i] <- if inputPixels[i] >= threshold then 1uy else 0uy
            i <- i + 1

    let private thresholdUInt16Vector (threshold: uint16) (inputPixels: Span<uint16>) (outputPixels: Span<uint16>) =
        let width = Vector<uint16>.Count
        let vectorEnd = inputPixels.Length - inputPixels.Length % width
        let thresholdVector = Vector<uint16>(threshold)
        let oneVector = Vector<uint16>(1us)
        let mutable i = 0

        while i < vectorEnd do
            let values = Vector<uint16>(inputPixels.Slice(i, width))
            let mask = Vector.GreaterThanOrEqual(values, thresholdVector)
            Vector.BitwiseAnd(mask, oneVector).CopyTo(outputPixels.Slice(i, width))
            i <- i + width

        while i < inputPixels.Length do
            outputPixels[i] <- if inputPixels[i] >= threshold then 1us else 0us
            i <- i + 1

    let private thresholdFloat32Vector (threshold: float32) (inputPixels: Span<float32>) (outputPixels: Span<float32>) =
        let width = Vector<float32>.Count
        let vectorEnd = inputPixels.Length - inputPixels.Length % width
        let thresholdVector = Vector<float32>(threshold)
        let oneVector = Vector<float32>(1.0f)
        let zeroVector = Vector<float32>.Zero
        let mutable i = 0

        while i < vectorEnd do
            let values = Vector<float32>(inputPixels.Slice(i, width))
            let mask = Vector.GreaterThanOrEqual(values, thresholdVector)
            Vector.ConditionalSelect(mask, oneVector, zeroVector).CopyTo(outputPixels.Slice(i, width))
            i <- i + width

        while i < inputPixels.Length do
            outputPixels[i] <- if inputPixels[i] >= threshold then 1.0f else 0.0f
            i <- i + 1

    let thresholdNativeChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (threshold: double) (chunk: Chunk<'T>) =
        let output = Chunk.create<'T> chunk.Size
        try
            let t = typeof<'T>
            if t = typeof<uint8> then
                let threshold = byte (Math.Clamp(Math.Ceiling(threshold), 0.0, 255.0))
                let inputPixels = chunk.Bytes.AsSpan(0, chunk.ByteLength)
                let outputPixels = output.Bytes.AsSpan(0, output.ByteLength)
                thresholdUInt8Vector threshold inputPixels outputPixels
            elif t = typeof<int8> then
                let threshold = sbyte (Math.Clamp(Math.Ceiling(threshold), float SByte.MinValue, float SByte.MaxValue))
                let inputPixels = MemoryMarshal.Cast<byte, sbyte>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
                let outputPixels = MemoryMarshal.Cast<byte, sbyte>(output.Bytes.AsSpan(0, output.ByteLength))
                let mutable i = 0
                while i < inputPixels.Length do
                    outputPixels[i] <- if inputPixels[i] >= threshold then 1y else 0y
                    i <- i + 1
            elif t = typeof<uint16> then
                let threshold = uint16 (Math.Clamp(Math.Ceiling(threshold), 0.0, float UInt16.MaxValue))
                let inputPixels = MemoryMarshal.Cast<byte, uint16>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
                let outputPixels = MemoryMarshal.Cast<byte, uint16>(output.Bytes.AsSpan(0, output.ByteLength))
                thresholdUInt16Vector threshold inputPixels outputPixels
            elif t = typeof<int16> then
                let threshold = int16 (Math.Clamp(Math.Ceiling(threshold), float Int16.MinValue, float Int16.MaxValue))
                let inputPixels = MemoryMarshal.Cast<byte, int16>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
                let outputPixels = MemoryMarshal.Cast<byte, int16>(output.Bytes.AsSpan(0, output.ByteLength))
                let mutable i = 0
                while i < inputPixels.Length do
                    outputPixels[i] <- if inputPixels[i] >= threshold then 1s else 0s
                    i <- i + 1
            elif t = typeof<int32> then
                let threshold = int32 (Math.Clamp(Math.Ceiling(threshold), float Int32.MinValue, float Int32.MaxValue))
                let inputPixels = MemoryMarshal.Cast<byte, int32>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
                let outputPixels = MemoryMarshal.Cast<byte, int32>(output.Bytes.AsSpan(0, output.ByteLength))
                let mutable i = 0
                while i < inputPixels.Length do
                    outputPixels[i] <- if inputPixels[i] >= threshold then 1 else 0
                    i <- i + 1
            elif t = typeof<float32> then
                let threshold = float32 threshold
                let inputPixels = MemoryMarshal.Cast<byte, float32>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
                let outputPixels = MemoryMarshal.Cast<byte, float32>(output.Bytes.AsSpan(0, output.ByteLength))
                thresholdFloat32Vector threshold inputPixels outputPixels
            else
                invalidArg "T" $"ChunkFunctions.thresholdNative supports Int8, UInt8, Int16, UInt16, Int32, and Float32 chunks, got {t.Name}."
            output
        with
        | _ ->
            Chunk.decRef output
            reraise()

    let private readRealAsDouble<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (chunk: Chunk<'T>)
        index
        =
        let t = typeof<'T>
        if t = typeof<uint8> then
            double chunk.Bytes[index]
        elif t = typeof<int8> then
            let pixels = MemoryMarshal.Cast<byte, sbyte>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            double pixels[index]
        elif t = typeof<uint16> then
            let pixels = MemoryMarshal.Cast<byte, uint16>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            double pixels[index]
        elif t = typeof<int16> then
            let pixels = MemoryMarshal.Cast<byte, int16>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            double pixels[index]
        elif t = typeof<uint32> then
            let pixels = MemoryMarshal.Cast<byte, uint32>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            double pixels[index]
        elif t = typeof<int32> then
            let pixels = MemoryMarshal.Cast<byte, int32>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            double pixels[index]
        elif t = typeof<uint64> then
            let pixels = MemoryMarshal.Cast<byte, uint64>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            double pixels[index]
        elif t = typeof<int64> then
            let pixels = MemoryMarshal.Cast<byte, int64>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            double pixels[index]
        elif t = typeof<float32> then
            let pixels = MemoryMarshal.Cast<byte, float32>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            double pixels[index]
        elif t = typeof<float> then
            let pixels = MemoryMarshal.Cast<byte, float>(chunk.Bytes.AsSpan(0, chunk.ByteLength))
            pixels[index]
        else
            invalidArg "T" $"ChunkFunctions.cast supports real numeric chunks, got {t.Name}."

    let private writeNumericValue<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (output: Chunk<'T>)
        index
        real
        =
        let t = typeof<'T>
        if t = typeof<uint8> then
            output.Bytes[index] <- clampRoundDoubleToByte real
        elif t = typeof<int8> then
            let pixels = MemoryMarshal.Cast<byte, sbyte>(output.Bytes.AsSpan(0, output.ByteLength))
            pixels[index] <- clampRoundDoubleToSByte real
        elif t = typeof<uint16> then
            let pixels = MemoryMarshal.Cast<byte, uint16>(output.Bytes.AsSpan(0, output.ByteLength))
            pixels[index] <- clampRoundDoubleToUInt16 real
        elif t = typeof<int16> then
            let pixels = MemoryMarshal.Cast<byte, int16>(output.Bytes.AsSpan(0, output.ByteLength))
            pixels[index] <- clampRoundDoubleToInt16 real
        elif t = typeof<uint32> then
            let pixels = MemoryMarshal.Cast<byte, uint32>(output.Bytes.AsSpan(0, output.ByteLength))
            pixels[index] <- clampRoundDoubleToUInt32 real
        elif t = typeof<int32> then
            let pixels = MemoryMarshal.Cast<byte, int32>(output.Bytes.AsSpan(0, output.ByteLength))
            pixels[index] <- clampRoundDoubleToInt32 real
        elif t = typeof<uint64> then
            let pixels = MemoryMarshal.Cast<byte, uint64>(output.Bytes.AsSpan(0, output.ByteLength))
            pixels[index] <- clampRoundDoubleToUInt64 real
        elif t = typeof<int64> then
            let pixels = MemoryMarshal.Cast<byte, int64>(output.Bytes.AsSpan(0, output.ByteLength))
            pixels[index] <- clampRoundDoubleToInt64 real
        elif t = typeof<float32> then
            let pixels = MemoryMarshal.Cast<byte, float32>(output.Bytes.AsSpan(0, output.ByteLength))
            pixels[index] <- float32 real
        elif t = typeof<float> then
            let pixels = MemoryMarshal.Cast<byte, float>(output.Bytes.AsSpan(0, output.ByteLength))
            pixels[index] <- real
        else
            invalidArg "T" $"ChunkFunctions.cast supports real numeric chunks, got {t.Name}."

    let castChunk<'S, 'T when 'S: equality and 'S: (new: unit -> 'S) and 'S: struct and 'S :> ValueType
                            and 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
        (chunk: Chunk<'S>)
        =
        if typeof<'S> = typeof<'T> then
            unbox (box (ChunkLayoutOps.copyChunk chunk))
        elif NativeKernels.isScalar<'S> && NativeKernels.isScalar<'T> then
            if chunk.ByteLength = 0 then Chunk.create<'T> chunk.Size
            else NativeKernels.cast chunk
        else
            let output = Chunk.create<'T> chunk.Size
            try
                // A Float64 intermediate can round a 64-bit integer onto a Float32 midpoint.
                if typeof<'T> = typeof<float32> && typeof<'S> = typeof<int64> then
                    let src = NativeKernels.samples<int64> chunk.Bytes chunk.ByteLength
                    let dst = MemoryMarshal.Cast<byte,float32>(output.Bytes.AsSpan(0, output.ByteLength))
                    for i = 0 to src.Length - 1 do dst[i] <- float32 src[i]
                elif typeof<'T> = typeof<float32> && typeof<'S> = typeof<uint64> then
                    let src = NativeKernels.samples<uint64> chunk.Bytes chunk.ByteLength
                    let dst = MemoryMarshal.Cast<byte,float32>(output.Bytes.AsSpan(0, output.ByteLength))
                    for i = 0 to src.Length - 1 do dst[i] <- float32 src[i]
                else
                    let count = chunk.ByteLength / Marshal.SizeOf<'S>()
                    for i in 0 .. count - 1 do
                        writeNumericValue output i (readRealAsDouble chunk i)
                output
            with
            | _ ->
                Chunk.decRef output
                reraise()

    let inline private nextGaussian (rng: Random) mean stddev =
        let u1 = max Double.Epsilon (rng.NextDouble())
        let u2 = rng.NextDouble()
        mean + stddev * sqrt (-2.0 * log u1) * cos (2.0 * Math.PI * u2)

    let private nextPoisson (rng: Random) lambda =
        if lambda <= 0.0 then
            0.0
        elif lambda < 30.0 then
            let threshold = exp (-lambda)
            let mutable k = 0
            let mutable p = 1.0
            while p > threshold do
                k <- k + 1
                p <- p * rng.NextDouble()
            float (k - 1)
        else
            let sample = nextGaussian rng lambda (sqrt lambda)
            max 0.0 (Math.Round sample)

    let private defaultSaltAndPepperValues<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> =
        let t = typeof<'T>
        if t = typeof<float32> then double -Single.MaxValue, double Single.MaxValue
        elif t = typeof<float> then -Double.MaxValue, Double.MaxValue
        elif t = typeof<uint8> then 0.0, 255.0
        elif t = typeof<int8> then double SByte.MinValue, double SByte.MaxValue
        elif t = typeof<uint16> then 0.0, 65535.0
        elif t = typeof<int16> then double Int16.MinValue, double Int16.MaxValue
        elif t = typeof<int32> then double Int32.MinValue, double Int32.MaxValue
        elif t = typeof<uint32> then 0.0, double UInt32.MaxValue
        else invalidArg "T" $"Unsupported salt-and-pepper sample type {t.Name}."

    let internal saltPepper<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> probability pepper salt =
        let low, high = if probability <= 0. then 0., 0. else defaultSaltAndPepperValues<'T>
        NativeKernels.SaltPepper(probability, defaultArg pepper low, defaultArg salt high)

    let internal validateNoise op =
        let finite name value =
            if not (Double.IsFinite value) then invalidArg name "Noise parameters must be finite."
        match op with
        | NativeKernels.Normal(mean, stddev) ->
            finite "mean" mean
            finite "stddev" stddev
        | NativeKernels.Poisson lambda ->
            finite "lambda" lambda
            if lambda > 1099511627776. then invalidArg "lambda" "Poisson lambda must not exceed 2^40."
        | NativeKernels.SaltPepper(probability, pepper, salt) ->
            finite "probability" probability
            finite "pepper" pepper
            finite "salt" salt

    // Only the two unbound 64-bit integer types still use the host sampler.
    let private noise64 op (chunk: Chunk<'T>) =
        let rng = Random.Shared
        let draw =
            match op with
            | NativeKernels.Normal(mean, stddev) -> fun () -> nextGaussian rng mean stddev
            | NativeKernels.Poisson lambda -> fun () -> nextPoisson rng lambda
            | _ -> invalidArg "op" "Unsupported Int64/UInt64 noise operation."
        let output = Chunk.create<'T> chunk.Size
        try
            for i = 0 to chunk.ByteLength / 8 - 1 do
                writeNumericValue output i (readRealAsDouble chunk i + draw ())
            output
        with _ ->
            Chunk.decRef output
            reraise()

    let internal noiseAt op seed first (chunk: Chunk<'T>) =
        let result =
            match op with
            | _ when chunk.ByteLength = 0 -> ChunkLayoutOps.copyChunk chunk
            | NativeKernels.Normal(_, strength)
            | NativeKernels.Poisson strength
            | NativeKernels.SaltPepper(strength, _, _) when strength <= 0. -> ChunkLayoutOps.copyChunk chunk
            | _ when NativeKernels.isScalar<'T> -> NativeKernels.noise op seed first chunk
            | _ when typeof<'T> = typeof<int64> || typeof<'T> = typeof<uint64> -> noise64 op chunk
            | _ -> invalidArg "T" $"Unsupported noise sample type {typeof<'T>.Name}."
        Chunk.withSameIndex chunk result

    let internal noiseSeed () = uint64 (Random.Shared.NextInt64())
