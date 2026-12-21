// SPDX-License-Identifier: MPL-2.0
module StackFFT

open System
open System.IO
open FSharp.Control
open SlimPipeline
open StackCore

module ChunkKernel = ChunkCore.ChunkFunctions

let private chunkElementBytes<'T> =
    System.Runtime.InteropServices.Marshal.SizeOf<'T>()

let private chunkMemoryNeed<'T> nPixels =
    nPixels * uint64 (chunkElementBytes<'T>)

let private releaseUnaryChunk name f memoryNeed : Stage<Chunk<'T>, Chunk<'U>> =
    let mapper _debug chunk =
        try
            f chunk
        finally
            Chunk.decRef chunk

    Stage.map name mapper memoryNeed id

let private releaseBinaryChunk name f memoryNeed : Stage<Chunk<'T> * Chunk<'U>, Chunk<'V>> =
    let mapper _debug (a, b) =
        try
            f a b
        finally
            Chunk.decRef a
            Chunk.decRef b

    Stage.map name mapper memoryNeed id

let private validateSameSize name (a: Chunk<'T>) (b: Chunk<'U>) =
    if a.Size <> b.Size then
        invalidArg "b" $"{name}: chunk sizes differ: {a.Size} vs {b.Size}."

let private validateComplex64Interleaved name (chunk: Chunk<float32>) =
    let width, height, depth = chunk.Size
    if depth <> 1UL then
        invalidArg "chunk" $"{name} expects 2D complex64-interleaved chunks with depth 1, got {chunk.Size}."
    if width % 2UL <> 0UL then
        invalidArg "chunk" $"{name} expects even interleaved width, got {chunk.Size}."
    int (width / 2UL), int height

let private validateComplex128Interleaved name (chunk: Chunk<float>) =
    let width, height, depth = chunk.Size
    if depth <> 1UL then
        invalidArg "chunk" $"{name} expects 2D complex128-interleaved chunks with depth 1, got {chunk.Size}."
    if width % 2UL <> 0UL then
        invalidArg "chunk" $"{name} expects even interleaved width, got {chunk.Size}."
    int (width / 2UL), int height

let private complex64FromRealImag (real: Chunk<float>) (imag: Chunk<float>) =
    validateSameSize "chunkToComplex64" real imag
    let width, height, depth = real.Size
    if depth <> 1UL then
        invalidArg "real" $"chunkToComplex64 expects 2D slice chunks with depth 1, got {real.Size}."

    let output = Chunk.create<float32> (2UL * width, height, 1UL)
    try
        let realPixels = Chunk.span real
        let imagPixels = Chunk.span imag
        let outputPixels = Chunk.span output
        let mutable j = 0
        for i in 0 .. realPixels.Length - 1 do
            outputPixels[j] <- float32 realPixels[i]
            outputPixels[j + 1] <- float32 imagPixels[i]
            j <- j + 2
        output
    with
    | _ ->
        Chunk.decRef output
        reraise()

let private complex128FromRealImag (real: Chunk<float>) (imag: Chunk<float>) =
    validateSameSize "chunkToComplex128" real imag
    let width, height, depth = real.Size
    if depth <> 1UL then
        invalidArg "real" $"chunkToComplex128 expects 2D slice chunks with depth 1, got {real.Size}."

    let output = Chunk.create<float> (2UL * width, height, 1UL)
    try
        let realPixels = Chunk.span real
        let imagPixels = Chunk.span imag
        let outputPixels = Chunk.span output
        let mutable j = 0
        for i in 0 .. realPixels.Length - 1 do
            outputPixels[j] <- realPixels[i]
            outputPixels[j + 1] <- imagPixels[i]
            j <- j + 2
        output
    with
    | _ ->
        Chunk.decRef output
        reraise()

let private complex64FromPolar (modulus: Chunk<float>) (argument: Chunk<float>) =
    validateSameSize "chunkPolarToComplex64" modulus argument
    let width, height, depth = modulus.Size
    if depth <> 1UL then
        invalidArg "modulus" $"chunkPolarToComplex64 expects 2D slice chunks with depth 1, got {modulus.Size}."

    let output = Chunk.create<float32> (2UL * width, height, 1UL)
    try
        let modulusPixels = Chunk.span modulus
        let argumentPixels = Chunk.span argument
        let outputPixels = Chunk.span output
        let mutable j = 0
        for i in 0 .. modulusPixels.Length - 1 do
            let r = modulusPixels[i]
            let theta = argumentPixels[i]
            outputPixels[j] <- float32 (r * Math.Cos theta)
            outputPixels[j + 1] <- float32 (r * Math.Sin theta)
            j <- j + 2
        output
    with
    | _ ->
        Chunk.decRef output
        reraise()

let private complex128FromPolar (modulus: Chunk<float>) (argument: Chunk<float>) =
    validateSameSize "chunkPolarToComplex128" modulus argument
    let width, height, depth = modulus.Size
    if depth <> 1UL then
        invalidArg "modulus" $"chunkPolarToComplex128 expects 2D slice chunks with depth 1, got {modulus.Size}."

    let output = Chunk.create<float> (2UL * width, height, 1UL)
    try
        let modulusPixels = Chunk.span modulus
        let argumentPixels = Chunk.span argument
        let outputPixels = Chunk.span output
        let mutable j = 0
        for i in 0 .. modulusPixels.Length - 1 do
            let r = modulusPixels[i]
            let theta = argumentPixels[i]
            outputPixels[j] <- r * Math.Cos theta
            outputPixels[j + 1] <- r * Math.Sin theta
            j <- j + 2
        output
    with
    | _ ->
        Chunk.decRef output
        reraise()

let toComplex64 : Stage<Chunk<float> * Chunk<float>, Chunk<float32>> =
    releaseBinaryChunk "chunkToComplex64" complex64FromRealImag (fun n -> n * uint64 (2 * sizeof<float> + 2 * sizeof<float32>))

let polarToComplex64 : Stage<Chunk<float> * Chunk<float>, Chunk<float32>> =
    releaseBinaryChunk "chunkPolarToComplex64" complex64FromPolar (fun n -> n * uint64 (2 * sizeof<float> + 2 * sizeof<float32>))

let toComplex128 : Stage<Chunk<float> * Chunk<float>, Chunk<float>> =
    releaseBinaryChunk "chunkToComplex128" complex128FromRealImag (fun n -> n * uint64 (4 * sizeof<float>))

let polarToComplex128 : Stage<Chunk<float> * Chunk<float>, Chunk<float>> =
    releaseBinaryChunk "chunkPolarToComplex128" complex128FromPolar (fun n -> n * uint64 (4 * sizeof<float>))

let private complex64Part name selector (chunk: Chunk<float32>) =
    let logicalWidth, height = validateComplex64Interleaved name chunk
    let output = Chunk.create<float32> (uint64 logicalWidth, uint64 height, 1UL)
    try
        let inputPixels = Chunk.span chunk
        let outputPixels = Chunk.span output
        let mutable j = 0
        for i in 0 .. outputPixels.Length - 1 do
            outputPixels[i] <- selector inputPixels[j] inputPixels[j + 1]
            j <- j + 2
        output
    with
    | _ ->
        Chunk.decRef output
        reraise()

let private complex128Part name selector (chunk: Chunk<float>) =
    let logicalWidth, height = validateComplex128Interleaved name chunk
    let output = Chunk.create<float> (uint64 logicalWidth, uint64 height, 1UL)
    try
        let inputPixels = Chunk.span chunk
        let outputPixels = Chunk.span output
        let mutable j = 0
        for i in 0 .. outputPixels.Length - 1 do
            outputPixels[i] <- selector inputPixels[j] inputPixels[j + 1]
            j <- j + 2
        output
    with
    | _ ->
        Chunk.decRef output
        reraise()

let complex64Real : Stage<Chunk<float32>, Chunk<float32>> =
    releaseUnaryChunk "chunkComplex64Real" (complex64Part "chunkComplex64Real" (fun re _im -> re)) (fun n -> n * uint64 (3 * sizeof<float32>))

let complex64Imag : Stage<Chunk<float32>, Chunk<float32>> =
    releaseUnaryChunk "chunkComplex64Imag" (complex64Part "chunkComplex64Imag" (fun _re im -> im)) (fun n -> n * uint64 (3 * sizeof<float32>))

let complex128Real : Stage<Chunk<float>, Chunk<float>> =
    releaseUnaryChunk "chunkComplex128Real" (complex128Part "chunkComplex128Real" (fun re _im -> re)) (fun n -> n * uint64 (3 * sizeof<float>))

let complex128Imag : Stage<Chunk<float>, Chunk<float>> =
    releaseUnaryChunk "chunkComplex128Imag" (complex128Part "chunkComplex128Imag" (fun _re im -> im)) (fun n -> n * uint64 (3 * sizeof<float>))

let complex64Modulus : Stage<Chunk<float32>, Chunk<float32>> =
    releaseUnaryChunk "chunkComplex64Modulus" (complex64Part "chunkComplex64Modulus" (fun re im -> sqrt (re * re + im * im))) (fun n -> n * uint64 (3 * sizeof<float32>))

let complex64Argument : Stage<Chunk<float32>, Chunk<float32>> =
    releaseUnaryChunk "chunkComplex64Argument" (complex64Part "chunkComplex64Argument" (fun re im -> float32 (Math.Atan2(float im, float re)))) (fun n -> n * uint64 (3 * sizeof<float32>))

let complex128Modulus : Stage<Chunk<float>, Chunk<float>> =
    releaseUnaryChunk "chunkComplex128Modulus" (complex128Part "chunkComplex128Modulus" (fun re im -> Math.Sqrt(re * re + im * im))) (fun n -> n * uint64 (3 * sizeof<float>))

let complex128Argument : Stage<Chunk<float>, Chunk<float>> =
    releaseUnaryChunk "chunkComplex128Argument" (complex128Part "chunkComplex128Argument" (fun re im -> Math.Atan2(im, re))) (fun n -> n * uint64 (3 * sizeof<float>))

let private complex64ConjugateChunk (chunk: Chunk<float32>) =
    let logicalWidth, height = validateComplex64Interleaved "chunkComplex64Conjugate" chunk
    let output = Chunk.create<float32> (uint64 (2 * logicalWidth), uint64 height, 1UL)
    try
        let inputPixels = Chunk.span chunk
        let outputPixels = Chunk.span output
        let mutable j = 0
        while j < inputPixels.Length do
            outputPixels[j] <- inputPixels[j]
            outputPixels[j + 1] <- -inputPixels[j + 1]
            j <- j + 2
        output
    with
    | _ ->
        Chunk.decRef output
        reraise()

let complex64Conjugate : Stage<Chunk<float32>, Chunk<float32>> =
    releaseUnaryChunk "chunkComplex64Conjugate" complex64ConjugateChunk (fun n -> n * uint64 (4 * sizeof<float32>))

let private complex128ConjugateChunk (chunk: Chunk<float>) =
    let logicalWidth, height = validateComplex128Interleaved "chunkComplex128Conjugate" chunk
    let output = Chunk.create<float> (uint64 (2 * logicalWidth), uint64 height, 1UL)
    try
        let inputPixels = Chunk.span chunk
        let outputPixels = Chunk.span output
        let mutable j = 0
        while j < inputPixels.Length do
            outputPixels[j] <- inputPixels[j]
            outputPixels[j + 1] <- -inputPixels[j + 1]
            j <- j + 2
        output
    with
    | _ ->
        Chunk.decRef output
        reraise()

let complex128Conjugate : Stage<Chunk<float>, Chunk<float>> =
    releaseUnaryChunk "chunkComplex128Conjugate" complex128ConjugateChunk (fun n -> n * uint64 (4 * sizeof<float>))

let fftShiftXYComplex64Interleaved : Stage<Chunk<float32>, Chunk<float32>> =
    releaseUnaryChunk
        "chunkFftShiftXYComplex64Interleaved"
        ChunkKernel.fftShiftXYComplex64InterleavedChunk
        (fun n -> n * uint64 (2 * sizeof<float32> + 2 * sizeof<float32>))

let fftShiftZComplex64InterleavedViaTempChunks : Stage<Chunk<float32>, Chunk<float32>> =
    let name = "chunkFftShiftZComplex64InterleavedViaTempChunks"
    let transition = ProfileTransition.create Streaming Streaming
    let memoryModel =
        StageMemoryModel.fromSinglePeak
            (Custom name)
            (fun n -> n * uint64 (3 * sizeof<float32>))

    let apply _debug (input: AsyncSeq<Chunk<float32>>) =
        asyncSeq {
            let tempDir =
                Path.Combine(
                    Path.GetTempPath(),
                    $"stackprocessing-fftshift-{Guid.NewGuid():N}")

            Directory.CreateDirectory(tempDir) |> ignore
            let paths = ResizeArray<string>()
            let mutable expectedSize = ValueNone

            let cleanup () =
                for path in paths do
                    try
                        if File.Exists(path) then
                            File.Delete(path)
                    with _ ->
                        ()

                try
                    if Directory.Exists(tempDir) then
                        Directory.Delete(tempDir)
                with _ ->
                    ()

            try
                for chunk in input do
                    try
                        let interleavedWidth, _height, depth = chunk.Size
                        if depth <> 1UL then
                            invalidArg "chunk" $"{name} expects 2D complex64-interleaved chunks with depth 1, got {chunk.Size}."
                        if interleavedWidth % 2UL <> 0UL then
                            invalidArg "chunk" $"{name} expects even interleaved width, got {chunk.Size}."

                        match expectedSize with
                        | ValueNone ->
                            expectedSize <- ValueSome chunk.Size
                        | ValueSome size when size <> chunk.Size ->
                            invalidArg "chunk" $"{name} expects all slices to have the same size, got {chunk.Size} after {size}."
                        | ValueSome _ ->
                            ()

                        let path = Path.Combine(tempDir, $"{paths.Count:D12}.bin")
                        use stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None, 1024 * 1024, FileOptions.SequentialScan)
                        stream.Write(chunk.Bytes, 0, chunk.ByteLength)
                        paths.Add(path)
                    finally
                        Chunk.decRef chunk

                let depth = paths.Count
                if depth > 0 then
                    let shiftZ = depth / 2
                    let start = depth - shiftZ
                    let size =
                        match expectedSize with
                        | ValueSome value -> value
                        | ValueNone -> invalidOp $"{name} internal error: missing chunk size for non-empty stream."

                    for outZ in 0 .. depth - 1 do
                        let sourceZ = (start + outZ) % depth
                        let path = paths[sourceZ]
                        let bytes = File.ReadAllBytes(path)
                        let output = Chunk.create<float32> size

                        try
                            if bytes.Length <> output.ByteLength then
                                invalidOp $"{name} expected {output.ByteLength} bytes in {path}, got {bytes.Length}."
                            bytes.AsSpan().CopyTo(output.Bytes.AsSpan(0, output.ByteLength))
                            yield output
                            File.Delete(path)
                        with
                        | ex ->
                            Chunk.decRef output
                            raise ex
            finally
                cleanup()
        }

    Stage.fromAsyncSeq name apply transition memoryModel id

let fftShift3DComplex64Interleaved : Stage<Chunk<float32>, Chunk<float32>> =
    fftShiftXYComplex64Interleaved --> fftShiftZComplex64InterleavedViaTempChunks

let private xyStage name packed (run: StackFftPlans.XY -> 'T -> 'U) : Stage<'T,'U> =
    let apply _ (input:AsyncSeq<'T>) = asyncSeq {
        use plan = if StackFftPlans.backend() = StackFftPlans.Rust then new StackFftPlans.XY(packed) else Unchecked.defaultof<_>
        for item in input do yield run plan item
    }
    Stage.fromAsyncSeq name apply (ProfileTransition.create Streaming Streaming)
        (StageMemoryModel.fromSinglePeak Map (fun n -> n * 12UL)) id

let private fullForward (plan:StackFftPlans.XY) input =
    try
        if isNull (box plan) then ChunkKernel.fftXYFloat32ToComplex64InterleavedChunk input
        else plan.Forward input
    finally Chunk.decRef input

let private fullInverse (plan:StackFftPlans.XY) (input:Chunk<float32>) =
    let mutable data = input
    try
        if isNull (box plan) then ChunkKernel.invFftXYComplex64InterleavedToFloat32Chunk input
        else
            data <- StackFftPlans.exclusive input
            let w,_,_ = data.Size
            plan.Inverse(Checked.int (w/2UL),data)
    finally Chunk.decRef data

let fftXYFloat32ToComplex64Interleaved =
    xyStage "chunkFftXYFloat32ToComplex64Interleaved" false fullForward

let invFftXYComplex64InterleavedToFloat32 =
    xyStage "chunkInvFftXYComplex64InterleavedToFloat32" false fullInverse

let fftRealXYFloat32ToHermitianPackedComplex64Interleaved : Stage<Chunk<float32>, SpectralChunk> =
    xyStage "chunkFftRealXYFloat32ToHermitianPackedComplex64Interleaved" true (fun plan input ->
        try
            if isNull (box plan) then ChunkKernel.fftRealXYFloat32ToHermitianPackedComplex64InterleavedChunk input
            else StackFftPlans.packedPlane input.Size 1 (plan.Forward input)
        finally Chunk.decRef input)

let invFftXYHermitianPackedComplex64InterleavedToFloat32 : Stage<SpectralChunk, Chunk<float32>> =
    xyStage "chunkInvFftXYHermitianPackedComplex64InterleavedToFloat32" true (fun plan input ->
        let mutable data = input.Chunk
        try
            StackFftPlans.validatePacked 1UL input
            data <- StackFftPlans.exclusive data
            if isNull (box plan) then
                ChunkKernel.invFftXYHermitianPackedComplex64InterleavedToFloat32Chunk {input with Chunk=data}
            else
                let w,_,_ = input.LogicalSize
                plan.Inverse(int w,data)
        finally Chunk.decRef data)

let private parallelXY workers (stage:Stage<Chunk<float32>,Chunk<float32>>) run =
    if workers < 1 then invalidArg "workers" "Expected at least one FFT worker."
    if workers = 1 then stage
    else
        let name = $"{stage.Name}.parallelCollect.workers{workers}"
        let memory n = n * 12UL * uint64 workers
        let apply debug input = asyncSeq {
            let rust = StackFftPlans.backend() = StackFftPlans.Rust
            let plans = Collections.Concurrent.ConcurrentBag<StackFftPlans.XY>()
            let mapper _ (window:Window<Chunk<float32>>) =
                let plan =
                    if not rust then Unchecked.defaultof<_>
                    else
                        match plans.TryTake() with
                        | true,p -> p
                        | _ -> new StackFftPlans.XY(false)
                try [run plan (List.exactlyOne window.Items)]
                finally if rust then plans.Add plan
            let worker = parallelCollectWithResourceWindow name 1 workers 1 0 (fun _ c -> c) mapper memory id
            try yield! (worker.Build()).Apply debug input
            finally for p in plans do (p :> IDisposable).Dispose()
        }
        Stage.fromAsyncSeq name apply (ProfileTransition.create Streaming Streaming)
            (StageMemoryModel.fromSinglePeak Map memory) id

let fftXYFloat32ToComplex64InterleavedParallelCollect workers =
    parallelXY workers fftXYFloat32ToComplex64Interleaved fullForward

let invFftXYComplex64InterleavedToFloat32ParallelCollect workers =
    parallelXY workers invFftXYComplex64InterleavedToFloat32 fullInverse

let private fftwBatches (length:int) create execute releaseInput releaseOutput (input:AsyncSeq<'T>) = asyncSeq {
    use plans = create()
    let batch = ResizeArray<'T>(length)
    let release () =
        for item in batch do releaseInput item
        batch.Clear()
    let flush () =
        let outputs = execute plans batch
        release()
        StackFftPlans.transfer releaseOutput outputs
    try
        for item in input do
            batch.Add item
            if batch.Count = length then yield! flush()
        if batch.Count > 0 then yield! flush()
    finally release()
}

let private releaseSpectrum (s:SpectralChunk) = Chunk.decRef s.Chunk

let fftXYThenZFloat32ToComplex64InterleavedPlanned (windowLength: int) : Stage<Chunk<float32>, Chunk<float32>> =
    if windowLength < 1 then
        invalidArg "windowLength" $"Chunk FFT XY+Z planned expects a positive window length, got {windowLength}."

    let name = $"chunkFftXYThenZFloat32ToComplex64Interleaved.planned.window{windowLength}"
    let transition = ProfileTransition.create Streaming Streaming
    let memoryModel =
        StageMemoryModel.fromSinglePeak
            (Custom name)
            (fun nPixels -> nPixels * uint64 windowLength * uint64 (sizeof<float32> + 2 * sizeof<float32> + 2 * sizeof<float32>))

    let apply _debug (input: AsyncSeq<Chunk<float32>>) = asyncSeq {
        match StackFftPlans.backend() with
        | StackFftPlans.Fftw ->
            yield! fftwBatches windowLength (fun () -> new ChunkKernel.FftXYAndZPlanCache())
                (fun p batch -> p.ForwardFloat32SlicesToComplex64Interleaved batch)
                Chunk.decRef Chunk.decRef input
        | backend -> yield! StackFftPlans.forward backend false windowLength (fun _ _ c -> c) input
    }

    Stage.fromAsyncSeq name apply transition memoryModel id

let fft3DFloat32ToComplex64Interleaved (windowLength: int) : Stage<Chunk<float32>, Chunk<float32>> =
    fftXYThenZFloat32ToComplex64InterleavedPlanned windowLength

let fft3DRealXYFloat32ToComplex64Interleaved (windowLength: int) : Stage<Chunk<float32>, SpectralChunk> =
    if windowLength < 1 then
        invalidArg "windowLength" $"Chunk FFT real-XY+Z expects a positive window length, got {windowLength}."

    let name = $"chunkFft3DRealXYFloat32ToComplex64Interleaved.window{windowLength}"
    let transition = ProfileTransition.create Streaming Streaming
    let memoryModel =
        StageMemoryModel.fromSinglePeak
            (Custom name)
            (fun nPixels -> nPixels * uint64 windowLength * uint64 (sizeof<float32> + 2 * sizeof<float32> + 2 * sizeof<float32>))

    let apply _debug (input: AsyncSeq<Chunk<float32>>) = asyncSeq {
        match StackFftPlans.backend() with
        | StackFftPlans.Fftw ->
            yield! fftwBatches windowLength (fun () -> new ChunkKernel.FftRealXYAndZPlanCache())
                (fun p batch -> p.ForwardFloat32SlicesToComplex64Interleaved batch)
                Chunk.decRef releaseSpectrum input
        | backend -> yield! StackFftPlans.forward backend true windowLength StackFftPlans.packedPlane input
    }

    Stage.fromAsyncSeq name apply transition memoryModel id

let invFft3DRealXYComplex64InterleavedToFloat32 (windowLength: int) : Stage<SpectralChunk, Chunk<float32>> =
    if windowLength < 1 then
        invalidArg "windowLength" $"Chunk inverse FFT real-XY+Z expects a positive window length, got {windowLength}."

    let name = $"chunkInvFft3DRealXYComplex64InterleavedToFloat32.window{windowLength}"
    let transition = ProfileTransition.create Streaming Streaming
    let memoryModel =
        StageMemoryModel.fromSinglePeak
            (Custom name)
            (fun nPixels -> nPixels * uint64 windowLength * uint64 (2 * sizeof<float32> + sizeof<float32>))

    let apply _debug (input: AsyncSeq<SpectralChunk>) = asyncSeq {
        match StackFftPlans.backend() with
        | StackFftPlans.Fftw ->
            yield! fftwBatches windowLength (fun () -> new ChunkKernel.InvFftRealXYAndZPlanCache())
                (fun p batch -> p.InverseHermitianPackedToFloat32Slices batch)
                releaseSpectrum Chunk.decRef input
        | backend -> yield! StackFftPlans.inverse backend windowLength input
    }

    Stage.fromAsyncSeq name apply transition memoryModel id
