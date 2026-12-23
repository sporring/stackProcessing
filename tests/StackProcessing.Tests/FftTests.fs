// SPDX-License-Identifier: MPL-2.0
module Tests.FftTests

open System
open System.IO
open Expecto
open FSharp.Control
open StackCore

let private apply (s:Stage<'T,'U>) input = (s.Build()).Apply false input
let private drain input = input |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
let private balanced run =
    let live = (Chunk.stats()).Live
    run ()
    Expect.equal (Chunk.stats()).Live live "Balanced FFT rentals"

let private samples w h z =
    Array.init (w*h) (fun i -> float32 ((i*13 + z*7)%23-11) / 13.f)

let private input w h d =
    AsyncSeq.init (int64 d) (fun z ->
        let c = Chunk.create<float32> (uint64 w,uint64 h,1UL)
        c.Bytes.AsSpan().Fill 77uy
        (samples w h (int z)).AsSpan().CopyTo(Chunk.span c)
        c)

let private close expected actual =
    Expect.isTrue (abs (float actual-expected) <= 1e-5*(1.+abs expected))
        $"Expected {expected}, got {actual}"

let private spectrum w h start d packed (planes:Chunk<float32>[]) =
    let rows = Array.init d (fun z -> samples w h (start+z))
    let k = if packed then w/2+1 else w
    for l = 0 to d-1 do
        let c = planes[start+l]
        Expect.equal c.Size (uint64 (2*k),uint64 h,1UL) "Storage shape"
        let data = Chunk.span c
        for m = 0 to h-1 do
            for n = 0 to k-1 do
                let mutable re,im = 0.,0.
                for z = 0 to d-1 do
                    for y = 0 to h-1 do
                        for x = 0 to w-1 do
                            let a = -2.*Math.PI*(float (l*z)/float d + float (m*y)/float h + float (n*x)/float w)
                            let v = float (rows[z][y*w+x])
                            re <- re + v*cos a
                            im <- im + v*sin a
                let offset = 2*(m*k+n)
                close re data[offset]
                close im data[offset+1]

let private recovered w h d (planes:Chunk<float32>[]) =
    try
        Expect.equal planes.Length d "Restored depth"
        for z = 0 to d-1 do
            Expect.equal planes[z].Size (uint64 w,uint64 h,1UL) "Original width"
            Array.iter2 (float >> close) (samples w h z) ((Chunk.span planes[z]).ToArray())
    finally Array.iter Chunk.decRef planes

let private checkPacked w h d batch =
    let fft,inv =
        if batch=1 then StackProcessing.fftRealXY, StackProcessing.invFftRealXY
        else StackProcessing.fft3DRealXY batch, StackProcessing.invFft3DRealXY batch
    let planes = input w h d |> apply fft |> drain
    try
        let chunks = Array.map (fun (s:SpectralChunk) -> s.Chunk) planes
        for start in 0..batch..d-1 do
            let count = min batch (d-start)
            for i = start to start+count-1 do
                Expect.equal planes[i].LogicalSize (uint64 w,uint64 h,uint64 count) "Actual window"
                Expect.equal planes[i].Layout (SpectralLayout.HermitianPackedComplex64Interleaved(0,uint64 w)) "Packed X"
            spectrum w h start count true chunks
        let saved = chunks |> Array.map (fun c -> Array.copy c.Bytes)
        planes |> AsyncSeq.ofSeq |> AsyncSeq.map (fun s -> Chunk.incRef s.Chunk |> ignore; s)
        |> apply inv |> drain |> recovered w h d
        Array.iter2 (fun (c:Chunk<float32>) bytes -> Expect.equal c.Bytes bytes "Preserve shared plane") chunks saved
    finally
        for s in planes do Chunk.decRef s.Chunk

let private checkZarr raw =
    let root = Directory.CreateTempSubdirectory("stack-fft-")
    let path name = Path.Combine(root.FullName,name)
    try
        let x,y = if raw then 4u,3u else 3u,2u
        let write = StackProcessing.writeZarrComplexHermitianTiled (path "xy") "xy" 7u 3u 5u x y 2u 1. 1. 1. 0
        input 7 3 5 |> apply StackProcessing.fftRealXY
        |> AsyncSeq.map (fun s -> { s with LogicalSize=(7UL,3UL,5UL) })
        |> apply write |> drain |> ignore
        let read name =
            source (1UL <<< 26)
            |> StackProcessing.readZarrComplexHermitianTiledRange 0u 1 4u (path name) 0 0 0 0 1
            |> SlimPipeline.Plan.drainList name |> List.toArray
        if raw then
            StackIO.fftZComplex64InterleavedZarrRawChunks (path "xy") (path "z") "z" 4u 3u 5u 2u 1. 1. 1. 0
        else
            StackIO.fftZComplex64InterleavedZarrSubchunks (path "xy") (path "z") "z" 4u 3u 5u x y 2u 1. 1. 1. 0
        let freq = read "z"
        try spectrum 7 3 0 5 true (freq |> Array.map (fun s -> s.Chunk))
        finally for s in freq do Chunk.decRef s.Chunk
        StackIO.invFftZComplex64InterleavedZarrTiles (path "z") (path "back") "back" 4u 3u 5u 3u 2u x y 2u 1. 1. 1. 0
        read "back" |> AsyncSeq.ofSeq
        |> AsyncSeq.map (fun s -> { s with LogicalSize=(7UL,3UL,1UL) })
        |> apply StackProcessing.invFftRealXY |> drain |> recovered 7 3 5
    finally root.Delete(true)

let suite =
    testList "FFT" [
        testCase "borrowed direct transforms preserve spectra and reuse plans" <| fun _ ->
            balanced (fun () ->
                use full = new ChunkCore.ChunkFunctions.FftXYAndZPlanCache()
                use packed = new ChunkCore.ChunkFunctions.FftRealXYAndZPlanCache()
                use inverse = new ChunkCore.ChunkFunctions.InvFftRealXYAndZPlanCache()
                for d in [3;3;2] do
                    let src = input 5 3 d |> drain
                    try
                        let xy = ChunkCore.ChunkFunctions.fftXYFloat32ToComplex64InterleavedChunk src[0]
                        try
                            let saved = Array.copy xy.Bytes
                            let back = ChunkCore.ChunkFunctions.invFftXYComplex64InterleavedToFloat32Chunk xy
                            recovered 5 3 1 [|back|]
                            Expect.equal xy.Bytes saved "Full inverse borrows"
                        finally Chunk.decRef xy
                        let half = ChunkCore.ChunkFunctions.fftRealXYFloat32ToHermitianPackedComplex64InterleavedChunk src[0]
                        try
                            let saved = Array.copy half.Chunk.Bytes
                            let back = ChunkCore.ChunkFunctions.invFftXYHermitianPackedComplex64InterleavedToFloat32Chunk half
                            recovered 5 3 1 [|back|]
                            Expect.equal half.Chunk.Bytes saved "Packed inverse borrows"
                        finally Chunk.decRef half.Chunk
                        let volume = full.ForwardFloat32SlicesToComplex64Interleaved src
                        try spectrum 5 3 0 d false volume
                        finally Array.iter Chunk.decRef volume
                        let spectra = packed.ForwardFloat32SlicesToComplex64Interleaved src
                        try
                            let saved = spectra |> Array.map (fun s -> Array.copy s.Chunk.Bytes)
                            inverse.InverseHermitianPackedToFloat32Slices spectra |> recovered 5 3 d
                            for i = 0 to d-1 do Expect.equal spectra[i].Chunk.Bytes saved[i] "Z inverse borrows"
                        finally for s in spectra do Chunk.decRef s.Chunk
                    finally Array.iter Chunk.decRef src)

        testCase "independent window DCs, zero and Nyquist" <| fun _ ->
            balanced (fun () ->
                let transform d value =
                    input 4 2 d
                    |> AsyncSeq.map (fun c ->
                        let data = Chunk.span c
                        for i = 0 to data.Length-1 do data[i] <- value i
                        c)
                    |> apply (StackProcessing.fft3DRealXY 3) |> drain
                let planes = Array.concat [transform 5 (fun _ -> 1.f); transform 1 (fun _ -> 0.f)
                                           transform 1 (fun i -> if i%2=0 then 1.f else -1.f)]
                try
                    Expect.equal planes.Length 7 "All planes"
                    for z = 0 to 6 do
                        let values = Chunk.span planes[z].Chunk
                        for i = 0 to values.Length-1 do
                            match z,i with
                            | 0,0 -> close 24. values[i]
                            | 3,0 -> close 16. values[i]
                            | 6,4 -> close 8. values[i]
                            | _ -> close 0. values[i]
                finally for s in planes do Chunk.decRef s.Chunk)

        testCase "shared imaginary complex input" <| fun _ ->
            balanced (fun () ->
                let c = Chunk.create<float32> (8UL,1UL,1UL)
                try
                    (Chunk.span c).Clear()
                    (Chunk.span c)[3] <- 4.f
                    let saved = Array.copy c.Bytes
                    Chunk.incRef c |> ignore
                    let real = AsyncSeq.singleton c |> apply StackProcessing.invFft |> drain |> Array.exactlyOne
                    try
                        Array.iter2 close [|0.;-1.;0.;1.|] ((Chunk.span real).ToArray())
                        Expect.equal c.Bytes saved "Do not mutate another owner's spectrum"
                    finally Chunk.decRef real
                finally Chunk.decRef c)

        testCase "packed DFT, shared inverse, singleton and tails" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                for w,h,d,b in [1,1,1,1; 4,3,2,1; 5,3,3,1; 7,3,5,3; 4,1,5,2; 1,3,3,3] do
                    checkPacked w h d b
                let calls = (KernelBackend.snapshot()).Calls - before
                Expect.equal calls 50L "Actual Rust dispatch")

        testCase "full DFT and complex inverse" <| fun _ ->
            balanced (fun () ->
                let all = input 5 3 5 |> apply (StackProcessing.fft3D 3) |> drain
                try
                    spectrum 5 3 0 3 false all
                    spectrum 5 3 3 2 false all
                finally Array.iter Chunk.decRef all
                let xy = input 5 3 2 |> apply StackProcessing.fft |> drain
                for z in 0..1 do spectrum 5 3 z 1 false xy
                xy |> AsyncSeq.ofSeq |> apply StackProcessing.invFft |> drain |> recovered 5 3 2)

        testCase "abandoned window outputs and bad shapes return to pool" <| fun _ ->
            balanced (fun () ->
                input 5 3 8 |> apply (StackProcessing.fft3DRealXY 4) |> AsyncSeq.take 1 |> drain
                |> Array.iter (fun s -> Chunk.decRef s.Chunk)
                input 5 3 8 |> apply (StackProcessing.fft3D 4) |> AsyncSeq.take 1 |> drain |> Array.iter Chunk.decRef
                input 5 3 8 |> apply (StackProcessing.fft3DRealXY 4)
                |> apply (StackProcessing.invFft3DRealXY 4) |> AsyncSeq.take 1 |> drain |> Array.iter Chunk.decRef
                Expect.throws (fun () ->
                    AsyncSeq.append (input 5 3 1) (input 6 3 1)
                    |> apply (StackProcessing.fft3DRealXY 2) |> drain |> ignore) "Mixed widths")

        testCase "cancellation, invalid packing and partial Z plans" <| fun _ ->
            balanced (fun () ->
                let packed = StackProcessing.fft3DRealXY 4
                use cts = new Threading.CancellationTokenSource()
                let interrupted = asyncSeq {
                    yield! input 5 3 6
                    cts.Cancel()
                    do! Async.Sleep 1
                }
                let work = interrupted |> apply packed |> AsyncSeq.iter (fun s -> Chunk.decRef s.Chunk)
                Expect.throwsT<OperationCanceledException>
                    (fun () -> Async.RunSynchronously(work,cancellationToken=cts.Token)) "Cancel mid-window"
                Expect.throws (fun () ->
                    input 5 3 3 |> apply packed
                    |> AsyncSeq.map (fun s -> { s with Layout=SpectralLayout.FullComplex64Interleaved })
                    |> apply (StackProcessing.invFft3DRealXY 4) |> drain |> ignore) "Packed axis required"
                input 5 3 71 |> apply (StackProcessing.fft3DRealXY 67)
                |> apply (StackProcessing.invFft3DRealXY 67) |> drain |> recovered 5 3 71)

        testCase "parallel XY with a short final batch" <| fun _ ->
            balanced (fun () ->
                input 13 5 11 |> apply (StackFFT.fftXYFloat32ToComplex64InterleavedParallelCollect 3)
                |> apply (StackFFT.invFftXYComplex64InterleavedToFloat32ParallelCollect 3)
                |> drain |> recovered 13 5 11)

        testCase "Zarr global columns, clipped tiles and raw tail" <| fun _ ->
            balanced (fun () -> checkZarr false; checkZarr true)
    ]
