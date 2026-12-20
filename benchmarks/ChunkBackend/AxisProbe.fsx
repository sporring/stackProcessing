// SPDX-License-Identifier: MPL-2.0
// Run with the optional binding and Release test assemblies; see docs/CHUNKPROCESSING_DELEGATION.md.
#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Cost.dll"
#r "StackProcessing.Core.dll"
#r "StackProcessing.dll"
#r "ChunkProcessing.dll"

open System
open StackCore
open FSharp.Control
open ChunkProcessing

if Environment.GetEnvironmentVariable("STACKPROCESSING_BACKEND") <> "stack" then
    failwith "Run the reference stages with STACKPROCESSING_BACKEND=stack."

let mutable failures = 0
let fixedPlane = fsi.CommandLineArgs |> Array.contains "--fixed-plane"

let probe w h d =
    let shape = uint64 w, uint64 h, 1UL
    let rng = Random(42)
    let input = Array.init d (fun _ -> Chunk.create<float32> shape)
    let result = Chunk.create<float32> shape
    let mutable worst = 0.0f
    let mutable planes = 0
    try
        for p in input do
            let values = Chunk.span p
            for i = 0 to values.Length - 1 do
                values[i] <- float32 (2.0 * rng.NextDouble() - 1.0)

        let check name (stage: Stage<Chunk<float32>, Chunk<float32>>) (taps: float32[]) (kx,ky,kz) =
            let source = input |> Seq.map (fun p -> Chunk.incRef p |> ignore; p)
            let expected =
                (stage.Build()).Apply false (AsyncSeq.ofSeq source)
                |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
            let mutable mismatches = 0
            let mutable explained = 0
            try
                if expected.Length <> d then failwithf "%s: wrong output length" name
                for z = 0 to d - 1 do
                    let window =
                        [| for k in max 0 (z-kz/2) .. min (d-1) (z+kz/2) ->
                            Plane(uint64 k, input[k].Bytes, input[k].ByteLength) |]
                    let actual = Chunk.span result
                    actual.Fill Single.NaN
                    if fixedPlane then
                        Native.ConvolvePlaneInto(uint64 d, uint64 h, uint64 w, uint64 z,
                            ReadOnlySpan window, uint64 kz, uint64 ky, uint64 kx, ReadOnlySpan taps, actual)
                    else
                        let axis = if kx > 1 then Axis.X elif ky > 1 then Axis.Y else Axis.Z
                        Native.ConvolveAxisPlaneInto(uint64 d, uint64 h, uint64 w, uint64 z,
                            ReadOnlySpan window, axis, ReadOnlySpan taps, actual)
                    planes <- planes + 1
                    let reference = Chunk.span expected[z]
                    for i = 0 to reference.Length - 1 do
                        let error = abs (actual[i] - reference[i])
                        if not (Single.IsFinite error && error <= 1e-6f + 1e-6f * abs reference[i]) then
                            // Compare the two arithmetic profiles only on failing samples.
                            let mutable split = 0.0f
                            let mutable fused = 0.0f
                            for k = 0 to taps.Length - 1 do
                                let delta = k - taps.Length / 2
                                let x = i % w + (if kx > 1 then delta else 0)
                                let y = i / w + (if ky > 1 then delta else 0)
                                let zz = z + (if kz > 1 then delta else 0)
                                if x >= 0 && x < w && y >= 0 && y < h && zz >= 0 && zz < d then
                                    let v = (Chunk.span input[zz])[y*w+x]
                                    let product = v * taps[k]
                                    split <- split + product
                                    fused <- MathF.FusedMultiplyAdd(v, taps[k], fused)
                            if actual[i] = split && reference[i] = fused then
                                explained <- explained + 1
                            if mismatches = 0 then
                                printfn "%s: z=%d i=%d: %.9g vs %.9g" name z i actual[i] reference[i]
                            mismatches <- mismatches + 1
                        worst <- max worst error
            finally
                Array.iter Chunk.decRef expected
            if mismatches > 0 then
                printfn "%s: %d mismatches (%d Rust=split and reference=fused)" name mismatches explained
                failures <- failures + mismatches
            if input |> Array.exists (fun p -> p.RefCount.Value <> 1) then
                failwithf "%s: unbalanced input references" name

        for order in 1u .. 6u do
            let taps = StackProcessing.finiteDiffKernel1D order
            let n = taps.Length
            check $"X{order}" (StackProcessing.finiteDiffX order) taps (n,1,1)
            check $"Y{order}" (StackProcessing.finiteDiffY order) taps (1,n,1)
            check $"Z{order}" (StackProcessing.finiteDiffZ order) taps (1,1,n)
        printfn "%dx%dx%d: %d planes, maximum absolute difference %g" w h d planes worst
    finally
        Chunk.decRef result
        Array.iter Chunk.decRef input

for workers in [1; 3] do
    StackProcessing.setWorkers workers
    printfn "Workers: %d" workers
    probe 31 17 11
    probe 1 5 2
    probe 7 1 1

if failures > 0 then failwithf "%d samples outside the integration tolerance" failures
