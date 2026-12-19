// SPDX-License-Identifier: MPL-2.0
// Write the dominant gradient direction estimated from the gradient covariance matrix as RGB color slices.
open StackProcessing

[<EntryPoint>]
let main args =
    let availableMemory = 2UL * 1024UL * 1024UL * 1024UL
    let src, args = commandLineSource availableMemory args

    let input, output =
        match args with
        | [| input; output |] -> input, output
        | [| input |] -> input, "../tmp/pcaGradientDirection"
        | _ -> "../data/volume", "../tmp/pcaGradientDirection"

    // Estimate the gradient covariance matrix from valid sampled slices, then compute the eigenbasis, and finally project the gradient vectors onto the eigenbasis and write the result as RGB color slices.

    let gradientWindowSize = 7u
    let gradientBoundary = gradientWindowSize / 2u
    let covariance =
        src
        |> readRange<float32> 0u 1 (5u + 2u * gradientBoundary) input ".tiff"
        >=> gradientVector 1.0 gradientWindowSize
        >=> cropBoundary gradientBoundary
        >=> covarianceMatrix
        |> drain
    let eigenbasis = symmetricMatrixEigenbasis covariance

    src
    |> read<float32> input ".tiff"
    >=> gradientVector 1.0 gradientWindowSize
(*
    >=> projectVectorBasis eigenbasis
    >=> intensityStretch -1.0 1.0 0.0 255.0
    >=> vectorCast<_, uint8>
    >=> writeColor output ".tiff"
*)
    >=> ignoreSingles ()
    |> sink

    0
