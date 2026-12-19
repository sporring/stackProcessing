// SPDX-License-Identifier: MPL-2.0
// Custom convolution with a small 3D sharpening kernel.
open StackProcessing

[<EntryPoint>]
let main args =
    let availableMemory = 2UL * 1024UL * 1024UL * 1024UL
    let src, args = commandLineSource availableMemory args

    let input, output =
        match args with
        | [| input; output |] -> input, output
        | [| input |] -> input, "../tmp/convolve"
        | _ -> "../data/volume", "../tmp/convolve"

    let kernel =
        let k = Array3D.zeroCreate<float32> 3 3 3
        k[1, 1, 1] <- 2.0f
        k[0, 1, 1] <- -1.0f / 6.0f
        k[2, 1, 1] <- -1.0f / 6.0f
        k[1, 0, 1] <- -1.0f / 6.0f
        k[1, 2, 1] <- -1.0f / 6.0f
        k[1, 1, 0] <- -1.0f / 6.0f
        k[1, 1, 2] <- -1.0f / 6.0f
        k

    // Runs a custom non-separable kernel through the generic convolution stage.
    src
    |> read<float32> input ".tiff"
    >=> convolve kernel
    >=> cast<_, uint8>
    >=> write output ".tiff"
    |> sink

    0
