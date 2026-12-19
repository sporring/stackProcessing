// SPDX-License-Identifier: MPL-2.0
open StackProcessing

[<EntryPoint>]
let main arg =
    let availableMemory = 2UL * 1024UL * 1024UL *1024UL // 1MB for example

    let src, arg = commandLineSource availableMemory arg
    let input, output = 
        if arg.Length > 0 then
            "../data/volume", "../tmp/smoothWGauss"
        else
            "../data/volume", "../tmp/smoothWGauss"

    // Smooth an image wit a separable Gaussian filter in the x, y, and z directions and with standard deviation 1.0 and kernel size 7, which corresponds to sampling the gaussin out to 2 times standard deviation in both directions.
    src
    |> read<uint8> input ".tiff"
    >=> cast<_, float32>
    >=> gaussianFilter 1.0 (Some 9u)
    >=> cast<_, uint8>
    >=> write output ".tiff"
    |> sink

    0
