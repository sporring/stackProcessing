// SPDX-License-Identifier: MPL-2.0
// To run, remember to:
// export DYLD_LIBRARY_PATH=../Core/lib:$(pwd)/bin/Debug/net10.0
open StackProcessing

[<EntryPoint>]
let main arg =
    let availableMemory = 2UL * 1024UL * 1024UL *1024UL // 1MB for example
    let sigma = 3.0

    let src, arg = commandLineSource availableMemory arg
    let input,output = 
        if arg.Length > 0 then
            "../data/volume", "../tmp/transition"
        else
            "../data/volume", "../tmp/transition"

    src
    |> read<float32> input ".tiff"
    >=> sqrt
    >=> gaussianFilter sigma (Some 7u)
    >=> sqrt
    >=> gaussianFilter sigma (Some 7u)
    >=> cast<_, uint8>
    >=> write output ".tiff"
    |> sink


    0
