// SPDX-License-Identifier: MPL-2.0
// Separable uniform box filtering.
open StackProcessing

[<EntryPoint>]
let main args =
    let availableMemory = 2UL * 1024UL * 1024UL * 1024UL
    let src, args = commandLineSource availableMemory args

    let input, output =
        match args with
        | [| input; output |] -> input, output
        | [| input |] -> input, "../tmp/boxFilter"
        | _ -> "../data/volume", "../tmp/boxFilter"

    // Runs a separable uniform filter on an input image.
    src
    |> read<float32> input ".tiff"
    >=> boxFilter 1 1 1
    >=> cast<_, uint8>
    >=> write output ".tiff"
    |> sink

    0
