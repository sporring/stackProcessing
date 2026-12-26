// SPDX-License-Identifier: MPL-2.0
// Extract small foreground structures with a binary zonohedral white top-hat filter.
open StackProcessing

[<EntryPoint>]
let main args =
    let availableMemory = 2UL * 1024UL * 1024UL * 1024UL
    let src, args = commandLineSource availableMemory args

    let input, output =
        match args with
        | [| input; output |] -> input, output
        | [| input |] -> input, "../tmp/whiteTopHat"
        | _ -> "../data/volume", "../tmp/whiteTopHat"

    src
    |> read<uint8> input ".tiff"
    >=> threshold 1.0
    >=> binaryWhiteTopHat 3u
    >=> fromBinary
    >=> write output ".tiff"
    |> sink

    0
