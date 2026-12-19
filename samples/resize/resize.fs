// SPDX-License-Identifier: MPL-2.0
// Resize a stack to an explicit x/y/z size.
open StackProcessing

[<EntryPoint>]
let main args =
    let availableMemory = 2UL * 1024UL * 1024UL * 1024UL
    let src, args = commandLineSource availableMemory args

    let input, output =
        match args with
        | [| input; output |] -> input, output
        | [| input |] -> input, "../tmp/resize"
        | _ -> "../data/rotatingBoxes", "../tmp/resize"

    src
    |> read<uint8> input ".tiff"
    |> resize 96u 96u 96u "Linear"
    >=> write output ".tiff"
    |> sink

    0
