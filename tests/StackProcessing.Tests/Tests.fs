// SPDX-License-Identifier: MPL-2.0
module Tests.entrypoint

open Expecto

[<Tests>]
let allTests =
    testSequenced
    <| testList "All Tests" [
        Tests.ChunkTests.chunkSuite
        Tests.BackendTests.suite
        Tests.PlanarTests.suite
        Tests.StreamingTests.suite
        Tests.FftTests.suite
    ]

[<EntryPoint>]
let main argv =
    runTestsWithCLIArgs [] argv allTests
