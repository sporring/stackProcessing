// SPDX-License-Identifier: MPL-2.0
module Tests.entrypoint

open Expecto

[<Tests>]
let allTests =
    testList "All Tests" []

[<EntryPoint>]
let main argv =
    runTestsWithCLIArgs [] argv allTests
