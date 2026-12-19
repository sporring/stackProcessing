// SPDX-License-Identifier: MPL-2.0
module ProbeSelection

open System

type EvidenceSelector =
    { Families: string list
      Members: string list
      UpTo: string option
      Shapes: string list }

let ladder =
    [ "empty"
      "io"
      "io-cast"
      "sources"
      "singleton"
      "window-slab"
      "neighbourhood"
      "geometry"
      "fourier"
      "keypoints"
      "dependency"
      "reducers" ]

let implicitLadder =
    ladder |> List.filter ((<>) "window-slab")

let splitCsvList (value: string) =
    value.Split([| ','; ';' |], StringSplitOptions.RemoveEmptyEntries ||| StringSplitOptions.TrimEntries)
    |> Array.toList

let normalizeShape (value: string) =
    let text = value.Trim().ToLowerInvariant()
    if String.IsNullOrWhiteSpace text then None else Some text

let parseShapes value =
    let tokens = splitCsvList value
    if tokens.IsEmpty then
        None
    else
        tokens
        |> List.choose normalizeShape
        |> List.distinct
        |> Some

let normalizeFamily (value: string) =
    match value.Trim().ToLowerInvariant().Replace("_", "-") with
    | "all" -> Some "all"
    | "empty" | "intercept" | "startup" | "process" | "process-overhead" -> Some "empty"
    | "io" | "read-write" | "readwrite" -> Some "io"
    | "io-cast" | "io-casts" | "read-cast" | "readcast" | "conversion" | "conversions" -> Some "io-cast"
    | "sources" | "source" -> Some "sources"
    | "singleton" | "singletons" | "simple" | "simple-unary" -> Some "singleton"
    | "window-slab" | "windowslab" | "slab" | "slabs" | "z-agnostic-slab" | "zagnostic-slab" -> Some "window-slab"
    | "neighbourhood" | "neighborhood" | "window" | "windowed" | "windowed-unary" -> Some "neighbourhood"
    | "geometry" | "projection" | "geometry-and-projection" -> Some "geometry"
    | "fourier" | "vector" | "fourier-and-vector" -> Some "fourier"
    | "keypoints" | "keypoint" | "distance" | "keypoint-and-distance" -> Some "keypoints"
    | "dependency" | "dependency-breakers" -> Some "dependency"
    | "reducers" | "reducer" -> Some "reducers"
    | _ -> None

let parseFamilies value =
    let tokens = splitCsvList value
    if tokens.IsEmpty then
        None
    else
        let parsed = tokens |> List.map normalizeFamily
        if parsed |> List.forall Option.isSome then
            parsed |> List.choose id |> List.distinct |> Some
        else
            None

let familiesUpTo maxStep =
    match normalizeFamily maxStep with
    | Some "all" -> Some implicitLadder
    | Some "window-slab" ->
        ladder
        |> List.tryFindIndex ((=) "window-slab")
        |> Option.map (fun index -> ladder |> List.take (index + 1))
    | Some family ->
        implicitLadder
        |> List.tryFindIndex ((=) family)
        |> Option.map (fun index -> implicitLadder |> List.take (index + 1))
    | None -> None

let familyForRowId (rowId: string) =
    let text = rowId.ToLowerInvariant()
    if text.Contains("00-empty") || text.Contains("bottomup-00-empty") then Some "empty"
    elif text.Contains("01-starters") then Some "io"
    elif text.Contains("02-io-casts") then Some "io-cast"
    elif text.Contains("02-sources") then Some "sources"
    elif text.Contains("03-simple-unary") || text.Contains("05-intensity-and-additive") then Some "singleton"
    elif text.Contains("04-window-slab") then Some "window-slab"
    elif text.Contains("04-windowed-unary") then Some "neighbourhood"
    elif text.Contains("06-geometry-and-projection") then Some "geometry"
    elif text.Contains("07-fourier-and-vector") then Some "fourier"
    elif text.Contains("08-keypoint-and-distance") then Some "keypoints"
    elif text.Contains("09-dependency-breakers") then Some "dependency"
    elif text.Contains("10-reducers") then Some "reducers"
    else None

let graphNameFromRowId (rowId: string) =
    let normalized = rowId.Replace('\\', '/')
    let slash = normalized.LastIndexOf('/')
    if slash >= 0 then normalized.Substring(slash + 1) else normalized

let shapeForRowId (rowId: string) =
    let normalized = rowId.Replace('\\', '/')
    let marker = "/size_"
    let markerIndex = normalized.IndexOf(marker, StringComparison.OrdinalIgnoreCase)
    if markerIndex >= 0 then
        let start = markerIndex + marker.Length
        let finish = normalized.IndexOf('/', start)
        if finish > start then Some(normalized.Substring(start, finish - start).ToLowerInvariant()) else None
    else
        let graphName = graphNameFromRowId rowId
        let parts = graphName.Split('-', StringSplitOptions.RemoveEmptyEntries)
        parts
        |> Array.tryLast
        |> Option.filter (fun value -> value.Contains('x'))
        |> Option.map (fun value -> value.ToLowerInvariant())

let normalizeMember (value: string) =
    value.Trim().ToLowerInvariant()

let selectedFamilies selector =
    match selector.UpTo with
    | Some upTo ->
        familiesUpTo upTo
        |> Option.defaultValue selector.Families
    | None ->
        if selector.Families.IsEmpty || selector.Families |> List.exists ((=) "all") then
            let explicitFamilies = selector.Families |> List.filter ((<>) "all")
            implicitLadder @ explicitFamilies |> List.distinct
        else
            selector.Families

let selectorMatchesFamily selector family =
    selectedFamilies selector |> List.contains family

let selectorMatchesMembers selector members =
    if selector.Members.IsEmpty then
        true
    else
        let memberSet = selector.Members |> List.map normalizeMember |> Set.ofList
        members |> List.exists (normalizeMember >> memberSet.Contains)

let selectorMatchesShape selector rowId =
    if selector.Shapes.IsEmpty then
        true
    else
        let shapeSet = selector.Shapes |> List.choose normalizeShape |> Set.ofList
        shapeForRowId rowId
        |> Option.map shapeSet.Contains
        |> Option.defaultValue false
