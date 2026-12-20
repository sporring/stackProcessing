// SPDX-License-Identifier: MPL-2.0
module StackPoints

open System
open System.Globalization
open System.IO
open System.Text
open FSharp.Control
open SlimPipeline
open StackCore
open TinyLinAlg

type Position3D<'T> =
    { X: 'T
      Y: 'T
      Z: 'T }

type CoordinatePoint =
    { X: float
      Y: float
      Z: float
      Scale: float
      Response: float }

type PointSet =
    { Points: CoordinatePoint list }

let coordinatePoint x y z : CoordinatePoint =
    { X = x
      Y = y
      Z = z
      Scale = 1.0
      Response = 1.0 }

let toVector3 (p: CoordinatePoint) = v3 p.X p.Y p.Z
let ofVector3 (v: V3) = coordinatePoint v.x v.y v.z
let toPointSet (a: V3 list) =
    let lst = List.map (fun (p: V3) -> coordinatePoint p.x p.y p.z) a
    {Points=lst}
let ofPointSet (a: PointSet) =
    List.map (fun p -> v3 p.X p.Y p.Z) a.Points

module PointSet =
    let empty = { Points = [] }

type VectorizedMatrix = StackCore.VectorizedMatrix

let private invariant = CultureInfo.InvariantCulture

let private f (value: float) =
    value.ToString("R", invariant)

let private invariantText (value: 'T) =
    match box value with
    | null -> ""
    | :? IFormattable as formattable -> formattable.ToString(null, invariant)
    | value -> value.ToString()

let private escapeCsv (text: string) =
    if text.Contains(",", StringComparison.Ordinal)
       || text.Contains("\"", StringComparison.Ordinal)
       || text.Contains("\n", StringComparison.Ordinal)
       || text.Contains("\r", StringComparison.Ordinal) then
        "\"" + text.Replace("\"", "\"\"") + "\""
    else
        text

let private parseFloat (text: string) =
    Double.Parse(text.Trim(), NumberStyles.Float ||| NumberStyles.AllowThousands, invariant)

let private outputPathWithSuffix (output: string) (suffix: string) =
    let suffix = if String.IsNullOrWhiteSpace suffix then ".csv" else suffix
    if not (suffix.Equals(".csv", StringComparison.OrdinalIgnoreCase)) then
        failwith $"Unsupported point/matrix output format '{suffix}'. Currently supported: .csv."

    if output.EndsWith(suffix, StringComparison.OrdinalIgnoreCase) then
        output
    else
        output + suffix

let private splitCsvLine (line: string) =
    line.Split(',')
    |> Array.map _.Trim()

let readPointSetFile (path: string) : PointSet =
    let lines =
        File.ReadLines(path)
        |> Seq.filter (fun line -> not (String.IsNullOrWhiteSpace line))
        |> Seq.toArray

    let start =
        if lines.Length > 0 && lines[0].ToLowerInvariant().Contains("x") then 1 else 0

    let points =
        lines
        |> Seq.skip start
        |> Seq.map (fun line ->
            let columns = splitCsvLine line
            if columns.Length < 3 then
                failwith $"Point-set CSV rows must contain at least x,y,z columns, but got '{line}'."

            { X = parseFloat columns[0]
              Y = parseFloat columns[1]
              Z = parseFloat columns[2]
              Scale = if columns.Length > 3 then parseFloat columns[3] else Double.NaN
              Response = if columns.Length > 4 then parseFloat columns[4] else Double.NaN })
        |> Seq.toList

    { Points = points }

let writePointSetFile (path: string) (points: PointSet) =
    let directory = Path.GetDirectoryName(path)
    if not (String.IsNullOrWhiteSpace directory) then
        Directory.CreateDirectory(directory) |> ignore

    use writer = new StreamWriter(path, false)
    writer.WriteLine("x,y,z,scale,response")

    for point in points.Points do
        writer.WriteLine($"{f point.X},{f point.Y},{f point.Z},{f point.Scale},{f point.Response}")

let readPointSet (path: string) (pl: Plan<unit, unit>) : Plan<unit, PointSet> =
    let mapper (_idx: int) =
        if pl.debug then
            printfn $"[readPointSet] Reading {path}"

        readPointSetFile path

    let stage =
        Stage.init "readPointSet" 1u mapper (ProfileTransition.create Unit Streaming) (fun _ -> 0UL) id
        |> Some

    Plan.createWithOptimizer stage pl.memAvail 0UL 0UL 1UL pl.debug pl.optimize
    |> Plan.withRuntimeOptionsFrom pl

let writePointSet (output: string) (suffix: string) : Stage<PointSet, unit> =
    let reducer (debug: bool) (input: AsyncSeq<PointSet>) =
        async {
            let outputPath = outputPathWithSuffix output suffix
            if debug then
                printfn $"[writePointSet] Writing {outputPath}"

            let directory = Path.GetDirectoryName(outputPath)
            if not (String.IsNullOrWhiteSpace directory) then
                Directory.CreateDirectory(directory) |> ignore

            use writer = new StreamWriter(outputPath, false)
            writer.WriteLine("x,y,z,scale,response")

            do!
                input
                |> AsyncSeq.iterAsync (fun chunk ->
                    async {
                        for point in chunk.Points do
                            writer.WriteLine($"{f point.X},{f point.Y},{f point.Z},{f point.Scale},{f point.Response}")
                    })
        }

    Stage.reduce $"writePointSet \"{output}\" \"{suffix}\"" reducer Streaming (fun _ -> 0UL) (fun _ -> 1UL)

let writeCSVPointSet (output: string) : Stage<PointSet, unit> =
    writePointSet output ".csv"

let vectorizeMatrix (matrix: float[,]) =
    let rows = matrix.GetLength(0)
    let columns = matrix.GetLength(1)
    { Rows = uint rows
      Columns = uint columns
      Values =
          [ for row in 0 .. rows - 1 do
                for column in 0 .. columns - 1 do
                    matrix[row, column] ] }

let unvectorizeMatrix (matrix: VectorizedMatrix) =
    let rows = int matrix.Rows
    let columns = int matrix.Columns
    if matrix.Values.Length <> rows * columns then
        invalidArg "matrix" $"Vectorized matrix has {matrix.Values.Length} values, but {rows}x{columns} requires {rows * columns}."

    let result = Array2D.zeroCreate<float> rows columns
    matrix.Values
    |> List.iteri (fun index value ->
        let row = index / columns
        let column = index % columns
        result[row, column] <- value)
    result

let writeMatrix (output: string) (suffix: string) : Stage<VectorizedMatrix, unit> =
    let reducer (debug: bool) (input: AsyncSeq<VectorizedMatrix>) =
        async {
            let! matrices = input |> AsyncSeq.toListAsync

            let writeOne (outputPath: string) matrix =
                if debug then
                    printfn $"[writeMatrix] Writing {outputPath}"

                let directory = Path.GetDirectoryName(outputPath)
                if not (String.IsNullOrWhiteSpace directory) then
                    Directory.CreateDirectory(directory) |> ignore

                let values = unvectorizeMatrix matrix
                use writer = new StreamWriter(outputPath, false, Encoding.UTF8)
                for row in 0 .. values.GetLength(0) - 1 do
                    let line =
                        [ for column in 0 .. values.GetLength(1) - 1 ->
                            f values[row, column] ]
                        |> String.concat ","
                    writer.WriteLine(line)

            match matrices with
            | [] -> invalidOp "writeMatrix expected at least one vectorized matrix, but the stream was empty."
            | [ matrix ] ->
                writeOne (outputPathWithSuffix output suffix) matrix
            | _ ->
                let firstPath = outputPathWithSuffix output suffix
                let directory = Path.GetDirectoryName(firstPath)
                let stem = Path.GetFileNameWithoutExtension(firstPath)
                let extension = Path.GetExtension(firstPath)

                matrices
                |> List.iteri (fun index matrix ->
                    let fileName = sprintf "%s_%03d%s" stem index extension
                    let outputPath =
                        if String.IsNullOrWhiteSpace directory then
                            fileName
                        else
                            Path.Combine(directory, fileName)
                    writeOne outputPath matrix)
        }

    Stage.reduce $"writeMatrix \"{output}\" \"{suffix}\"" reducer Streaming (fun _ -> 0UL) (fun _ -> 1UL)

let writeCSVMatrix (output: string) : Stage<VectorizedMatrix, unit> =
    writeMatrix output ".csv"

let writeCSVHistogram<'T when 'T: comparison> (output: string) : Stage<Map<'T, uint64>, unit> =
    let reducer (debug: bool) (input: AsyncSeq<Map<'T, uint64>>) =
        async {
            let! histogram =
                input
                |> AsyncSeq.foldAsync
                    (fun state partial ->
                        async {
                            return
                                partial
                                |> Map.fold
                                    (fun histogram key count ->
                                        let current = histogram |> Map.tryFind key |> Option.defaultValue 0UL
                                        histogram |> Map.add key (current + count))
                                    state
                        })
                    Map.empty

            let outputPath = outputPathWithSuffix output ".csv"
            if debug then
                printfn $"[writeHistogram] Writing {outputPath}"

            let directory = Path.GetDirectoryName(outputPath)
            if not (String.IsNullOrWhiteSpace directory) then
                Directory.CreateDirectory(directory) |> ignore

            use writer = new StreamWriter(outputPath, false, Encoding.UTF8)
            writer.WriteLine("key,count")

            for KeyValue(key, count) in histogram do
                writer.WriteLine($"{escapeCsv (invariantText key)},{count.ToString(invariant)}")
        }

    Stage.reduce $"writeCSVHistogram \"{output}\"" reducer Streaming (fun _ -> 0UL) (fun _ -> 1UL)

let private validateUnit name value =
    if value <= 0.0 then
        invalidArg name $"{name} must be positive."

let private scaledDistance xUnit yUnit zUnit (a: CoordinatePoint) (b: CoordinatePoint) =
    let dx = (a.X - b.X) * xUnit
    let dy = (a.Y - b.Y) * yUnit
    let dz = (a.Z - b.Z) * zUnit
    Math.Sqrt(dx * dx + dy * dy + dz * dz)

let pointPairDistances xUnit yUnit zUnit : Stage<PointSet, VectorizedMatrix> =
    validateUnit (nameof xUnit) xUnit
    validateUnit (nameof yUnit) yUnit
    validateUnit (nameof zUnit) zUnit

    let reducer (_debug: bool) (input: AsyncSeq<PointSet>) =
        async {
            let! points =
                input
                |> AsyncSeq.foldAsync
                    (fun points pointSet -> async { return (List.rev pointSet.Points) @ points })
                    []

            let points = points |> List.rev |> List.toArray
            let count = points.Length
            let distances = Array2D.zeroCreate<float> count count
            for row in 0 .. count - 1 do
                for column in row + 1 .. count - 1 do
                    let distance = scaledDistance xUnit yUnit zUnit points[row] points[column]
                    distances[row, column] <- distance
                    distances[column, row] <- distance

            return vectorizeMatrix distances
        }

    Stage.reduce "pointPairDistances" reducer Streaming (fun _ -> 0UL) (fun _ -> 1UL)

let selectGroupedValueOutput (groupSize: uint) (part: uint) : Stage<'T, 'T> =
    if groupSize = 0u then
        invalidArg "groupSize" "selectGroupedValueOutput: groupSize must be positive."
    if part >= groupSize then
        invalidArg "part" $"selectGroupedValueOutput: part must be smaller than groupSize ({groupSize})."

    Stage.mapi
        "selectGroupedValueOutput"
        (fun _ index value ->
            if uint (index % int64 groupSize) = part then [ value ] else [])
        id
        (fun values -> (values + uint64 groupSize - 1UL) / uint64 groupSize)
    --> StackCore.flattenList ()

let private chunkToVolume<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (chunks: Chunk<'T> list) =
    match chunks with
    | [] -> Array3D.zeroCreate<double> 0 0 0
    | first :: _ ->
        let width64, height64, depth64 = first.Size
        if depth64 <> 1UL then
            invalidArg "chunks" $"Chunk keypoint stages expect 2D slice chunks with depth 1, got {first.Size}."
        if width64 > uint64 Int32.MaxValue || height64 > uint64 Int32.MaxValue then
            invalidArg "chunks" $"Chunk keypoint slice dimensions must fit Int32, got {first.Size}."

        let width = int width64
        let height = int height64
        let depth = chunks.Length
        let volume = Array3D.zeroCreate<double> width height depth

        chunks
        |> List.iteri (fun z chunk ->
            if chunk.Size <> first.Size then
                invalidArg "chunks" $"Chunk keypoint windows need same-sized slices, got {chunk.Size} and {first.Size}."
            let pixels = Chunk.span chunk
            for y in 0 .. height - 1 do
                for x in 0 .. width - 1 do
                    volume[x, y, z] <- Convert.ToDouble(pixels[Chunk.toIndex width height x y 0], invariant))

        volume

let private chunkToVolumeFloat32<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> (chunks: Chunk<'T> list) =
    match chunks with
    | [] -> Array3D.zeroCreate<float32> 0 0 0
    | first :: _ ->
        let width64, height64, depth64 = first.Size
        if depth64 <> 1UL then
            invalidArg "chunks" $"Chunk keypoint stages expect 2D slice chunks with depth 1, got {first.Size}."
        if width64 > uint64 Int32.MaxValue || height64 > uint64 Int32.MaxValue then
            invalidArg "chunks" $"Chunk keypoint slice dimensions must fit Int32, got {first.Size}."

        let width = int width64
        let height = int height64
        let depth = chunks.Length
        let volume = Array3D.zeroCreate<float32> width height depth

        chunks
        |> List.iteri (fun z chunk ->
            if chunk.Size <> first.Size then
                invalidArg "chunks" $"Chunk keypoint windows need same-sized slices, got {chunk.Size} and {first.Size}."
            let pixels = Chunk.span chunk
            for y in 0 .. height - 1 do
                for x in 0 .. width - 1 do
                    volume[x, y, z] <- Convert.ToSingle(pixels[Chunk.toIndex width height x y 0], invariant))

        volume

let private clamp lo hi value =
    if value < lo then lo elif value > hi then hi else value

let private gaussianBlur3D sigma (source: double[,,]) =
    let radius = max 1 (int (ceil (3.0 * sigma)))
    let kernel =
        [| for i in -radius .. radius -> Math.Exp(-(float (i * i)) / (2.0 * sigma * sigma)) |]
    let kernelSum = kernel |> Array.sum
    for i in 0 .. kernel.Length - 1 do
        kernel[i] <- kernel[i] / kernelSum

    let width = source.GetLength(0)
    let height = source.GetLength(1)
    let depth = source.GetLength(2)
    let tmpX = Array3D.zeroCreate<double> width height depth
    let tmpY = Array3D.zeroCreate<double> width height depth
    let output = Array3D.zeroCreate<double> width height depth

    for z in 0 .. depth - 1 do
        for y in 0 .. height - 1 do
            for x in 0 .. width - 1 do
                let mutable acc = 0.0
                for k in -radius .. radius do
                    acc <- acc + kernel[k + radius] * source[clamp 0 (width - 1) (x + k), y, z]
                tmpX[x, y, z] <- acc

    for z in 0 .. depth - 1 do
        for y in 0 .. height - 1 do
            for x in 0 .. width - 1 do
                let mutable acc = 0.0
                for k in -radius .. radius do
                    acc <- acc + kernel[k + radius] * tmpX[x, clamp 0 (height - 1) (y + k), z]
                tmpY[x, y, z] <- acc

    for z in 0 .. depth - 1 do
        for y in 0 .. height - 1 do
            for x in 0 .. width - 1 do
                let mutable acc = 0.0
                for k in -radius .. radius do
                    acc <- acc + kernel[k + radius] * tmpY[x, y, clamp 0 (depth - 1) (z + k)]
                output[x, y, z] <- acc

    output

let private gaussianBlur3DFloat32 sigma (source: float32[,,]) =
    let radius = max 1 (int (ceil (3.0 * sigma)))
    let sigma32 = float32 sigma
    let kernel =
        [| for i in -radius .. radius ->
            MathF.Exp(-(float32 (i * i)) / (2.0f * sigma32 * sigma32)) |]
    let kernelSum = kernel |> Array.sum
    for i in 0 .. kernel.Length - 1 do
        kernel[i] <- kernel[i] / kernelSum

    let width = source.GetLength(0)
    let height = source.GetLength(1)
    let depth = source.GetLength(2)
    let tmpX = Array3D.zeroCreate<float32> width height depth
    let tmpY = Array3D.zeroCreate<float32> width height depth
    let output = Array3D.zeroCreate<float32> width height depth

    for z in 0 .. depth - 1 do
        for y in 0 .. height - 1 do
            for x in 0 .. width - 1 do
                let mutable acc = 0.0f
                for k in -radius .. radius do
                    acc <- acc + kernel[k + radius] * source[clamp 0 (width - 1) (x + k), y, z]
                tmpX[x, y, z] <- acc

    for z in 0 .. depth - 1 do
        for y in 0 .. height - 1 do
            for x in 0 .. width - 1 do
                let mutable acc = 0.0f
                for k in -radius .. radius do
                    acc <- acc + kernel[k + radius] * tmpX[x, clamp 0 (height - 1) (y + k), z]
                tmpY[x, y, z] <- acc

    for z in 0 .. depth - 1 do
        for y in 0 .. height - 1 do
            for x in 0 .. width - 1 do
                let mutable acc = 0.0f
                for k in -radius .. radius do
                    acc <- acc + kernel[k + radius] * tmpY[x, y, clamp 0 (depth - 1) (z + k)]
                output[x, y, z] <- acc

    output

let private central (source: double[,,]) x y z axis =
    let width = source.GetLength(0)
    let height = source.GetLength(1)
    let depth = source.GetLength(2)

    match axis with
    | 0 -> (source[clamp 0 (width - 1) (x + 1), y, z] - source[clamp 0 (width - 1) (x - 1), y, z]) / 2.0
    | 1 -> (source[x, clamp 0 (height - 1) (y + 1), z] - source[x, clamp 0 (height - 1) (y - 1), z]) / 2.0
    | _ -> (source[x, y, clamp 0 (depth - 1) (z + 1)] - source[x, y, clamp 0 (depth - 1) (z - 1)]) / 2.0

let private centralFloat32 (source: float32[,,]) x y z axis =
    let width = source.GetLength(0)
    let height = source.GetLength(1)
    let depth = source.GetLength(2)

    match axis with
    | 0 -> (source[clamp 0 (width - 1) (x + 1), y, z] - source[clamp 0 (width - 1) (x - 1), y, z]) * 0.5f
    | 1 -> (source[x, clamp 0 (height - 1) (y + 1), z] - source[x, clamp 0 (height - 1) (y - 1), z]) * 0.5f
    | _ -> (source[x, y, clamp 0 (depth - 1) (z + 1)] - source[x, y, clamp 0 (depth - 1) (z - 1)]) * 0.5f

let private second (source: double[,,]) x y z axis =
    let width = source.GetLength(0)
    let height = source.GetLength(1)
    let depth = source.GetLength(2)

    match axis with
    | 0 -> source[clamp 0 (width - 1) (x + 1), y, z] - 2.0 * source[x, y, z] + source[clamp 0 (width - 1) (x - 1), y, z]
    | 1 -> source[x, clamp 0 (height - 1) (y + 1), z] - 2.0 * source[x, y, z] + source[x, clamp 0 (height - 1) (y - 1), z]
    | _ -> source[x, y, clamp 0 (depth - 1) (z + 1)] - 2.0 * source[x, y, z] + source[x, y, clamp 0 (depth - 1) (z - 1)]

let private secondFloat32 (source: float32[,,]) x y z axis =
    let width = source.GetLength(0)
    let height = source.GetLength(1)
    let depth = source.GetLength(2)

    match axis with
    | 0 -> source[clamp 0 (width - 1) (x + 1), y, z] - 2.0f * source[x, y, z] + source[clamp 0 (width - 1) (x - 1), y, z]
    | 1 -> source[x, clamp 0 (height - 1) (y + 1), z] - 2.0f * source[x, y, z] + source[x, clamp 0 (height - 1) (y - 1), z]
    | _ -> source[x, y, clamp 0 (depth - 1) (z + 1)] - 2.0f * source[x, y, z] + source[x, y, clamp 0 (depth - 1) (z - 1)]

let private mixedFloat32 (source: float32[,,]) x y z axisA axisB =
    let shifted da db =
        let sx = if axisA = 0 then x + da elif axisB = 0 then x + db else x
        let sy = if axisA = 1 then y + da elif axisB = 1 then y + db else y
        let sz = if axisA = 2 then z + da elif axisB = 2 then z + db else z
        source[clamp 0 (source.GetLength(0) - 1) sx, clamp 0 (source.GetLength(1) - 1) sy, clamp 0 (source.GetLength(2) - 1) sz]

    (shifted 1 1 - shifted 1 -1 - shifted -1 1 + shifted -1 -1) * 0.25f

let private isStrictLocalMaximum (response: double[,,]) x y z =
    let value = response[x, y, z]
    let mutable isMaximum = true
    let mutable dz = -1

    while isMaximum && dz <= 1 do
        let mutable dy = -1
        while isMaximum && dy <= 1 do
            let mutable dx = -1
            while isMaximum && dx <= 1 do
                if dx <> 0 || dy <> 0 || dz <> 0 then
                    if value <= response[x + dx, y + dy, z + dz] then
                        isMaximum <- false
                dx <- dx + 1
            dy <- dy + 1
        dz <- dz + 1

    isMaximum

let private isStrictLocalMaximumFloat32 (response: float32[,,]) x y z =
    let value = response[x, y, z]
    let mutable isMaximum = true
    let mutable dz = -1

    while isMaximum && dz <= 1 do
        let mutable dy = -1
        while isMaximum && dy <= 1 do
            let mutable dx = -1
            while isMaximum && dx <= 1 do
                if dx <> 0 || dy <> 0 || dz <> 0 then
                    if value <= response[x + dx, y + dy, z + dz] then
                        isMaximum <- false
                dx <- dx + 1
            dy <- dy + 1
        dz <- dz + 1

    isMaximum

let private keypointsFromChunkResponse threshold scale (window: Window<Chunk<'T>>) (response: double[,,]) =
    let width = response.GetLength(0)
    let height = response.GetLength(1)
    let depth = response.GetLength(2)
    let emitStart, emitCount = window.EmitRange
    let emitStop = int emitStart + int emitCount - 1
    let points = ResizeArray<CoordinatePoint>()

    if width >= 3 && height >= 3 && depth >= 3 then
        for z in 1 .. depth - 2 do
            if z >= int emitStart && z <= emitStop then
                for y in 1 .. height - 2 do
                    for x in 1 .. width - 2 do
                        let value = response[x, y, z]
                        if value >= threshold && isStrictLocalMaximum response x y z then
                            points.Add
                                { X = float x
                                  Y = float y
                                  Z = float z
                                  Scale = scale
                                  Response = value }

    { Points = points |> Seq.toList }

let private keypointsFromChunkResponseFloat32 threshold scale (window: Window<Chunk<'T>>) (response: float32[,,]) =
    let width = response.GetLength(0)
    let height = response.GetLength(1)
    let depth = response.GetLength(2)
    let emitStart, emitCount = window.EmitRange
    let emitStop = int emitStart + int emitCount - 1
    let points = ResizeArray<CoordinatePoint>()

    if width >= 3 && height >= 3 && depth >= 3 then
        for z in 1 .. depth - 2 do
            if z >= int emitStart && z <= emitStop then
                for y in 1 .. height - 2 do
                    for x in 1 .. width - 2 do
                        let value = response[x, y, z]
                        if float value >= threshold && isStrictLocalMaximumFloat32 response x y z then
                            points.Add
                                { X = float x
                                  Y = float y
                                  Z = float z
                                  Scale = scale
                                  Response = float value }

    { Points = points |> Seq.toList }

let private zeroChunkLike<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType> _index (source: Chunk<'T>) =
    let width, height, depth = source.Size
    if depth <> 1UL then
        invalidArg "source" $"Chunk keypoint stages expect 2D slice chunks with depth 1, got {source.Size}."
    let chunk = Chunk.create<'T> (width, height, 1UL)
    chunk.Bytes.AsSpan(0, chunk.ByteLength).Clear()
    chunk

let private keypointWindows<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    name pad stride (response: Window<Chunk<'T>> -> PointSet) =
    let size = Checked.(+) stride (Checked.(*) 2u pad)
    let compute window =
        if snd window.EmitRange = 0u then PointSet.empty
        else
            let result = response window
            if result.Points.IsEmpty then result
            else
                // Each detector reports integer coordinates within this padded window.
                // Look up each emitting slice: sampled source indices need not be consecutive.
                let slices = List.toArray window.Items
                let globalPoint (p:CoordinatePoint) =
                    let x,y,z = slices[int p.Z].Index.Value
                    { p with X=p.X + float x; Y=p.Y + float y; Z=float z }
                { Points = List.map globalPoint result.Points }
    indexUnlocatedSlices ()
    --> mapChunkWindow name (Checked.int size) (int pad) (int stride) zeroChunkLike<'T> compute

let private smoothingRadius sigma = Checked.uint32 (ceil (3.0 * sigma))

let private localChunkWindowStage<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    name
    sigma
    extraRadius
    stride
    response
    : Stage<Chunk<'T>, PointSet> =
    if sigma <= 0.0 then invalidArg "sigma" $"{name} sigma must be positive."
    if stride = 0u then invalidArg "stride" $"{name} stride must be positive."

    let pad = Checked.(+) (smoothingRadius sigma) (Checked.(+) extraRadius 2u)
    keypointWindows<'T> name pad stride response

let private localChunkKeypointStage<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    name
    sigma
    stride
    response
    : Stage<Chunk<'T>, PointSet> =
    localChunkWindowStage<'T> name sigma 0u stride (fun window ->
        response window (chunkToVolume window.Items))

let private dogKeypointsInChunkWindow<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    sigma0
    scaleFactor
    scaleLevels
    contrastThreshold
    (window: Window<Chunk<'T>>)
    =
    let scaleLevels = int scaleLevels
    if scaleLevels < 4 then
        invalidArg "scaleLevels" "chunkDogKeypoints needs at least 4 Gaussian scale levels, giving at least 3 Difference-of-Gaussian levels."

    let volume = chunkToVolume window.Items
    let width = volume.GetLength(0)
    let height = volume.GetLength(1)
    let depth = volume.GetLength(2)
    let emitStart, emitCount = window.EmitRange
    let emitStop = int emitStart + int emitCount - 1

    if width < 3 || height < 3 || depth < 3 then
        PointSet.empty
    else
        let sigmas =
            [| for level in 0 .. scaleLevels - 1 -> sigma0 * Math.Pow(scaleFactor, float level) |]

        let blurred =
            sigmas
            |> Array.map (fun sigma -> gaussianBlur3D sigma volume)

        let dogs =
            [| for level in 0 .. scaleLevels - 2 ->
                let lower = blurred[level]
                let upper = blurred[level + 1]
                let dog = Array3D.zeroCreate<double> width height depth
                for z in 0 .. depth - 1 do
                    for y in 0 .. height - 1 do
                        for x in 0 .. width - 1 do
                            dog[x, y, z] <- upper[x, y, z] - lower[x, y, z]
                dog |]

        let points = ResizeArray<CoordinatePoint>()

        for scaleIndex in 0 .. dogs.Length - 1 do
            let dog = dogs[scaleIndex]
            for z in 1 .. depth - 2 do
                if z >= int emitStart && z <= emitStop then
                    for y in 1 .. height - 2 do
                        for x in 1 .. width - 2 do
                            let value = dog[x, y, z]
                            if abs value >= contrastThreshold then
                                let mutable greater = true
                                let mutable less = true

                                let scaleNeighborStart = max 0 (scaleIndex - 1)
                                let scaleNeighborStop = min (dogs.Length - 1) (scaleIndex + 1)

                                for neighborScaleIndex in scaleNeighborStart .. scaleNeighborStop do
                                    let neighborDog = dogs[neighborScaleIndex]
                                    for dz in -1 .. 1 do
                                        for dy in -1 .. 1 do
                                            for dx in -1 .. 1 do
                                                if neighborScaleIndex <> scaleIndex || dz <> 0 || dy <> 0 || dx <> 0 then
                                                    let neighbor = neighborDog[x + dx, y + dy, z + dz]
                                                    if value <= neighbor then greater <- false
                                                    if value >= neighbor then less <- false

                                if greater || less then
                                    points.Add
                                        { X = float x
                                          Y = float y
                                          Z = float z
                                          Scale = sigmas[scaleIndex]
                                          Response = value }

        { Points = points |> Seq.toList }

let dogKeypointsChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (sigma0: float)
    (scaleFactor: float)
    (scaleLevels: uint)
    (contrastThreshold: float)
    (stride: uint)
    : Stage<Chunk<'T>, PointSet> =
    if sigma0 <= 0.0 then invalidArg "sigma0" "chunkDogKeypoints sigma0 must be positive."
    if scaleFactor <= 1.0 then invalidArg "scaleFactor" "chunkDogKeypoints scaleFactor must be greater than 1."
    if scaleLevels < 4u then invalidArg "scaleLevels" "chunkDogKeypoints needs at least 4 Gaussian scale levels."
    if stride = 0u then invalidArg "stride" "chunkDogKeypoints stride must be positive."

    let maxSigma = sigma0 * Math.Pow(scaleFactor, float (scaleLevels - 1u))
    let pad = Checked.(+) (smoothingRadius maxSigma) 1u
    keypointWindows<'T> "chunkDogKeypoints" pad stride
        (dogKeypointsInChunkWindow sigma0 scaleFactor scaleLevels contrastThreshold)

let logBlobKeypointsChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (sigma: float)
    (threshold: float)
    (stride: uint)
    : Stage<Chunk<'T>, PointSet> =
    localChunkKeypointStage<'T> "chunkLogBlobKeypoints" sigma stride (fun window volume ->
        let smoothed = gaussianBlur3D sigma volume
        let width = smoothed.GetLength(0)
        let height = smoothed.GetLength(1)
        let depth = smoothed.GetLength(2)
        let response = Array3D.zeroCreate<double> width height depth

        for z in 0 .. depth - 1 do
            for y in 0 .. height - 1 do
                for x in 0 .. width - 1 do
                    let laplacian =
                        second smoothed x y z 0
                        + second smoothed x y z 1
                        + second smoothed x y z 2
                    response[x, y, z] <- sigma * sigma * abs laplacian

        keypointsFromChunkResponse threshold sigma window response)

let inline private sortValuesDescending3 a b c =
    if a >= b then
        if b >= c then struct (a, b, c)
        elif a >= c then struct (a, c, b)
        else struct (c, a, b)
    else
        if a >= c then struct (b, a, c)
        elif b >= c then struct (b, c, a)
        else struct (c, b, a)

let inline private symmetricEigenvalues3Raw xx xy xz yy yz zz =
    let p1 = xy * xy + xz * xz + yz * yz
    if p1 = 0.0 then
        sortValuesDescending3 xx yy zz
    else
        let q = (xx + yy + zz) / 3.0
        let axx = xx - q
        let ayy = yy - q
        let azz = zz - q
        let p2 = axx * axx + ayy * ayy + azz * azz + 2.0 * p1
        let p = sqrt (p2 / 6.0)
        let bxx = axx / p
        let bxy = xy / p
        let bxz = xz / p
        let byy = ayy / p
        let byz = yz / p
        let bzz = azz / p
        let detB =
            bxx * (byy * bzz - byz * byz)
            - bxy * (bxy * bzz - byz * bxz)
            + bxz * (bxy * byz - byy * bxz)
        let r = detB / 2.0
        let phi =
            if r <= -1.0 then Math.PI / 3.0
            elif r >= 1.0 then 0.0
            else Math.Acos(r) / 3.0
        let e0 = q + 2.0 * p * Math.Cos(phi)
        let e2 = q + 2.0 * p * Math.Cos(phi + 2.0 * Math.PI / 3.0)
        let e1 = 3.0 * q - e0 - e2
        sortValuesDescending3 e0 e1 e2

let inline private sortAbsValuesDescending3 a b c =
    sortValuesDescending3 (abs a) (abs b) (abs c)

let private hessianResponseFloat32 (responseKind: string) sigma (smoothed: float32[,,]) =
    let width = smoothed.GetLength(0)
    let height = smoothed.GetLength(1)
    let depth = smoothed.GetLength(2)
    let response = Array3D.zeroCreate<float32> width height depth
    let kind = responseKind.Trim().ToLowerInvariant()
    let scale = float32 (sigma ** 6.0)
    let epsilon = 1.0e-12f

    for z in 0 .. depth - 1 do
        for y in 0 .. height - 1 do
            for x in 0 .. width - 1 do
                let hxx = secondFloat32 smoothed x y z 0
                let hyy = secondFloat32 smoothed x y z 1
                let hzz = secondFloat32 smoothed x y z 2
                let hxy = mixedFloat32 smoothed x y z 0 1
                let hxz = mixedFloat32 smoothed x y z 0 2
                let hyz = mixedFloat32 smoothed x y z 1 2
                let value =
                    match kind with
                    | "blob"
                    | "blobness" ->
                        abs
                            (hxx * (hyy * hzz - hyz * hyz)
                             - hxy * (hxy * hzz - hyz * hxz)
                             + hxz * (hxy * hyz - hyy * hxz))
                    | "tube"
                    | "tubeness"
                    | "vessel"
                    | "vesselness" ->
                        let struct (l1, l2, l3) =
                            symmetricEigenvalues3Raw
                                (float hxx) (float hxy) (float hxz)
                                (float hyy) (float hyz) (float hzz)
                            |> fun struct (e0, e1, e2) -> sortAbsValuesDescending3 (float32 e0) (float32 e1) (float32 e2)
                        l2 * l3 / (l1 + epsilon)
                    | "sheet"
                    | "sheetness" ->
                        let struct (l1, l2, l3) =
                            symmetricEigenvalues3Raw
                                (float hxx) (float hxy) (float hxz)
                                (float hyy) (float hyz) (float hzz)
                            |> fun struct (e0, e1, e2) -> sortAbsValuesDescending3 (float32 e0) (float32 e1) (float32 e2)
                        l1 * l3 / (l2 + epsilon)
                    | _ ->
                        invalidArg "responseKind" $"Unsupported Hessian response kind '{responseKind}'. Expected Blob, Tube, or Sheet."

                response[x, y, z] <- scale * value

    response

let hessianKeypointsChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (sigma: float)
    (responseKind: string)
    (threshold: float)
    (stride: uint)
    : Stage<Chunk<'T>, PointSet> =
    localChunkWindowStage<'T> "chunkHessianKeypoints" sigma 0u stride (fun window ->
        let volume = chunkToVolumeFloat32 window.Items
        let smoothed = gaussianBlur3DFloat32 sigma volume
        let response = hessianResponseFloat32 responseKind sigma smoothed
        keypointsFromChunkResponseFloat32 threshold sigma window response)

let harris3DKeypointsChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (sigma: float)
    (rho: float)
    (k: float)
    (threshold: float)
    (stride: uint)
    : Stage<Chunk<'T>, PointSet> =
    if sigma <= 0.0 then invalidArg "sigma" "chunkHarris3DKeypoints sigma must be positive."
    if rho <= 0.0 then invalidArg "rho" "chunkHarris3DKeypoints rho must be positive."
    if stride = 0u then invalidArg "stride" "chunkHarris3DKeypoints stride must be positive."

    localChunkWindowStage<'T> "chunkHarris3DKeypoints" sigma (smoothingRadius rho) stride (fun window ->
        let volume = chunkToVolumeFloat32 window.Items
        let smoothed = gaussianBlur3DFloat32 sigma volume
        let width = smoothed.GetLength(0)
        let height = smoothed.GetLength(1)
        let depth = smoothed.GetLength(2)
        let ixx = Array3D.zeroCreate<float32> width height depth
        let iyy = Array3D.zeroCreate<float32> width height depth
        let izz = Array3D.zeroCreate<float32> width height depth
        let ixy = Array3D.zeroCreate<float32> width height depth
        let ixz = Array3D.zeroCreate<float32> width height depth
        let iyz = Array3D.zeroCreate<float32> width height depth

        for z in 0 .. depth - 1 do
            for y in 0 .. height - 1 do
                for x in 0 .. width - 1 do
                    let gx = centralFloat32 smoothed x y z 0
                    let gy = centralFloat32 smoothed x y z 1
                    let gz = centralFloat32 smoothed x y z 2
                    ixx[x, y, z] <- gx * gx
                    iyy[x, y, z] <- gy * gy
                    izz[x, y, z] <- gz * gz
                    ixy[x, y, z] <- gx * gy
                    ixz[x, y, z] <- gx * gz
                    iyz[x, y, z] <- gy * gz

        let ixx = gaussianBlur3DFloat32 rho ixx
        let iyy = gaussianBlur3DFloat32 rho iyy
        let izz = gaussianBlur3DFloat32 rho izz
        let ixy = gaussianBlur3DFloat32 rho ixy
        let ixz = gaussianBlur3DFloat32 rho ixz
        let iyz = gaussianBlur3DFloat32 rho iyz
        let response = Array3D.zeroCreate<float32> width height depth
        let k = float32 k

        for z in 0 .. depth - 1 do
            for y in 0 .. height - 1 do
                for x in 0 .. width - 1 do
                    let xx = ixx[x, y, z]
                    let xy = ixy[x, y, z]
                    let xz = ixz[x, y, z]
                    let yy = iyy[x, y, z]
                    let yz = iyz[x, y, z]
                    let zz = izz[x, y, z]
                    let trace = xx + yy + zz
                    let det =
                        xx * (yy * zz - yz * yz)
                        - xy * (xy * zz - yz * xz)
                        + xz * (xy * yz - yy * xz)
                    response[x, y, z] <- det - k * trace * trace * trace

        keypointsFromChunkResponseFloat32 threshold (max sigma rho) window response)

let forstner3DKeypointsChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (sigma: float)
    (rho: float)
    (threshold: float)
    (stride: uint)
    : Stage<Chunk<'T>, PointSet> =
    if sigma <= 0.0 then invalidArg "sigma" "chunkForstner3DKeypoints sigma must be positive."
    if rho <= 0.0 then invalidArg "rho" "chunkForstner3DKeypoints rho must be positive."
    if stride = 0u then invalidArg "stride" "chunkForstner3DKeypoints stride must be positive."

    localChunkWindowStage<'T> "chunkForstner3DKeypoints" sigma (smoothingRadius rho) stride (fun window ->
        let volume = chunkToVolumeFloat32 window.Items
        let smoothed = gaussianBlur3DFloat32 sigma volume
        let width = smoothed.GetLength(0)
        let height = smoothed.GetLength(1)
        let depth = smoothed.GetLength(2)
        let ixx = Array3D.zeroCreate<float32> width height depth
        let iyy = Array3D.zeroCreate<float32> width height depth
        let izz = Array3D.zeroCreate<float32> width height depth
        let ixy = Array3D.zeroCreate<float32> width height depth
        let ixz = Array3D.zeroCreate<float32> width height depth
        let iyz = Array3D.zeroCreate<float32> width height depth

        for z in 0 .. depth - 1 do
            for y in 0 .. height - 1 do
                for x in 0 .. width - 1 do
                    let gx = centralFloat32 smoothed x y z 0
                    let gy = centralFloat32 smoothed x y z 1
                    let gz = centralFloat32 smoothed x y z 2
                    ixx[x, y, z] <- gx * gx
                    iyy[x, y, z] <- gy * gy
                    izz[x, y, z] <- gz * gz
                    ixy[x, y, z] <- gx * gy
                    ixz[x, y, z] <- gx * gz
                    iyz[x, y, z] <- gy * gz

        let ixx = gaussianBlur3DFloat32 rho ixx
        let iyy = gaussianBlur3DFloat32 rho iyy
        let izz = gaussianBlur3DFloat32 rho izz
        let ixy = gaussianBlur3DFloat32 rho ixy
        let ixz = gaussianBlur3DFloat32 rho ixz
        let iyz = gaussianBlur3DFloat32 rho iyz
        let response = Array3D.zeroCreate<float32> width height depth

        for z in 0 .. depth - 1 do
            for y in 0 .. height - 1 do
                for x in 0 .. width - 1 do
                    let xx = ixx[x, y, z]
                    let xy = ixy[x, y, z]
                    let xz = ixz[x, y, z]
                    let yy = iyy[x, y, z]
                    let yz = iyz[x, y, z]
                    let zz = izz[x, y, z]
                    let trace = xx + yy + zz
                    if trace <= 1.0e-12f then
                        response[x, y, z] <- 0.0f
                    else
                        let det =
                            xx * (yy * zz - yz * yz)
                            - xy * (xy * zz - yz * xz)
                            + xz * (xy * yz - yy * xz)
                        response[x, y, z] <- det / trace

        keypointsFromChunkResponseFloat32 threshold (max sigma rho) window response)

let phaseCongruencyKeypointsChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (sigma: float)
    (threshold: float)
    (stride: uint)
    : Stage<Chunk<'T>, PointSet> =
    localChunkKeypointStage<'T> "chunkPhaseCongruencyKeypoints" sigma stride (fun window volume ->
        let smoothed = gaussianBlur3D sigma volume
        let width = smoothed.GetLength(0)
        let height = smoothed.GetLength(1)
        let depth = smoothed.GetLength(2)
        let response = Array3D.zeroCreate<double> width height depth

        for z in 0 .. depth - 1 do
            for y in 0 .. height - 1 do
                for x in 0 .. width - 1 do
                    let gx = central smoothed x y z 0
                    let gy = central smoothed x y z 1
                    let gz = central smoothed x y z 2
                    let gradient = sqrt (gx * gx + gy * gy + gz * gz)
                    let laplacian =
                        second smoothed x y z 0
                        + second smoothed x y z 1
                        + second smoothed x y z 2
                    response[x, y, z] <- abs laplacian / (gradient + 1.0e-6)

        keypointsFromChunkResponse threshold sigma window response)

let siftKeypointsChunk<'T when 'T: equality and 'T: (new: unit -> 'T) and 'T: struct and 'T :> ValueType>
    (sigma0: float)
    (scaleFactor: float)
    (scaleLevels: uint)
    (contrastThreshold: float)
    (stride: uint)
    : Stage<Chunk<'T>, PointSet> =
    dogKeypointsChunk<'T> sigma0 scaleFactor scaleLevels contrastThreshold stride
