// SPDX-License-Identifier: MPL-2.0
namespace Studio.Views

open System
open System.Collections.Generic
open System.IO
open System.Runtime.CompilerServices
open System.Text
open System.Text.RegularExpressions
open System.Threading.Tasks
open Avalonia
open Avalonia.Controls
open Avalonia.Controls.Primitives
open Avalonia.Input
open Avalonia.Interactivity
open Avalonia.Threading
open Avalonia.Markup.Xaml
open Avalonia.Media
open Avalonia.Controls.Shapes
open Avalonia.Layout
open Avalonia.Platform.Storage
open Avalonia.VisualTree
open Avalonia.Controls.PanAndZoom
open Studio.Graph
open NodeEditor.Controls
open NodeEditor.Model
open NodeEditor.Mvvm
open Studio.Models
open Studio.ViewModels

type MainView() as this =
    inherit UserControl()

    let pipelineKindFormat = DataFormat.CreateStringApplicationFormat("stackprocessing-pipeline-kind")
    let mutable paletteDragInProgress = false
    let mutable paletteDragFunctionId: string option = None
    let mutable pendingPin: IPin option = None
    let mutable draggingPin: IPin option = None
    let mutable highlightedConnectionTarget: IPin option = None
    let mutable groupDragLastPoint: Point option = None
    let mutable miniMapDragStartPoint: Point option = None
    let mutable miniMapDragStartVisible: Rect option = None
    let mutable graphPrimaryPressTime = DateTime.MinValue
    let mutable graphPrimaryPressPoint: Point option = None
    let mutable suppressNativeSelectionSyncOnce = false
    let mutable suppressGraphWheelUntil = DateTime.MinValue
    let mutable blankGraphPressInProgress = false
    let minGraphWidth = 3000.
    let minGraphHeight = 2000.

    let pinCenter (pin: IPin) =
        if isNull pin.Parent then
            Point(pin.X + pin.Width / 2., pin.Y + pin.Height / 2.)
        else
            Point(pin.Parent.X + pin.X + pin.Width / 2., pin.Parent.Y + pin.Y + pin.Height / 2.)

    let tryPinControlCenter (pin: IPin) =
        let graphHost = this.FindControl<Grid>("GraphHost")
        let editor = this.FindControl<Editor>("PipelineEditor")

        if isNull graphHost || isNull editor then
            None
        else
            editor.GetVisualDescendants()
            |> Seq.choose (fun visual ->
                match visual with
                | :? Control as control ->
                    match control.DataContext with
                    | :? IPin as candidate when Object.ReferenceEquals(candidate, pin) ->
                        let localCenter = Point(control.Bounds.Width / 2., control.Bounds.Height / 2.)
                        let translated = control.TranslatePoint(localCenter, graphHost)

                        if translated.HasValue then Some translated.Value else None
                    | _ ->
                        None
                | _ ->
                    None)
            |> Seq.tryHead

    let pinCenterInGraphHost (pin: IPin) =
        tryPinControlCenter pin |> Option.defaultWith (fun () -> pinCenter pin)

    let graphZoomBorder () =
        this.FindControl<ZoomBorder>("GraphZoomBorder")

    let viewportToGraphContent (point: Point) =
        let zoomBorder = graphZoomBorder ()

        if isNull zoomBorder then
            point
        else
            zoomBorder.ViewportToContent(point)

    let graphContentToViewport (point: Point) =
        let zoomBorder = graphZoomBorder ()

        if isNull zoomBorder then
            point
        else
            zoomBorder.ContentToViewport(point)

    let jsonFileType () =
        let fileType = FilePickerFileType("Pipeline JSON")
        fileType.Patterns <- [ "*.json"; "*.JSON" ]
        fileType

    let localPath (file: IStorageFile) =
        if file.Path.IsFile then
            Some file.Path.LocalPath
        else
            None

    let folderLocalPath (folder: IStorageFolder) =
        if folder.Path.IsAbsoluteUri then
            Some folder.Path.LocalPath
        else
            None

    let parentWindow () =
        match TopLevel.GetTopLevel(this) with
        | :? Window as window -> window
        | _ -> null

    let imageSuffixes =
        [ ".tiff"; ".tif"; ".png"; ".jpg"; ".jpeg"; ".bmp"; ".mha"; ".mhd"; ".nrrd"; ".nhdr"; ".nii"; ".nii.gz"; ".hdr"; ".img"; ".img.gz"; ".gipl"; ".gipl.gz"; ".mrc"; ".rec"; ".vtk" ]

    let extensionOf (path: string) =
        [ ".nii.gz"; ".img.gz"; ".gipl.gz" ]
        |> List.tryFind (fun suffix -> path.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
        |> Option.defaultWith (fun () -> Path.GetExtension(path))

    let formatList values =
        values |> Seq.map string |> String.concat " x "

    let appendFileInfo (builder: StringBuilder) (info: StackIO.FileInfo) =
        builder.AppendLine($"Dimensions: {info.dimensions}") |> ignore
        builder.AppendLine($"Size: {formatList info.size}") |> ignore
        builder.AppendLine($"Component type: {info.componentType}") |> ignore
        builder.AppendLine($"Components per pixel: {info.numberOfComponents}") |> ignore

    let appendChunkInfo (builder: StringBuilder) (info: StackIO.ChunkInfo) =
        builder.AppendLine($"Chunks: {formatList info.chunks}") |> ignore
        builder.AppendLine($"Full size: {formatList info.size}") |> ignore
        builder.AppendLine($"Component type: {info.topLeftInfo.componentType}") |> ignore
        builder.AppendLine($"Components per pixel: {info.topLeftInfo.numberOfComponents}") |> ignore
        builder.AppendLine($"Top-left chunk size: {formatList info.topLeftInfo.size}") |> ignore

    let appendImageInfo (builder: StringBuilder) (info: StackIO.ImageInfo) =
        builder.AppendLine($"Format: {info.format}") |> ignore
        builder.AppendLine($"Dimensions: {info.dimensions}") |> ignore
        builder.AppendLine($"Size: {formatList info.size}") |> ignore
        builder.AppendLine($"Chunk shape: {formatList info.chunks}") |> ignore
        builder.AppendLine($"Component type: {info.componentType}") |> ignore
        builder.AppendLine($"Components per pixel: {info.numberOfComponents}") |> ignore

    let inferStackSuffix (directory: string) =
        if Directory.Exists directory then
            let files = Directory.EnumerateFiles(directory) |> Seq.toArray

            imageSuffixes
            |> List.tryPick (fun suffix ->
                let count =
                    files
                    |> Array.filter (fun file ->
                        if suffix = ".tiff" || suffix = ".tif" then
                            file.EndsWith(".tiff", StringComparison.OrdinalIgnoreCase)
                            || file.EndsWith(".tif", StringComparison.OrdinalIgnoreCase)
                        elif suffix = ".jpg" || suffix = ".jpeg" then
                            file.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase)
                            || file.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase)
                        else
                            file.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
                    |> Array.length

                if count > 0 then Some(suffix, count) else None)
        else
            None

    let directoryLooksLikeZarr (directory: string) =
        directory.EndsWith(".zarr", StringComparison.OrdinalIgnoreCase)
        || File.Exists(Path.Combine(directory, ".zattrs"))
        || File.Exists(Path.Combine(directory, ".zgroup"))
        || File.Exists(Path.Combine(directory, "zarr.json"))

    let directoryLooksLikeChunks (directory: string) =
        Directory.Exists directory
        && Directory.EnumerateFiles(directory)
           |> Seq.exists (fun file -> Regex.IsMatch(Path.GetFileName(file), @"^chunk\d+_\d+_\d+", RegexOptions.IgnoreCase))

    let inspectPath (path: string) =
        let builder = StringBuilder()

        let appendHeader kind source =
            builder.AppendLine($"Path: {path}") |> ignore
            builder.AppendLine($"Image kind: {kind}") |> ignore
            builder.AppendLine($"Info source: {source}") |> ignore
            builder.AppendLine() |> ignore

        if Directory.Exists path then
            if directoryLooksLikeZarr path then
                let info = StackIO.getZarrInfo path 0 0
                appendHeader "OME-Zarr directory" "getZarrInfo path 0 0"
                appendImageInfo builder info
                builder.AppendLine("Multiscale index: 0") |> ignore
                builder.AppendLine("Dataset index: 0") |> ignore
            elif directoryLooksLikeChunks path then
                match inferStackSuffix path with
                | Some(suffix, fileCount) ->
                    let info = StackIO.getChunkInfo path suffix
                    appendHeader "chunked slab stack directory" $"getChunkInfo path {suffix}"
                    appendChunkInfo builder info
                    builder.AppendLine($"Matching files: {fileCount}") |> ignore
                    builder.AppendLine($"Suffix: {suffix}") |> ignore
                | None ->
                    appendHeader "chunked slab stack directory" "directory scan"
                    builder.AppendLine("No supported image suffix was found for chunk files.") |> ignore
            else
                match inferStackSuffix path with
                | Some(suffix, fileCount) ->
                    let info = StackIO.getImageInfo path suffix
                    appendHeader $"stack of {suffix} files" $"getImageInfo path {suffix}"
                    appendImageInfo builder info
                    builder.AppendLine($"Matching files: {fileCount}") |> ignore
                    builder.AppendLine($"Suffix: {suffix}") |> ignore
                | None ->
                    appendHeader "directory" "directory scan"
                    builder.AppendLine("No supported stack image files were found.") |> ignore
        elif File.Exists path then
            let ext = extensionOf path

            if [ ".h5"; ".hdf5"; ".nxs"; ".nx" ] |> List.exists (fun suffix -> ext.Equals(suffix, StringComparison.OrdinalIgnoreCase)) then
                try
                    let datasetPath = "/entry/data/data"
                    let info = StackIO.getNexusInfo path datasetPath 0 1 2
                    appendHeader "NeXus/HDF5 detector stack file" $"getNexusInfo path {datasetPath} 0 1 2"
                    appendImageInfo builder info
                    builder.AppendLine($"Dataset path: {datasetPath}") |> ignore
                    builder.AppendLine("Axes: frame=0, y=1, x=2") |> ignore
                with ex ->
                    appendHeader "HDF5/NeXus-like file" "getNexusInfo path /entry/data/data 0 1 2"
                    builder.AppendLine($"Could not inspect the default NeXus dataset: {ex.Message}") |> ignore
            else
                let info = StackIO.getFileInfo path

                let kind =
                    if ext.Equals(".tif", StringComparison.OrdinalIgnoreCase)
                       || ext.Equals(".tiff", StringComparison.OrdinalIgnoreCase) then
                        if info.dimensions >= 3u then "volume TIFF file" else "TIFF image file"
                    elif info.dimensions >= 3u then
                        "volume image file"
                    else
                        $"{ext.TrimStart('.').ToUpperInvariant()} image file"

                appendHeader kind "getFileInfo"
                appendFileInfo builder info
                builder.AppendLine($"Extension: {ext}") |> ignore
        else
            appendHeader "missing path" "filesystem"
            builder.AppendLine("The selected path does not exist.") |> ignore

        builder.ToString().TrimEnd()

    let fileDirectoryKind (node: PipelineNodeViewModel) =
        node.State.Parameters
        |> Seq.tryFind (fun parameter -> parameter.Key = "kind")
        |> Option.map _.Value
        |> Option.defaultValue "Directory"

    let resolveFileDirectoryPathAsync (node: PipelineNodeViewModel) =
        async {
            match TopLevel.GetTopLevel(this) with
            | null ->
                return None
            | topLevel ->
                let title = $"Select {fileDirectoryKind node} for {node.State.Title}"

                if String.Equals(fileDirectoryKind node, "File", StringComparison.OrdinalIgnoreCase) then
                    let options =
                        FilePickerOpenOptions(
                            Title = title,
                            AllowMultiple = false,
                            FileTypeFilter = [ FilePickerFileTypes.All ])

                    let! files = topLevel.StorageProvider.OpenFilePickerAsync(options) |> Async.AwaitTask
                    return files |> Seq.tryHead |> Option.bind localPath
                else
                    let options =
                        FolderPickerOpenOptions(
                            Title = title,
                            AllowMultiple = false)

                    let! folders = topLevel.StorageProvider.OpenFolderPickerAsync(options) |> Async.AwaitTask
                    return folders |> Seq.tryHead |> Option.bind folderLocalPath
        }

    let readFormat (node: PipelineNodeViewModel) =
        node.State.Parameters
        |> Seq.tryFind (fun parameter -> parameter.Key = "format")
        |> Option.map _.Value
        |> Option.defaultValue "Image stack"

    let resolveReadInputPathAsync (node: PipelineNodeViewModel) =
        async {
            match TopLevel.GetTopLevel(this) with
            | null ->
                return None
            | topLevel ->
                let format = readFormat node
                let title = $"Select {format} input for {node.State.Title}"

                match format with
                | "Volume file" ->
                    let fileType =
                        FilePickerFileType(
                            "TIFF volume",
                            Patterns = [ "*.tif"; "*.tiff"; "*.btf"; "*.bigtiff" ])

                    let options =
                        FilePickerOpenOptions(
                            Title = title,
                            AllowMultiple = false,
                            FileTypeFilter = [ fileType; FilePickerFileTypes.All ])

                    let! files = topLevel.StorageProvider.OpenFilePickerAsync(options) |> Async.AwaitTask
                    return files |> Seq.tryHead |> Option.bind localPath
                | "NeXus/HDF5" ->
                    let fileType =
                        FilePickerFileType(
                            "NeXus/HDF5",
                            Patterns = [ "*.h5"; "*.hdf5"; "*.nxs"; "*.nx" ])

                    let options =
                        FilePickerOpenOptions(
                            Title = title,
                            AllowMultiple = false,
                            FileTypeFilter = [ fileType; FilePickerFileTypes.All ])

                    let! files = topLevel.StorageProvider.OpenFilePickerAsync(options) |> Async.AwaitTask
                    return files |> Seq.tryHead |> Option.bind localPath
                | _ ->
                    let options =
                        FolderPickerOpenOptions(
                            Title = title,
                            AllowMultiple = false)

                    let! folders = topLevel.StorageProvider.OpenFolderPickerAsync(options) |> Async.AwaitTask
                    return folders |> Seq.tryHead |> Option.bind folderLocalPath
        }

    let showLoadErrorAsync (message: string) =
        task {
            let dialog = Window()
            dialog.Title <- "Could not load graph"
            dialog.Width <- 640.
            dialog.Height <- 300.
            dialog.WindowStartupLocation <- WindowStartupLocation.CenterOwner
            dialog.CanResize <- true

            let text =
                TextBox(
                    Text = message,
                    IsReadOnly = true,
                    AcceptsReturn = true,
                    TextWrapping = TextWrapping.Wrap,
                    Margin = Thickness(16.),
                    BorderThickness = Thickness(0.),
                    Background = Brushes.Transparent)

            let ok =
                Button(
                    Content = "OK",
                    Width = 88.,
                    HorizontalAlignment = HorizontalAlignment.Right,
                    Margin = Thickness(16., 0., 16., 16.))

            ok.Click.Add(fun _ -> dialog.Close())

            let panel = DockPanel(LastChildFill = true)
            DockPanel.SetDock(ok, Dock.Bottom)
            panel.Children.Add(ok)
            panel.Children.Add(text)
            dialog.Content <- panel

            match parentWindow () with
            | null ->
                dialog.Show()
            | owner ->
                do! dialog.ShowDialog(owner)
        }

    let graphLoadErrorMessage (file: IStorageFile) (ex: exn) =
        let location =
            match localPath file with
            | Some path -> path
            | None -> file.Name

        let hint =
            if ex.Message.Contains("invalid start of a value", StringComparison.OrdinalIgnoreCase)
               && ex.Message.Contains("<", StringComparison.Ordinal) then
                "\n\nThe selected file appears to start with '<', so Studio received something like HTML or XML rather than graph JSON. Check that this is the .json graph file you meant to load."
            else
                ""

        $"File:\n{location}\n\nError:\n{ex.Message}{hint}"

    let confirmIfGraphIsNonEmptyAsync (viewModel: MainWindowViewModel) title message =
        task {
            if viewModel.HasGraph then
                return! ConfirmationDialogs.confirmAsync (parentWindow()) title message
            else
                return true
        }

    let confirmIfGraphIsDirtyAsync (viewModel: MainWindowViewModel) title message =
        task {
            if viewModel.HasGraph && viewModel.IsGraphDirty then
                return! ConfirmationDialogs.confirmAsync (parentWindow()) title message
            else
                return true
        }

    let showConnectionPreview (pin: IPin) (pointer: Point) =
        let preview = this.FindControl<Line>("ConnectionPreview")

        if not (isNull preview) then
            let start = pinCenterInGraphHost pin
            preview.StartPoint <- start
            preview.EndPoint <- pointer
            preview.IsVisible <- true

    let updateConnectionPreview (pointer: Point) =
        let preview = this.FindControl<Line>("ConnectionPreview")

        if not (isNull preview) && preview.IsVisible then
            preview.EndPoint <- pointer

    let hideConnectionPreview () =
        let preview = this.FindControl<Line>("ConnectionPreview")

        if not (isNull preview) then
            preview.IsVisible <- false

    let currentDrawing () =
        let editor = this.FindControl<Editor>("PipelineEditor")

        if isNull editor then
            None
        else
            match editor.DrawingSource with
            | :? DrawingNodeViewModel as drawing -> Some drawing
            | _ -> None

    let isDataConnector (connector: IConnector) =
        match connector.Start, connector.End with
        | (:? PipelinePinViewModel as startPin), (:? PipelinePinViewModel as endPin) ->
            (startPin.Kind = DataOutput || startPin.Kind = ReducerOutput) && endPin.Kind = DataInput
        | _ ->
            false

    let isReducerNode (node: INode) =
        match node with
        | :? PipelineNodeViewModel as pipelineNode ->
            pipelineNode.State.Definition.Id = "ComputeStats"
            || pipelineNode.State.Definition.Id = "ComponentTranslationTable"
            || pipelineNode.State.Definition.Id = "ImHistogramData"
            || pipelineNode.State.Definition.Id = "Histogram"
            || pipelineNode.State.Definition.Id = "Stats"
            || pipelineNode.State.Definition.Id = "ObjectSurfaceArea"
            || pipelineNode.State.Definition.Id = "ObjectVolume"
            || pipelineNode.State.Definition.Id = "PointPairDistances"
            || pipelineNode.State.Definition.Id = "AffineRegistrationMatrix"
            || pipelineNode.State.Definition.Id = "AffineRegistrationInverseMatrix"
        | _ -> false

    let isDataNode (node: INode) =
        match node with
        | :? PipelineNodeViewModel as pipelineNode -> pipelineNode.State.Definition.Inputs.Length > 0
        | _ -> false

    let candidateIsDataConnector (outputPin: PipelinePinViewModel) (inputPin: PipelinePinViewModel) =
        (outputPin.Kind = DataOutput || outputPin.Kind = ReducerOutput) && inputPin.Kind = DataInput

    let candidateIsParameterConnector (outputPin: PipelinePinViewModel) (inputPin: PipelinePinViewModel) =
        (outputPin.Kind = ScalarOutput || outputPin.Kind = ReducerOutput) && inputPin.Kind = ParameterInput

    let concreteImageType (portType: PortType) =
        match portType with
        | Image Number -> None
        | Image numericType -> Some numericType
        | _ -> None

    let tapConcreteTypes (drawing: DrawingNodeViewModel) (tapNode: INode) =
        drawing.Connectors
        |> Seq.choose (fun connector ->
            match connector.Start, connector.End with
            | (:? PipelinePinViewModel as startPin), (:? PipelinePinViewModel as endPin)
                when Object.ReferenceEquals(startPin.Parent, tapNode)
                     && startPin.Kind = DataOutput ->
                concreteImageType endPin.Port.Type
            | (:? PipelinePinViewModel as startPin), (:? PipelinePinViewModel as endPin)
                when Object.ReferenceEquals(endPin.Parent, tapNode)
                     && endPin.Kind = DataInput ->
                concreteImageType startPin.Port.Type
            | _ ->
                None)
        |> Seq.distinct
        |> Seq.toArray

    let portTypeLabel portType =
        match portType with
        | Scalar basicType -> BasicType.toString basicType
        | Image numericType -> NumericType.toString numericType
        | Custom label -> label
        | Tuple _ -> "Tuple"
        | Any -> "Any"
        | Unit -> "Unit"

    let assignedParameterInputType (drawing: DrawingNodeViewModel) (inputPin: PipelinePinViewModel) =
        drawing.Connectors
        |> Seq.tryPick (fun connector ->
            if Object.ReferenceEquals(connector.End, inputPin) then
                match connector.Start with
                | :? PipelinePinViewModel as startPin -> Some startPin.Port.Type
                | _ -> None
            else
                None)

    let assignedParameterInputSourceName (drawing: DrawingNodeViewModel) (inputPin: PipelinePinViewModel) =
        let sourceName (value: string) =
            let index = value.IndexOf(':')

            if index > 0 then
                value.Substring(0, index).Trim()
            else
                let trimmed = value.Trim()
                let spaceIndex = trimmed.IndexOf(' ')

                if spaceIndex > 0 then
                    trimmed.Substring(0, spaceIndex).Trim()
                else
                    trimmed

        drawing.Connectors
        |> Seq.tryPick (fun connector ->
            if Object.ReferenceEquals(connector.End, inputPin) then
                match connector.Start with
                | :? PipelinePinViewModel as startPin ->
                    let name = sourceName startPin.Name
                    if String.IsNullOrWhiteSpace name then None else Some name
                | _ ->
                    None
            else
                None)

    let updateTapPinNames (drawing: DrawingNodeViewModel) =
        drawing.Nodes
        |> Seq.choose (function
            | :? PipelineNodeViewModel as node when node.State.Definition.Id = "Tap" -> Some node
            | _ -> None)
        |> Seq.iter (fun node ->
            let name =
                match tapConcreteTypes drawing node with
                | [| numericType |] -> NumericType.toString numericType
                | _ -> "Number"

            let streamName = $"I: {name}"

            node.Pins
            |> Seq.choose (function
                | :? PipelinePinViewModel as pin when pin.Kind = DataInput || pin.Kind = DataOutput || pin.Kind = ScalarOutput -> Some pin
                | _ -> None)
            |> Seq.iter (fun pin -> pin.Name <- streamName)

            let hasTapItOutputConnection =
                drawing.Connectors
                |> Seq.exists (fun connector ->
                    match connector.Start with
                    | :? PipelinePinViewModel as startPin ->
                        Object.ReferenceEquals(startPin.Parent, node)
                        && startPin.Kind = ScalarOutput
                    | _ ->
                        false)

            node.State.Parameters
            |> Seq.tryFind (fun parameter -> parameter.Key = "label")
            |> Option.iter (fun parameter -> parameter.IsValueEnabled <- not hasTapItOutputConnection))

        drawing.Nodes
        |> Seq.choose (function
            | :? PipelineNodeViewModel as node when node.State.Definition.Id = "Print" -> Some node
            | _ -> None)
        |> Seq.iter (fun node ->
            node.Pins
            |> Seq.choose (function
                | :? PipelinePinViewModel as pin when pin.Kind = ParameterInput && pin.IsActive && pin.ParameterKey.StartsWith("input", StringComparison.Ordinal) -> Some pin
                | _ -> None)
            |> Seq.iter (fun pin ->
                let name =
                    assignedParameterInputSourceName drawing pin
                    |> Option.defaultValue pin.ParameterKey

                pin.Name <- name

                node.State.Parameters
                |> Seq.tryFind (fun parameter -> parameter.Key = pin.ParameterKey)
                |> Option.iter (fun parameter ->
                    let oldName = parameter.Value
                    parameter.Value <- name

                    if not (String.Equals(oldName, name, StringComparison.Ordinal)) then
                        node.State.Parameters
                        |> Seq.tryFind (fun parameter -> parameter.Key = "format")
                        |> Option.iter (fun formatParameter ->
                            let oldPlaceholder = $"{{{oldName}}}"
                            let newPlaceholder = $"{{{name}}}"
                            formatParameter.Value <- formatParameter.Value.Replace(oldPlaceholder, newPlaceholder)))))

    let compatiblePortTypes (outputPin: PipelinePinViewModel) (inputPin: PipelinePinViewModel) =
        let selectedSuffix (node: PipelineNodeViewModel) =
            node.State.Parameters
            |> Seq.tryFind (fun parameter -> parameter.Key = "suffix")
            |> Option.map _.Value
            |> Option.defaultValue ".tiff"

        let selectedFormat (node: PipelineNodeViewModel) =
            node.State.Parameters
            |> Seq.tryFind (fun parameter -> parameter.Key = "format")
            |> Option.map _.Value
            |> Option.defaultValue "Image stack"

        let supportedWriterTypes (node: PipelineNodeViewModel) =
            match node.State.Definition.Id with
            | "Write" ->
                match selectedFormat node with
                | "Volume file" -> ImageFileFormat.readSupportedTypes ".tiff"
                | "OME-Zarr" -> [ UInt8; UInt16; Float32; Float64; Complex64 ]
                | "NeXus/HDF5" -> [ UInt8; Int8; UInt16; Int16; UInt32; Int32; Float32; Float64 ]
                | _ -> ImageFileFormat.supportedTypes (selectedSuffix node)
            | _ -> ImageFileFormat.supportedTypes (selectedSuffix node)

        let writerAcceptsOutputType numericType =
            match inputPin.Parent with
            | :? PipelineNodeViewModel as node
                when node.State.Definition.Id = "Write"
                     || node.State.Definition.Id = "WriteThrough"
                     || node.State.Definition.Id = "WriteChunks" ->
                supportedWriterTypes node
                |> List.contains numericType
            | _ ->
                true

        let isPrintParameter =
            match inputPin.Parent with
            | :? PipelineNodeViewModel as node ->
                node.State.Definition.Id = "Print" && inputPin.Kind = ParameterInput
            | _ ->
                false

        if isPrintParameter && (outputPin.Kind = ScalarOutput || outputPin.Kind = ReducerOutput) then
            match currentDrawing () with
            | Some drawing ->
                assignedParameterInputType drawing inputPin
                |> Option.forall (PortType.canConnect outputPin.Port.Type)
            | None ->
                true
        elif outputPin.Kind = ReducerOutput
             && inputPin.Kind = DataInput
             && (match inputPin.Parent with
                 | :? PipelineNodeViewModel as node -> node.State.Definition.Id = "Expand"
                 | _ -> false) then
            PortType.canConnect outputPin.Port.Type inputPin.Port.Type
        elif (outputPin.Kind = DataOutput || outputPin.Kind = ReducerOutput) && inputPin.Kind = DataInput then
            let baseCompatible = PortType.canConnect outputPin.Port.Type inputPin.Port.Type
            let formatCompatible =
                match outputPin.Port.Type with
                | Image Number -> true
                | Image numericType -> writerAcceptsOutputType numericType
                | _ -> true

            let isTapNode (node: INode) =
                match node with
                | :? PipelineNodeViewModel as pipelineNode -> pipelineNode.State.Definition.Id = "Tap"
                | _ -> false

            let candidateTypesForTap tapNode =
                seq {
                    match currentDrawing () with
                    | Some drawing ->
                        yield! tapConcreteTypes drawing tapNode
                    | None ->
                        ()

                    if Object.ReferenceEquals(outputPin.Parent, tapNode) then
                        match concreteImageType inputPin.Port.Type with
                        | Some numericType -> yield numericType
                        | None -> ()

                    if Object.ReferenceEquals(inputPin.Parent, tapNode) then
                        match concreteImageType outputPin.Port.Type with
                        | Some numericType -> yield numericType
                        | None -> ()
                }
                |> Seq.distinct
                |> Seq.toArray

            let tapTypesAreConsistent =
                [| outputPin.Parent; inputPin.Parent |]
                |> Array.filter isTapNode
                |> Array.distinctBy RuntimeHelpers.GetHashCode
                |> Array.forall (fun tapNode -> (candidateTypesForTap tapNode).Length <= 1)

            let hasTapEndpoint = isTapNode outputPin.Parent || isTapNode inputPin.Parent

            if hasTapEndpoint then
                tapTypesAreConsistent && formatCompatible
            else
                baseCompatible && formatCompatible
        elif candidateIsParameterConnector outputPin inputPin then
            PortType.canConnect outputPin.Port.Type inputPin.Port.Type
        else
            false

    let isCandidateDataConnector (candidate: (PipelinePinViewModel * PipelinePinViewModel) option) connectorEndParent =
        match candidate with
        | Some(outputPin: PipelinePinViewModel, inputPin: PipelinePinViewModel) ->
            candidateIsDataConnector outputPin inputPin
            && Object.ReferenceEquals(inputPin.Parent, connectorEndParent)
        | None ->
            false

    let cycleNodesForCandidate (drawing: DrawingNodeViewModel) (outputPin: PipelinePinViewModel) (inputPin: PipelinePinViewModel) =
        let startNode = outputPin.Parent
        let targetNode = inputPin.Parent
        let visited = HashSet<INode>(HashIdentity.Reference)

        let outgoingNodes node =
            drawing.Connectors
            |> Seq.choose (fun connector ->
                match connector.Start, connector.End with
                | (:? PipelinePinViewModel as startPin), (:? PipelinePinViewModel as endPin)
                    when startPin.IsOutput
                         && endPin.IsInput
                         && Object.ReferenceEquals(startPin.Parent, node) ->
                    Some endPin.Parent
                | _ ->
                    None)

        let rec tryFindPath node =
            if Object.ReferenceEquals(node, startNode) then
                Some [ node ]
            elif visited.Add node then
                outgoingNodes node
                |> Seq.tryPick (fun nextNode ->
                    tryFindPath nextNode
                    |> Option.map (fun path -> node :: path))
            else
                None

        tryFindPath targetNode
        |> Option.map (fun path -> path |> List.toArray)
        |> Option.defaultValue Array.empty

    let wouldCreateCycle drawing outputPin inputPin =
        cycleNodesForCandidate drawing outputPin inputPin |> Array.isEmpty |> not

    let dataAncestors (drawing: DrawingNodeViewModel) (candidate: (PipelinePinViewModel * PipelinePinViewModel) option) (node: INode) =
        let visited = HashSet<INode>(HashIdentity.Reference)

        let rec visit (node: INode) =
            if visited.Add node then
                drawing.Connectors
                |> Seq.filter (fun connector ->
                    isDataConnector connector
                    && Object.ReferenceEquals(connector.End.Parent, node))
                |> Seq.iter (fun connector -> visit connector.Start.Parent)

                match candidate with
                | Some(outputPin: PipelinePinViewModel, inputPin: PipelinePinViewModel) when isCandidateDataConnector candidate node ->
                    visit outputPin.Parent
                | _ ->
                    ()

        visit node
        visited

    let shareDataAncestor (drawing: DrawingNodeViewModel) (candidate: (PipelinePinViewModel * PipelinePinViewModel) option) left right =
        let leftAncestors = dataAncestors drawing candidate left
        let rightAncestors = dataAncestors drawing candidate right
        leftAncestors |> Seq.exists rightAncestors.Contains

    let sharedDataSources drawing candidate left right =
        let leftAncestors = dataAncestors drawing candidate left
        let rightAncestors = dataAncestors drawing candidate right

        let commonAncestors =
            leftAncestors
            |> Seq.filter rightAncestors.Contains
            |> Seq.toArray

        let hasIncomingData (node: INode) =
            drawing.Connectors
            |> Seq.exists (fun connector ->
                isDataConnector connector
                && Object.ReferenceEquals(connector.End.Parent, node))

        let sourceAncestors =
            commonAncestors
            |> Array.filter (hasIncomingData >> not)

        if sourceAncestors.Length > 0 then sourceAncestors else commonAncestors

    let parameterTargetsFrom (drawing: DrawingNodeViewModel) (candidate: (PipelinePinViewModel * PipelinePinViewModel) option) (node: INode) =
        seq {
            yield!
                drawing.Connectors
                |> Seq.choose (fun connector ->
                    match connector.Start, connector.End with
                    | (:? PipelinePinViewModel as startPin), (:? PipelinePinViewModel as endPin)
                        when (startPin.Kind = ScalarOutput || startPin.Kind = ReducerOutput)
                             && endPin.Kind = ParameterInput
                             && Object.ReferenceEquals(startPin.Parent, node) ->
                        Some endPin.Parent
                    | _ ->
                        None)

            match candidate with
            | Some(outputPin: PipelinePinViewModel, inputPin: PipelinePinViewModel)
                when candidateIsParameterConnector outputPin inputPin
                     && Object.ReferenceEquals(outputPin.Parent, node) ->
                yield inputPin.Parent
            | _ ->
                ()
        }

    let nodesDependingOnReducerOutput (drawing: DrawingNodeViewModel) (candidate: (PipelinePinViewModel * PipelinePinViewModel) option) reducerNode =
        let visited = HashSet<INode>(HashIdentity.Reference)
        let dependents = ResizeArray<INode>()

        let rec visit node =
            parameterTargetsFrom drawing candidate node
            |> Seq.iter (fun target ->
                if visited.Add target then
                    dependents.Add target
                    visit target)

        visit reducerNode
        dependents |> Seq.toArray

    let reducerMapDependencySources (drawing: DrawingNodeViewModel) (outputPin: PipelinePinViewModel) (inputPin: PipelinePinViewModel) : INode array =
        let candidate = Some(outputPin, inputPin)

        drawing.Nodes
        |> Seq.filter isReducerNode
        |> Seq.collect (fun reducerNode ->
            nodesDependingOnReducerOutput drawing candidate reducerNode
            |> Seq.collect (fun dependentNode ->
                if isDataNode dependentNode && not (isReducerNode dependentNode) then
                    sharedDataSources drawing candidate reducerNode dependentNode
                else
                    Array.empty))
        |> Seq.distinctBy RuntimeHelpers.GetHashCode
        |> Seq.toArray

    let wouldCreateReducerMapDependency (drawing: DrawingNodeViewModel) (outputPin: PipelinePinViewModel) (inputPin: PipelinePinViewModel) =
        reducerMapDependencySources drawing outputPin inputPin |> Array.isEmpty |> not

    let canConnectPins (first: IPin) (second: IPin) =
        let outputPin, inputPin =
            match first, second with
            | (:? PipelinePinViewModel as firstPin), (:? PipelinePinViewModel as secondPin) when firstPin.IsOutput && secondPin.IsInput ->
                Some first, Some second
            | (:? PipelinePinViewModel as firstPin), (:? PipelinePinViewModel as secondPin) when firstPin.IsInput && secondPin.IsOutput ->
                Some second, Some first
            | _ -> None, None

        match outputPin, inputPin with
        | Some (:? PipelinePinViewModel as outputPin), Some (:? PipelinePinViewModel as inputPin) ->
            not (Object.ReferenceEquals(outputPin.Parent, inputPin.Parent))
            && outputPin.IsActive
            && inputPin.IsActive
            && compatiblePortTypes outputPin inputPin
            && (currentDrawing ()
                |> Option.map (fun drawing ->
                    not (wouldCreateReducerMapDependency drawing outputPin inputPin)
                    && not (wouldCreateCycle drawing outputPin inputPin))
                |> Option.defaultValue true)
        | _ -> false

    let connectorOrientation (startPin: IPin) (endPin: IPin) =
        match startPin, endPin with
        | (:? PipelinePinViewModel as outputPin), (:? PipelinePinViewModel as inputPin)
            when outputPin.Kind = ScalarOutput || inputPin.Kind = ParameterInput ->
            ConnectorOrientation.Vertical
        | (:? PipelinePinViewModel as outputPin), (:? PipelinePinViewModel as inputPin)
            when outputPin.Kind = ReducerOutput
                 && inputPin.Kind = DataInput
                 && (match inputPin.Parent with
                     | :? PipelineNodeViewModel as node -> node.State.Definition.Id = "Expand"
                     | _ -> false) ->
            ConnectorOrientation.Vertical
        | _ ->
            ConnectorOrientation.Horizontal

    let inputPinIsFree (pin: IPin) =
        let editor = this.FindControl<Editor>("PipelineEditor")

        if isNull editor then
            false
        else
            match editor.DrawingSource with
            | :? DrawingNodeViewModel as drawing ->
                drawing.Connectors
                |> Seq.exists (fun connector -> Object.ReferenceEquals(connector.End, pin))
                |> not
            | _ -> false

    let setCompatiblePinHighlight (candidate: IPin option) =
        let editor = this.FindControl<Editor>("PipelineEditor")

        let clearProblemHighlights () =
            currentDrawing ()
            |> Option.iter (fun drawing ->
                drawing.Nodes
                |> Seq.choose (function
                    | :? PipelineNodeViewModel as node -> Some node
                    | _ -> None)
                |> Seq.iter (fun node -> node.State.IsProblemHighlighted <- false))

        let candidatePins (first: IPin) (second: IPin) =
            match first, second with
            | (:? PipelinePinViewModel as firstPin), (:? PipelinePinViewModel as secondPin) when firstPin.IsOutput && secondPin.IsInput ->
                Some(firstPin, secondPin)
            | (:? PipelinePinViewModel as firstPin), (:? PipelinePinViewModel as secondPin) when firstPin.IsInput && secondPin.IsOutput ->
                Some(secondPin, firstPin)
            | _ ->
                None

        let isBaseCompatible (outputPin: PipelinePinViewModel) (inputPin: PipelinePinViewModel) =
            not (Object.ReferenceEquals(outputPin.Parent, inputPin.Parent))
            && outputPin.IsActive
            && inputPin.IsActive
            && compatiblePortTypes outputPin inputPin
            && (if inputPin.IsInput then inputPinIsFree inputPin else true)

        let highlightSemanticProblemSources () =
            clearProblemHighlights()

            match draggingPin, candidate, currentDrawing () with
            | Some firstPin, Some candidatePin, Some drawing ->
                match candidatePins firstPin candidatePin with
                | Some(outputPin, inputPin) when isBaseCompatible outputPin inputPin ->
                    let problemNodes =
                        let cycleNodes = cycleNodesForCandidate drawing outputPin inputPin

                        if cycleNodes.Length > 0 then
                            cycleNodes
                        else
                            reducerMapDependencySources drawing outputPin inputPin

                    problemNodes
                    |> Array.choose (function
                        | :? PipelineNodeViewModel as node -> Some(node: PipelineNodeViewModel)
                        | _ -> None)
                    |> Array.iter (fun node -> node.State.IsProblemHighlighted <- true)
                | _ -> ()
            | _ -> ()

        let isCompatibleHighlight (firstPin: IPin) (candidatePin: IPin) =
            match firstPin, candidatePin with
            | (:? PipelinePinViewModel as firstPin), (:? PipelinePinViewModel as candidatePin) ->
                candidatePin.IsActive
                && canConnectPins firstPin candidatePin
                && (if candidatePin.IsInput then inputPinIsFree candidatePin else true)
            | _ -> false

        highlightSemanticProblemSources()

        if not (isNull editor) then
            for visual in editor.GetVisualDescendants() do
                match visual with
                | :? Control as control ->
                    match control.DataContext with
                    | :? IPin as pin ->
                        control.Opacity <-
                            match draggingPin, candidate with
                            | Some firstPin, _ ->
                                match pin with
                                | :? PipelinePinViewModel when isCompatibleHighlight firstPin pin ->
                                    1.0
                                | _ -> 0.55
                            | _ -> 1.0
                    | _ -> ()
                | _ -> ()

    let tryFindPinFromSource (source: obj) =
        match source with
        | :? Control as sourceControl ->
            match sourceControl.DataContext with
            | :? IPin as pin -> Some pin
            | _ ->
                sourceControl.GetVisualAncestors()
                |> Seq.choose (fun visual ->
                    match visual with
                    | :? Control as control ->
                        match control.DataContext with
                        | :? IPin as pin -> Some pin
                        | _ -> None
                    | _ -> None)
                |> Seq.tryHead
        | _ -> None

    let tryFindConnectorFromSource (source: obj) =
        let connectorFromControl (control: Control) =
            match control with
            | :? Connector as connectorControl when not (isNull connectorControl.ConnectorSource) ->
                Some connectorControl.ConnectorSource
            | _ ->
                match control.DataContext with
                | :? IConnector as connector -> Some connector
                | _ -> None

        match source with
        | :? Control as sourceControl ->
            match connectorFromControl sourceControl with
            | Some connector -> Some connector
            | None ->
                sourceControl.GetVisualAncestors()
                |> Seq.choose (fun visual ->
                    match visual with
                    | :? Control as control -> connectorFromControl control
                    | _ -> None)
                |> Seq.tryHead
        | _ -> None

    let tryFindPipelineNodeFromContent (content: PipelineNodeContent) =
        currentDrawing ()
        |> Option.bind (fun drawing ->
            drawing.Nodes
            |> Seq.choose (function
                | :? PipelineNodeViewModel as node when Object.ReferenceEquals(node.State, content.State) -> Some node
                | _ -> None)
            |> Seq.tryHead)

    let tryFindPipelineNodeFromSource (source: obj) =
        let nodeFromControl (control: Control) =
            match control.DataContext with
            | :? PipelineNodeViewModel as node -> Some node
            | :? PipelineNodeContent as content -> tryFindPipelineNodeFromContent content
            | _ -> None

        match source with
        | :? Control as sourceControl ->
            match nodeFromControl sourceControl with
            | Some node -> Some node
            | None ->
                sourceControl.GetVisualAncestors()
                |> Seq.choose (function
                    | :? Control as control -> nodeFromControl control
                    | _ -> None)
                |> Seq.tryHead
        | _ -> None

    let tryFindPipelineNodeAtPoint (point: Point) =
        currentDrawing ()
        |> Option.bind (fun drawing ->
            drawing.Nodes
            |> Seq.choose (function
                | :? PipelineNodeViewModel as node -> Some node
                | _ -> None)
            |> Seq.toArray
            |> Array.rev
            |> Array.tryFind (fun node ->
                point.X >= node.X
                && point.X <= node.X + node.Width
                && point.Y >= node.Y
                && point.Y <= node.Y + node.Height))

    let deleteConnector (connector: IConnector) =
        let editor = this.FindControl<Editor>("PipelineEditor")

        if isNull editor then
            false
        else
            match editor.DrawingSource with
            | :? DrawingNodeViewModel as drawing ->
                let removed = drawing.Connectors.Remove(connector)
                updateTapPinNames drawing
                removed
            | _ -> false

    let distanceToSegment (point: Point) (startPoint: Point) (endPoint: Point) =
        let dx = endPoint.X - startPoint.X
        let dy = endPoint.Y - startPoint.Y
        let lengthSquared = dx * dx + dy * dy

        if lengthSquared = 0. then
            let px = point.X - startPoint.X
            let py = point.Y - startPoint.Y
            Math.Sqrt(px * px + py * py)
        else
            let t =
                ((point.X - startPoint.X) * dx + (point.Y - startPoint.Y) * dy) / lengthSquared
                |> max 0.
                |> min 1.

            let projection = Point(startPoint.X + t * dx, startPoint.Y + t * dy)
            let px = point.X - projection.X
            let py = point.Y - projection.Y
            Math.Sqrt(px * px + py * py)

    let tryFindConnectorAtPoint (point: Point) =
        let editor = this.FindControl<Editor>("PipelineEditor")

        if isNull editor then
            None
        else
            match editor.DrawingSource with
            | :? DrawingNodeViewModel as drawing ->
                drawing.Connectors
                |> Seq.choose (fun connector ->
                    if isNull connector.Start || isNull connector.End then
                        None
                    else
                        let distance = distanceToSegment point (pinCenterInGraphHost connector.Start) (pinCenterInGraphHost connector.End)
                        if distance <= 10. then Some(connector, distance) else None)
                |> Seq.sortBy snd
                |> Seq.tryHead
                |> Option.map fst
            | _ -> None

    let deleteConnectionsForPin (pin: IPin) =
        let editor = this.FindControl<Editor>("PipelineEditor")

        if isNull editor then
            false
        else
            match editor.DrawingSource with
            | :? DrawingNodeViewModel as drawing ->
                let connectors =
                    drawing.Connectors
                    |> Seq.filter (fun connector ->
                        Object.ReferenceEquals(connector.Start, pin)
                        || Object.ReferenceEquals(connector.End, pin))
                    |> Seq.toArray

                for connector in connectors do
                    drawing.Connectors.Remove(connector) |> ignore

                updateTapPinNames drawing
                connectors.Length > 0
            | _ -> false

    let resetConnectionGesture () =
        pendingPin <- None
        draggingPin <- None
        highlightedConnectionTarget <- None
        hideConnectionPreview()
        setCompatiblePinHighlight None

    let tryFindPinAtPoint (point: Point) =
        let editor = this.FindControl<Editor>("PipelineEditor")

        if isNull editor then
            None
        else
            match editor.DrawingSource with
            | :? DrawingNodeViewModel as drawing ->
                drawing.Nodes
                |> Seq.collect _.Pins
                |> Seq.choose (fun pin ->
                    let center = pinCenterInGraphHost pin
                    let dx = center.X - point.X
                    let dy = center.Y - point.Y
                    let distance = Math.Sqrt(dx * dx + dy * dy)

                    if distance <= 18. then Some(pin, distance) else None)
                |> Seq.sortBy snd
                |> Seq.tryHead
                |> Option.map fst
            | _ -> None

    let tryConnectPins (first: IPin) (second: IPin) =
        let editor = this.FindControl<Editor>("PipelineEditor")

        if isNull editor then
            false
        else
            match editor.DrawingSource with
            | :? DrawingNodeViewModel as drawing ->
                let outputPin, inputPin =
                    match first, second with
                    | (:? PipelinePinViewModel as firstPin), (:? PipelinePinViewModel as secondPin) when firstPin.IsOutput && secondPin.IsInput ->
                        Some first, Some second
                    | (:? PipelinePinViewModel as firstPin), (:? PipelinePinViewModel as secondPin) when firstPin.IsInput && secondPin.IsOutput ->
                        Some second, Some first
                    | _ -> None, None

                match outputPin, inputPin with
                | Some outputPin, Some inputPin when canConnectPins outputPin inputPin ->
                    let alreadyConnected =
                        drawing.Connectors
                        |> Seq.exists (fun connector ->
                            Object.ReferenceEquals(connector.Start, outputPin)
                            && Object.ReferenceEquals(connector.End, inputPin))

                    let existingInputConnectors =
                        drawing.Connectors
                        |> Seq.filter (fun connector -> Object.ReferenceEquals(connector.End, inputPin))
                        |> Seq.toArray

                    if not alreadyConnected then
                        for connector in existingInputConnectors do
                            drawing.Connectors.Remove(connector) |> ignore

                        let connector = ConnectorViewModel()
                        connector.Start <- outputPin
                        connector.End <- inputPin
                        connector.Orientation <- connectorOrientation outputPin inputPin

                        Dispatcher.UIThread.Post(
                            (fun () ->
                                drawing.Connectors.Add(connector :> IConnector)
                                updateTapPinNames drawing),
                            DispatcherPriority.Background)

                    true
                | _ -> false
            | _ -> false

    let finishConnectionDrag (args: PointerReleasedEventArgs) =
        match draggingPin with
        | None ->
            false
        | Some firstPin ->
            let graphHost = this.FindControl<Grid>("GraphHost")

            let targetPin =
                if isNull graphHost then
                    tryFindPinFromSource args.Source
                else
                    match tryFindPinFromSource args.Source with
                    | Some pin -> Some pin
                    | None ->
                        match highlightedConnectionTarget with
                        | Some pin -> Some pin
                        | None -> tryFindPinAtPoint (args.GetPosition(graphHost))

            match targetPin with
            | Some secondPin when tryConnectPins firstPin secondPin ->
                pendingPin <- None
                draggingPin <- None
                highlightedConnectionTarget <- None
            | _ ->
                draggingPin <- None
                highlightedConnectionTarget <- None

            args.Pointer.Capture(null) |> ignore
            hideConnectionPreview()
            setCompatiblePinHighlight None
            args.PreventGestureRecognition()
            args.Handled <- true
            true

    let syncGraphWindowSize () =
        let graphHost = this.FindControl<Grid>("GraphHost")
        let editor = this.FindControl<Editor>("PipelineEditor")

        if not (isNull graphHost) && not (isNull editor) && not (isNull editor.DrawingSource) then
            let width = graphHost.Bounds.Width
            let height = graphHost.Bounds.Height

            if width > 0. && height > 0. then
                editor.DrawingSource.Width <- max editor.DrawingSource.Width (max minGraphWidth width)
                editor.DrawingSource.Height <- max editor.DrawingSource.Height (max minGraphHeight height)

                editor.DrawingSource.Nodes
                |> Seq.iter (fun node ->
                    node.X <- min (max 0. (editor.DrawingSource.Width - node.Width)) (max 0. node.X)
                    node.Y <- min (max 0. (editor.DrawingSource.Height - node.Height)) (max 0. node.Y))

    let deleteSelectedNodeIfOverTrash () =
        let graphHost = this.FindControl<Grid>("GraphHost")
        let trash = this.FindControl<Border>("GraphTrash")

        match this.DataContext with
        | :? MainWindowViewModel as viewModel when not (isNull graphHost) && not (isNull trash) && viewModel.SelectedNodes.Length > 0 ->
            let zoomBorder = graphZoomBorder ()

            let graphContentToGraphHost point =
                let viewportPoint = graphContentToViewport point

                if isNull zoomBorder then
                    viewportPoint
                else
                    let translated = zoomBorder.TranslatePoint(viewportPoint, graphHost)
                    if translated.HasValue then translated.Value else viewportPoint

            let selectedBounds =
                viewModel.SelectedNodes
                |> Array.map (fun node ->
                    let nodeTopLeft = Point(node.X, node.Y) |> graphContentToGraphHost
                    let nodeBottomRight = Point(node.X + node.Width, node.Y + node.Height) |> graphContentToGraphHost
                    Rect(
                        min nodeTopLeft.X nodeBottomRight.X,
                        min nodeTopLeft.Y nodeBottomRight.Y,
                        abs (nodeBottomRight.X - nodeTopLeft.X),
                        abs (nodeBottomRight.Y - nodeTopLeft.Y)))
                |> Array.reduce (fun bounds nodeBounds -> bounds.Union nodeBounds)

            let trashTopLeft = trash.TranslatePoint(Point(0., 0.), graphHost)

            if trashTopLeft.HasValue then
                let trashBounds = Rect(trashTopLeft.Value, trash.Bounds.Size)

                if selectedBounds.Intersects trashBounds then
                    viewModel.DeleteSelectedElement()
        | _ -> ()

    let clearNativeNodeSelection () =
        let editor = this.FindControl<Editor>("PipelineEditor")

        if not (isNull editor) then
            match editor.DrawingSource with
            | :? DrawingNodeViewModel as drawing -> drawing.DeselectAllNodes()
            | _ -> ()

    let syncSelectionFromNative () =
        match this.DataContext, currentDrawing () with
        | :? MainWindowViewModel as viewModel, Some drawing ->
            let selected =
                let nativeSelection = drawing.GetSelectedNodes()

                if isNull nativeSelection then
                    Seq.empty
                else
                    nativeSelection
                |> Seq.choose (function
                    | :? PipelineNodeViewModel as node -> Some node
                    | _ -> None)
                |> Seq.toArray

            if selected.Length > 0 then
                viewModel.SelectNodes selected
                blankGraphPressInProgress <- false
            elif blankGraphPressInProgress then
                viewModel.ClearSelection()
                blankGraphPressInProgress <- false
        | _ -> ()

    let isInsideGraphHost (point: Point) (graphHost: Grid) =
        point.X >= 0.
        && point.Y >= 0.
        && point.X <= graphHost.Bounds.Width
        && point.Y <= graphHost.Bounds.Height

    let eventSourceIsInside (control: Control) (source: obj) =
        match control, source with
        | null, _ ->
            false
        | _, (:? Visual as visual) when Object.ReferenceEquals(visual, control) ->
            true
        | _, (:? Visual as visual) ->
            visual.GetVisualAncestors()
            |> Seq.exists (fun ancestor -> Object.ReferenceEquals(ancestor, control))
        | _ ->
            false

    let eventSourceIsTextControl (source: obj) =
        match source with
        | :? Control as control ->
            seq {
                yield control :> Visual
                yield! control.GetVisualAncestors()
            }
            |> Seq.exists (function
                | :? TextBox -> true
                | :? SelectableTextBlock -> true
                | _ -> false)
        | _ ->
            false

    let noteWheelSource (args: PointerWheelEventArgs) =
        let graphHost = this.FindControl<Grid>("GraphHost")

        if not (eventSourceIsInside graphHost args.Source) then
            suppressGraphWheelUntil <- DateTime.UtcNow.AddMilliseconds(450.)

    let showPaletteDragPreview functionId (rootPoint: Point) =
        let preview = this.FindControl<Border>("PaletteDragPreview")
        let label = this.FindControl<TextBlock>("PaletteDragPreviewLabel")

        if not (isNull preview) then
            Canvas.SetLeft(preview, rootPoint.X - preview.Width / 2.)
            Canvas.SetTop(preview, rootPoint.Y - preview.Height / 2.)
            preview.IsVisible <- true

        if not (isNull label) then
            let text =
                match BuiltInCatalog.tryFind functionId with
                | Some definition -> definition.DisplayName
                | None -> functionId

            label.Text <- text

    let hidePaletteDragPreview () =
        let preview = this.FindControl<Border>("PaletteDragPreview")

        if not (isNull preview) then
            preview.IsVisible <- false

    let movePaletteDragNode (args: PointerEventArgs) =
        match paletteDragFunctionId with
        | Some functionId ->
            let graphHost = this.FindControl<Grid>("GraphHost")

            if not (isNull graphHost) then
                let viewportPoint = args.GetPosition(graphHost)
                let point = viewportToGraphContent viewportPoint
                let isOutsideGraph = not (isInsideGraphHost viewportPoint graphHost)

                match this.DataContext with
                | :? MainWindowViewModel as viewModel ->
                    viewModel.MoveSelectedElementTo(point.X, point.Y, false, isOutsideGraph)
                | _ -> ()

                if isOutsideGraph then
                    showPaletteDragPreview functionId (args.GetPosition(this))
                else
                    hidePaletteDragPreview()

            args.Handled <- true
        | None -> ()

    let moveGroupDrag (args: PointerEventArgs) =
        match groupDragLastPoint with
        | Some previousPoint ->
            let graphHost = this.FindControl<Grid>("GraphHost")

            if not (isNull graphHost) then
                let point = viewportToGraphContent (args.GetPosition(graphHost))
                let dx = point.X - previousPoint.X
                let dy = point.Y - previousPoint.Y

                if dx <> 0. || dy <> 0. then
                    match this.DataContext with
                    | :? IGraphWindowController as controller -> controller.MoveSelectionBy dx dy
                    | _ -> ()

                groupDragLastPoint <- Some point
                args.Handled <- true
        | None ->
            ()

    let finishGroupDrag (args: PointerReleasedEventArgs) =
        match groupDragLastPoint with
        | Some _ ->
            groupDragLastPoint <- None
            suppressNativeSelectionSyncOnce <- true
            args.Pointer.Capture(null) |> ignore
            args.PreventGestureRecognition()
            args.Handled <- true
            true
        | None ->
            false

    let updateConnectionDrag (args: PointerEventArgs) =
        match draggingPin with
        | Some _ ->
            let graphHost = this.FindControl<Grid>("GraphHost")

            if not (isNull graphHost) then
                let pointer = args.GetPosition(graphHost)
                let candidate = tryFindPinAtPoint pointer
                updateConnectionPreview pointer
                highlightedConnectionTarget <- candidate
                setCompatiblePinHighlight candidate
                args.Handled <- true
        | None ->
            ()

    let finishPaletteDrag (args: PointerReleasedEventArgs) =
        match paletteDragFunctionId with
        | Some _ ->
            paletteDragFunctionId <- None
            paletteDragInProgress <- false
            hidePaletteDragPreview()
            args.Pointer.Capture(null) |> ignore

            let graphHost = this.FindControl<Grid>("GraphHost")

            if not (isNull graphHost) then
                let dropPoint = args.GetPosition(graphHost)
                let graphPoint = viewportToGraphContent dropPoint

                match this.DataContext with
                | :? MainWindowViewModel as viewModel ->
                    if isInsideGraphHost dropPoint graphHost then
                        viewModel.MoveSelectedElementTo(graphPoint.X, graphPoint.Y, true, false)
                    else
                        viewModel.DeleteSelectedElement()
                | _ -> ()

            args.Handled <- true
        | None -> ()

    let fitGraphToViewport () =
        let zoomBorder = graphZoomBorder ()
        let graphHost = this.FindControl<Grid>("GraphHost")
        let trash = this.FindControl<Border>("GraphTrash")

        let clamp low high value =
            if high <= low then
                low
            else
                min high (max low value)

        let canvasClampedViewportRect (drawing: DrawingNodeViewModel) (viewportSize: Size) (desired: Rect) =
            if drawing.Width <= 0. || drawing.Height <= 0. || viewportSize.Width <= 0. || viewportSize.Height <= 0. then
                desired
            else
                let aspect = viewportSize.Width / viewportSize.Height
                let desiredLeft = clamp 0. drawing.Width desired.Left
                let desiredTop = clamp 0. drawing.Height desired.Top
                let desiredRight = clamp desiredLeft drawing.Width desired.Right
                let desiredBottom = clamp desiredTop drawing.Height desired.Bottom
                let desiredWidth = max 1. (desiredRight - desiredLeft)
                let desiredHeight = max 1. (desiredBottom - desiredTop)
                let desiredCenterX = desiredLeft + desiredWidth / 2.
                let desiredCenterY = desiredTop + desiredHeight / 2.

                let mutable targetWidth = desiredWidth
                let mutable targetHeight = desiredHeight

                if targetWidth / targetHeight > aspect then
                    targetHeight <- targetWidth / aspect
                else
                    targetWidth <- targetHeight * aspect

                if targetWidth > drawing.Width then
                    targetWidth <- drawing.Width
                    targetHeight <- targetWidth / aspect

                if targetHeight > drawing.Height then
                    targetHeight <- drawing.Height
                    targetWidth <- targetHeight * aspect

                let maxLeft = max 0. (drawing.Width - targetWidth)
                let maxTop = max 0. (drawing.Height - targetHeight)
                let left = clamp 0. maxLeft (desiredCenterX - targetWidth / 2.)
                let top = clamp 0. maxTop (desiredCenterY - targetHeight / 2.)

                Rect(left, top, targetWidth, targetHeight)

        match currentDrawing () with
        | Some drawing when not (isNull zoomBorder) && not (isNull graphHost) && drawing.Nodes.Count > 0 ->
            let left = drawing.Nodes |> Seq.map _.X |> Seq.min
            let top = drawing.Nodes |> Seq.map _.Y |> Seq.min
            let right = drawing.Nodes |> Seq.map (fun node -> node.X + node.Width) |> Seq.max
            let bottom = drawing.Nodes |> Seq.map (fun node -> node.Y + node.Height) |> Seq.max
            let fitPadding = 32.
            let rightPadding =
                if isNull trash then
                    fitPadding
                else
                    trash.Bounds.Width + 12. + fitPadding

            let bottomPadding =
                if isNull trash then
                    fitPadding
                else
                    trash.Bounds.Height + 12. + fitPadding

            let paddedBounds =
                Rect(
                    left - fitPadding,
                    top - fitPadding,
                    (right - left) + fitPadding + rightPadding,
                    (bottom - top) + fitPadding + bottomPadding)

            let target = canvasClampedViewportRect drawing graphHost.Bounds.Size paddedBounds
            zoomBorder.ZoomToRectangle(target, Nullable(Thickness(0.)), false)
            zoomBorder.Focus() |> ignore
        | _ ->
            ()

    let miniMapViewportRect (miniMap: Canvas) (drawing: DrawingNodeViewModel) (zoomBorder: ZoomBorder) =
        if isNull miniMap || isNull zoomBorder || drawing.Width <= 0. || drawing.Height <= 0. then
            None
        else
            let mapWidth = miniMap.Bounds.Width
            let mapHeight = miniMap.Bounds.Height

            if mapWidth <= 0. || mapHeight <= 0. then
                None
            else
                let visible = zoomBorder.GetVisibleContentBounds()

                if visible.Width <= 0. || visible.Height <= 0. then
                    None
                else
                    let scaleX = mapWidth / drawing.Width
                    let scaleY = mapHeight / drawing.Height
                    Some(Rect(visible.Left * scaleX, visible.Top * scaleY, max 4. (visible.Width * scaleX), max 4. (visible.Height * scaleY)), visible)

    let updateMiniMap () =
        let miniMap = this.FindControl<Canvas>("MiniMapCanvas")
        let zoomBorder = graphZoomBorder ()

        match currentDrawing () with
        | Some drawing when not (isNull miniMap) && drawing.Width > 0. && drawing.Height > 0. ->
            miniMap.Children.Clear()

            let mapWidth = miniMap.Bounds.Width
            let mapHeight = miniMap.Bounds.Height

            if mapWidth > 0. && mapHeight > 0. then
                let scaleX = mapWidth / drawing.Width
                let scaleY = mapHeight / drawing.Height

                let mapPoint (point: Point) =
                    Point(point.X * scaleX, point.Y * scaleY)

                drawing.Connectors
                |> Seq.iter (fun connector ->
                    let start = pinCenter connector.Start |> mapPoint
                    let finish = pinCenter connector.End |> mapPoint
                    let line =
                        Line(
                            StartPoint = start,
                            EndPoint = finish,
                            Stroke = SolidColorBrush.Parse("#D32F2F"),
                            StrokeThickness = 1.)

                    miniMap.Children.Add(line) |> ignore)

                drawing.Nodes
                |> Seq.iter (fun node ->
                    let point = mapPoint (Point(node.X, node.Y))
                    let rectangle =
                        Rectangle(
                            Width = max 3. (node.Width * scaleX),
                            Height = max 3. (node.Height * scaleY),
                            Fill = SolidColorBrush.Parse("#DCEEFF"),
                            Stroke = SolidColorBrush.Parse("#0B7DE3"),
                            StrokeThickness = 1.)

                    Canvas.SetLeft(rectangle, point.X)
                    Canvas.SetTop(rectangle, point.Y)
                    miniMap.Children.Add(rectangle) |> ignore)

                if not (isNull zoomBorder) then
                    let visible = zoomBorder.GetVisibleContentBounds()

                    if visible.Width > 0. && visible.Height > 0. then
                        let topLeft = mapPoint (Point(visible.Left, visible.Top))
                        let viewport =
                            Rectangle(
                                Width = max 4. (visible.Width * scaleX),
                                Height = max 4. (visible.Height * scaleY),
                                Fill = SolidColorBrush.Parse("#1A111111"),
                                Stroke = SolidColorBrush.Parse("#111111"),
                                StrokeThickness = 1.5,
                                Cursor = new Cursor(StandardCursorType.SizeAll))

                        Canvas.SetLeft(viewport, topLeft.X)
                        Canvas.SetTop(viewport, topLeft.Y)
                        miniMap.Children.Add(viewport) |> ignore
        | _ ->
            if not (isNull miniMap) then
                miniMap.Children.Clear()

    let tryStartMiniMapDrag (args: PointerPressedEventArgs) =
        let miniMap = this.FindControl<Canvas>("MiniMapCanvas")
        let zoomBorder = graphZoomBorder ()

        match currentDrawing () with
        | Some drawing when not (isNull miniMap) && not (isNull zoomBorder) ->
            let position = args.GetPosition(miniMap)

            match miniMapViewportRect miniMap drawing zoomBorder with
            | Some(viewportRect, visible) when viewportRect.Contains(position) ->
                miniMapDragStartPoint <- Some position
                miniMapDragStartVisible <- Some visible
                args.Pointer.Capture(miniMap) |> ignore
                args.Handled <- true
                true
            | _ ->
                false
        | _ ->
            false

    let moveMiniMapDrag (args: PointerEventArgs) =
        match miniMapDragStartPoint, miniMapDragStartVisible with
        | Some startPoint, Some startVisible ->
            let miniMap = this.FindControl<Canvas>("MiniMapCanvas")
            let zoomBorder = graphZoomBorder ()

            match currentDrawing () with
            | Some drawing when not (isNull miniMap) && not (isNull zoomBorder) && drawing.Width > 0. && drawing.Height > 0. ->
                let mapWidth = miniMap.Bounds.Width
                let mapHeight = miniMap.Bounds.Height

                if mapWidth > 0. && mapHeight > 0. then
                    let current = args.GetPosition(miniMap)
                    let deltaX = (current.X - startPoint.X) * drawing.Width / mapWidth
                    let deltaY = (current.Y - startPoint.Y) * drawing.Height / mapHeight
                    let targetWidth = min drawing.Width startVisible.Width
                    let targetHeight = min drawing.Height startVisible.Height
                    let maxLeft = max 0. (drawing.Width - targetWidth)
                    let maxTop = max 0. (drawing.Height - targetHeight)
                    let left = min maxLeft (max 0. (startVisible.Left + deltaX))
                    let top = min maxTop (max 0. (startVisible.Top + deltaY))
                    let target = Rect(left, top, targetWidth, targetHeight)

                    zoomBorder.ZoomToRectangle(target, Nullable(Thickness(0.)), false)
                    zoomBorder.Focus() |> ignore
                    updateMiniMap()

                args.Handled <- true
                true
            | _ ->
                false
        | _ ->
            false

    let finishMiniMapDrag (args: PointerReleasedEventArgs) =
        match miniMapDragStartPoint, miniMapDragStartVisible with
        | Some _, Some _ ->
            miniMapDragStartPoint <- None
            miniMapDragStartVisible <- None
            args.Pointer.Capture(null) |> ignore
            args.Handled <- true
            true
        | _ ->
            false

    let scheduleFitGraphToViewport () =
        Dispatcher.UIThread.Post(
            (fun () ->
                fitGraphToViewport()
                updateMiniMap()

                Dispatcher.UIThread.Post(
                    (fun () ->
                        fitGraphToViewport()
                        updateMiniMap()),
                    DispatcherPriority.Render)),
            DispatcherPriority.Render)

    let handleGraphKeyboardCommand (args: KeyEventArgs) =
        let isPrimaryModifier =
            args.KeyModifiers.HasFlag KeyModifiers.Control
            || args.KeyModifiers.HasFlag KeyModifiers.Meta
        let isCharacterLeftDeleteKey = args.Key = Key.Back
        let isForwardDeleteKey = args.Key = Key.Delete

        if not (eventSourceIsTextControl args.Source) then
            match this.DataContext with
            | :? MainWindowViewModel as viewModel when (isCharacterLeftDeleteKey || isForwardDeleteKey) && viewModel.HasSelectedNodes ->
                viewModel.DeleteSelectedElement()
                updateMiniMap()
                args.Handled <- true
                true
            | :? MainWindowViewModel as viewModel when isPrimaryModifier && (args.Key = Key.C || args.Key = Key.V) && viewModel.HasSelectedNodes ->
                viewModel.DuplicateSelectedElements()
                updateMiniMap()
                args.Handled <- true
                true
            | :? MainWindowViewModel as viewModel when isPrimaryModifier && args.Key = Key.S && viewModel.HasGraph ->
                task {
                    match viewModel.CurrentGraphPath with
                    | Some path ->
                        viewModel.SaveGraph(path)
                    | None ->
                        do! this.SaveGraphAsAsync()
                }
                |> ignore
                args.Handled <- true
                true
            | _ ->
                false
        else
            false

    let zoomGraphWithWheel (args: PointerWheelEventArgs) =
        let zoomBorder = graphZoomBorder ()
        let graphHost = this.FindControl<Grid>("GraphHost")
        let eventStartedInGraphHost = eventSourceIsInside graphHost args.Source

        let clamp low high value =
            if high <= low then
                low
            else
                min high (max low value)

        match currentDrawing () with
        | _ when not eventStartedInGraphHost ->
            ()
        | _ when DateTime.UtcNow < suppressGraphWheelUntil ->
            args.Handled <- true
        | Some drawing when not (isNull zoomBorder) && not (isNull graphHost) && drawing.Width > 0. && drawing.Height > 0. ->
            let delta = args.Delta.Y

            if delta <> 0. then
                let pointerInViewport = args.GetPosition(graphHost)

                if isInsideGraphHost pointerInViewport graphHost then
                    let visible = zoomBorder.GetVisibleContentBounds()
                    let viewportSize = graphHost.Bounds.Size

                    if visible.Width > 0. && visible.Height > 0. && viewportSize.Width > 0. && viewportSize.Height > 0. then
                        let zoomFactor = if delta > 0. then 1.025 else 1. / 1.025
                        let mutable targetWidth = visible.Width / zoomFactor
                        let mutable targetHeight = visible.Height / zoomFactor

                        let fitInsideCanvas =
                            min (drawing.Width / targetWidth) (drawing.Height / targetHeight)

                        if fitInsideCanvas < 1. then
                            targetWidth <- targetWidth * fitInsideCanvas
                            targetHeight <- targetHeight * fitInsideCanvas

                        let minVisibleWidth = min drawing.Width 80.
                        let minVisibleHeight = min drawing.Height 80.

                        if targetWidth < minVisibleWidth || targetHeight < minVisibleHeight then
                            let growToMinimum =
                                max (minVisibleWidth / targetWidth) (minVisibleHeight / targetHeight)

                            targetWidth <- min drawing.Width (targetWidth * growToMinimum)
                            targetHeight <- min drawing.Height (targetHeight * growToMinimum)

                        let pointerInContent = viewportToGraphContent pointerInViewport
                        let anchorX = clamp 0. 1. (pointerInViewport.X / viewportSize.Width)
                        let anchorY = clamp 0. 1. (pointerInViewport.Y / viewportSize.Height)
                        let left = pointerInContent.X - targetWidth * anchorX
                        let top = pointerInContent.Y - targetHeight * anchorY
                        let maxLeft = max 0. (drawing.Width - targetWidth)
                        let maxTop = max 0. (drawing.Height - targetHeight)
                        let target = Rect(clamp 0. maxLeft left, clamp 0. maxTop top, targetWidth, targetHeight)

                        zoomBorder.ZoomToRectangle(target, Nullable(Thickness(0.)), false)
                        zoomBorder.Focus() |> ignore
                        updateMiniMap()

                args.Handled <- true
        | _ ->
            ()

    let panGraphWithArrowKey (args: KeyEventArgs) =
        let zoomBorder = graphZoomBorder ()
        let graphHost = this.FindControl<Grid>("GraphHost")

        let eventStartedInGraphHost = eventSourceIsInside graphHost args.Source

        let clamp low high value =
            if high <= low then
                low
            else
                min high (max low value)

        match currentDrawing () with
        | Some drawing when
            not (isNull zoomBorder)
            && not (isNull graphHost)
            && eventStartedInGraphHost
            && drawing.Width > 0.
            && drawing.Height > 0.
            ->
            let baseStep = 24.
            let step =
                if args.KeyModifiers.HasFlag KeyModifiers.Shift then
                    baseStep * 4.
                else
                    baseStep

            let direction =
                match args.Key with
                | Key.Left -> Some(-1., 0.)
                | Key.Right -> Some(1., 0.)
                | Key.Up -> Some(0., -1.)
                | Key.Down -> Some(0., 1.)
                | _ -> None

            match direction with
            | Some(directionX, directionY) ->
                let visible = zoomBorder.GetVisibleContentBounds()
                let viewportSize = graphHost.Bounds.Size

                if visible.Width > 0.
                   && visible.Height > 0.
                   && viewportSize.Width > 0.
                   && viewportSize.Height > 0. then
                    let targetWidth = min drawing.Width visible.Width
                    let targetHeight = min drawing.Height visible.Height
                    let stepX = step * visible.Width / viewportSize.Width
                    let stepY = step * visible.Height / viewportSize.Height
                    let maxLeft = max 0. (drawing.Width - targetWidth)
                    let maxTop = max 0. (drawing.Height - targetHeight)
                    let target =
                        Rect(
                            clamp 0. maxLeft (visible.Left + directionX * stepX),
                            clamp 0. maxTop (visible.Top + directionY * stepY),
                            targetWidth,
                            targetHeight)

                    zoomBorder.ZoomToRectangle(target, Nullable(Thickness(0.)), false)
                    updateMiniMap()
                    args.Handled <- true
            | None ->
                ()
        | _ ->
            ()

    let suppressGraphDoubleClickZoom (args: PointerPressedEventArgs) =
        let graphHost = this.FindControl<Grid>("GraphHost")
        let zoomBorder = graphZoomBorder ()

        if isNull graphHost || isNull zoomBorder || not (eventSourceIsInside zoomBorder args.Source) then
            false
        else
            let point = args.GetCurrentPoint(graphHost)

            if not point.Properties.IsLeftButtonPressed then
                false
            else
                let now = DateTime.UtcNow
                let position = point.Position
                let isDoublePress =
                    match graphPrimaryPressPoint with
                    | Some previousPosition ->
                        let elapsed = now - graphPrimaryPressTime
                        let dx = position.X - previousPosition.X
                        let dy = position.Y - previousPosition.Y
                        elapsed.TotalMilliseconds <= 500. && (dx * dx + dy * dy) <= 36.
                    | None ->
                        false

                if isDoublePress then
                    graphPrimaryPressTime <- DateTime.MinValue
                    graphPrimaryPressPoint <- None
                    args.PreventGestureRecognition()
                    args.Handled <- true
                    true
                else
                    graphPrimaryPressTime <- now
                    graphPrimaryPressPoint <- Some position
                    false

    do
        this.InitializeComponent()
        this.AddHandler(
            InputElement.KeyDownEvent,
            EventHandler<KeyEventArgs>(fun _ args ->
                if not (handleGraphKeyboardCommand args) then
                    panGraphWithArrowKey args),
            RoutingStrategies.Tunnel,
            true)

        this.AddHandler(
            InputElement.PointerWheelChangedEvent,
            EventHandler<PointerWheelEventArgs>(fun _ args -> noteWheelSource args),
            RoutingStrategies.Tunnel,
            true)

        this.AddHandler(
            InputElement.PointerMovedEvent,
            EventHandler<PointerEventArgs>(fun _ args ->
                if not (moveMiniMapDrag args) then
                    moveGroupDrag args

                    if not args.Handled then
                        updateConnectionDrag args

                    if not args.Handled then
                        movePaletteDragNode args

                    updateMiniMap()),
            RoutingStrategies.Tunnel,
            true)

        this.AddHandler(
            InputElement.PointerReleasedEvent,
            EventHandler<PointerReleasedEventArgs>(fun _ args ->
                if not (finishMiniMapDrag args) && not (finishGroupDrag args) && not (finishConnectionDrag args) then
                    finishPaletteDrag args),
            RoutingStrategies.Tunnel,
            true)

        this.Loaded.Add(fun _ ->
            Dispatcher.UIThread.Post(fun () ->
                let graphHost = this.FindControl<Grid>("GraphHost")
                let miniMap = this.FindControl<Canvas>("MiniMapCanvas")
                let editor = this.FindControl<Editor>("PipelineEditor")
                let zoomBorder = graphZoomBorder ()

                if not (isNull zoomBorder) then
                    zoomBorder.EnableDoubleClickZoom <- false
                    zoomBorder.DoubleClickZoomMode <- DoubleClickZoomMode.None

                if not (isNull graphHost) then
                    graphHost.SizeChanged.Add(fun _ ->
                        Dispatcher.UIThread.Post(syncGraphWindowSize))

                    syncGraphWindowSize()
                    updateMiniMap()

                    graphHost.AddHandler(
                        DragDrop.DragOverEvent,
                        EventHandler<DragEventArgs>(fun _ args -> this.PipelineEditorDragOver(graphHost, args)),
                        RoutingStrategies.Tunnel,
                        true)

                    graphHost.AddHandler(
                        DragDrop.DropEvent,
                        EventHandler<DragEventArgs>(fun _ args -> this.PipelineEditorDrop(graphHost, args)),
                        RoutingStrategies.Tunnel,
                        true)

                    graphHost.AddHandler(
                        InputElement.PointerPressedEvent,
                        EventHandler<PointerPressedEventArgs>(fun _ args ->
                            if not (suppressGraphDoubleClickZoom args) then
                                if not (isNull zoomBorder) then
                                    zoomBorder.Focus() |> ignore

                                updateMiniMap()),
                        RoutingStrategies.Tunnel,
                        true)

                    graphHost.AddHandler(
                        InputElement.DoubleTappedEvent,
                        EventHandler<TappedEventArgs>(fun _ args ->
                            args.Handled <- true),
                        RoutingStrategies.Tunnel,
                        true)

                    graphHost.AddHandler(
                        InputElement.PointerWheelChangedEvent,
                        EventHandler<PointerWheelEventArgs>(fun _ args -> zoomGraphWithWheel args),
                        RoutingStrategies.Tunnel,
                        true)

                if not (isNull zoomBorder) then
                    zoomBorder.AddHandler(
                        InputElement.DoubleTappedEvent,
                        EventHandler<TappedEventArgs>(fun _ args ->
                            args.Handled <- true),
                        RoutingStrategies.Tunnel,
                        true)

                if not (isNull miniMap) then
                    miniMap.AddHandler(
                        InputElement.PointerPressedEvent,
                        EventHandler<PointerPressedEventArgs>(fun _ args -> tryStartMiniMapDrag args |> ignore),
                        RoutingStrategies.Tunnel,
                        true)

                if not (isNull editor) then
                    match editor.DrawingSource with
                    | :? DrawingNodeViewModel as drawing ->
                        match drawing.Connectors with
                        | :? System.Collections.Specialized.INotifyCollectionChanged as connectors ->
                            connectors.CollectionChanged.Add(fun _ ->
                                Dispatcher.UIThread.Post(
                                    (fun () -> updateTapPinNames drawing),
                                    DispatcherPriority.Background))
                        | _ ->
                            ()
                    | _ ->
                        ()

                    editor.AddHandler(
                        DragDrop.DragOverEvent,
                        EventHandler<DragEventArgs>(fun _ args -> this.PipelineEditorDragOver(editor, args)),
                        RoutingStrategies.Tunnel,
                        true)

                    editor.AddHandler(
                        DragDrop.DropEvent,
                        EventHandler<DragEventArgs>(fun _ args -> this.PipelineEditorDrop(editor, args)),
                        RoutingStrategies.Tunnel,
                        true)

                    let selectFromPointerSource (args: PointerEventArgs) =
                        match this.DataContext with
                        | :? MainWindowViewModel as viewModel ->
                            let isCtrlPressed = args.KeyModifiers.HasFlag KeyModifiers.Control
                            let node =
                                match tryFindPipelineNodeFromSource args.Source with
                                | Some node -> Some node
                                | None when not (isNull graphHost) ->
                                    args.GetPosition(graphHost)
                                    |> viewportToGraphContent
                                    |> tryFindPipelineNodeAtPoint
                                | None -> None

                            match node with
                            | Some node when node.State.IsSelected && viewModel.SelectedNodes.Length > 1 ->
                                blankGraphPressInProgress <- false
                                viewModel.SelectNodeFromEditor node

                                if not (isNull graphHost) then
                                    groupDragLastPoint <- Some(viewportToGraphContent (args.GetPosition(graphHost)))
                                    args.Pointer.Capture(this) |> ignore
                                    args.PreventGestureRecognition()
                                    args.Handled <- true
                            | Some node when isCtrlPressed ->
                                blankGraphPressInProgress <- false

                                if not node.State.IsSelected then
                                    viewModel.ToggleNodeSelection node

                                if not (isNull graphHost) then
                                    groupDragLastPoint <- Some(viewportToGraphContent (args.GetPosition(graphHost)))
                                    args.Pointer.Capture(this) |> ignore
                                    args.PreventGestureRecognition()
                                    args.Handled <- true
                            | Some node ->
                                blankGraphPressInProgress <- false
                                viewModel.SelectSingleNode node
                            | None ->
                                blankGraphPressInProgress <- true
                        | _ -> ()

                    editor.AddHandler(
                        InputElement.PointerPressedEvent,
                        EventHandler<PointerPressedEventArgs>(fun _ args ->
                            let point = args.GetCurrentPoint(editor)
                            let graphPoint =
                                if isNull graphHost then
                                    Point()
                                else
                                    args.GetPosition(graphHost)

                            if point.Properties.IsRightButtonPressed then
                                match tryFindPinFromSource args.Source, tryFindConnectorFromSource args.Source, tryFindConnectorAtPoint graphPoint with
                                | Some pin, _, _ -> deleteConnectionsForPin pin |> ignore
                                | None, Some connector, _ -> deleteConnector connector |> ignore
                                | None, None, Some connector -> deleteConnector connector |> ignore
                                | None, None, None -> ()

                                resetConnectionGesture()
                                args.PreventGestureRecognition()
                                args.Handled <- true
                            else
                                match tryFindPinFromSource args.Source, tryFindConnectorFromSource args.Source with
                                | Some pin, _ ->
                                    match pendingPin with
                                    | Some firstPin when tryConnectPins firstPin pin ->
                                        resetConnectionGesture()
                                        args.Handled <- true
                                    | _ ->
                                        draggingPin <- Some pin
                                        pendingPin <- Some pin

                                        if not (isNull graphHost) then
                                            showConnectionPreview pin (args.GetPosition(graphHost))

                                        args.Pointer.Capture(this) |> ignore
                                        args.PreventGestureRecognition()
                                        args.Handled <- true
                                | None, Some connector when point.Properties.IsRightButtonPressed ->
                                    resetConnectionGesture()
                                    deleteConnector connector |> ignore
                                    args.Handled <- true
                                | None, _ ->
                                    selectFromPointerSource args),
                        RoutingStrategies.Tunnel,
                        true)

                    editor.AddHandler(
                        Control.ContextRequestedEvent,
                        EventHandler<ContextRequestedEventArgs>(fun _ args ->
                            args.Handled <- true),
                        RoutingStrategies.Tunnel,
                        true)

                    editor.AddHandler(
                        InputElement.PointerMovedEvent,
                        EventHandler<PointerEventArgs>(fun _ args -> updateConnectionDrag args),
                        RoutingStrategies.Bubble,
                        true)

                    editor.AddHandler(
                        InputElement.PointerReleasedEvent,
                        EventHandler<PointerReleasedEventArgs>(fun _ args ->
                            let point = args.GetCurrentPoint(editor)

                            if point.Properties.PointerUpdateKind = PointerUpdateKind.RightButtonReleased then
                                resetConnectionGesture()
                                args.PreventGestureRecognition()
                                args.Handled <- true
                            else
                                finishConnectionDrag args |> ignore

                                if suppressNativeSelectionSyncOnce then
                                    suppressNativeSelectionSyncOnce <- false
                                    Dispatcher.UIThread.Post(fun () ->
                                        deleteSelectedNodeIfOverTrash()
                                        updateMiniMap())
                                else
                                    Dispatcher.UIThread.Post(fun () ->
                                        syncSelectionFromNative()
                                        deleteSelectedNodeIfOverTrash()
                                        clearNativeNodeSelection()
                                        updateMiniMap())),
                        RoutingStrategies.Bubble,
                        true)

                    editor.GetVisualDescendants()
                    |> Seq.iter (fun visual ->
                        match visual with
                        | :? ScrollViewer as scrollViewer ->
                            scrollViewer.HorizontalScrollBarVisibility <- ScrollBarVisibility.Disabled
                            scrollViewer.VerticalScrollBarVisibility <- ScrollBarVisibility.Disabled
                        | :? ScrollBar as scrollBar ->
                            scrollBar.IsVisible <- false
                        | _ -> ())

                    match this.DataContext with
                    | :? MainWindowViewModel as viewModel ->
                        viewModel.ResolveFileDirectoryPath <- resolveFileDirectoryPathAsync
                        viewModel.ResolveReadInputPath <- resolveReadInputPathAsync
                        Dispatcher.UIThread.Post(fun () -> viewModel.ConnectSeedPipeline())
                    | _ -> ()

                let graphOutputTextBox = this.FindControl<TextBox>("GraphOutputTextBox")

                if not (isNull graphOutputTextBox) then
                    graphOutputTextBox.TextChanged.Add(fun _ ->
                        Dispatcher.UIThread.Post(
                            (fun () ->
                                let text = graphOutputTextBox.Text
                                graphOutputTextBox.CaretIndex <- if isNull text then 0 else text.Length
                                let lineCount =
                                    if String.IsNullOrEmpty text then
                                        0
                                    else
                                        text.Split([| '\n' |]).Length - 1
                                graphOutputTextBox.ScrollToLine(lineCount)),
                            DispatcherPriority.Background))))

    member private this.InitializeComponent() =
        AvaloniaXamlLoader.Load(this)

    member _.PipelineNodeClicked(sender: obj, args: RoutedEventArgs) =
        match sender with
        | :? Control as control ->
            match control.DataContext with
            | :? PipelineNodeContent as nodeContent ->
                nodeContent.Select()
                args.Handled <- true
            | _ -> ()
        | _ -> ()

    member _.SaveGraphClicked(_sender: obj, args: RoutedEventArgs) =
        task {
            args.Handled <- true

            match this.DataContext with
            | :? MainWindowViewModel as viewModel ->
                match viewModel.CurrentGraphPath with
                | Some path when viewModel.HasGraph ->
                    viewModel.SaveGraph(path)
                | _ ->
                    do! this.SaveGraphAsAsync()
            | _ -> ()
        }
        |> ignore

    member this.SaveGraphAsAsync() =
        task {
            match TopLevel.GetTopLevel(this), this.DataContext with
            | null, _ -> ()
            | _, (:? MainWindowViewModel as viewModel) ->
                let topLevel = TopLevel.GetTopLevel(this)
                let jsonType = jsonFileType()

                let options =
                    FilePickerSaveOptions(
                        Title = "Save pipeline graph",
                        SuggestedFileName = viewModel.SuggestedGraphFileName,
                        DefaultExtension = "json",
                        ShowOverwritePrompt = true,
                        FileTypeChoices = [ jsonType ],
                        SuggestedFileType = jsonType)

                let! file = topLevel.StorageProvider.SaveFilePickerAsync(options)

                if not (isNull file) then
                    let graph = viewModel.ExportGraph()

                    match localPath file with
                    | Some path ->
                        PipelineGraphStorage.save path graph
                        viewModel.SetCurrentGraphPath(path)
                    | None ->
                        let! stream = file.OpenWriteAsync()
                        use stream = stream
                        do! PipelineGraphStorage.writeJsonAsync stream graph

                    viewModel.MarkGraphSaved()
            | _ -> ()
        }

    member this.SaveGraphAsClicked(_sender: obj, args: RoutedEventArgs) =
        task {
            args.Handled <- true
            do! this.SaveGraphAsAsync()
        }
        |> ignore

    member _.LoadGraphClicked(_sender: obj, args: RoutedEventArgs) =
        task {
            args.Handled <- true

            match TopLevel.GetTopLevel(this), this.DataContext with
            | null, _ -> ()
            | _, (:? MainWindowViewModel as viewModel) ->
                let! confirmed =
                    confirmIfGraphIsDirtyAsync
                        viewModel
                        "Load graph?"
                        "Loading a graph will replace the unsaved graph currently in memory. Continue?"

                if confirmed then
                    let topLevel = TopLevel.GetTopLevel(this)

                    let options =
                        FilePickerOpenOptions(
                            Title = "Load pipeline graph",
                            AllowMultiple = false,
                            FileTypeFilter = [ jsonFileType(); FilePickerFileTypes.All ])

                    let! files = topLevel.StorageProvider.OpenFilePickerAsync(options)

                    match files |> Seq.tryHead with
                    | Some file ->
                        try
                            let! stream = file.OpenReadAsync()
                            use stream = stream
                            let! graph = PipelineGraphStorage.readJsonAsync stream
                            viewModel.ImportGraph(graph)
                            file |> localPath |> Option.iter viewModel.SetCurrentGraphPath
                            scheduleFitGraphToViewport()
                        with ex ->
                            do! showLoadErrorAsync (graphLoadErrorMessage file ex)
                    | None -> ()
            | _ -> ()
        }
        |> ignore

    member _.BrowseReadInputClicked(_sender: obj, args: RoutedEventArgs) =
        args.Handled <- true

        match this.DataContext with
        | :? MainWindowViewModel as viewModel ->
            let command = viewModel.BrowseReadInputCommand
            if command.CanExecute(null) then
                command.Execute(null)
        | _ ->
            ()

    member this.InspectImagePathAsync(path: string) =
        task {
            let appendToOutput (text: string) =
                Dispatcher.UIThread.Post(fun () ->
                    match this.DataContext with
                    | :? MainWindowViewModel as viewModel -> viewModel.AppendGraphOutput(text)
                    | _ -> ())

            try
                let! report = Task.Run(fun () -> inspectPath path)
                appendToOutput $"Inspection: {path}{Environment.NewLine}{report}{Environment.NewLine}"
            with ex ->
                appendToOutput $"Inspection failed: {path}{Environment.NewLine}{ex.Message}{Environment.NewLine}"
        }

    member private this.InspectFileAsync(title: string, fileTypes: FilePickerFileType list, args: RoutedEventArgs) =
        task {
            args.Handled <- true

            let appendToOutput (text: string) =
                match this.DataContext with
                | :? MainWindowViewModel as viewModel -> viewModel.AppendGraphOutput(text)
                | _ -> ()

            try
                match TopLevel.GetTopLevel(this) with
                | null -> ()
                | topLevel ->
                    let options =
                        FilePickerOpenOptions(
                            Title = title,
                            AllowMultiple = false,
                            FileTypeFilter = FilePickerFileTypes.All :: fileTypes)

                    let! files = topLevel.StorageProvider.OpenFilePickerAsync(options)

                    files
                    |> Seq.tryHead
                    |> Option.bind localPath
                    |> Option.iter (fun path -> this.InspectImagePathAsync(path) |> ignore)
            with ex ->
                appendToOutput $"Inspection picker failed:{Environment.NewLine}{ex.Message}{Environment.NewLine}"
        }

    member private this.InspectDirectoryAsync(title: string, args: RoutedEventArgs) =
        task {
            args.Handled <- true

            let appendToOutput (text: string) =
                match this.DataContext with
                | :? MainWindowViewModel as viewModel -> viewModel.AppendGraphOutput(text)
                | _ -> ()

            try
                match TopLevel.GetTopLevel(this) with
                | null -> ()
                | topLevel ->
                    let options =
                        FolderPickerOpenOptions(
                            Title = title,
                            AllowMultiple = false)

                    let! folders = topLevel.StorageProvider.OpenFolderPickerAsync(options)

                    folders
                    |> Seq.tryHead
                    |> Option.bind folderLocalPath
                    |> Option.iter (fun path -> this.InspectImagePathAsync(path) |> ignore)
            with ex ->
                appendToOutput $"Inspection picker failed:{Environment.NewLine}{ex.Message}{Environment.NewLine}"
        }

    member this.InspectStackClicked(_sender: obj, args: RoutedEventArgs) =
        this.InspectDirectoryAsync("Inspect image stack directory", args) |> ignore

    member this.InspectVolumeClicked(_sender: obj, args: RoutedEventArgs) =
        let volumeTypes =
            let fileType = FilePickerFileType("Volume image")
            fileType.Patterns <- [ "*.tif"; "*.tiff"; "*.mha"; "*.mhd"; "*.nrrd"; "*.nhdr"; "*.nii"; "*.nii.gz"; "*.hdr"; "*.img"; "*.img.gz"; "*.gipl"; "*.gipl.gz"; "*.mrc"; "*.rec"; "*.vtk" ]
            fileType

        this.InspectFileAsync("Inspect volume image file", [ volumeTypes ], args) |> ignore

    member this.InspectZarrClicked(_sender: obj, args: RoutedEventArgs) =
        this.InspectDirectoryAsync("Inspect OME-Zarr directory", args) |> ignore

    member this.InspectNexusClicked(_sender: obj, args: RoutedEventArgs) =
        let nexusTypes =
            let fileType = FilePickerFileType("NeXus/HDF5")
            fileType.Patterns <- [ "*.nxs"; "*.nx"; "*.h5"; "*.hdf5" ]
            fileType

        this.InspectFileAsync("Inspect NeXus/HDF5 file", [ nexusTypes ], args) |> ignore

    member _.ClearGraphClicked(_sender: obj, args: RoutedEventArgs) =
        task {
            args.Handled <- true

            match this.DataContext with
            | :? MainWindowViewModel as viewModel ->
                let! confirmed =
                    confirmIfGraphIsDirtyAsync
                        viewModel
                        "Clear graph?"
                        "Clearing will delete the unsaved graph currently in memory. Continue?"

                if confirmed then
                    viewModel.ClearGraph()
                    updateMiniMap()
            | _ -> ()
        }
        |> ignore

    member _.FitGraphClicked(_sender: obj, args: RoutedEventArgs) =
        args.Handled <- true
        fitGraphToViewport()
        updateMiniMap()

    member _.MiniMapSizeChanged(_sender: obj, _args: SizeChangedEventArgs) =
        updateMiniMap()

    member _.ArrangeGraphClicked(_sender: obj, args: RoutedEventArgs) =
        args.Handled <- true

        match this.DataContext with
        | :? MainWindowViewModel as viewModel ->
            viewModel.ArrangeGraph()
            scheduleFitGraphToViewport()
        | _ -> ()

    member _.PaletteElementPointerPressed(sender: obj, args: PointerPressedEventArgs) =
        match sender with
        | :? Control as control when not paletteDragInProgress && args.GetCurrentPoint(control).Properties.IsLeftButtonPressed ->
            match control.Tag with
            | :? string as functionId ->
                paletteDragInProgress <- true
                paletteDragFunctionId <- Some functionId
                args.PreventGestureRecognition()
                args.Handled <- true
                args.Pointer.Capture(this) |> ignore

                let graphHost = this.FindControl<Grid>("GraphHost")

                if not (isNull graphHost) then
                    let viewportPoint = args.GetPosition(graphHost)
                    let point = viewportToGraphContent viewportPoint
                    let isOutsideGraph = not (isInsideGraphHost viewportPoint graphHost)

                    match this.DataContext with
                    | :? MainWindowViewModel as viewModel ->
                        viewModel.AddPaletteDragElementAt(functionId, point.X, point.Y, isOutsideGraph)
                    | _ -> ()

                    if isOutsideGraph then
                        showPaletteDragPreview functionId (args.GetPosition(this))
                    else
                        hidePaletteDragPreview()
            | _ -> ()
        | _ -> ()

    member _.PipelineEditorDragOver(_sender: obj, args: DragEventArgs) =
        if not (isNull args.DataTransfer) && args.DataTransfer.Contains(pipelineKindFormat) then
            args.DragEffects <- DragDropEffects.Copy
            args.Handled <- true

    member _.PipelineEditorDrop(_sender: obj, args: DragEventArgs) =
        if not (isNull args.DataTransfer) && args.DataTransfer.Contains(pipelineKindFormat) then
            match args.DataTransfer.TryGetValue(pipelineKindFormat) with
            | functionId when not (String.IsNullOrWhiteSpace functionId) ->
                match this.DataContext with
                | :? MainWindowViewModel as viewModel ->
                    let graphHost = this.FindControl<Grid>("GraphHost")
                    let dropPoint =
                        if isNull graphHost then
                            Point()
                        else
                            args.GetPosition(graphHost) |> viewportToGraphContent

                    viewModel.AddElementAt(functionId, dropPoint.X, dropPoint.Y)
                    updateMiniMap()
                    args.Handled <- true
                | _ -> ()
            | _ -> ()

    member _.TrashDragOver(_sender: obj, args: DragEventArgs) =
        args.DragEffects <- DragDropEffects.Move
        args.Handled <- true

    member _.TrashDrop(_sender: obj, args: DragEventArgs) =
        if not (isNull this.DataContext) then
            let methodInfo = this.DataContext.GetType().GetMethod("DeleteSelectedElement")
            if not (isNull methodInfo) then
                methodInfo.Invoke(this.DataContext, Array.empty) |> ignore
            args.Handled <- true
