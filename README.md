# StackProcessing

StackProcessing is a toolkit for processing very large 3D image volumes without loading the whole volume into memory at once.

It is designed for image stacks from microscopy, medical imaging, synchrotron imaging, and similar volume-imaging workflows. The main idea is simple: describe a workflow, then let StackProcessing stream typed `Chunk<'T>` data through that workflow with bounded memory.

You do not need to know F# to use StackProcessing. The easiest entry point is **Studio**, a visual graph editor for building and running image-processing workflows.

## Who This README Is For

This README is for general users who want to install StackProcessing, run Studio, try examples, and understand what the project does.

More technical notes are in:

- [notes/Concepts.md](notes/Concepts.md): current vocabulary and high-level architecture.
- [notes/ChunkPayload.md](notes/ChunkPayload.md): the central Chunk payload representation.
- [notes/SlimPipeline.md](notes/SlimPipeline.md): the streaming and deferred execution engine.
- [notes/StackProcessing.md](notes/StackProcessing.md): how Chunk operations are bound to the streaming engine.
- [notes/ChunkBackboneStageGaps.md](notes/ChunkBackboneStageGaps.md): current Chunk runtime status.
- [notes/supportingSoftware.md](notes/supportingSoftware.md): build, test, calibration, and benchmark support tools.
- [ChunkProcessing integration](docs/CHUNKPROCESSING.md): required Rust kernels, supported operations and measured results.
- [Remaining ChunkProcessing work](docs/CHUNKPROCESSING_REMAINING.md): migration priorities, open decisions and acceptance criteria.
- [StackProcessing.Core audit](docs/STACKPROCESSING_CORE_AUDIT.md): streaming correctness, chunk ownership and numerical work by module.
- [notes/dsl-stage-graph-enrichment.md](notes/dsl-stage-graph-enrichment.md): possible future optimizer/DSL graph work.

Those notes are written for programmers, maintainers, and theoretically minded readers.

## What StackProcessing Is Good For

StackProcessing is useful when:

- your 3D image is too large to comfortably fit in memory,
- you want to process image stacks as repeatable workflows,
- you need local 3D filters, morphology, statistics, connected components, or object measurements,
- you want a visual way to build workflows but still keep a generated program for reproducibility,
- you want to compare memory and timing behaviour across image-processing plans.

Examples of supported workflow pieces include:

- read and write TIFF stacks, OME-Zarr, and NeXus/HDF5 where supported,
- create synthetic sources such as zeros, coordinate images, and noise images,
- cast between pixel types,
- threshold, smooth, convolve, and apply intensity transforms,
- run binary morphology,
- compute histograms, quantiles, and image statistics,
- label connected components and measure streamed objects,
- work with vector chunks, point sets, meshes, registration, manifests, serial sections, FFT experiments, and keypoints.

Some algorithms are naturally outside the streaming model, especially algorithms that require repeated unrestricted access to the whole volume. StackProcessing focuses on algorithms that can be expressed with bounded local context or carefully staged passes.

## Install And Run Studio

StackProcessing is a .NET 10 F# solution.

Install the .NET 10 SDK and Rust with Cargo. The default build uses
[ChunkProcessing from source](docs/CHUNKPROCESSING_NUGET.md#source-development).
Use a matching managed and native build with **numerical API revision 11
or later**. The first `0.2.0-dev.1` feed and public 0.1.0 packages are
too old. A [local NuGet feed](docs/CHUNKPROCESSING_NUGET.md#development-feed)
can replace the source checkout and Rust toolchain once rebuilt.
Zarr.NET is still a separate project dependency for metadata and other profiles.

**Numerical change:** [convolution](docs/CHUNKPROCESSING.md#convolution-and-derivatives)
now uses mathematical convolution. A unit ramp has interior derivative +1.
Review asymmetric kernels and signed derivatives in existing pipelines.

```bash
git clone https://github.com/sporring/Zarr.NET.git
git clone https://github.com/sporring/ChunkProcessing.git
git clone https://github.com/sporring/stackProcessing.git
cd stackProcessing
dotnet msbuild scripts/ChunkProcessing.proj -p:WithTiff=true -p:WithHdf5=true
dotnet build StackProcessing.sln
dotnet run --project src/Studio/Studio.fsproj
```

For another Zarr.NET location set `ZarrNetProject` to the absolute path of
`Zarr.NET.csproj`. Repeat the preparation step after updating ChunkProcessing.

TIFF defaults to BitMiracle.LibTiff.NET, with no system LibTIFF dependency.
For the [experimental scalar TIFF reader and writer](benchmarks/TiffPathBench/CHUNKPROCESSING.md),
run with `STACKPROCESSING_TIFF=chunkprocessing`.
Use a fresh output directory. The native writer does not overwrite existing files.

[Scalar OME-Zarr I/O](docs/CHUNKPROCESSING_STORAGE.md) uses ChunkProcessing
by default for supported local v3 arrays. Zarr.NET still handles metadata and other profiles;
set `STACKPROCESSING_ZARR=net` to force the managed path. For tiled slice
and thick transfers, use a concurrency limit of 1 for serial I/O, 0 for
automatic selection, or a positive upper bound for independent XY tiles.
NeXus pixel transfers use the included HDF5 package.

## Studio

Studio is the visual way to build StackProcessing programs.

![Studio graph editor showing a StackProcessing workflow](images/StudioExample.png)

A Studio graph is a recipe:

- boxes describe data sources, processing steps, statistics, and outputs,
- lines connect compatible inputs and outputs,
- parameters control values such as filenames, thresholds, filter radii, and output paths,
- pressing `Run` turns the graph into a StackProcessing program and executes it.

The main screen contains:

| Area | Purpose |
| ---- | ------- |
| Palette | Search and drag available boxes. |
| Graph | Connect boxes into a workflow. |
| Parameters | Edit settings for the selected box. |
| Output | See generated code, build logs, run output, and errors. |
| Overview | Small minimap of the graph canvas. |

### Basic Studio Workflow

1. Drag boxes from the Palette into the Graph.
2. Connect compatible pins.
3. Select boxes and adjust their Parameters.
4. Save the graph as JSON.
5. Press `Run`.

Studio checks common graph mistakes while you work, such as incompatible connections and cycles.

### Pins

Studio has two main kinds of pins:

| Pin kind | Meaning |
| -------- | ------- |
| White side pins | Streaming data, usually images or tuples of images. |
| Brown top/bottom pins | Scalar parameters and reducer outputs, such as numbers, paths, thresholds, statistics, or tables. |

If a parameter is connected from another box, Studio disables the text field and uses the connected value instead.

### Common Box Categories

| Category | Examples |
| -------- | -------- |
| Sources and sinks | read, zero, coordinate images, noise sources, write, print, charts |
| Arithmetic | image-image and image-scalar operations |
| Filters | Gaussian smoothing, median, finite differences, gradients, FFT |
| Segmentation | threshold, morphology, connected components |
| Statistics | histograms, quantiles, image stats, object measurements |
| Points and meshes | keypoints, point sets, registration, marching cubes |
| Serial sections | slice-wise correction and registration workflows |
| Debug | tap and print boxes |

Many boxes have type or operation dropdowns so the graph stays compact.

## Optional F# DSL

Studio generates F# code behind the scenes. Programmers can also write the same workflows directly.

```fsharp
open StackProcessing

let availableMemory = 2UL * 1024UL * 1024UL * 1024UL

source availableMemory
|> read<float32> "../data/volume" ".tiff"
>=> gaussianFilter 1.0 (Some 7u)
>=> cast<_, uint8>
>=> write "../tmp/smoothedVolume" ".tiff"
|> sink
```

The important user-level idea is that the workflow is built first and executed only at `sink`. StackProcessing can then check memory estimates and stream the data through the workflow.

Thresholds and image comparisons produce a [binary mask](docs/PACKED_BINARY.md).
Use `toBinary` for existing 0/1 bytes and `fromBinary` before a byte consumer
such as `write`. Consecutive binary stages stay bit-packed.

```fsharp
let volume =
    source availableMemory
    |> read<uint16> input ".tiff"
    >=> threshold 31001.0
    >=> binaryOpening 3u
    >=> binaryClosing 5u
    >=> objectVolume 1.0 1.0 1.0
    |> drain
```

### Compile Studio Graphs From The Terminal

Studio JSON graphs can also be compiled to F# DSL files without opening the GUI:

```bash
dotnet run --project src/Studio.Compile -- samples/normalize/normalize.json /tmp/normalize.fs
```

This uses the same graph-to-code compiler as Studio's `Run` button and writes the generated StackProcessing program to the requested `.fs` file.

## Samples

The `samples/` folder contains example workflows. Most sample folders include:

- a small F# program,
- a matching Studio JSON graph,
- paths that read from `samples/data` and write to `samples/tmp`.

Run a sample from its folder:

```bash
cd samples/copy
dotnet run
```

Many samples accept a debug flag:

```bash
dotnet run -- -d 1
```

Debug levels are cumulative:

| Level | Typical output |
| ----- | -------------- |
| `-d 1` | basic debug mode and debug-safe execution |
| `-d 2` | plan composition, memory/cost summaries, Chunk allocation/refcount logs where enabled |
| `-d 3` | per-item and `parallelCollect` batch traces for following streaming behaviour |

Good samples to start with:

| Sample | Demonstrates |
| ------ | ------------ |
| `copy` | simplest read/write pipeline |
| `chunk` | TIFF Chunk slices to OME-Zarr and back |
| `smoothWGauss` | local 3D Gaussian smoothing |
| `threshold` | binary thresholding |
| `dilate`, `erode`, `opening`, `closing` | morphology |
| `objectsSizeHistogram` | connected objects, measurements, histogram output |
| `objectsMarchingCubes` | object surfaces and mesh writing |
| `structureTensor` | vector-image output and visualization |
| `sumProjection` | projection reducer |
| `quantileClamp` | histogram sampling, quantiles, and intensity stretch |
| `siftKeypoints`, `harris3DKeypoints`, `hessianKeypoints` | keypoint detection |

Samples are also useful for learning how Studio graphs correspond to direct F# workflows.

## Working With Large Images

StackProcessing's usual pattern is:

```text
read Chunk slices
  -> process with bounded local context
  -> write results
```

For local 3D operations, StackProcessing can keep only the neighbouring slices needed by the algorithm. For example, a smoothing filter with a 10-slice depth does not need the whole volume in memory; it needs the local z-window and a small amount of bookkeeping.

This is the main larger-than-memory advantage: the workflow can be written as a 3D image-processing task, while execution stays bounded by the local context of the operations.

Memory is not estimated by simply adding every stage in a linear pipeline.
Because the pipeline is pull-driven, early singleton stages often feed a
travelling batch into the first stage that actually has to wait for a
neighbourhood. Linear pipelines are therefore closer to the maximum live
frontier plus batch and boundary slack. Fan-out is different: synchronized
branches can require the sum of branch maxima plus shared input retention.
This distinction is especially visible in separable filters such as Gaussian
smoothing, where X and Y passes are slice-local while the Z pass owns the
streaming halo.

## F# Interactive

Publish the Probe app for the current machine so the managed assemblies
and native libraries are together. Run from the repository root:

```bash
dotnet publish src/StackProcessing.Probe -c Release --use-current-runtime --self-contained false -o tmp/fsi
dotnet fsi
```

Inside `dotnet fsi`:

```fsharp
#load "scripts/stackprocessing.fsx";;
open StackProcessing;;

let availableMemory = 2UL * 1024UL * 1024UL * 1024UL;;

source availableMemory
|> zero<uint8> 64u 64u 8u
>=> write "tmp/fsi-zero" ".tiff"
|> sink;;
```

## Repository Layout

| Path | Purpose |
| ---- | ------- |
| `src/Chunk` | Chunk payloads, ownership, ChunkProcessing adapters and the direct `ChunkCore.ChunkFunctions` API. |
| `src/SlimPipeline` | Generic streaming, stages, plans, deferred execution, and cost metadata. |
| `src/StackProcessing.Core` | Chunk IO, algorithms, windows, objects, points, registration, manifests, and more. |
| `src/StackProcessing` | Public F# DSL re-exporting the StackProcessing API. |
| `src/Studio.Graph` | Studio graph model and box catalog. |
| `src/Studio.Compiler` | Compiler from Studio graph JSON to StackProcessing F# code. |
| `src/Studio` | Visual graph editor. |
| `src/StackProcessing.Probe` | Measurement, fitting, and inspection tooling. |
| `samples` | Example F# programs and Studio graphs. |
| `tests` | Unit and integration tests. |
| `notes` | Programmer/theory notes and future-development design notes. |
| `benchmarks` | Benchmark side project for comparing read-process-write workflows. |

Build, test, calibration, and benchmark support commands are collected in [notes/supportingSoftware.md](notes/supportingSoftware.md).

## Design Principles

> StackProcessing owns the movement, lifetime and scheduling of data. ChunkProcessing owns numerical operations on that data, including SIMD optimization.

See the [integration contract](docs/CHUNKPROCESSING.md#boundary-and-selection) for this division of responsibilities and the [migration backlog](docs/CHUNKPROCESSING_REMAINING.md) for remaining exceptions.

- Keep workflows visual and reproducible.
- Stream large volumes instead of materializing them when possible.
- Make memory use explicit.
- Prefer local 3D algorithms that can run with bounded z-neighbourhoods.
- Let advanced users write the same workflows directly in F#.
- Keep the technical architecture documented separately from the user guide.

## Acknowledgements

StackProcessing builds on excellent open-source work, including:

- FSharp.Control.AsyncSeq for asynchronous streams.
- Avalonia, NodeEditorAvalonia, PanAndZoom, and CommunityToolkit.Mvvm for Studio.
- Plotly.NET for charts and reports.
- PureHDF for NeXus inspection, Zarr.NET for OME metadata and ChunkProcessing
  for local Zarr transfers and optional HDF5 datasets.
- DIKU.Graph for graph algorithms used in the core.

## How To Cite

Sporring, J. and Stansby, D. Larger than memory image processing, January 2026, [https://arxiv.org/abs/2601.18407](https://arxiv.org/abs/2601.18407)

## License

StackProcessing is licensed under the [Mozilla Public License, version 2.0 (MPL-2.0)](LICENSE). Incorporated third-party material and external dependencies carry their own terms. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for attribution and [Licensing](docs/LICENSING.md) for redistribution, native dependencies, and outstanding provenance checks.
