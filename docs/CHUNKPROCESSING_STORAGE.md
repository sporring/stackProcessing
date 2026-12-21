# Storage integration contract

Use the ChunkProcessing Zarr and HDF5 .NET handles synchronously.
No per-pixel interop, pixel buffers retained across calls, volume staging in
RAM, or retries through a second codec. Keep ownership and ordering in F#.

* Default to ChunkProcessing for supported local scalar OME-Zarr v3
  blocks, range/random/aligned slices and thick chunks. Keep the public
  stream lengths, slice order and declared output geometry. Slice and
  thick writers must reconstruct a storage block across input boundaries,
  zero all padding and write each key once. Do not retain the whole grid.
  Select managed storage before transfers for incompatible profiles or
  an explicit net override. Never retry a failed native transfer. Require TCZYX with
  unit T and C storage extents. Select T/C, stream XYZ block indices in
  X-fastest order, preserve logical sizes, expand missing keys from fill,
  crop padded edges and initialize new edge padding. Reuse an index and
  one handle per enumeration. Stage a new complete dataset before rename.
  Zarr.NET still supplies OME metadata.
* Implement Studio's rank-three NeXus dataset calls: slab (slice stream),
  inclusive range, random with replacement, and new-file writer. Preserve
  physical indices, explicit frame/Y/X axes and native values. Reorder only
  when needed. Use exact active spans; finish only after the declared
  depth has arrived and enumeration ends normally. Keep PureHDF inspection.
* Verify independent h5py and Python Zarr round trips, type and axis
  validation, edge geometry, pool balance, partial output and existing targets.

## Build and run

Tested with ChunkProcessing `78da364`, Zarr.NET `4375831`, .NET 10 on
macOS arm64. Prepare the required wrapper and the matching native libraries
before building StackProcessing or Studio:

```sh
dotnet msbuild scripts/ChunkProcessing.proj -p:WithHdf5=true
```

Zarr builds by default; omit the HDF5 switch if not needed. For a managed-only
Zarr build omit the native library with `-p:WithZarr=false` and set
`STACKPROCESSING_ZARR=net` at runtime. Add `-p:WithTiff=true` if also using native
TIFF. Matching native libraries found in `lib/` are copied on build/publish.
For prebuilt libraries, set `ChunkProcessingZarr` or `ChunkProcessingHdf5`
on the .NET build. Missing libraries or unsupported inputs fail explicitly
when requested. Use trusted local paths with stable metadata. The native
64 MiB decoded chunk limits are admission checks, not process memory caps.
Budget separately for codec buffers, caches, managed pools and staging space.

## HDF5 and NeXus

```fsharp
open StackProcessing

let src = source (512UL <<< 20)
let dataset = "/entry/data/data"
src |> readNexusRange<uint16> 6u -2 0u "input.h5" dataset 0 1 2
    >=> writeNexus "subset.h5" dataset 4u 128u 128u 2u 0 1 2
    |> sink
```

The last three arguments are the zero-based frame, Y and X axis positions
in the file. The example reads frames 6, 4, 2 and 0, then writes four
frames with XYZ chunk sizes 128, 128 and 2, clipped to fit. Replace
`readNexusRange<uint16> 6u -2 0u` with `readNexusSlab<uint16>` for all
frames or `readNexusRandom<uint16> 4u` to sample with replacement. Ranges
and random selections store frame indices, not images. A regular read uses
one frame per call, even on compressed multi-frame storage chunks. This can
repeat decoding. Native reads use the file type; different requested types
use the usual cast stage. A reversed X/Y order needs one pooled frame for
transposition. The writer also accepts multiple frames per input chunk.

Only named rank-three numeric datasets are in scope. Output is one new,
chunked HDF5 dataset, **not** a copy of NeXus attributes, links or instrument
metadata. Use a new target on a filesystem supporting hard links. The writer
rejects short or long streams. No external links, virtual datasets, arbitrary
plugins or edits to existing files. `getNexusInfo` still uses PureHDF.

## Local OME-Zarr

```fsharp
src |> readZarrChunks<uint16> "input.zarr" 0 0 0 0
    >=> writeZarrChunks "output.zarr" "copy" 1.0 1.0 1.0 1
    |> sink
```

Reader arguments select multiscale, dataset, time and channel. Set
`STACKPROCESSING_ZARR` before constructing the stages:

| Value | Scalar transfers |
| --- | --- |
| unset | Native Close by default, managed for incompatible metadata profiles |
| `net` | Force Zarr.NET reader and writer |
| `chunkprocessing` | Require native reads and close-before-rename writes |
| `sync` | Same reads, file sync before each key rename |

This covers `readZarrChunks`, `readZarrRange`, `readZarrRandom`,
`readZarrAlignedSlices`, `readZarrThick`, `writeZarrChunks`, `writeZarr`,
`writeZarrAlignedSlices`, `writeZarrThick` and their compression variants.
Encoded, complex and FFT-specific Zarr operations stay managed. Native
input must be a compatible local scalar TCZYX v3 array with unit T/C
chunks, regular default keys and raw, Zstd or Blosc-LZ4/Zstd data.
The default checks version, axes, T/C chunks and codec chain before
dispatch. Native validation and transfer errors propagate; they never
trigger a managed retry. The managed route
can return zero for absent keys even with a nonzero fill; the native route
uses the declared fill. New native output uses Zarr.NET's OME metadata,
one time/channel, supplied XYZ spacing and default Blosc-LZ4 compression.
XY chunk sizes are clipped to image bounds. One writer owns the output
dataset, with at most one worker per key. Supply located blocks once
in X-fastest order and consume to completion with `sink`. An early stop
discards staging. Neither policy syncs parent directories or guarantees
crash recovery. Use new targets; remove abandoned stages after a process crash.

## Streaming costs

For tiled plane transfers, positive `maxParallelChunks` and
`maxConcurrentWrites` are ceilings, not queue depths. One forces serial
execution. Each active lane owns a handle and key. Assign disjoint XY
rectangles within a Z layer and join before yielding, releasing the input,
or publishing the dataset. On cancellation or failure, stop scheduling
keys and drain active calls before returning any borrowed buffers. Never
prefetch an additional layer to fill lanes. Charge extra tile scratch to
the stage model; reduce read concurrency before reducing the slice batch.
Located blocks still stream one by one.

For the plane paths, zero (also the internal setting for aligned reads)
selects up to two lanes for non-direct blocks from 64 KiB through 8 MiB.
Other automatic transfers stay serial. These are conservative heuristics,
not measured crossover points. Positive overrides are capped by CPU count
and XY keys. The reader also fits scratch into the remaining source budget.
The host uses synchronous `Parallel.For` with no outstanding work after
the current layer. Cancellation is cooperative between keys, not inside
a codec call. See [measurements](../benchmarks/ZarrPathBench/README.md#tile-scheduling).

Native read batches group consecutive requests for the same
Z layer up to the source memory budget. Tighter budgets may require repeat
decoding. Random sampling is with replacement. A thick read assembles one
output at a time; matching full-width, full-height blocks read directly into
its active bytes. Align thick depth and start with storage Z to avoid
decoding a block twice. Other reads reuse one pooled tile per lane.

Writers borrow whole packed blocks directly. A complete tiled layer needs
one scratch block per lane. For split layers, keep one padded block per XY key
until the layer is complete. Budget for
`ceil(width/tx) * ceil(height/ty) * tx * ty * tz * itemBytes`
in addition to the upstream images, allowing for pool rounding. For large
planes prefer aligned thick chunks or located blocks. Generic planner
estimates cannot infer XY padding from a pixel count alone. The writer
uses the existing layer estimate, not the reader's remaining budget.
The planner takes stage maxima, so allow separately for concurrent
reader and writer buffers, pool rounding and each lane's codec memory.
The estimate is not a hard cap on the working set of the process.

## Verification

With NumPy, h5py and Python Zarr 3 available:

```sh
dotnet build tests/StorageInterop -c Release --artifacts-path tmp/fft
python tests/StorageInterop/check.py tmp/fft/bin/StorageInterop/release/StorageInterop.dll
```

The optional checks passed on macOS arm64: all six axis permutations,
gzip/shuffle big-endian input, reverse and random reads, UInt16 to Float32,
exact UInt64 above 2^53, missing Zarr keys with fill 7, nonzero T/C, uneven
and oversized blocks, both write policies, failed transfers, existing
targets, upstream truncation, downstream early stop and balanced chunk counts.
The default-path checks also cover reversed, random and aligned Zarr
slices, changing thick depths, direct raw transfers and a 400-byte source
budget (one 234-byte plane plus a 120-byte tile, before pool rounding).
Parallel checks include limits of 1, 2, 3 and 8, a corrupt final key and
cancellation after the first written layer with an unread buffered plane.
Expected negative cases print errors.
See the [verified block measurements](../benchmarks/ZarrPathBench/README.md).
