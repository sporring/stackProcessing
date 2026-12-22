# LMIP window traversal audit, 22 December 2026

**No report measurements replaced.** The five affected .NET plane operations
are outside the ranked LMIP workloads. The five 256-cubed TIFF controls
exercise other paths. Neither the source trace nor the paired controls
justifies a 512/1024-cubed TIFF refresh. The two widths below refer to
resident planes, not TIFF stack sizes.

Recounting the minima in [TIFF](../../results/summary.csv) and
[local OME-Zarr](../../results/summary.zarr-chunk-fast.csv) by operation,
type, shape and parameters gives the existing rankings:

| Grid retained | Cases | Internal wins | Wall wins | Peak RSS wins |
|---|---:|---:|---:|---:|
| TIFF | 84 | 80 | 81 | 73 |
| Local OME-Zarr | 21 | 21 | 21 | 20 |
| Total | 105 | 101 | 102 | 93 |

This leaves all three external TIFF drivers, Dask, storage controls,
worker sweeps, full-range median, historical packing comparisons and
the report figures unchanged. The slow-filesystem sweep remains unmeasured.

## Which code ran?

The baseline for this experiment is a matched rebuild, not a claim that
every historical row used the same binary. See [runTiffSeries and
runZarrTyped](../../StackProcessing.Benchmarks/Program.fs),
[StackChunk](../../../src/StackProcessing.Core/StackChunk.fs) and
[NativeKernels](../../../src/Chunk/NativeKernels.fs).

| Route | Timed numerical entry point | Affected by the new Rust traversal? |
|---|---|---|
| TIFF threshold | `StackChunk.threshold` -> `Native.ThresholdInto` on active spans. UInt8: `cp_v1_threshold_u8`; UInt16: `cp_v1_threshold`; Float32: `cp_v1_threshold_array_f32`. | No. Flat, inclusive >= 128, outputs 0/1. Neither the Rust window threshold nor the paper's strict threshold. |
| TIFF connected components | Same UInt8 threshold, then StackProcessing's six-neighbour SAUF, slab reconciliation and UInt32 remapping. | No. Window 256 covers one slab here. Not the paper's dense labelling ABI. |
| TIFF median | `StackMedian.median` -> `Native.MedianPlaneInto` with reusable scratch. Float32: `cp_v1_median_f32` -> `median_plane_into`. | No. The Float32 report rows already include sliding selection from `d5d67cd`. |
| TIFF and Zarr convolution | Fixed kernel -> `Native.ConvolvePlaneInto` on clipped plane descriptors. | No. Also distinct from Gaussian, whose streamed passes use `ConvolveAxisPlaneInto`, not resident Gaussian traversal. |
| TIFF dilation | Float32 range mask (`cp_v1_range_f32`), then zonohedral `BinaryPass.ApplyInto` calls. Worker sweep starts with flat UInt8 threshold. | No. Not a generic radius-one extrema filter. |
| Zarr threshold | `thresholdZarrChunksUInt8` -> `thresholdLocatedNativeUInt8` -> same flat UInt8 call. | No. Copy, conversion and TIFF publication are storage paths. Histogram reductions use separate accumulators. |
| Crop, resize and affine | Managed `ChunkLayoutOps.cropChunk`; `ResizePairInto`, `Resample2DInto`, `Euler2DInto` use the separate geometry plane routines. | Not report cases. Do not extrapolate the resident resize speedup. |
| Int64/UInt64 minimum and maximum | `minimumFilter3D` / `maximumFilter3D` -> `StackMedian.extrema` -> `MinimumPlaneInto` / `MaximumPlaneInto` -> `cp_v1_{minimum,maximum}_{i64,u64}`. | Yes. FFI `extrema.rs` builds `Window::slabs`; full rows now reuse owners per plane. |
| Float32 Sobel magnitude | `sobelMagnitude` -> `scalarDerivative` -> `SobelMagnitudePlaneInto` -> `cp_v1_stencil_f32`, op 0. | Yes. FFI `planes.rs` builds `Window::slabs`; `sobel_into` uses span lookup. Not the individual axis filters. |

Borrowing planes alone does not imply use of Rust's generic `Window`.
The historical [packing experiment](../Windows.md) includes Sobel, but
compares two storage strategies at a fixed revision, not these revisions.

## Matched TIFF controls

Apple M1, macOS arm64, .NET 10 Release. Values are baseline / candidate
medians over two series with reversed pair order. Each series follows the
archived repeat counts (four threshold, three median and labelling).
Times in ms, peak RSS in MiB. Medians are taken per metric, not summed.

| 256 cubed | Internal | Wall | Peak RSS |
|---|---:|---:|---:|
| UInt8 threshold | 149.78 / 150.31 | 193.42 / 196.12 | 60.62 / 60.73 |
| UInt16 threshold | 211.93 / 230.50 | 261.67 / 283.26 | 61.06 / 61.29 |
| Float32 threshold | 222.16 / 261.72 | 270.43 / 310.62 | 61.40 / 61.54 |
| Float32 median, radius 2 | 847.30 / 863.15 | 890.63 / 905.71 | 69.28 / 69.77 |
| UInt8 connected components, window 256 | 275.25 / 290.60 | 323.33 / 337.57 | 145.20 / 145.10 |

**Launch order matters.** The first process took longer internally in
every UInt16 and Float32 threshold pair, independent of revision. In
a separate diagnostic we also decoded and checked all input planes
immediately before *each* launch. This did not remove the effect.
Across all 12 pairs per type, first / second medians were 295 / 159 ms
(UInt16) and 294 / 163 ms (Float32). In the diagnostic alone the revision
medians reversed to 218 / 215 ms and 251 / 188 ms respectively. The
two binaries differ in scalar remainder instructions in those exports,
but the 64-sample vector loops match and 65,536 samples leave no tail.
The process-level cause remains unresolved. The main table's differences
are not evidence for a traversal regression or speedup. Connected components
and median also changed direction between the two main series.

[Raw controls](../results/layout-tiff.csv) preserve launch order.
`timed` and `reverse` are the two main series; `primed` is the diagnostic
only. No outliers excluded. Select StackProcessing rows in
[raw.csv](../../results/raw.csv) for the cases above in file order.
Replay each archived `run-tiff-series` command with the matching host DLL
and a fresh absent output directory, `STACKPROCESSING_TIFF=chunkprocessing`,
three workers where applicable and [measure.py](../../tools/measure.py)
in a fresh process. Alternate the first build per pair. Timings include
reading and publishing; wall includes process overhead. Verify outside
measurement. The ten [instrumented warm-ups](../results/layout-warm.csv)
are separate: a process-exit diagnostic checked dyld paths for compute
and TIFF and read `ChunkCore.NativeKernels.callCount/errorCount` (256/0
each). These count successful computational dispatches, not every FFI
helper. Timed runs omitted the diagnostic and used the same isolated
hosts and hash-checked libraries.

All 98 TIFF outputs including warm-ups passed full checks:

* Inputs: every sample equals `(3*x + 5*y + 11*z) % 256` in the declared
  type. Threshold masks matched the inclusive predicate byte for byte.
* Median: sort 125 values for each ramp phase and combination of clipped
  face distances, including exterior zeros. Compare the middle value's
  Float32 bits at every voxel.
* Components: keep background zero and number foreground labels by first
  occurrence in ZYX scan order. All 19 components and every UInt32 label
  matched an independent six-connected SciPy reference. SHA-256 of the
  canonical little-endian volume:
  `4e8b2558b1648d570b0fdf7a0026a85d10d221c1c474a7cf3f4d814900f6c38c`.

## Independent plane probes

[Program.cs](Program.cs) calls the same .NET methods directly, one worker,
32 independently rented square XY inputs and 32 pooled outputs. Pass
only the clipped two or three descriptors, including nonzero first Z.
The binding's `Plane` describes an array prefix with no base offset.
These methods do not support varying the physical partition of one
fixed-address volume. Packing or adding a private ABI would change the
experiment. No storage, F# scheduling or ChunkProcessing paper numbers
enter these results.

Median milliseconds per complete volume, old / new (old divided by new):

| Operation | 128 x 128 x 32 | 512 x 512 x 32 |
|---|---:|---:|
| Int64 minimum | 0.953 / 0.766 (1.24x) | 12.964 / 11.624 (1.12x) |
| Int64 maximum | 1.001 / 0.739 (1.35x) | 12.498 / 11.723 (1.07x) |
| UInt64 minimum | 0.962 / 0.740 (1.30x) | 13.269 / 12.444 (1.07x) |
| UInt64 maximum | 0.960 / 0.777 (1.24x) | 12.509 / 11.102 (1.13x) |
| Float32 Sobel magnitude | 2.075 / 1.800 (1.15x) | 22.379 / 20.706 (1.08x) |

[Raw plane results](../results/layout-planes.csv): two processes per
revision and case, reversing launch order in round two. Each process
times one warm-up and five full passes. Pool the ten warm times above.
Process wall/RSS include the independent reference, warm-up and checks;
they do not measure streaming working memory. Every pass matched the
scalar oracle bitwise, including clipped boundaries and integer limit
cases. Sobel uses integer inputs with exact dyadic stencil sums before
square root and zero exterior. All 2,560 explicit rentals were returned.

## Build provenance

StackProcessing `0549865e`, ChunkProcessing `d5d67cd` vs `2574ee8`.
The latter committed the local layout benchmark work after the candidate
build; crates, bindings and lockfile matched `cb108ad` exactly.
The Rust implementation diff from baseline is confined to
`window.rs`, `view.rs`, `geometry.rs` and `gaussian.rs`. See the sibling
`benchmarks/layout/README.md` and `build/StackProcessing-handoff.md`.

Build both with the same Rust toolchain, `cargo build --locked --release
-p chunkprocessing-ffi`, using separate target directories under StackProcessing
and a baseline source archive. Copy one Release benchmark output tree
twice and replace only the local compute dylib. SHA-256:

```text
4a9435f83144d361ec01b0553a651cd6e2177b81abd4a151e8ceeb9e9562cb50  d5d67cd libchunkprocessing_ffi.dylib
e08b12d7dfa7aa3058718a290f749085a6199cef05f70821ba9a7df455bcd72b  2574ee8 libchunkprocessing_ffi.dylib
efb79ac1fe9b1a96d723fe1d463bfa30dfb997e3ec1c6317461f9fcb566458a1  shared libchunkprocessing_tiff.dylib
1276d3c9259e82a73fe4c6aa8ff6a362e96ee929ad467971328e7045bf39a073  shared ChunkProcessing.dll
869513a8d1b6adbbd71a839158d054ba1e0b4b31f3e7157e073497f01c6ee0da  shared StackProcessing.Benchmarks.dll
```

With the matching wrapper in `lib/`, run the probe from the repository root:

```sh
dotnet build benchmarks/ChunkBackend/Traversal -c Release
dotnet benchmarks/ChunkBackend/Traversal/bin/Release/net10.0/Traversal.dll \
  "$COMPUTE_LIBRARY" min-i64 128
```

Supply an explicit native library path, one of `min-i64`, `max-i64`,
`min-u64`, `max-u64`, `sobel`, and width 128 or 512. Repeat zero is warm-up.
