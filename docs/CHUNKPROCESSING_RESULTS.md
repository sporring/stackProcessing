# ChunkProcessing experiments

See [current tensor and replay results](CHUNKPROCESSING_NUMERICS.md)
and the [historical FFT comparison](FFT_INTEGRATION.md#measurements).
FFTW and short-span host replay are no longer available.

## Geometry and phase follow-up

macOS arm64, .NET 10 Release, baseline StackProcessing `fa4ee514` versus
the working tree with the same scale-detector libraries. The sequenced
StackProcessing suite passed 185/185. Release IL references all eight
overloads each of `Resample2DInto`, `ResizePairInto` and `Euler2DInto`.
UInt32 and Float64 tests include 16,777,217, UInt32.MaxValue and
1.00000000001, fractional non-square transforms, both Euler directions,
Z ties, singleton axes, repeated end planes, guards and balanced rentals.
The convolution rejection cases still pass.

Run the [driver](../benchmarks/ChunkBackend/Keypoints.fsx) from this tree
against both Release directories as below, adding `--phase-only`. Use
sigma 0.8, threshold 0.0001, stride 4. All ordered coordinates and scales
matched: 21 random, 12 impulse, 9 adjacent impulses and 0 flat. Across
these 42 peaks, max `abs(new-old)/(1+abs(old))` was 3.30e-6 or less.
The zero-gradient impulse center changed from 403404.39288777841 to
403404.46875. A threshold between them would change selection. These
results are not an error bound for arbitrary near-zero gradients.

Three processes per version, seven warmed 11 x 9 x 10 random runs per
process with tiering disabled. Medians over 21 runs:

| Phase approximation | Time (ms) | Managed bytes allocated | Peak active chunk bytes |
|---|---:|---:|---:|
| Double windows | 1.268 | 783,032 | 5,544 |
| Rolling Float32 | 0.675 | 153,104 | 7,524 |

About 1.88x faster on this small fixture. Timing varied (process medians
1.150-1.389 ms before, 0.526-1.005 ms after). Pool counters now include
the scratch planes; they never included the old managed XYZ arrays.
With `--timings --depth`, peak active chunk payload stayed at 311,296
bytes for 64 x 64 planes at depths 16, 32 and 128, with zero live chunks
after each run. This excludes index storage, allocator slack and emitted
points. No RSS reduction or cross-platform speedup is inferred.

## Rolling detectors

macOS arm64, .NET 10 Release. Compared pre-migration StackPoints with
the [rolling stages](CHUNKPROCESSING.md#rolling-keypoints) using the
ChunkProcessing working tree subsequently committed as `0fffbca`.
Use separate Release test directories, one per build:

```sh
dotnet fsi --optimize+ --lib:"$OLD" --exec benchmarks/ChunkBackend/Keypoints.fsx
dotnet fsi --optimize+ --lib:"$NEW" --exec benchmarks/ChunkBackend/Keypoints.fsx
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:"$OLD" --exec benchmarks/ChunkBackend/Keypoints.fsx --timings
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:"$NEW" --exec benchmarks/ChunkBackend/Keypoints.fsx --timings --depth
```

The [driver](../benchmarks/ChunkBackend/Keypoints.fsx) emits ordered
coordinates, scales and scores for seeded random, impulse, two adjacent
impulses and constant Float32 volumes, 11 x 9 x 10, stride 4. In all four
fixtures the LoG and DoG selections agreed exactly (17 and 51 points
total); maximum absolute score changes were 2.11e-7 and 2.44e-7, inside
the declared budgets. These are selected-point checks, not bounds on
every intermediate. Harris and Forstner selections also matched. Blob
picked X=5 rather than X=4 on the symmetric pair at Y=Z=4.

Selection is strict, not epsilon-based. For the isolated unit impulse,
setting LoG threshold to 0.25817883 changed zero detections to one
(0.2581788114 to 0.2581788599). DoG contrast 0.18538626 changed one
to zero (-0.1853862766 to -0.1853862405). On the UInt8 TIFF fixtures
at k=0.005, Harris retained the eight large cuboid corners in `objects`
and added (7,6,7), score 5.29211, on the small cube. Identical results
at strides 1, 7, 16 and 64. Both builds found 34 points on
`rotatingBoxes`. See [parameters](CHUNKPROCESSING_REMAINING.md#keypoint-windows).

Median of seven warmed runs on the small random fixture, one stream,
including input generation, scheduling and draining point sets, excluding
planning and file I/O. Managed bytes are process-wide allocation traffic
from GC.GetTotalAllocatedBytes, not RSS. Last column is a **separate**
64 x 64 depth sweep of the new code; peak active chunk payload was
unchanged at depths 16, 32 and 128. No live chunks remained.

| Detector | Old ms | New ms | Ratio | Old managed bytes | New managed bytes | 64 x 64 peak chunk bytes |
|---|---:|---:|---:|---:|---:|---:|
| LoG | 17.798 | 0.465 | 38x | 10,677,624 | 151,808 | 262,144 |
| DoG | 127.880 | 0.636 | 201x | 75,091,552 | 170,560 | 1,277,952 |
| Hessian Blob | 41.499 | 0.445 | 93x | 24,074,496 | 153,584 | 360,448 |
| Harris | 246.039 | 0.655 | 376x | 143,470,480 | 168,968 | 1,490,944 |
| Forstner | 252.964 | 0.646 | 392x | 143,470,472 | 168,832 | 1,490,944 |

These ratios reflect eliminating repeated halo work and generic comparisons
as well as Rust arithmetic. They are not isolated kernel speedups or
predictions for larger volumes. Scratch now appears in chunk counters;
the old managed XYZ arrays did not. The counters exclude pooled index
storage, descriptor tables, allocator slack and emitted points.
Repeating the [earlier zero-input allocation probe](STACKPROCESSING_CORE_AUDIT.md#current-audit)
at 64 x 64 x 16, sigma 3, rho 1.5, k 0.04, stride 16, gave 256,264
managed bytes for Harris and 274,792 for Forstner after warm-up versus
4.89 GB each previously. Both now peaked at 1,691,648 active chunk bytes
at depths 16 and 32, previously 196,608.

Release StackProcessing.Tests: 179/179 passed, including shape errors,
cancellation, partial consumption, signed contrast, global index offsets,
singleton axes, 67 taps, multiple strides and concurrent enumerations.
The detector itself is sequential per stream. No multi-worker speedup,
Windows or Linux execution was measured here.

## Streamed structure tensor

The [driver](../benchmarks/ChunkBackend/StructureTensor.fsx) compares the
F# SIMD product in StackProcessing `ef6dc0fd` with the integrated
`OuterProduct3Into` path. Both Release builds used the same wrapper and
native library from the working tree subsequently committed as ChunkProcessing
`09357b2`. Run against each assembly directory on macOS arm64:

```sh
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:"$OLD" --exec benchmarks/ChunkBackend/StructureTensor.fsx
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:"$NEW" --exec benchmarks/ChunkBackend/StructureTensor.fsx
```

Median of seven runs after verification and one warm-up. Includes gradient
smoothing (sigma 1, radius 2), differentiation, six products and integration
smoothing (sigma 1.5, radius 3). Excludes I/O, planning and verification.
SHA-256 over all six active channel buffers in plane order matched between
builds and worker counts for each volume. Rentals equaled returns. Peak
active bytes include resident inputs; these are not RSS measurements.

| Volume | Workers | F# SIMD ms | Rust ms | Rentals both | Peak bytes both |
|---|---:|---:|---:|---:|---:|
| 65 x 33 x 11 | 1 | 2.494 | 2.542 | 330 | 557700 |
| 65 x 33 x 11 | 3 | 1.933 | 2.166 | 330 | 737880 |
| 257 x 129 x 17 | 1 | 19.672 | 17.226 | 510 | 9415452 |
| 257 x 129 x 17 | 3 | 10.794 | 9.955 | 510 | 12995976 |

The larger case improved at both worker counts; the smaller case did not.
These are complete pipeline timings from one paired run, not a general
speed guarantee for the isolated multiplication.

## Binary line pipelines

macOS arm64, Release, StackProcessing `ef6dc0fd` versus the integrated
working tree with ChunkProcessing `988ba24` plus local changes including
`OuterProduct3Into`. [Driver](../benchmarks/ChunkBackend/BinaryLines.fsx).
Run from the root with separate Release test output directories and a new
scratch directory for the baseline:

```sh
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:"$OLD" --define:BASELINE --exec benchmarks/ChunkBackend/BinaryLines.fsx "$SCRATCH"
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:"$NEW" --exec benchmarks/ChunkBackend/BinaryLines.fsx "$SCRATCH"
```

All 12 output volumes matched byte for byte. Resident 512 x 509 x 25
UInt8 masks with deterministic sparse foreground for dilation and sparse
holes for erosion. One complete verification, one additional warm-up,
then median of seven full stage executions including intermediate rentals,
worker scheduling and releases. Excludes planning, input generation and
file I/O. Both use the same batch size; the new scheduler clips physical
support instead of allocating padding. This measures the integrated change,
not isolated Rust arithmetic. Peak active bytes include retained input,
not process RSS. All intermediate rentals were returned in each run.

| Operation | Radius | Workers | F# SIMD ms | Rust ms | Speedup | Rentals old / new | Peak bytes both |
|---|---:|---:|---:|---:|---:|---:|---:|
| dilate | 1 | 1 | 6.567 | 3.263 | 2.01x | 76 / 75 | 7297024 |
| erode | 1 | 1 | 8.247 | 3.397 | 2.43x | 76 / 75 | 7297024 |
| dilate | 3 | 1 | 28.634 | 8.444 | 3.39x | 181 / 175 | 8600064 |
| erode | 3 | 1 | 20.172 | 9.687 | 2.08x | 181 / 175 | 8600064 |
| dilate | 5 | 1 | 40.013 | 15.702 | 2.55x | 335 / 325 | 9642496 |
| erode | 5 | 1 | 35.469 | 19.910 | 1.78x | 335 / 325 | 9642496 |
| dilate | 1 | 3 | 4.034 | 4.248 | 0.95x | 76 / 75 | 8860672 |
| erode | 1 | 3 | 5.585 | 3.747 | 1.49x | 76 / 75 | 8860672 |
| dilate | 3 | 3 | 19.817 | 7.632 | 2.60x | 181 / 175 | 11206144 |
| erode | 3 | 3 | 19.511 | 7.647 | 2.55x | 181 / 175 | 11206144 |
| dilate | 5 | 3 | 29.768 | 13.332 | 2.23x | 335 / 325 | 13291008 |
| erode | 5 | 3 | 26.577 | 15.796 | 1.68x | 335 / 325 | 13291008 |

Radius-1 dilation with three workers was slightly slower in this run.
Small-case timings varied between runs; do not infer a universal speedup.
The final Release test runner passed 167 tests, plus separate missing-wrapper
and missing-native runs. These include dispatch, pooling and numerical tests
for tensor products, RGB TIFF, inversion and checked histogram merges. The
table measures morphology only, not those other operations.

## Ordered replay and noise

Apple M1, macOS arm64, .NET SDK 10.0.203, Release. StackProcessing
`b9f7a42b` vs the [integrated stages](CHUNKPROCESSING.md#ordered-replay-and-noise),
using the ChunkProcessing working tree based on `4df8344` including Replay.
[Script](../benchmarks/ChunkBackend/Replay.fsx) and [raw timings](../benchmarks/ChunkBackend/results/replay.csv).
Use the [verification command](CHUNKPROCESSING.md#local-build-and-verification);
for the old build use its assembly directory and add `--define:BASELINE`.
Rebuild old sources separately: today's direct mapper factories also call Rust.

UInt16, one worker, resident chunks. Each entry gives the median of seven
trials in each of two fresh FSI processes, after validation and a warm-up.
Includes stage setup, model preparation, enumeration and output release;
excludes first sweep, file I/O and planning. Checked every output against
a fixture before timing, source contents after timing and pool balance on
every trial (one rental and return per chunk). The dense model has 16
occupied bins of 65,536, the other models 256 keys or left edges.

| Model, samples per chunk x chunks | Old ms | Integrated ms | Old / integrated |
|---|---:|---:|---:|
| Dense 257 x 64 | 0.348 / 0.366 | 0.211 / 0.212 | 1.65x / 1.73x |
| Dense 65,536 x 8 | 1.534 / 1.514 | 1.356 / 1.367 | 1.13x / 1.11x |
| Dense 262,144 x 4 | 2.804 / 2.761 | 2.487 / 2.603 | 1.13x / 1.06x |
| Keys 262,144 x 4 | 173.997 / 168.719 | 16.579 / 16.523 | 10.50x / 10.21x |
| Left edges 262,144 x 4 | 58.061 / 58.846 | 10.017 / 9.975 | 5.80x / 5.90x |

For the last three rows, managed bytes per trial went from 1,581,376 to
1,057,656, 50,308,888 to 32,312 and 38,416 to 36,984 respectively.
The interim `native-all` run took 1.998 / 2.049 ms at 257 samples because
each checked dense call scans 65,536 bins. The integrated version shares
the Rust-prepared prefix and ranks with a short-span host loop below 8,192
samples. This threshold is provisional, not a measured universal crossover.
The raw file retains the interim large dense outlier (12.628 / 2.522 ms).

Seeded noise, 65,536 x 4, checked against one contiguous call with the
same seed. No historical speedup claim: the generator and Poisson algorithm
changed. Managed allocation was about 9 KB per trial.

| Noise | Integrated ms |
|---|---:|
| Normal, standard deviation 10 | 9.268 / 9.312 |
| Salt and pepper, probability 0.2 | 2.958 / 2.817 |
| Poisson, lambda 2 | 12.493 / 12.407 |
| Poisson, lambda 30 | 14.786 / 14.969 |
| Poisson, lambda 10,000 | 9.293 / 9.264 |

Release: 137/137 StackProcessing tests passed, including rank reset,
signed dense indexing, mixed short/long chunks, seeded splits, offsets
crossing 2^32, cancellation and ownership. The backend suite also passed
60/60 without lowlevel. Separate missing-wrapper and missing-native checks
passed. Other processors and OSes were not tested.

## Typed span stages

Apple M1, macOS arm64, .NET 10 Release. Compared host `37b8a8a7` with
the typed-span migration, both using the same ChunkProcessing working tree
based on `68f9e20` with the typed-span update (subsequently `4df8344`).
No runtime selector.
[Script](../benchmarks/ChunkBackend/TypedSpans.fsx) and [raw timings](../benchmarks/ChunkBackend/results/typed-spans.csv).
Use the [verification command](CHUNKPROCESSING.md#local-build-and-verification)
with each build's assembly directory. Run order: old/new, new/old, fresh
FSI processes with tiering off. Each cell shows both runs in that order
by pair. Speedup = old median divided by new median.

| UInt16 stage | Old ms | New ms | Speedup | Rentals old to new |
|---|---:|---:|---:|---:|
| Statistics | 0.488 / 0.482 | 0.172 / 0.176 | 2.83x / 2.73x | 0 to 0 |
| Square sum projection | 1.476 / 1.482 | 0.153 / 0.161 | 9.67x / 9.23x | 1 to 1 |
| Histogram, 16 bins | 12.097 / 11.720 | 2.781 / 2.818 | 4.35x / 4.16x | 0 to 0 |
| Histogram, 4096 bins | 51.917 / 50.526 | 11.549 / 11.537 | 4.50x / 4.38x | 0 to 0 |
| Cast to Float32 | 0.103 / 0.105 | 0.115 / 0.106 | 0.89x / 0.98x | 8 to 8 |
| Inverted stretch | 2.056 / 2.031 | 0.379 / 0.376 | 5.42x / 5.41x | 24 to 8 |

One streaming stage over eight resident 512 x 256 planes, repeating
0..4095. Each run checks all outputs against analytical or scalar results
before a warm-up and seven timed trials. Includes stage build, enumeration,
result maps and releasing outputs, not file IO or planning. New rentals
exclude the resident input. All timed trials returned as many as they
rented. These are not zero-allocation pipelines: managed bytes per trial
include F# enumeration and result construction. Projection fell from
546,072 to 18,400 bytes and stretch from 6,317,880 to 13,096.
The old DSL already delegated this particular cast to Rust; it showed
no reliable improvement. Do not extrapolate these figures to other
architectures, input distributions or disk-backed stacks.

Release verification: 124/124 StackProcessing tests, 50/50 backend tests
without lowlevel, separate missing-wrapper and missing-native checks, and
the sibling's frozen threshold fixture. The new tests exercise the eight
types, all distinct conversions, active subranges, checked dispatch, reuse,
precision, bounds, inversion, cancellation and ownership.

## Required ChunkProcessing, no runtime selector

StackProcessing based on `1cec8cd0`, ChunkProcessing working tree at
`68f9e20`, Zarr.NET `4375831`. Apple M1, macOS arm64, .NET 10 Release.
The rebuilt lowlevel library exports 13 TIFF and 21 FFTW entry points;
all 33 custom computational exports were removed.

* StackProcessing.Tests: 118/118 with the reduced library. Backend subset:
  44/44 with lowlevel absent. Separate missing-wrapper and missing-native
  checks both reported the required error. This does not remove the need
  for lowlevel when using TIFF or FFTW.
* The derivative probe checked 1,008 planes exactly. The smoothWGauss
  sample built with both binding files copied to its output.
* [Raw measurements](../benchmarks/ChunkBackend/results/retired.csv):
  18/18 full outputs matched independent scalar FMA or NumPy oracles
  bit for bit. Fresh processes, 33 x 64 x 131 ZYX, median milliseconds
  of seven trials following first call and two warm-ups. Each pair is
  **one worker / three workers**. TIFF and Zarr include reads and writes.

| Kernel | Resident ms | TIFF ms | Zarr ms | Calls per trial |
|---|---:|---:|---:|---:|
| Float32 convolution 5³ | 7.00 / 1.68 | 62.13 / 77.49 | 504.13 / 418.13 | 33 |
| UInt16 Gaussian XYZ, 7 taps | 3.07 / 4.07 | 73.00 / 78.72 | 510.74 / 598.03 | 99 |
| UInt16 median, radius 1 | 121.84 / 63.16 | 160.64 / 116.17 | 348.90 / 606.27 | 33 |

Worker count is not a universal speedup, especially for small I/O workloads.
The CSV also records live bytes, pool activity, allocations, RSS and first
calls. These measurements validate the single route, not a paired speedup.
Linux and Windows still need verification.

## Historical experiments

Everything below describes earlier revisions. Environment switches, C++
comparators and paired-run options mentioned there no longer exist. For
the old benchmark harness see revision `1cec8cd0`.

## Fused plane migration (ChunkProcessing 68f9e20)

Host 92a533c0 plus this migration, sibling working tree including its untracked
handover, scratch Zarr.NET 4375831. macOS arm64, .NET SDK 10.0.203, Release
Rust and matching wrapper, CMake Release lowlevel (AppleClang 21). No FFT changes.

**Verification.** Against the old host, strict tests exposed six failures:
unsupported types/support, padded rentals and singleton handling. After migration
StackProcessing.Tests passed 107/107 bound stack, 110/110 preferred chunk,
44/44 strict Backend and 107/107 unbound stack. The additional strict managed
convolution comparison passed. The missing native library and missing wrapper
each passed in both chunk and require. Removing lowlevel entirely gave 43/44
strict tests: only the geometry test that explicitly runs a C++ comparator
failed. This does not establish that the whole application can drop lowlevel.
The sibling's .NET kernels, axis, median, planes and Gaussian scripts passed
against the scratch build, including pin cleanup, guard bytes, bad coverage,
misaligned and overlapping workspace and median total order.

[AxisProbe](../benchmarks/ChunkBackend/AxisProbe.fsx) checked both bindings
against ordered MathF.FusedMultiplyAdd for orders 1-6, X/Y/Z, 1/3 workers,
31x17x11, 1x5x2 and 7x1x1: 1,008 plane comparisons, no bit mismatch.
The largest volume includes 17,391 order-six samples per route per worker
setting, including the original Y6/Z6 cases. At each worker count ten C++
X6 samples exceeded 1e-6 + 1e-6 |reference|; max absolute delta 3.8147e-6.
That threshold is diagnostic. The adopted UInt16 centers are 35087, 25501,
31816. Byte and signed byte fused half-ties give 1; Int32 16777217 gives
16777216. Neither split products nor a wide accumulator are substitutes.

**Streaming.** A paused consumer of 65-tap Z or radius-32 median (three
workers) saw no prefetch during its pause and at most 35 arrivals beyond
already consumed outputs. After 37 of 4,097 requested slices disposal
balanced the owners. A separate five-plane case initially held six owners
at the last write; after the final join the queue now drops all inputs,
leaving just the published result. Source cancellation, failed partial
pinning and reusing the stage after failure passed. Cancellation acts between
synchronous batches, not inside a pinned call. At 65 real inputs the binding
requests 2,080 descriptor bytes per worker; UInt8 median on 1x1x67 at radius
32 also needs 65 scratch bytes per worker, not a 65-cubed image.

**Paired measurements.** [Raw final run](../benchmarks/ChunkBackend/results/fused.csv)
using [run.py](../benchmarks/ChunkBackend/run.py) with `--migration --reverse`.
Fresh processes, tiering off, alternating launch order, identical seeded
33x64x131 ZYX images. Float32 5-cubed asymmetric convolution, UInt16 seven-tap
sigma-one XYZ Gaussian, UInt16 radius-one median. First call and two warm-ups
recorded separately; median of seven subsequent trials. Memory holds the
source; TIFF and Zarr include reading and writing (Zarr 64x64x4 blocks).
The strict route asserts 33, 99 or 33 calls per trial respectively and zero
fallback. Re-read the last written output or rerun resident verification
outside timing. Compare every Rust bit with a separate scalar FMA process
(including typed Gaussian intermediates) or a zero-extended NumPy median.
C++ convolution and median agreed on these fixtures; the 120 differing
Gaussian voxels (of 276,672) were all one unit from the fused oracle.
Hashes agree across storage and worker counts within each route.

Pairs are stack/require. Speedup = stack ms / require ms. RSS is child
high-water including setup and verification, not just live plane bytes.
The last column counts legacy deviations from the oracle outside tolerance.

| Scope | Op | Workers | ms | Speedup | Mvox/s | Peak planes | RSS MiB | Rents | Deviations |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | convolve | 1 | 66.68/2.82 | 23.62 | 4.1/98.0 | 36/34 | 68.1/64.7 | 37/33 | 0 |
| memory | gaussian16 | 1 | 43.58/2.43 | 17.97 | 6.3/114.1 | 41/41 | 68.0/66.8 | 105/99 | 120 |
| memory | median16 | 1 | 123.73/58.21 | 2.13 | 2.2/4.8 | 35/34 | 61.7/64.7 | 35/33 | 0 |
| memory | convolve | 3 | 31.64/1.26 | 25.09 | 8.7/219.4 | 38/36 | 68.7/65.0 | 37/33 | 0 |
| memory | gaussian16 | 3 | 44.65/2.13 | 20.91 | 6.2/129.6 | 45/45 | 68.7/67.2 | 105/99 | 120 |
| memory | median16 | 3 | 50.87/22.99 | 2.21 | 5.4/12.0 | 37/36 | 63.0/65.1 | 35/33 | 0 |
| tiff | convolve | 1 | 85.27/20.67 | 4.13 | 3.2/13.4 | 6/6 | 74.6/73.5 | 70/66 | 0 |
| tiff | gaussian16 | 1 | 68.72/25.87 | 2.66 | 4.0/10.7 | 8/8 | 73.9/72.9 | 138/132 | 120 |
| tiff | median16 | 1 | 143.46/110.92 | 1.29 | 1.9/2.5 | 4/4 | 72.2/72.6 | 68/66 | 0 |
| tiff | convolve | 3 | 54.22/22.86 | 2.37 | 5.1/12.1 | 10/10 | 74.7/73.9 | 70/66 | 0 |
| tiff | gaussian16 | 3 | 70.67/25.12 | 2.81 | 3.9/11.0 | 12/12 | 74.2/73.3 | 138/132 | 120 |
| tiff | median16 | 3 | 93.80/53.54 | 1.75 | 2.9/5.2 | 8/8 | 72.7/72.9 | 68/66 | 0 |
| zarr | convolve | 1 | 329.34/264.53 | 1.24 | 0.8/1.0 | 6/6 | 78.4/77.2 | 70/66 | 0 |
| zarr | gaussian16 | 1 | 273.67/258.22 | 1.06 | 1.0/1.1 | 8/8 | 77.3/74.7 | 138/132 | 120 |
| zarr | median16 | 1 | 344.27/300.94 | 1.14 | 0.8/0.9 | 4/4 | 75.5/74.6 | 68/66 | 0 |
| zarr | convolve | 3 | 293.84/275.17 | 1.07 | 0.9/1.0 | 10/10 | 79.0/77.8 | 70/66 | 0 |
| zarr | gaussian16 | 3 | 269.97/259.83 | 1.04 | 1.0/1.1 | 12/12 | 77.8/76.3 | 138/132 | 120 |
| zarr | median16 | 3 | 268.45/261.37 | 1.03 | 1.0/1.1 | 8/8 | 75.5/76.1 | 68/66 | 0 |

Every reported chunk rental was returned. One active Float32 plane is
33,536 bytes (observed input pool capacity 65,536); UInt16 is 16,768
(capacity 32,768). For example, three-worker TIFF Gaussian peaked at
201,216 active bytes, about 393,216 in live rental capacity assuming
the observed bucket, on both routes. This is not a measurement of idle
pool retention. The CSV separates active peaks and managed allocations.
The migrated adapter passes original active buffers directly (zero pixel
staging by design, checked via alias rejection; no I/O copy counter).
These short supports use inline descriptors, no convolution pixel scratch
and 54 active bytes of typed median scratch per worker. The scheduler
still allocates managed window references and descriptors. Resident
median RSS increased by 2-3 MiB even with fewer rentals.

**Rollout.** Prefer fused fixed and axis kernels, including separable
Gaussian, in validated macOS arm64 deployments with matching builds.
Median is promising but validate the new singleton convention on real
data. Keep strict mode for reproducible runs. The small-volume timings
include host scheduling changes and are not isolated kernel speedups.
In particular, Zarr costs dominate and small differences can reverse
across runs. Repeat on production-sized volumes, compressed storage,
Windows and Linux, verify packaged assets and mixed-version handling,
and measure other dtypes and fused compound stages before switching
the global default. Keep the legacy comparison path and FFTW/TIFF.
Earlier sections below are historical, not current eligibility rules.

## Integer XY convolution (ChunkProcessing 0ec7362)

Release, macOS arm64. StackProcessing.Tests passed **107/107** in each
of unbound `stack`, bound `stack` and bound `chunk`; strict `require`
passed **38/38** Backend tests. Both integer convolution cases passed
without lowlevel in strict mode. Missing-library checks passed in both
preferred and required modes.

Tested asymmetric signed XY taps, zero exterior, half ties, saturation,
metadata, active spans, immutable input, one result rental per plane,
one and three workers and an uneven final batch. Strict mode rejects
unsafe weights, Int32 and unsupported multi-plane input; preferred mode
retains the Float32 tie result for byte 5 times 0.1f. These are correctness
results only. No throughput improvement is assumed for the wide accumulator.

## Geometry and banded distance (ChunkProcessing a782057)

Release, macOS arm64, same baseline and scratch build setup as below.
StackProcessing.Tests passed **105/105** in each of unbound `stack`,
bound `stack` and bound `chunk`. Strict `require` passed **36/36** Backend
tests with the C++ reference available. The four standalone geometry and
distance tests passed in strict mode with no lowlevel library. Missing
Rust library checks passed in both preferred and required modes.

- Fractional geometry: all six reference types, 7x3 input, both Euler
  directions, anisotropic sampling, nearest and linear paired resize.
  Exact integers, Float32 within 1e-6 absolute plus relative tolerance.
  The DSL checks include Z ties and repeated end planes. Stopping at
  `take 2u` previously left one input live; both routes now release it.
- Distance: independent brute-force oracle for sign, virtual Z background,
  no XY frame, exact NaN support and strict radius. Includes one to three
  workers, stride 1/2/4, partial tails, singleton and 67-plane cases.
  Errors with a short active buffer release unpublished destinations.
  The memory model bounds the longest XY line by the plane area because
  the stage receives area only. Actual scratch uses the binding's shape
  query. Budget figures are logical bytes, not ArrayPool bucket sizes.

These are correctness and dispatch results, not pipeline benchmarks.

## Fused planes and dense image counts (ChunkProcessing a782057)

Release, macOS arm64, StackProcessing based on `b6fcde8d`. Built the
matching .NET and Rust binaries in scratch storage. Ran the sequenced
StackProcessing.Tests executable in separate processes.

| Configuration | Passed |
|---|---:|
| No binding, original implementation | 102/102 |
| Bound, `stack` | 102/102 |
| Bound, `chunk` | 102/102 |
| Bound, `require`, Backend suite | 31/31 |
| Without lowlevel, `require`, fused and dense histogram cases | 5/5 |
| Without the Rust library, missing-library case, `chunk` and `require` | 1/1 each |

Before wiring, the four new or updated strict dispatch checks failed
against the composed paths. After wiring, the derivative part alone takes
one call per plane instead of 3 (gradient), 13 (Hessian), 3 (Laplacian)
or 13 (Sobel). Gaussian calls are counted separately. The vector tests
check exact components, center metadata and rentals (inputs, two pads
and final outputs only). The scalar tests check every output against
independent stencils. Both include singleton dimensions and uneven batches.
Short planes exercise destination cleanup. All four dense integer domains
check active lengths, repeated bins and serial vs two-worker results.
These are dispatch and correctness results, not pipeline speedups.

## Scalar thresholds (ChunkProcessing 34aff6c)

Release, macOS arm64, StackProcessing based on `0bc45a1e`. Built the
matching Rust library and .NET wrapper in scratch storage. StackProcessing.Tests
passed 99/99 in each of `stack`, `chunk` and the unbound `stack` build.
All 27 Backend tests passed in `require` mode. Missing-library checks passed
in both `chunk` and `require`. The upstream `bindings/dotnet/scalar.fsx`
volume and managed-allocation probe passed against the same binaries.

The strict tests check one native call per chunk across all eight numeric
types, including signed fractions, UInt32 limits, Int32 values above 2^24,
Float32 versus Float64 levels, NaNs, and located Zarr byte masks. The
thick-chunk test checks metadata, input and rental tails and a single
output rental. This is correctness evidence, not a throughput comparison.

## Gaussian planning and median verification

Release, macOS arm64, StackProcessing changes based on `b7886c24`.
ChunkProcessing started at `63de1e4` with the working-tree planner
subsequently committed upstream as `89ccc84`. StackProcessing.Tests
passed 97/97 with `stack`, 97/97 with `chunk`, and 97/97 in a build
without the optional wrapper. All 25 Backend cases passed in `require`.
Missing-native checks passed in both preferred and strict modes.

With liblowlevel absent, strict mode also passed the four focused tests:
original-owner identity with unchanged bit patterns and no image rentals,
mixed axes and width validation, UInt16 three-tap rounding (35087), and
sorted-cube medians for all four types. This does not establish parity for
the resident UInt16 Gaussian implementation (35086), nonfinite median
inputs, or untested platforms. No new performance measurements in this run.

## Dependency check without lowlevel

With ChunkProcessing `a782057` on macOS arm64, copy the Release test output
to an isolated directory without `liblowlevel.dylib`, retain the Rust
library and wrapper, and run the entire StackProcessing.Tests executable
with `STACKPROCESSING_BACKEND=chunk` and `--sequenced`.

**99 of 107 passed; 8 errored because the native helper was missing.**
The two stage exposure tests that previously failed now pass.

| Tests | Dependency exercised |
|---:|---|
| 1 | Direct C++ 2D resampling and Euler identity reference |
| 1 | Direct C++ banded signed distance reference |
| 3 | Fixed UInt8 and direct native axis convolution checks |
| 1 | Derivative reference explicitly using native axes, not the fused stage |
| 1 | C++ reference for wide UInt16 Gaussian |
| 1 | Deliberate unsupported UInt8 convolution fallback |

These are not eight missing Rust kernels. Some tests deliberately call the
original implementation. Conversely, a passing test does not establish
that every public route is independent of C++. In particular this suite
does not exercise all FFTW routes. See the [host migration plan](CHUNKPROCESSING_DELEGATION.md#retiring-computational-c-calls).

## Dedicated axis binding, macOS arm64

[Raw measurements](../benchmarks/ChunkBackend/results/axis-uint16.csv).
Same UInt16 fixture as below, Release, tiered compilation disabled, three
initial runs then seven steady trials. All 16 pairs matched byte for byte
and all rentals were returned. Strict mode made 99 Rust calls per Gaussian
trial (33 planes on each axis), including the 13-tap case. Separately,
AxisProbe matched C++ exactly on all 504 Float32 derivative planes for
orders 1-6 across X, Y and Z with one and three workers.

| UInt16 Gaussian | Taps | Workers | Stack ms | Strict ms | Speedup | Peak live chunk bytes, both |
|---|---:|---:|---:|---:|---:|---:|
| Memory | 7 | 1 | 42.514 | 4.536 | 9.37x | 687488 |
| Memory | 7 | 3 | 42.022 | 4.240 | 9.91x | 754560 |
| Memory | 13 | 1 | 47.923 | 5.856 | 8.18x | 788096 |
| TIFF | 7 | 3 | 99.744 | 52.067 | 1.92x | 201216 |
| Zarr | 7 | 3 | 313.985 | 306.618 | 1.02x | 201216 |

These are whole-pipeline medians, including host and native library lookup
overhead, not isolated kernel timings. Zarr shows little benefit here.
Peak live bytes were equal except for the three-worker 3-tap memory test
(one additional 16768-byte plane in strict mode). The mixed Gaussian
route below is historical. No zero-sigma optimization was measured.

## UInt16 extension, 20 December 2026

[Raw results](../benchmarks/ChunkBackend/results/uint16.csv), using the
[updated binding and Zarr.NET](CHUNKPROCESSING.md).
Release macOS arm64, one launch per mode, seven steady trials after three
initial runs. The 33x64x131 ZYX volume is uniform random UInt16 (seed
20261219), with a tail beyond the Rust 128-sample block. Signed normalized
fixed kernels and sigma 1 Gaussian. Compare all output voxels to C++, not
an FFT approximation. **All 15 pairs matched byte for byte**, including
TIFF and Zarr readback. Separate unit tests check intermediate rounding.

W = host workers. Candidate is strict Rust except Gaussian 7, which uses
C++ X/Y and Rust Z with exactly one reported partial selection per trial.
The benchmark checks the Rust call count each trial. The first UInt16
selection includes a cached arithmetic check using tiny pooled C++ fixtures.
Rentals below are from the last trial; all were returned. The two parallel
resident Gaussian candidates reached one more simultaneously live plane
(16,768 bytes) with unchanged total rentals. No extra conversion plane
was allocated. The I/O cases have identical peak live bytes; do not infer
a Zarr.NET version speedup from differently sized experiments.

| Scope | Op and width | W | C++ ms | Candidate ms | Speedup | Peak live bytes C++ / candidate | Rents | Rust calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| memory | convolve16 3 | 1 | 16.53 | 1.76 | 9.38 | 586880 / 586880 | 35 | 33 |
| memory | convolve16 5 | 1 | 41.20 | 5.65 | 7.29 | 603648 / 603648 | 37 | 33 |
| memory | convolve16 7 | 1 | 117.28 | 13.06 | 8.98 | 620416 / 620416 | 39 | 33 |
| memory | convolve16 11 | 1 | 455.46 | 48.25 | 9.44 | 653952 / 653952 | 43 | 33 |
| memory | gaussian16 3 | 1 | 26.23 | 2.65 | 9.90 | 620416 / 620416 | 101 | 99 |
| memory | gaussian16 7 | 1 | 27.16 | 20.00 | 1.36 | 687488 / 687488 | 105 | 33 |
| memory | convolve16 5 | 3 | 21.87 | 3.00 | 7.29 | 637184 / 637184 | 37 | 33 |
| memory | gaussian16 3 | 3 | 26.89 | 2.48 | 10.86 | 704256 / 721024 | 101 | 99 |
| memory | gaussian16 7 | 3 | 27.98 | 20.25 | 1.38 | 737792 / 754560 | 105 | 33 |
| tiff | convolve16 5 | 3 | 39.08 | 21.16 | 1.85 | 167680 / 167680 | 70 | 33 |
| tiff | gaussian16 3 | 3 | 44.41 | 20.68 | 2.15 | 167680 / 167680 | 134 | 99 |
| tiff | gaussian16 7 | 3 | 42.65 | 38.07 | 1.12 | 201216 / 201216 | 138 | 33 |
| zarr | convolve16 5 | 3 | 132.20 | 120.07 | 1.10 | 167680 / 167680 | 70 | 33 |
| zarr | gaussian16 3 | 3 | 179.89 | 174.60 | 1.03 | 167680 / 167680 | 134 | 99 |
| zarr | gaussian16 7 | 3 | 187.93 | 185.01 | 1.02 | 201216 / 201216 | 138 | 33 |

Release StackProcessing.Tests: 84/84 with the original backend and 84/84
in preferred mode, 12/12 focused checks in strict mode. The full Rust
7-tap Gaussian originally failed the exact comparison. See the [axis
rounding request](CHUNKPROCESSING_REQUIREMENTS.md) before extending it.

## Initial experiment, 19 December 2026

**Keep the current default.** The Rust kernels are viable for finite Float32
convolution, Float32 Gaussian passes and UInt16 masks. The resident gains
survived TIFF convolution, not Zarr convolution. No case needed additional
live pixel buffers. This is not a general result about Rust versus F#:
the threshold baseline is a scalar UInt16-to-byte loop, fixed convolution
is the existing C++ scalar slice kernel, and Gaussian uses the existing
native axis stages. Both backends use the corrected StackCore window
lifetime logic, not two different schedulers. These comparisons do not
measure the cost of that fix relative to the old checkout.

[Integration contract, revisions and commands](CHUNKPROCESSING.md) ·
[Upstream requests](CHUNKPROCESSING_REQUIREMENTS.md) ·
[First launch](../benchmarks/ChunkBackend/results/paired.csv) ·
[Reverse launch](../benchmarks/ChunkBackend/results/paired-reverse.csv)

## Correctness

Release builds on macOS arm64, Darwin 25.6, .NET SDK 10.0.203,
Rust 1.100.1 release, AppleClang 21 C++17 -O3, NumPy 2.4.6.
The local binding and native artifacts were built outside the sibling
checkout. The Rust build reported a symbol-stripping tool warning;
the resulting release library loaded and executed. Tests were run directly
through the sequenced Expecto executable, not the entire Studio solution.

| Configuration | Passed |
|---|---:|
| Normal build, no wrapper reference, unset backend | 81/81 |
| Opt-in build, stack | 81/81 |
| Same build, chunk (including unsupported cases) | 81/81 |
| require, Backend suite with actual native call assertions | 9/9 |
| require, existing Float32 native vs managed convolution | 1/1 |
| Native library absent, chunk and require in separate processes | 2/2 |
| Managed wrapper absent, chunk and require in separate processes | 2/2 |

Strict tests are intentionally selective: the full suite includes operations
that must reject strict dispatch. [BackendTests](../tests/StackProcessing.Tests/BackendTests.fs)
checks clamping and fractional thresholds, original metadata, independent
oversized arrays, inactive bytes, asymmetric kernels, singletons, physical
edges, interior seams, uneven batches, anisotropic Gaussian, all listed
worker counts, source immutability, and pool balance. Native alias rejection
checks that the adapter passes actual storage. Truncated active length,
early disposal, a source raising OperationCanceledException during lookahead
and out-of-order overlapping workers test cleanup. This does not simulate
forcefully interrupting a native call.

## Paired timings

Each cell gives first / reversed launch. Milliseconds are medians of seven
post-warm-up pipeline runs. Speedup = stack time / require time, calculated
before rounding. Sizes are Z,Y,X. Convolution 5 means 5x5x5; Gaussian 7 means
three 7-tap passes. W is the requested host worker count, not a thread
utilization measurement. Both peak active chunk KiB and rentals per timed
trial matched across both modes and orders. All recorded rentals were
returned. Resident peaks include the input; resident rentals exclude its
one-time preparation.

| Scope | Operation | Shape | W | Stack ms | Rust ms | Speedup | Peak KiB | Rents |
|---|---|---|---:|---:|---:|---:|---:|---:|
| memory | threshold  | 17x32x48 | 1 | 0.180 / 0.193 | 0.056 / 0.049 | 3.22 / 3.98 | 52.5 | 17 |
| memory | convolve 3 | 17x32x48 | 1 | 7.691 / 7.482 | 0.835 / 0.827 | 9.22 / 9.05 | 114 | 19 |
| memory | threshold  | 64x96x128 | 1 | 5.071 / 5.048 | 0.169 / 0.174 | 29.97 / 29.05 | 1548 | 64 |
| memory | convolve 3 | 64x96x128 | 1 | 57.566 / 58.392 | 5.393 / 5.476 | 10.67 / 10.66 | 3168 | 66 |
| memory | threshold  | 48x256x320 | 1 | 24.569 / 24.617 | 0.436 / 0.430 | 56.32 / 57.18 | 7760 | 48 |
| memory | convolve 3 | 48x256x320 | 1 | 178.956 / 179.046 | 15.984 / 17.654 | 11.20 / 10.14 | 16000 | 50 |
| memory | convolve 5 | 64x96x128 | 1 | 176.239 / 181.857 | 16.268 / 16.090 | 10.83 / 11.30 | 3216 | 68 |
| memory | convolve 7 | 64x96x128 | 1 | 516.257 / 516.177 | 39.675 / 40.041 | 13.01 / 12.89 | 3264 | 70 |
| memory | convolve 11 | 64x96x128 | 1 | 2031.387 / 2030.331 | 140.444 / 140.561 | 14.46 / 14.44 | 3360 | 74 |
| memory | convolve 5 | 64x96x128 | 2 | 101.527 / 102.993 | 15.059 / 9.899 | 6.74 / 10.40 | 3264 | 68 |
| memory | convolve 5 | 64x96x128 | 3 | 79.338 / 79.085 | 7.434 / 7.313 | 10.67 / 10.81 | 3312 | 68 |
| memory | convolve 5 | 64x96x128 | 4 | 83.892 / 64.642 | 6.079 / 6.115 | 13.80 / 10.57 | 3360 | 68 |
| memory | convolve 5 | 64x96x128 | 6 | 59.501 / 59.197 | 6.296 / 6.180 | 9.45 / 9.58 | 3456 | 68 |
| memory | convolve 5 | 64x96x128 | 8 | 54.755 / 53.686 | 5.852 / 5.974 | 9.36 / 8.99 | 3552 | 68 |
| memory | gaussian 7 | 64x96x128 | 1 | 81.450 / 89.873 | 9.285 / 9.007 | 8.77 / 9.98 | 3456 | 198 |
| memory | gaussian 7 | 64x96x128 | 3 | 82.143 / 93.578 | 7.735 / 7.749 | 10.62 / 12.08 | 3648 | 198 |
| tiff | convolve 5 | 64x96x128 | 3 | 132.536 / 139.849 | 51.050 / 44.671 | 2.60 / 3.13 | 480 | 132 |
| tiff | threshold  | 64x96x128 | 1 | 44.689 / 53.851 | 36.469 / 63.892 | 1.23 / 0.84 | 36 | 128 |
| zarr | convolve 5 | 64x96x128 | 3 | 730.423 / 742.136 | 746.417 / 762.785 | 0.98 / 0.97 | 480 | 132 |
| zarr | threshold  | 64x96x128 | 1 | 358.010 / 340.321 | 337.199 / 344.345 | 1.06 / 0.99 | 36 | 128 |

Selected medium cases, first launch, **Stack / Rust**. One worker except
three for I/O convolution. Warm is the sum of trials 2 and 3. Rust calls
per trial were checked at runtime; stack made zero Rust calls. C++ call
counts are inferred from the same emitting windows (D fixed, 3D Gaussian),
not separately instrumented. The original threshold does not call native.

| Case | First ms | Warm ms | Mvox/s | Peak RSS MiB | Managed KiB/trial | Rust calls |
|---|---:|---:|---:|---:|---:|---:|
| memory threshold  | 54.46 / 49.01 | 10.25 / 0.44 | 155.07 / 4647.94 | 60.53 / 60.86 | 119.34 / 121.85 | 64 |
| memory convolve 5 | 311.42 / 139.68 | 365.77 / 32.67 | 4.46 / 48.34 | 70.16 / 69.73 | 2805.98 / 2800.98 | 64 |
| memory convolve 11 | 2161.76 / 263.91 | 4088.21 / 284.04 | 0.39 / 5.60 | 70.41 / 70.00 | 3013.68 / 3011.69 | 64 |
| memory convolve 5 | 229.54 / 144.91 | 158.94 / 18.41 | 9.91 / 105.80 | 70.48 / 70.23 | 2599.28 / 2594.23 | 64 |
| memory gaussian 7 | 239.50 / 134.00 | 182.55 / 17.92 | 9.66 / 84.70 | 70.70 / 70.36 | 8220.18 / 8081.45 | 192 |
| tiff convolve 5 | 377.26 / 236.64 | 333.07 / 97.30 | 5.93 / 15.41 | 76.67 / 76.05 | 28662.56 / 28651.82 | 64 |
| zarr convolve 5 | 1136.81 / 1094.37 | 1449.16 / 1575.27 | 1.08 / 1.05 | 81.34 / 80.17 | 462239.30 / 462487.72 | 64 |

## Method and limits

- [Driver](../benchmarks/ChunkBackend/run.py) and [F# harness](../benchmarks/ChunkBackend/Program.fs)
  use the existing benchmark Python environment and public DSL. The existing
  general benchmark's same-type threshold would not test this mask operation.
  Each case uses fresh child processes, alternating order then reversing it,
  tiered compilation disabled, same release binary. The first call includes
  stage construction, JIT and any first native load, not process startup.
- Inputs are seeded (20261219), uniform random UInt16 at threshold 32767.2,
  or Float32 in [-1,1] with signed asymmetric L1-normalized taps (seed + k),
  or Gaussian sigma 1. Threshold speedups depend on input distribution;
  the neighboring project's benchmarks/RESULTS.md reports strong ramp vs
  random sensitivity for the baseline.
- Memory trials include constructing and applying the real stage to rented
  slices, retaining and releasing the input, and releasing every output.
  I/O trials include read, compute and write to fresh destinations through
  the plan and sink. Input preparation is outside timing, filesystem cache
  not flushed. Zarr uses BloscLz4, XYZ tiles 64x64x4, one concurrent write.
  Small local datasets do not measure out-of-core or network throughput.
- Before accepting a pair, compare **all voxels** (extra resident pass or
  readback of last I/O output) to each other and to an independent reference:
  exact integer mask or Float64 zero-padded FFT correlation with reversed
  taps, including the Gaussian outer product. The [specified tolerance](CHUNKPROCESSING.md#acceptance)
  held: largest absolute reference error 1.413e-7 or less; largest pair
  difference 1.193e-7 or less. All hashes reproduced across launch orders.
- GC.GetTotalAllocatedBytes measures process managed allocation, not resident
  memory or native allocation. Peak RSS via wait4 includes setup and validation.
  Peak live bytes count active chunk lengths, not pool capacity. The adapter
  copies **zero pixel bytes** by construction (spans and descriptors, tested
  with aliasing); this is not a measurement of copies inside codecs or the OS.
  Zarr convolution allocated about 451 MiB managed per trial on both paths,
  despite just 480 KiB peak live chunks. Profile I/O separately.
- ChunkProcessing benchmarks/BINDINGS.md at 639aeebe reports one-caller
  direct Rust 2.919/12.885/33.987/126.307 ms and prebuilt pooled F# binding
  3.150/13.602/35.877/135.973 ms for 3/5/7/11 cubes. All four medium Rust
  output SHA-256 values here match its results/m1-bindings.csv. The additional
  cost here includes stage setup, stream scheduling, allocation and ownership,
  not just pins. Two launches are not confidence intervals.

## Should calls batch outputs?

The existing stage emits one plane per stride-one window on both backends.
The batch probe (revision `1cec8cd0`, `benchmarks/ChunkBackend/Batch.fs`) isolated the multi-plane
C++ entry with one caller, fresh pin tables per call, independent resident
planes, 65 outputs and a short last batch. Seven-run medians after checking
the entire result exactly against B=1. Plane pins and maximum simultaneously
pinned pixel bytes follow from the actual call sizes, excluding descriptors
and weights.

| ZYX / k | B | Calls | Plane pins | Peak pinned KiB | ms |
|---|---:|---:|---:|---:|---:|
| 65x32x48 / 3 | 1 | 65 | 260 | 24 | 4.106 |
| | 4 | 17 | 164 | 60 | 4.082 |
| | 8 | 9 | 148 | 108 | 4.095 |
| 65x96x128 / 5 | 1 | 65 | 390 | 288 | 161.476 |
| | 4 | 17 | 198 | 576 | 158.901 |
| | 8 | 9 | 166 | 960 | 155.228 |

Under 4% lower elapsed time in this probe at the expense of longer and
larger simultaneous borrows. This does **not** establish Rust multi-plane
performance: no such binding exists. Keep B=1 per native call and use host
workers. Measure a future Rust batch API at a fixed total worker budget
before changing the scheduler.

## Historical next steps from the initial experiment

For current priorities see the [binding handover](CHUNKPROCESSING_REQUIREMENTS.md#remaining-chunkfunctions-bindings).

1. Repeat on Linux and Windows, x64 and arm64 as available, with production
   images, larger-than-memory inputs, other threshold distributions and JIT
   defaults. Establish Float32 nonfinite and overflow semantics and a stable
   native capability probe before considering a default change.
2. Prioritize UInt16 plane convolution. Verify exact ties and saturation
   against each target's C++ build, then reuse it for the three Gaussian
   passes with UInt16 intermediate rounding. Do not stage a Float32 volume.
3. Expose one binary line pass before migrating morphology. Measure the
   complete ordered chain including intermediate window memory. Keep the
   current implementation for unsupported inputs and unsupported platforms.
