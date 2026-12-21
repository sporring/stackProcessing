# FFT integration

ChunkProcessing is the sole FFT implementation. Rebuild the managed and
native bindings with `dotnet msbuild scripts/ChunkProcessing.proj` and rebuild
the TIFF-only helper to remove old binaries. The FFT backend variable,
hybrid path and FFTW exports were retired after the comparison below.

[ChunkFft](../src/Chunk/ChunkFft.fs) owns reusable plans and pooled scratch.
The direct ChunkFunctions calls borrow inputs. [StackFFT](../src/StackProcessing.Core/StackFFT.fs)
and [StackFftPlans](../src/StackProcessing.Core/StackFftPlans.fs) control
transfer, scheduling, window sizes and release. No contiguous staging
volume in the streaming path. Shifts and storage formats are unchanged.

## Contract

- X fastest, adjacent native Float32 real/imaginary pairs. `fft` expands
  real samples into the final full complex plane, not a packed spectrum.
  `invFft` returns the real component. `fftRealXY` uses K=floor(W/2)+1
  complex columns and stores the original W, H, depth and packed axis.
  Forward unscaled, negative sign; inverse scales by 1/D then 1/(WH).
- Reuse `FftPlan.RealXY(H,W)` or `ComplexXY(H,W)` and `ComplexZ(D)`
  per enumeration. Supply active spans, independent scratch per worker,
  no long-lived pins. Transform directly into caller-owned pooled planes.
  On inverse consume only exclusive data, copy a shared plane before
  mutation. Validate layouts and sizes before destructive calls.
- Each 3D window is one transform. Use the actual depth of a short tail.
  Transform XY as planes arrive. Pass the independent planes as ordered
  `Plane` descriptors to Z in place. Inverse runs Z first. No additional
  contiguous volume. Return pending buffers on errors and early stop.
- Zarr uses complete columns across storage chunk boundaries. Reuse
  `ComplexZ` on active dense tiles, including clipped edges, without
  repacking. Raw chunks remain a full-depth resident comparison, not
  the out-of-core route. Keep storage padding outside the transform.
- For small normalized inputs check every coefficient against a Double
  DFT with absolute plus relative tolerance 1e-5. Check full and packed
  spectra, odd/even widths, singleton axes, prime dimensions, multiple
  windows, DC, phase, shared inputs, short tails and pool balance.
  For larger runs require relative L2 below 2e-5 against FFTW and on
  reconstruction (zero separately). Time only verified cases. Separate
  cold from warmed timings, live chunk bytes from scratch and RSS, and
  resident from Zarr measurements.

## Measurements

Historical comparison at StackProcessing `2d6d11a5`, before FFTW retirement.
macOS arm64, .NET SDK 10.0.203, Release, one FFT worker. ChunkProcessing
working tree based on `14dcd12` (RealFFT 3.5.1 and RustFFT 6.4.1).
Run the [benchmark](../benchmarks/ChunkBackend/Fft.fs) from the repository root:

```sh
dotnet build benchmarks/ChunkBackend/ChunkBackend.fsproj -c Release --artifacts-path tmp/fft
DOTNET_TieredCompilation=0 dotnet tmp/fft/bin/ChunkBackend/release/ChunkBackend.dll fft 256 256 256 3d 5
```

Current arguments: W H D, mode, odd repeat count. The historical benchmark
took an extra backend argument before the count. The current benchmark checks
reconstruction and compares Zarr spectra to resident results; independent
small DFT comparisons live in the tests. Use a fresh process for
each row. `full-xy` runs `fft` and `invFft` independently on D planes;
`xy` uses their packed real counterparts. `3d` runs one packed real
window spanning D. `zarr` writes packed XY to local uncompressed Zarr
(32 x 32 x 4 storage chunks), performs two subchunk Z passes to separate
stores and streams the final read through inverse XY. The source is
deterministic resident Float32 data copied into rented input planes.
These are stage round trips including scheduling, input copy, planning
per enumeration and output disposal, not isolated kernel times.

Cold is the first round trip including JIT, warm is the median of subsequent
runs (9 for 64x48x9, 5 for 512x512x32, 256 cubed and 256x256x32 Zarr,
7 otherwise). Throughput counts input voxels once per round trip.
MiB: peak active chunk payload and rentals from the first warm run,
process peak RSS before validation (includes source, runtime, native memory
and pool capacity), median cumulative managed allocation per warm run.
Rentals exclude scratch. CP counts checked transform calls to ChunkProcessing,
not plan creation. Every timed run required zero remaining live chunks and
equal creation/release counts.

| W x H x D | Mode | Backend | Cold ms | Warm ms | Mvox/s | Live MiB | RSS MiB | Alloc MiB | Rents | CP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64x64x64 | full-xy | fftw | 82.766 | 33.819 | 7.75 | 0.078 | 56.1 | 0.401 | 256 | 0 |
| 64x64x64 | full-xy | rust | 46.379 | 2.688 | 97.52 | 0.047 | 55.8 | 0.414 | 192 | 128 |
| 256x256x32 | full-xy | fftw | 111.362 | 71.489 | 29.34 | 1.250 | 65.1 | 0.204 | 128 | 0 |
| 256x256x32 | full-xy | rust | 90.167 | 21.192 | 98.96 | 0.750 | 64.3 | 0.210 | 96 | 64 |
| 129x95x17 | zarr | fftw | 526.889 | 237.185 | 0.88 | 0.235 | 68.7 | 282.047 | 68 | 0 |
| 129x95x17 | zarr | rust-z | 668.720 | 230.188 | 0.91 | 0.235 | 68.5 | 282.127 | 68 | 18 |
| 129x95x17 | zarr | rust | 469.235 | 205.398 | 1.01 | 0.235 | 67.3 | 282.079 | 68 | 52 |
| 256x256x32 | zarr | fftw | 1726.031 | 1267.619 | 1.65 | 1.258 | 81.6 | 1954.149 | 128 | 0 |
| 256x256x32 | zarr | rust-z | 1240.840 | 1031.692 | 2.03 | 1.258 | 83.3 | 1953.704 | 128 | 80 |
| 256x256x32 | zarr | rust | 1467.041 | 1314.771 | 1.60 | 1.258 | 80.8 | 1954.826 | 128 | 144 |
| 64x48x9 | 3d | fftw | 58.996 | 0.861 | 32.11 | 0.214 | 57.4 | 0.166 | 27 | 0 |
| 64x48x9 | 3d | rust-z | 71.174 | 5.198 | 5.32 | 0.120 | 57.7 | 0.210 | 27 | 2 |
| 64x48x9 | 3d | rust | 59.665 | 0.373 | 74.12 | 0.120 | 56.7 | 0.211 | 27 | 20 |
| 256x256x32 | 3d | fftw | 83.967 | 18.084 | 115.97 | 16.063 | 115.7 | 0.796 | 96 | 0 |
| 256x256x32 | 3d | rust-z | 103.550 | 33.201 | 63.17 | 8.313 | 78.5 | 0.680 | 96 | 2 |
| 256x256x32 | 3d | rust | 119.466 | 14.530 | 144.33 | 8.313 | 77.8 | 0.683 | 96 | 66 |
| 257x127x17 | 3d | fftw | 83.227 | 26.425 | 21.00 | 4.242 | 76.0 | 4.426 | 51 | 0 |
| 257x127x17 | 3d | rust-z | 101.513 | 34.572 | 16.05 | 2.249 | 63.3 | 0.373 | 51 | 2 |
| 257x127x17 | 3d | rust | 84.704 | 24.282 | 22.85 | 2.249 | 62.2 | 0.375 | 51 | 36 |
| 256x256x32 | xy | fftw | 139.293 | 28.998 | 72.32 | 0.502 | 63.1 | 0.206 | 96 | 0 |
| 256x256x32 | xy | rust | 52.459 | 10.152 | 206.58 | 0.502 | 62.9 | 0.215 | 96 | 64 |
| 512x512x32 | 3d | fftw | 154.313 | 78.933 | 106.28 | 64.125 | 286.5 | 0.546 | 96 | 0 |
| 512x512x32 | 3d | rust | 127.900 | 61.169 | 137.14 | 33.125 | 128.6 | 0.683 | 96 | 66 |
| 256x256x256 | 3d | fftw | 357.614 | 280.258 | 59.86 | 128.500 | 619.3 | 133.244 | 768 | 0 |
| 256x256x256 | 3d | rust | 210.515 | 137.105 | 122.37 | 64.750 | 196.5 | 5.556 | 768 | 514 |

### Interpretation

- For packed 3D, FFTW time divided by Rust time was **2.31x** (64x48x9),
  **1.24x** (256x256x32), **1.09x** (257x127x17), **1.29x** (512x512x32)
  and **2.04x** (256 cubed). An earlier run of the last case measured
  272.1 vs 140.3 ms. Cold starts are not uniformly faster.
- For real input plane size R=4WH bytes and packed plane P=8HK, the
  observed exclusive resident peak was D*P + R for Rust versus D*(P+R)
  for FFTW. The FFTW caches also use contiguous staging outside chunk
  counters. Rust releases each real plane after XY and does Z directly
  across the pooled spectra. On 256 cubed the reduction was 128.5 to
  64.75 MiB live and 619 to 197 MiB RSS. RSS and managed allocations
  vary with pool reuse; neither is a deterministic memory budget.
- At 256x256x32, full XY improved **3.37x**, packed XY **2.86x**.
  The existing per-plane FFTW helpers plan on each call, whereas the Rust
  stage reuses plans and can consume exclusive inverse input. The hybrid
  also uses those per-plane FFTW helpers, *not* the resident FFTW 3D
  cache. Its slower resident results do not isolate the Z kernel.
- Zarr: full Rust was **1.15x** on 129x95x17 but **0.96x** on 256x256x32.
  Median combined Z passes including IO (FFTW / hybrid / Rust) took
  146.5 / 141.6 / 126.3 ms and 830.0 / 665.6 / 910.6 ms respectively.
  The last two use the same Rust Z code. Their spread and roughly 1.9 GiB
  of cumulative managed allocation on the larger case call for profiling
  storage and scheduling before attributing differences to arithmetic.
  These small disk jobs do not prove larger-than-memory performance.

## Historical verification

[FFT suite](../tests/StackProcessing.Tests/FftTests.fs): 25 cases including
all three routes, shared imaginary input, constant, zero and Nyquist
signals, direct DFT, partial batches, 67 independent slabs, invalid shapes,
cancellation, early disposal, parallel XY and clipped Zarr tiles. Fixed
three issues exposed during integration: unconsumed FFTW window outputs
on early disposal, destructive packed XY inverse on shared data, and
insufficient raw Zarr storage padding on the final chunk. The latter is
now zeroed outside the logical transform. The Release StackProcessing
suite passed 210/210 both unset and with Rust selected at startup (the FFT
suite itself sets and restores each route). The existing `samples/fft`
produced 64 byte-identical TIFFs from `samples/data/rotatingBoxes`.

Each benchmark process repeated the transform outside timing to compare
all forward coefficients with FFTW and all reconstructed values with the
input. Across the table the worst relative L2 errors were 3.47e-7 for
spectra and 4.56e-7 for reconstruction. Bitwise spectral equality is not
required.

## Follow-up

Repeat on Linux and Windows and measure a disk workload beyond RAM.
Test deep windows separately: the binding
checks slab overlaps pairwise. The existing stage estimates do not model
native plan tables, scratch capacity, descriptor arrays, extra copies of
shared spectra or Zarr buffers separately. Measure these before tightening
budgets. The trial does not benchmark dense one-call XYZ or arbitrary
thick chunks: the current DSL supplies independent complete XY planes.
