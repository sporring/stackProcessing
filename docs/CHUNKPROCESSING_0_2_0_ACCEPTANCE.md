# ChunkProcessing 0.2.0 consumer acceptance, 2027-01-01

**Pass for the current StackProcessing integration on macOS ARM64.**
No release blocker found for these four packages in ordinary framework-dependent
deployments. This is not a claim about other RIDs, trimming, public registry
installation, Studio GUI execution or performance on an idle host.

## Provenance

- [Actions run 52993941936](https://github.com/sporring/ChunkProcessing/actions/runs/52993941936),
  revision `e3570b9a4da572d00999134f320beba04925045a`.
  Feed: `/Users/jrh630/repositories/ChunkProcessing/target/candidate-e3570b9`.
  REVISION matched; 22/22 SHA256SUMS entries passed. No Rust build.
- Apple M1, macOS 26.7.4 (25G429), osx-arm64, AC, Low Power Mode off.
  `/usr/local/share/dotnet/dotnet`, SDK 10.0.203 (c23858a6d8), MSBuild
  18.3.3, host and Microsoft.NETCore.App 10.0.7 (b16286c228).
- The checkout was clean on `main` at `8e576e2257832586c9018036f0ce538c00a9b4e6`,
  ten commits ahead of, and containing, `chunkProcessingBackend`. No switch.
  The solution built in Release with zero warnings/errors. The only code
  changes for this run were in the benchmark, not in production or tests.
- **Older branch exception:** a separate archive of `chunkProcessingBackend`
  (`2699e18c`) pins all four packages to [0.1.0]. Changing only those pins to
  [0.2.0] in the disposable snapshot failed before tests: two FS0041 errors
  in `src/Chunk/NativeKernels.fs:548-549`, ambiguous Shape2/Shape3
  `MedianPreferredScratchLength`. Use the integrated code, not a version-only
  bump of that snapshot. Its tests are not included in the pass count.

### SHA-256

Fresh-cache archives matched the feed. All four nuspec versions are 0.2.0.
Each storage package requires exactly ChunkProcessing 0.2.0.

| Package | Archive | Deployed macOS ARM64 native library |
|---|---|---|
| ChunkProcessing | `5c9aec5d99c9adaf095b4e1cac15db6580d7044db5ba3d6f491d5397d3e0eaef` | `d95d365f6e0be8d5a014a44bf956bb8523b879cb17ae976b1f02009e6062a126` |
| ChunkProcessing.Tiff | `52ed7cb4ac2a2b03ff3d523ee1c5f3f05e4c04f7e2a729532c7c5baf1881eaba` | `086beab3175e474f150932922b3fd636b336d327954c868767a16ca62568b424` |
| ChunkProcessing.Zarr | `1791b7a656ccd7b7e54cde08a8be0c244dea708909d99a75f290a5ebc5c20c71` | `34b62876125349eddbda76051963bba5480f57520079a8c4323abc5379f82c78` |
| ChunkProcessing.Hdf5 | `390cfe00d889aaa74dad9d7a46dc610b240b1bd635faa197481cefa70785e9fc` | `1a03ce63a3694428965a81b11ca39097ef3d4c67d10037a3d5bc3c55897870f2` |

`ChunkProcessing.dll`: `d68cc1e3e64184b47d6af4561d186c122b4717364b94a7aa3bc36130fe76e46b`.
AssemblyVersion 1.0.0.0, informational version 0.2.0. Native ABI 3,
native and managed API revision 11, `Native.IsAvailable=true`.

### Actual loaded paths

Root: `/Users/jrh630/repositories/stackProcessing/tmp/rc-e3570b9/`.
For each directory below the assembly was `<directory>/ChunkProcessing.dll`
and each listed native image was
`<directory>/runtimes/osx-arm64/native/libchunkprocessing_<name>.dylib`.
Recorded via assembly location and dyld image enumeration at process exit;
hashes above agreed at every positive candidate location. No sibling library
paths. Negative controls and archived baseline binaries were isolated.

| Directory relative to root | Native images observed |
|---|---|
| host/bin/StackProcessing.Tests/release | ffi, tiff |
| host/bin/Studio.Tests/release | tiff |
| host/bin/InspectCandidate/release | ffi |
| host/bin/Long/release | ffi |
| moved/StackProcessing.Tests/release | ffi |
| moved/ChunkBackend/release | ffi, tiff, zarr |
| moved/StorageInterop/release | ffi, hdf5, zarr |

The repository package checker also verified dependency graph hashes and
portable runtime asset bytes in Studio, tests and all three moved hosts.
Relocation copied complete portable output directories, including deps.json
and runtimes, then invoked the moved DLLs directly.

## Tests

There are **not three numerical implementations**. Commit `52fae2c6`
removed the selector. Both branch tips require native numerics, so legacy
original and preferred numerical comparisons are not applicable. The
following are the actual storage configurations run, not substitute claims
of fallback coverage. Each TRX set contained 414 distinct passing tests,
including 252 StackProcessing tests, matching the [revision 11 baseline](../benchmarks/ChunkBackend/Planar.md).

| TIFF | Zarr | Passed | Failed | Skipped |
|---|---|---:|---:|---:|
| bitmiracle | net | 414 | 0 | 0 |
| chunkprocessing | unset (prefer native) | 414 | 0 | 0 |
| chunkprocessing | chunkprocessing (explicit) | 414 | 0 | 0 |

- Relocated `--Tests:Backend`: 103/103, a subset, not extra coverage.
  In three separate copies, the missing-wrapper test passed with the DLL
  absent, the numerical dylib absent, and the 0.1.0 native dylib substituted.
  The latter required the diagnostic `Native ABI 1, expected 3`.
- Candidate source archive: 21/21 standalone .NET scripts passed with
  package assets copied from the verified deployment. The separate stream
  check used the same body in a Release host referencing Chunk.Core, replacing
  only FSI source loading and command-line access. No tolerances changed.
- Coverage includes logical 2D and depth-one 3D, uneven row strips, thick
  chunks, independent planes, offsets, clipped halos, tails and guard bytes;
  convolution, derivatives, Gaussian, median, byte and packed morphology,
  labels and face joins, histogram and prepared replay, RGB/vector/eigen,
  triangles and real/complex XY, Z and XYZ FFTs. Cancellation, rejected
  inputs and early disposal are exercised.
- Relocated StorageInterop passed independent h5py 3.16.0 and Zarr 3.2.1
  checks including six axis permutations, exact wide values, missing chunks,
  packed transfers, incomplete writes, corruption and cleanup. Native TIFF
  round trips also passed the full-output benchmark comparison.

## Memory

Embedded `ChunkProcessing.Memory.csv` matched the package copy, 178 distinct
records covering the public numerical methods. For `Native.BoxInto`, exact
native peak is `8 * sum(2 * radius + 1)` bytes across **all** spatial axes,
including zero radii. Retained native bytes: zero. Four Float32 calls with
zero exterior matched the independent clipped constant-input calculation.

| YX or ZYX radii | Native bytes | Input | Output | Caller scratch |
|---|---:|---:|---:|---:|
| 0,0 | 16 | 252 | 252 | 252 |
| 0,2 | 48 | 252 | 252 | 252 |
| 0,1,2 | 72 | 756 | 756 | 504 |
| 2,0,1 | 72 | 756 | 756 | 1008 |

Missing and unrecognized units returned unknown in the probe, not zero.
Opaque FFT plan sizes remain unknown. StackProcessing's streaming box filter
uses three axis passes, not this resident method. Its stateless filter table
consumer only accepts supported bounds and fails on a missing bound.
Do not charge the resident box payload to those passes.

The stream test (257 x 63 UInt16, 3-plane window, queue of two) peaked at
seven chunks, 226,674 active bytes and 229,376 rented bytes at depths 17,
257, 4,097 and 1,100,000. All 2,200,000 rentals returned at maximum depth;
cancellation returned 9/9. Zero live at exit, matching historical acceptance.
All 14 planar measurements matched the previous live bytes, rented capacity,
scratch and call counts, with zero warmed managed allocation and 62/62 returns
per launch. Peak planar rented capacity was 4 MiB.

## Comparison under load

[Per-launch results](../benchmarks/ChunkBackend/results/acceptance-e3570b9.csv).
Baseline: archived StackProcessing `tmp/api11/host/bin/ChunkBackend/release`
with verified revision 11 `7942d17` assembly and native hashes from Planar.md.
No baseline was built or loaded from the neighboring repository.
Release, tiered compilation off. Used [run.py](../benchmarks/ChunkBackend/run.py)
fixtures and runner. Each launch measured a first call, two warm-ups and
seven timed passes. Reported milliseconds are medians of the seven-pass
medians. Timings exclude loader instrumentation. TIFF and Zarr include
read, processing and write. All output bytes matched the oracle and baseline.
Separate instrumented runs verified identical pool peaks and balanced counts.

| Workload, Z x Y x X | Workers | Pairs | Baseline ms | Candidate ms | Active / rented KiB | Rentals / calls |
|---|---:|---:|---:|---:|---:|---:|
| UInt16 threshold 32 x 192 x 256 | 1 | 12 | 0.211 | 0.205 | 3120 / 4160 | 32 / 32 |
| Float32 convolution 5^3, 33 x 128 x 160 | 3 | 12 | 4.321 | 5.177 | 2880 / 4608 | 33 / 33 |
| UInt16 Gaussian 7 taps, 33 x 128 x 160 | 3 | 4 | 5.786 | 5.440 | 1800 / 2880 | 99 / 99 |
| TIFF convolution 3^3, 13 x 64 x 96 | 3 | 4 | 28.752 | 24.556 | 192 / 256 | 26 / 13 |
| Zarr convolution 3^3, 13 x 64 x 96 | 3 | 4 | 30.752 | 27.242 | 240 / 320 | 26 / 13 |

The `hosts` comparisons alternated order; the extra eight pairs reversed
the starting order. The `pair` control used one identical executable,
changing only the numerical DLL and dylib, with 12 balanced, randomized
pairs per row. Three-worker convolution was slower in 10/12 original pairs
but only 3/12 controls (5.195 vs 4.658 ms). One-worker control: 9.280 vs
8.484 ms. Gaussian control: 3.241 vs 3.447 ms, reversing the earlier
direction. With concurrent qim3d testing these are smoke checks, not
evidence of a speedup or a reproducible performance regression.

**Benchmark correction:** the old scalar oracle computed correlation. For
the asymmetric 3^3 case all 79,872 samples disagreed before reversing tap
indices; none differed afterwards. The oracle now uses revision 11
mathematical convolution. Production orientation and acceptance criteria
were unchanged.

## Reproduction notes

Use the [development feed procedure](CHUNKPROCESSING_NUGET.md#development-feed)
with `ChunkProcessingVersion=0.2.0`, both modes `NuGet`, all three storage
flags true, fresh package, HTTP and scratch directories, and an isolated
`--artifacts-path`. Map `ChunkProcessing` and `ChunkProcessing.*` only to
the candidate feed; other dependencies here came from the local NuGet cache.
Use a local source snapshot of Zarr.NET (checkout HEAD `4375831`) via
`ZarrNetProject`. Run each TIFF/Zarr combination above via
`STACKPROCESSING_TIFF` and `STACKPROCESSING_ZARR` in a fresh test process.
Use `-p:CollectCoverage=false`. Run `tests/StorageInterop/check.py` with
the relocated StorageInterop DLL and `dotnet ChunkBackend.dll planar`.
Local scratch under the root above includes `results0..2`, `maps`, probe
sources, binding logs and `timing.jsonl`, `steady.jsonl`, `capacity.jsonl`.
These scratch files are not distribution inputs.
