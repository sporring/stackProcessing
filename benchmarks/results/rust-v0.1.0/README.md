# ChunkProcessing v0.1.0 versus 20aa80f in StackProcessing

26 December 2026, Apple M1 on AC. The complete v0.1.0 campaign used the
four released NuGet packages (tag a2dbb1c), with byte dilation. Native
osx-arm64 files in the Release host matched the cached packages by SHA-256.
A separate startup hook verified that dilation loaded the packaged TIFF
and numerical libraries. The [development run](../rust-20aa80f/README.md)
used local source builds with packed dilation. These are end-to-end
comparisons, **not** isolated changes to Rust kernel performance.

| Grid | Cases | Current faster | Median speedup | Sum of medians v0.1.0 / current (s) | Median change in peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TIFF | 84 | 37 | 0.990x | 478.95 / 476.52 | +1.40 |
| OME-Zarr | 21 | 17 | 1.058x | 106.17 / 98.05 | +0.77 |
| Report comparisons | 105 | 54 | 1.003x | 585.11 / 574.57 | +1.34 |
| Histogram worker sweep | 24 | 7 | 0.963x | 16.01 / 16.31 | +0.82 |
| Dilation worker sweep | 12 | 4 | 0.971x | 11.18 / 10.65 | -1.35 |
| Convolution worker sweep | 12 | 4 | 0.984x | 83.08 / 82.71 | +1.55 |
| Full-range UInt16 median | 3 | 3 | 1.052x | 26.49 / 25.37 | +0.97 |
| All grids | 156 | 72 | 0.996x | 721.88 / 709.61 | +1.21 |

Each time is internal read/process/write time (no write for histograms).
Speedup is the median of per-case v0.1.0/current time ratios. The sum
counts each case once and gives slower cases more influence. RSS change
is current minus release, not total allocation. The development build
used less median peak RSS in 10 of the 105 main cases. At chunk edge 256,
TIFF-to-Zarr RSS fell from 855 to 603 MiB, but one release repeat was
already 601 MiB. Zarr copy rose from 386 to 452 MiB. Three repeats and
variable peaks do not establish persistent changes in buffer ownership.

Against the same archived competitors:

| Lowest median | v0.1.0 | Current |
| --- | ---: | ---: |
| Internal | 102 | 102 |
| Wall | 103 | 102 |
| Peak RSS | 93 | 93 |
| Internal and RSS | 90 | 91 |

The release led on internal time for 82 TIFF and 20 OME-Zarr cases,
versus 81 and 21 for development. The two cases that changed hands were
256-cubed connected components and Zarr-to-TIFF at chunk edge 64.

Dilation is layout-sensitive. Current packed dilation beat release byte
dilation in two of nine main cases; current byte beat release byte in
five (median speedup 1.015x). Current byte beat current packed in all
nine. At 1024 cubed, radius 3, the medians were 2.008 s (release byte),
1.836 s (current byte), 1.957 s (current packed). Only current byte and
packed were measured in alternating order. Release runs took place
after the development campaign, so cache, I/O and thermal differences
can affect the results. The release host also includes the subsequent
TIFF filename padding fix; numerical slice ordering was used in both
runs. No timings were substituted for outliers.

## Evidence and reproduction

- [Raw release measurements and fingerprints](rust/): 621 launches,
  with the same repeat counts as the development grid.
- [Comparison](comparison.csv): all 156 case medians plus nine separate
  byte-control rows, excluded from the totals. Ratios are baseline/current.
- [Release rankings](rankings.csv) and [current rankings](../rust-20aa80f/rankings.csv):
  same 819 external measurements. No competitors were rerun.
- All 477 image-producing release launches matched the development pixel
  digests exactly. All 144 histogram launches checked for nonempty results.
  Separate untimed runs checked every bin in each of 24 configurations
  per build against the uniform ramp counts.

From the repository root with the existing prepared inputs and local package
cache, use the [report runner](../../README.md). Replace the local Zarr.NET
snapshot path as needed. The current directory below is the original
source campaign output, not the public package. No report files are replaced.

```sh
dotnet build benchmarks/StackProcessing.Benchmarks -c Release --artifacts-path tmp/lmip-20aa80f/release010 -p:ChunkProcessingMode=NuGet -p:ChunkProcessingStorageMode=NuGet -p:ZarrNetProject=$PWD/tmp/cpu26/Zarr.NET/Zarr.NET.csproj -p:NuGetAudit=false -p:EnableSigGeneration=false -p:CollectCoverage=false -m:3 -v minimal --source "$HOME/.nuget/packages"
.venv-benchmarks/bin/python -B benchmarks/tools/run_report.py --tool rust --mask-layout byte --out tmp/lmip-20aa80f/v010 --stackprocessing-dll tmp/lmip-20aa80f/release010/bin/StackProcessing.Benchmarks/release/StackProcessing.Benchmarks.dll
.venv-benchmarks/bin/python -B benchmarks/tools/compare_report.py --baseline tmp/lmip-20aa80f/v010 --current tmp/lmip-20aa80f/data --output tmp/lmip-20aa80f/comparison.csv
```

For the independent bin checks set `host` to each Release host directory
and `native` to its native asset directory (host itself for source,
`$host/runtimes/osx-arm64/native` for macOS ARM64 packages):

```sh
STACKPROCESSING_TIFF=chunkprocessing DYLD_LIBRARY_PATH="$native" dotnet fsi --lib:"$host" --exec benchmarks/tools/check_report_histogram.fsx tmp/benchmarks/input
```
