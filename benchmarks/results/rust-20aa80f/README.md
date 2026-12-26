# Rust-backed StackProcessing report run, 26 December 2026

Apple M1, AC, Low Power Mode off. StackProcessing 70d1ff57 with the benchmark
mask selector, ChunkProcessing 20aa80f, geotiff-rust 39e1615. .NET 10 Release
source mode, standard Cargo release profile (rustc 1.100.1). Build and
deployment were isolated under `tmp/lmip-20aa80f`. Numerical, TIFF and
Zarr libraries matched their builds by SHA-256. HDF5 was present but unused.
See [runner instructions](../../README.md) for reproduction. Timed invocation:

```sh
.venv-benchmarks/bin/python -B benchmarks/tools/run_report.py --tool rust --out tmp/lmip-20aa80f/data --stackprocessing-dll tmp/lmip-20aa80f/host/bin/StackProcessing.Benchmarks/release/StackProcessing.Benchmarks.dll
.venv-benchmarks/bin/python -B benchmarks/tools/render_report.py --tool rust --out tmp/lmip-20aa80f/data --baseline tmp/lmip-20aa80f/before
```

The renderer used a snapshot of the pre-refresh CSVs from 70d1ff57 as
`--baseline`. Without that snapshot, the current result directory also
contains the unchanged external data. For a fresh build substitute its
DLL and a new output directory. Machine-specific temporary output paths
in the raw commands are launch records, not required inputs.

621 Rust-backed report launches plus 54 alternating byte controls. All
completed. The six main raw CSVs and corresponding summaries live one
directory up. No external participant ran: 756 TIFF and 63 OME-Zarr raw
competitor rows were retained. See rankings.csv for per-case unrounded
medians (seconds or KiB) and relative gaps. Out of 105 comparisons,
StackProcessing led 102 on internal time, 102 on wall time, 93 on peak
RSS and 91 on both internal time and peak RSS. ITK led all three
connected-component cases on internal time.

| Side | Radius | Byte seconds | Packed seconds | Byte MiB | Packed MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 1 | 0.199 | 0.208 | 66.7 | 67.0 |
| 256 | 2 | 0.198 | 0.206 | 66.7 | 66.9 |
| 256 | 3 | 0.204 | 0.217 | 67.6 | 67.6 |
| 512 | 1 | 0.537 | 0.616 | 69.4 | 71.0 |
| 512 | 2 | 0.596 | 0.617 | 70.8 | 70.7 |
| 512 | 3 | 0.604 | 0.618 | 70.8 | 70.4 |
| 1024 | 1 | 1.385 | 1.716 | 79.1 | 78.9 |
| 1024 | 2 | 1.603 | 1.713 | 79.1 | 79.6 |
| 1024 | 3 | 1.836 | 1.957 | 82.8 | 79.3 |

Median internal time and median peak process RSS for the complete
single-worker dilation pipeline. The timed commands include byte TIFF
input, thresholdRange, packing (packed runs only), line passes, unpacking
and byte TIFF output. Six launches per layout per case. The controls in
byte-control.csv are excluded from the rankings. No claim about isolated
kernels or longer mask pipelines follows from this comparison.

digests.csv records SHA-256 over decoded pixels in numerical Z order.
All repeats matched, including packed versus byte masks and every worker
count. Histogram reductions have no image output; the host checks for a
nonempty result. All connected-component stacks matched the prior
canonical label hashes. Both format conversions matched copies of their
respective inputs, and Zarr outputs agreed across all three chunk sizes.

The timed host predates the filename padding correction. Separate checks
on the rebuilt host reproduced the measured hashes at 1024 cubed for
all three packed radii and Zarr-to-TIFF at chunk edge 128, with filenames
image_0000.tiff through image_1023.tiff. Recreating the older CPU audit's
three-digit-minimum alphabetical traversal reproduced its different
1024-cubed hashes exactly. The new filenames restore numerical order for
alphabetical consumers. Timing was not spliced across builds.
