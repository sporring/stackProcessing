# Six-connected TIFF labels, 26 December 2026

StackProcessing `6da38c0c` plus the native slab integration, ChunkProcessing
`68465b7` **plus the uncommitted slab labelling changes** (including
`bindings/dotnet/Labels.cs`). The revision by itself is insufficient.
Apple M1, .NET 10 Release, standard Cargo release build. The TIFF binary
was retained from [the previous run](../rust-20aa80f/README.md).
[Deployed binary hashes](binaries.json) identify the timed build. The
subsequent planner estimate adjustment does not affect the timed kernels;
plan selection was disabled.

| Cube | Slab | Internal s, old / new | Wall s, old / new | Peak RSS MiB, old / new |
|---:|---:|---:|---:|---:|
| 256 | 256 | 0.292 / 0.280 | 0.349 / 0.325 | 145.88 / 145.81 |
| 512 | 64 | 1.653 / 1.750 | 1.718 / 1.804 | 232.44 / 215.19 |
| 1024 | 16 | 11.668 / 11.244 | 11.913 / 11.400 | 254.73 / 219.48 |

Medians of three fresh processes per size; three workers, UInt8 ramp,
threshold 128, UInt32 output, TIFF read through publication. The old
rows are in `6da38c0c:benchmarks/results/raw.csv`. The first run was slowest
at every size. All runs are included; do not infer a consistent speedup
from these non-interleaved campaigns. At 1024 cubed the median RSS fell
13.8%, but the last 63 slab boundaries still require 3.94 GiB of spool
traffic in each direction. These low-component-count ramps do not bound
the parent workspace on fragmented masks.

Using the [report runner](../../README.md) with the prepared TIFF stacks
and a prebuilt Release host with matching development bindings:

```sh
.venv-benchmarks/bin/python -B benchmarks/tools/run_report.py --tool rust --out tmp/labels-68465b7/data --stackprocessing-dll tmp/labels-68465b7/host/bin/StackProcessing.Benchmarks/release/StackProcessing.Benchmarks.dll --suite tiff --operation connectedComponents
```

Use a fresh output directory for a new campaign. [All nine runs](tiff.csv)
matched the previous [decoded label hashes](../rust-20aa80f/digests.csv)
exactly. Merge by backend, operation, pixel type, shape, parameter and
repeat, omitting the digest column. Only nine StackProcessing rows in
`../raw.csv` and three summaries in `../summary.csv` changed. Use
`summarize_results.py` and `plot_results.py` on the merged TIFF data.
[Rankings](rankings.csv) use the unrounded medians and the unchanged local
OME-Zarr series. ITK still leads all three internal times.
