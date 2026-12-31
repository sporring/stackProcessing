# StackProcessing report refresh, 30-31 December 2026

Apple M1, AC power, Low Power Mode off. StackProcessing `0d2cf16c`,
ChunkProcessing `cbe7f7f` (API 11), geotiff-rust `39e1615`, Zarr.NET
`4375831` (isolated source copy). .NET 10 Release, standard Cargo release,
fresh process per measurement, default report runtime settings. No
competitor or slow-filesystem runs. The previous report was `f3beefa`;
its baseline CSVs are in StackProcessing `0d2cf16c:benchmarks/results`,
including the [later label run](../labels-68465b7/README.md).

Use the [source preparation instructions](../../../docs/CHUNKPROCESSING_NUGET.md#source-development)
with TIFF and Zarr enabled, the [report inputs](../../README.md), and
an empty output directory. Set `build` and `out` to fresh paths. Use
`--prepare` on the first runner invocation if inputs are absent.

```sh
export ChunkProcessingMode=Source ChunkProcessingStorageMode=Files
unset CHUNKPROCESSING_LIB
build=tmp/lmip-cbe7f7f/host
out=tmp/lmip-cbe7f7f/data
dotnet build benchmarks/StackProcessing.Benchmarks -c Release --artifacts-path "$build"
.venv-benchmarks/bin/python -B benchmarks/tools/run_report.py --tool rust --out "$out" --stackprocessing-dll "$build/bin/StackProcessing.Benchmarks/release/StackProcessing.Benchmarks.dll"
.venv-benchmarks/bin/python -B benchmarks/tools/render_report.py --tool rust --out "$out" --baseline benchmarks/results
```

The measured build used a private storage staging directory and an
unchanged snapshot of the pre-refresh CSVs for rendering. The managed and
native deployment fingerprints are in [binaries.json](binaries.json).
The six report raw/summary CSV pairs live one level up. The 621 accepted
launches comprise 297 TIFF, 63 local OME-Zarr, 144 histogram, 72 dilation,
36 convolution and 9 full-range median runs. The [54 byte-mask controls](byte-control.csv)
are additional. All [141 distinct output digests](digests.csv) matched
the prior campaign after decoding, including every label and both mask
layouts. Histograms produce no image; the host checks for nonempty results.
The renderer retained 756 external TIFF rows and 63 Dask rows unchanged.

## What changed

[Comparison](comparison.csv) pairs case medians by suite, backend,
operation, type, shape and parameters. Percentages below are medians of
per-case changes, 100 times (new / previous - 1); negative means lower.
They are not ratios of total campaign durations.

| Group | Cases | Internal | Wall | Peak RSS |
|---|---:|---:|---:|---:|
| TIFF copy | 9 | +1.1% | +0.6% | -0.9% |
| TIFF threshold | 9 | -4.2% | -0.8% | -0.7% |
| TIFF convolution | 27 | -2.8% | -4.2% | -0.9% |
| TIFF median | 27 | -1.3% | -1.3% | -0.2% |
| TIFF dilation | 9 | +0.9% | -0.1% | -1.7% |
| TIFF connected components | 3 | -18.4% | -17.7% | -0.1% |
| Local OME-Zarr | 21 | +0.6% | +0.6% | +0.1% |
| Comparative grid | 105 | -1.6% | -1.6% | -0.4% |

Internal time fell in 62 cases, by more than 10% in 24, and rose by
more than 10% in nine. Peak RSS fell in 71. [Rankings](rankings.csv)
changed from 102 to 103 wins each on internal and wall time, from 93 to
92 on RSS and from 91 to 90 on both internal time and RSS. Connected
components at 256 cubed gained the internal win; UInt8 3-cubed convolution
at 512 cubed gained the wall win. Encoded copy at chunk edge 128 lost
the RSS win. The two remaining time losses are connected components
at 512 and 1024 cubed, 40.2% and 8.0% behind ITK internally.

These are separate campaigns, not matched kernel timings. In particular,
the 1024-cubed UInt8 radius-3 median time rose from 10.87 to 14.44 s
(new repeats 11.53, 14.44, 15.41 s). UInt16 radius 3 fell from 42.87
to 30.49 s on the ramp, but only from 13.02 to 12.63 s on the shorter
full-range input. The symmetric convolution kernels do not test the
revision 11 change in asymmetric tap orientation.

## Controls outside the rankings

After observing concurrent macOS media analysis at about 200% CPU,
the runner was interrupted during verification of launch 595. The
incomplete output was discarded. All three 1024-cubed three-worker
[convolution](interference-convolve.csv) and twelve four-worker
[histogram](interference-histogram.csv) observations immediately around
the event were archived as a block. After load subsided the same binary
set resumed from launch 580. All replacement repeats were used; no
individual times were selected. The dense four-worker histogram median
was 1.582 s during interference and 0.729 s on the repeat.

Encoded Zarr copy at chunk edge 256 rose from 452.0 to 715.4 MiB in
the separate report runs. This route uses Zarr.NET, not a Rust pixel
kernel. A separate [ABBA ABBA check](zarr-copy-control.csv) used the
archived [20aa80f host](../rust-20aa80f/binaries.json) and the new host,
verifying binary hashes and decoded outputs. Median RSS was 712.6 versus
715.1 MiB and internal time 0.540 versus 0.547 s. The large inter-campaign
RSS difference did not reproduce as a version effect. A preliminary
archived-host launch before CSV collection is not part of those pairs.
