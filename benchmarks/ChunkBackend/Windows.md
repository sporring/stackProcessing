# Borrowed planes versus packed windows

The streaming stages already borrow independently allocated planes. Would
copying each overlapping input window into one contiguous array before
the same native call repay its cost through better locality or fewer pins?

Apple M1, 22 December 2026, .NET 10 Release assemblies, ChunkProcessing
`04f8934`. Times are warm medians in milliseconds per 512 x 384 x 32
volume. Each cell gives **borrowed / packed**. Speedup is packed time
divided by borrowed time, calculated before rounding. MiB is the sum of
active pixel bytes copied into slabs per volume, not peak memory.

| Stage | 1 worker | 3 workers | Speedup (3) | MiB avoided |
|---|---:|---:|---:|---:|
| Float32 Z, 7 taps | 4.84 / 15.55 | 2.26 / 8.93 | 3.95x | 159.0 |
| Float32 convolution, 3³ | 8.95 / 13.34 | 3.47 / 5.15 | 1.48x | 70.5 |
| Float32 Gaussian XYZ, 7 taps | 14.16 / 25.41 | 6.26 / 13.22 | 2.11x | 159.0 |
| Float32 Laplacian, no smoothing | 6.59 / 11.07 | 5.06 / 6.33 | 1.25x | 70.5 |
| Float32 Sobel magnitude | 17.42 / 21.93 | 8.59 / 9.90 | 1.15x | 70.5 |
| Binary dilation, radius 3 | 5.22 / 6.67 | 3.47 / 4.05 | 1.17x | 64.1 |
| UInt8 median, 3³ | 128.76 / 128.91 | 46.65 / 46.79 | 1.00x | 17.6 |
| UInt8 median, 7³ | 223.31 / 223.49 | 81.58 / 83.16 | 1.02x | 39.8 |
| UInt16 median, 7³ | 815.98 / 897.00 | 303.73 / 332.93 | 1.10x | 79.5 |

Keep borrowing as the default. The largest gains were for light Z
stencils. The UInt8 median differences are small enough to treat as ties.
This does not compare a resident volume kernel, a rolling contiguous ring
buffer, or packing once for several outputs. It does not measure storage
I/O, or explain the median improvement in the LMIP report: both those
StackProcessing versions already borrowed the input planes.

## Standard borrowing path

The [repeat with pooled descriptors](results/windows-pooled.csv) used the
same protocol after standardizing descriptor construction. All 18 cases
again passed byte and ownership checks. At three workers, borrowed versus
packed times were 2.40 vs 10.18 ms for the Z filter, 3.85 vs 5.71 ms for
3³ convolution, and 6.57 vs 13.06 ms for Gaussian XYZ. Both arms use the
same descriptor policy within each run. These are comparisons with
per-call packing, not speedups attributable to pooling descriptors.

## Reproduction

From the repository root, after building the matching native and managed
libraries, use the directory containing the Release DLLs and native FFI:

```sh
dotnet build benchmarks/StackProcessing.Benchmarks -c Release
python3 benchmarks/ChunkBackend/window_probe.py \
  benchmarks/StackProcessing.Benchmarks/bin/Release/net10.0 windows.csv
```

The script compiles a temporary copy of the neighbouring .NET wrapper.
Only the selected input pinning sites change. In the control, each
multi-plane call rents one pooled byte array, copies the active plane
prefixes in Z order, pins once, and points the original descriptors at
the offsets. It unpins and returns the slab on exit. Singleton inputs
take the original path in both modes. The Rust binary, clipping, stages,
worker schedule and output ownership are unchanged.

The input is resident, generated with System.Random(42) per case, and
streamed by reference. An untimed pass compares every output byte and
counts copies and slab rentals. Each mode gets one further warm-up.
Eight paired trials alternate order, checking output count and chunk
balance each time. [Raw pairs](results/windows.csv) include copy counts
from verification. The figures describe one machine and shape, not a
guarantee for other data, processors or worker counts.
