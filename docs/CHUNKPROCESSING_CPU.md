# CPU integration audit, 26 December 2026

**Use the new ChunkProcessing numerics.** No compatibility kernels, runtime
version tests, SIMD, new production dependencies or additional worker pools.
The largest measured wins are integer conversion and byte statistics.
For TIFF dilation the most useful host change was avoiding a temporary
Float32 mask input. It reduced RSS much more consistently than run time.

[Build, inputs, checksums and commands](../benchmarks/ChunkBackend/CpuAudit/README.md) |
[Raw measurements and summaries](../benchmarks/ChunkBackend/results/cpu-262d89c/) |
[Binding requests](CHUNKPROCESSING_REQUIREMENTS.md#cpu-follow-up-bbe6819)

## What was measured

Apple M1 on AC, Release, serial campaign. Same StackProcessing and .NET
wrapper within each pair; clean 262d89c versus optimized working tree
(subsequently committed as bbe6819). Matched active bytes, independent
slices, scheduling, kernel parameters and storage. Three launches per
variant; alternating pair order. 492 resident launches, 126 original TIFF
launches and 54 after routing the open threshold. Complete output digests
matched within all pairs, across matched workers and both threshold paths.
Resident validation replays each case untimed; TIFF validation rereads every
output. Equality between builds checks for regressions, not correctness in
isolation. Independent fixtures remain in the test suites.

Tables show median steady milliseconds unless marked seconds. Direct =
one native operation through .NET on preallocated spans; stream = real
stages with a memory source and consuming sink, no disk. They are **not**
time per voxel or directly comparable to disk times. First call, warm-up,
GC allocations, peak live bytes, RSS, calls and paired wins are in
[resident-summary.csv](../benchmarks/ChunkBackend/results/cpu-262d89c/resident-summary.csv).
See resident.jsonl for all trials. Small differences are not evidence of
a speedup. No baseline adjusted for outliers or launch order.

| Operation | Direct old to new, 1024 squared | Stream old to new, 8 such planes | Stream speedup | Peak chunks MiB, both |
|---|---:|---:|---:|---:|
| UInt16 to UInt8 | 1.016 to 0.035 | 8.138 to 0.362 | 22.46x | 17 |
| Int16 to UInt8 | 1.011 to 0.033 | 8.210 to 0.384 | 21.37x | 17 |
| UInt8 to UInt16 | 1.009 to 0.036 | 8.111 to 0.355 | 22.87x | 10 |
| Int32 to UInt16 | 0.999 to 0.068 | 8.154 to 0.675 | 12.07x | 34 |
| Float32 to UInt8 | 0.081 to 0.081 | 0.737 to 0.725 | 1.02x | 33 |
| Float32 to UInt16 | 0.071 to 0.070 | 0.713 to 0.702 | 1.02x | 34 |
| UInt8 stats | 0.158 to 0.026 | 1.302 to 0.257 | 5.08x | 8 |
| Int8 stats | 0.157 to 0.022 | 1.311 to 0.221 | 5.92x | 8 |
| UInt16 stats | 0.149 to 0.146 | 1.256 to 1.251 | 1.00x | 16 |
| Float32 stats | 5.522 to 5.464 | 43.212 to 43.140 | 1.00x | 32 |
| Project XYZ | 0.763 to 0.764 | 6.372 to 6.198 | 1.03x | 108 |
| UInt16 to UInt8 then stats | | 9.407 to 0.575 | 16.36x | 17 |
| UInt16 stretch then UInt8 | | 9.818 to 1.959 | 5.01x | 19 |
| Float32 stretch then UInt8 | | 2.651 to 2.627 | 1.01x | 37 |

A conversion now takes about 45 microseconds per 1024 squared plane
(UInt16 to UInt8 stream). It still accounts for substantial time in the
cast-plus-stats microbenchmark. Avoid redundant conversions; don't assume
that eliminating a cast would save seconds in any arbitrary IO pipeline.
Compared to the upstream M1 operator study, direct integer cast and byte
statistics gains reproduce; its 1.23x projection gain did **not** reproduce.
The 24 MiB direct projection working set includes all six arrays. Test
smaller cache-resident planes before concluding anything about cache effects.

## Morphology and other windows

Single directional 1024 squared calls: dilation X 73.5 to 25.5 us,
erosion Y 77.1 to 23.4 us, dilation Z 69.4 to 34.9 us and diagonal
erosion 81.0 to 40.4 us. Complete streamed results below use deterministic
sparse masks (dense with holes for erosion/opening), 256 squared by 25,
one worker. Values are old/new ms; last column is the range of speedups
across the same four operations at three workers.

| Radius | Dilation | Erosion | Opening | Closing | 3 workers |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.776/0.536 | 0.869/0.560 | 1.698/1.036 | 1.686/1.144 | 1.26-1.50x |
| 2 | 1.069/0.871 | 1.262/0.945 | 2.241/1.818 | 2.298/1.824 | 1.12-1.20x |
| 3 | 2.055/1.564 | 2.314/1.518 | 4.603/3.200 | 4.444/3.192 | 1.12-1.28x |
| 5 | 3.766/2.804 | 4.198/2.699 | 7.753/5.396 | 7.833/5.542 | 1.14-1.33x |
| 9 | 4.343/3.448 | 5.075/3.484 | 9.126/7.068 | 9.488/6.996 | 1.02-1.23x |

The plan has 3, 3, 7, 13 and 13 passes respectively per erosion/dilation,
twice that for opening/closing. Whole-stage gains are smaller than isolated
line gains. At radius 3 opening made 350 calls and 350 rentals per stream.
Peak live chunk storage was 2.44 MiB serial and 3.44 MiB with three workers,
including 1.56 MiB of retained test inputs. Worker count affects scheduling
and retained outputs; more workers are not always faster.

| 512 squared by 13, independent planes | 1 worker old/new ms | 3 workers old/new ms | Peak MiB 1/3 workers |
|---|---:|---:|---:|
| UInt16 maximum | 1.383/1.225 | 0.634/0.602 | 7/8 |
| Int64 minimum | 4.558/4.088 | 2.240/2.049 | 28/32 |
| UInt64 maximum | 4.770/4.219 | 2.280/2.104 | 28/32 |
| Gradient, project | 14.816/14.954 | 10.959/10.772 | 27/29 |
| UInt16 threshold, opening r3 | 5.707/3.242 | 3.804/2.994 | 10/11.75 |

Float32 minimum **dense only**, 512 squared by four: 1.794 to 1.541 ms,
8 MiB input plus output total. No equivalent borrowed plane binding; not
a reason to assemble a slab. The gradient benchmark includes three smoothing
passes, fused gradient and projection. Its time is effectively unchanged.

## TIFF and LMIP

The main case used to apply thresholdRange 128 infinity by widening bytes,
then running a Float32 comparison. For eight resident 1024 squared slices
this took 1.680 ms versus 0.231 ms with the typed threshold on bbe6819,
16 versus 8 calls and rentals, 13 versus 9 MiB peak. The new stage chooses
the latter at construction for 8/16-bit integers when the inclusive range
contains the type maximum. Retain the rounded Float32 bound and use the
range for lower bounds above the maximum; threshold alone would admit the
maximum due to saturation. Other two-sided cases remain unchanged.

Internal seconds and median peak process RSS for the nine main cases.
Compare columns 2 and 3 for the Rust change alone **after** host routing.
The last column compares the original and new host on the optimized Rust
build, across separate campaigns. See [main](../benchmarks/ChunkBackend/results/cpu-262d89c/main-summary.csv)
and [control and worker sweep](../benchmarks/ChunkBackend/results/cpu-262d89c/tiff-summary.csv)
for wall times and all baselines.

| Cube, radius | Base s | Current s | Speedup | Current Rust RSS MiB, range to typed |
|---|---:|---:|---:|---:|
| 256, 1 | 0.369 | 0.356 | 1.04x | 68.3 to 65.8 |
| 256, 2 | 0.184 | 0.184 | 1.00x | 67.4 to 65.8 |
| 256, 3 | 0.203 | 0.196 | 1.04x | 68.3 to 66.6 |
| 512, 1 | 0.657 | 0.875 | 0.75x | 79.3 to 70.2 |
| 512, 2 | 0.583 | 0.530 | 1.10x | 79.2 to 69.9 |
| 512, 3 | 0.637 | 0.610 | 1.04x | 79.0 to 71.1 |
| 1024, 1 | 1.899 | 1.873 | 1.01x | 107.9 to 77.8 |
| 1024, 2 | 1.752 | 1.673 | 1.05x | 104.0 to 79.1 |
| 1024, 3 | 2.053 | 1.788 | 1.15x | 112.0 to 82.4 |

Be cautious with radius 1. At 512 the first variant in each pair took
0.916, 0.910, 0.875 s, the second 0.657, 0.521, 0.507 s. Current ran
first twice. The median loss is real in these data but confounded with
order, not evidence that the kernel slowed down. Don't infer a general
speedup from three launches. For publication repeat with even balanced
orders, including the first size transition, and six repeats for the worker
sweep. At 1024 radius 3, current worker sweep times were 2.644, 1.707,
1.669 and 1.708 s for 1-4 workers; the serial main measurement above is
the same computation in another run. Do not prescribe an optimum from this.

The report now lives in the separate stackProcessingReport repository.
Update the UInt8 size and complexity figures, parallel dilation time and
memory panels, IO/scaffolding discussion, aggregate distances and method
description (borrowed masks, no staging copy). Only nine of the 84 main
TIFF cases use this chain. All nine still lead the preserved external
internal-time and peak RSS medians in benchmarks/results/summary.csv.
These are historical comparisons with different implementations of the ball,
not a new head-to-head trial. Copy, typed threshold, connected components,
same-type convolution/median, histogram counting and FFT are not conversion,
byte-moments or zonohedral line benchmarks. No replacement of those data,
Zarr or external timings. No edits to the report or historical measurements.

## Delegation and next steps

StackProcessing owns data movement, lifetime and scheduling. ChunkProcessing
owns numerical operations including SIMD. No CPU-specific managed intrinsics
or size-based managed fallback found in the audited paths. Keep empty-span,
identity and ownership guards; Rust's own small-span choices are not host policy.

- ChunkScalarOps.castChunk and NativeKernels use CastInto for the 56 distinct
  pairs across signed/unsigned 8, 16, 32 and Float32/64, also for vector
  components. Same-type copies give independent ownership. Int64/UInt64
  conversions outside supported bindings still use scalar host code; do not
  generalize via Double around 2^53. Shift, clamp and inversion can still
  round-trip through Float32. The range shortcut above removes one common case.
- StackChunk.computeStats uses StatisticsOf on every active span and ordered
  Native.Merge (eight planes, 15 dispatches). Count, min, max, sum, mean,
  sample variance and standard deviation are one reduction, not seven scans.
  No sampling or reordering. Wide integer fallback and objectVolume's
  foreground count remain host loops. A checked nonzero-count reduction
  would avoid a scan in F# without changing label or mask representation.
- StackBinaryMorphology schedules Native.BinaryPlan passes with real clipped
  Z support and independent destinations. Gradient, contour and top hats
  compose those passes with forks and native logical difference. Contour's
  fullyConnected flag is ignored by the existing radius-one recipe; this
  semantic issue is separate from SIMD. No request for Rust to roll windows.
- ProjectVectorBasis uses Project3Into on Float32 components. Other projection
  reducers are different operations. Chunk.vectorCross3D still computes two
  Float64 fields in F#; Rust's Float32 field crossed with a constant isn't
  interchangeable. Vector stretch extrapolates with separate arithmetic,
  not the clamped scalar FMA operation. UInt16 maximum now joins both 64-bit
  extrema in the borrowed reflected plane stage, with a dtype-sized budget.
- Request mixed StretchInto first. For eight planes the current scalar
  stretch-cast pipelines make 16 calls and rentals. A direct Float32 to
  UInt8 destination could remove eight 4 MiB temporaries over the stream,
  **one** at a time (UInt16: eight 2 MiB temporaries). Projected pixel peak
  37 to 33 or 19 to 17 MiB including fixed inputs, not measured savings.
  Establish the desired final-store semantics explicitly; no silent fusion
  across intermediate saturation. See the separate binding requests.

## Packed masks: initial analysis

Follow-up: [packed source integration](PACKED_BINARY.md) and
[end-to-end results](../benchmarks/ChunkBackend/Packed/README.md).

Keep UInt8 0/1 externally. The upstream 1024 squared X-pass measurements
are 31.83 us byte, 6.92 us packed, 73.50 us including both conversions.
Assuming similar passes and once-only conversion cost gives an illustrative
break-even of (73.50 - 6.92)/(31.83 - 6.92) = 2.67 passes. This is **not**
a prediction for Y, Z, diagonals or IO. Don't repack for individual kernels.
Investigate threshold straight to packed, sustained opening/closing and
logical runs, decoding once at the first byte-only consumer (including
connected components or publication). Include fork retention and transition
peaks with both representations live. Short isolated filters may lose.

Use explicit word order and aligned row pitch, at least 8*ceil(width/64)
bytes per row. A 1024 squared plane falls from 1 MiB to 128 KiB before
pool rounding. Track logical width separately, mask unused tail bits after
NOT and shifts, forbid row wrap, preserve physical exterior and cross-word
carry, and borrow Z halos without stitching. Budget actual pooled capacity,
not just active bits. Future tests: widths 1, 63, 64, 65 and 1025, every
direction, uneven batches, exact byte decode, lifetime on failures/cancel.

## Verification and release

364/364 solution tests, 80/80 strict Backend subset, managed typed,
reductions, logic, spatial, integer64, kernels, planes, pointwise and long
stream checks passed. Six Rust CPU regressions and 14 allocation checks
passed from the isolated copy. The long stream processed 1.1 million
planes at seven live chunks (224 KiB capacity); all 2.2 million rentals
returned, including balanced cleanup in the separate 9-rental cancellation
case. Existing failure and ownership tests retained. Loader traces of the
test host and benchmark controls confirmed the app-local numerical binaries
and identical TIFF library for both revisions.

All 82 resident cases matched on median peak live bytes, peak chunks,
calls and rentals between Rust builds. Every trial balanced. Median RSS
differences within 0.25 MiB. Direct measured probes reported zero warmed
managed allocation. Across resident cases median managed allocation deltas
ranged from -13,424 to +592 bytes per operation (asynchronous scheduling
included). Rust allocation tests are kernel checks, not whole-process
native allocation measurements. No claim that IO or scheduling is free.

Both CPU revisions already use the post-0.1.0 Int32 convolution standard:
identity preserves 16777217 and cancellation gives 2, checked for fixed
and axis kernels. The wide stretch guard now validates Int32, UInt32 and
Float64 in Float64, including adjacent endpoints. No tolerance changes.
These are not speedups from the CPU patch. Use source mode until a matching
release is available; the public 0.1.0 pin cannot provide these semantics.
Revalidate the new package and other architectures before release.
