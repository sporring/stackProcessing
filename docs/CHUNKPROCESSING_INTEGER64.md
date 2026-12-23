# Exact Int64 and UInt64 pixels (issue #8)

Contract: StackProcessing 4a4f8930, ChunkProcessing 1b2cb73. Rebuild the
wrapper and native library together. This expands specific operations, not
the general scalar type set.

* `threshold 9007199254740993UL` preserves the integer level. Resolve
  `Native.ThresholdInto` once per stage. Floating-point levels also work
  on wide inputs, with ceiling and saturation before integer conversion.
  Bits lost in a Double argument cannot be restored. Use L/UL literals
  for large integer levels. The inclusive 0/1 byte mask plus its borrowed
  64-bit input cost nine bytes per pixel. Studio emits typed literals
  for integer levels on wide inputs.
* `equal`, `notEqual`, `less`, `lessEqual`, `greater`, `greaterEqual` use
  `CompareInto` with two same-type active spans. No signed/unsigned mixing.
* `minimumFilter3D ()` and `maximumFilter3D ()` are reflected 3x3x3
  neighborhood filters for these two types, not pairwise operations.
  Supply clipped, independently owned XY planes to `MinimumPlaneInto` or
  `MaximumPlaneInto`. `median radius` infers the input type and
  replaces the former type-specific stages. It uses `MedianRequirementsFor` and
  `MedianPlaneInto` with pooled typed scratch, zero exterior and no extension of singleton axes.
  Use the existing plane scheduler. For radius r and b workers budget
  2r+b input planes and b destinations, plus per-worker scratch and
  descriptor workspace. No contiguous halo or converted pixel buffers.
* `imageHistogram ()` retains typed keys. For exact maps or unbinned
  histograms, use `PrepareEqualization` once per enumeration, then
  `EqualizeKeysInto` once per nonempty chunk in stream order. Sorted keys,
  counts, prefix and mutable ranks use 32 bytes/key plus 8 bytes of array
  payload for the final prefix entry. Missing keys interpolate without
  consuming ranks. Exact rational evaluation and nearest-even rounding
  supersede historical Double results. Float64 left-edge models remain
  separate host operations.

Require native dispatch and exact results around 2^53 and at both limits.
Test pooled tails, source lifetime, singleton axes, uneven batches and
partition-independent replay. Do not silently substitute another algorithm.
The .NET handover excludes broad arithmetic, conversions, label capacity,
nonzero labeling, EDT and coordinate sampling. Rust/Python coverage does
not change these StackProcessing contracts.

## Consumer measurements

Run the Release [ChunkBackend](../benchmarks/ChunkBackend/Batched.fs)
command `wide` with `DOTNET_TieredCompilation=0`. These are in-memory
UInt64 stage times on macOS arm64, not TIFF or Zarr throughput. Each
case validates a plane against an integer oracle before timing repeated
planes, alternating occupied keys with gaps. Uniform counts of one let
both implementations agree exactly throughout the timed stream. The
first timed traversal follows validation; medians use nine further runs.
Includes stage enumeration, model preparation and pooled output release.

| Keys | Samples per chunk x chunks | Host median | Native median | Speedup | Output rentals, both | New native calls |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4096 x 64 | 10.371 ms | 4.333 ms | 2.39x | 64 | 65 |
| 4096 | 65536 x 8 | 42.193 ms | 15.043 ms | 2.80x | 8 | 9 |

The extra call prepares the model. Live rentals returned to baseline.
These figures do not measure total process memory or predict speedup for
every histogram. Precision tests separately cover adjacent keys above
2^53, signed endpoints, interpolation and occurrence ranks.
