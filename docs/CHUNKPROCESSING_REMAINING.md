# What remains in the ChunkProcessing migration?

Use this page to prioritize remaining work. The [routing table](CHUNKPROCESSING.md#what-is-wired-up)
records what actually runs, the [caller audit](CHUNKFUNCTIONS_AUDIT.md) covers the direct API,
and the [binding handover](CHUNKPROCESSING_REQUIREMENTS.md) includes historical requests as
well as open ones. Check the current .NET binding before requesting a new function.

Snapshot: StackProcessing `fae4b768`, ChunkProcessing `81f978d` including local changes.
The priorities below are recommendations, not commitments from ChunkProcessing.

## What is complete

- Rust is required and defines the numerical standard for delegated operations.
  There is no production backend switch. All 33 custom computational C++ exports
  have been retired. **TIFF and FFTW stay in lowlevel. FFT migration is on hold.**
- The five recent groups are integrated for the supported types: accumulating
  binned histograms, statistics and projections, conversions and intensity
  stretch, ordered histogram equalization, and noise. Exceptions are listed below.
- [Fourteen direct APIs](CHUNKFUNCTIONS_AUDIT.md#api-review) were retired.
  This did not retire `Chunk.Core`, its public chunk types or the remaining
  `ChunkCore.ChunkFunctions` API. Removing the assembly is not a migration goal.

## Recommended next steps

The [first host fixes](STACKPROCESSING_CORE_AUDIT.md#host-fixes) are in place
for window coordinates and support, serial state, partial consumption,
label replay and affine output streaming. Measure temporary storage and
replay throughput for multi-slab labels. Budget data-dependent equivalences,
detector scratch and the dense pair-distance result separately; the planner
cannot infer point count from input image size.

| Order | Work | Who can act now? | Decision |
|---|---|---|---|
| 1 | Binary morphology and RGB packing | StackProcessing, bindings available | Compare with SIMD, and test RGB round trips without changing codecs. |
| 2 | Short dense 16-bit equalization | ChunkProcessing, binding improvement needed | Validate once per replay, not once per chunk. |
| 3 | Structure tensor and keypoints | ChunkProcessing: [fused Float32 outer product](CHUNKPROCESSING_REQUIREMENTS.md#open-request-fused-float32-outer-product); StackProcessing: integration | Replace the SIMD product in `structureTensor`, then evaluate reuse in Harris and Forstner. |
| 4 | Direct threshold and merge helpers | StackProcessing, API review | Decide which contracts to keep before requesting kernels. |
| 5 | Int64 and UInt64 pixels | Both projects, proposed extension | Specify individual operations, not blanket support. |

### Binary morphology

In [StackBinaryMorphology.fs](../src/StackProcessing.Core/StackBinaryMorphology.fs),
keep the bounded queues, worker limits and intermediate rentals. Build
`Native.BinaryPlan(filter, radius)` once. For each pass, use `BinaryPass.InputRange`
to select borrowed planes and `ApplyInto` to fill the pooled destination.
Do not assemble a contiguous volume. Compound operations already delegate
their final byte difference, not the directional passes.

Compare pass outputs and complete filters with the current SIMD path. Check
direction order, signed anchors, asymmetric halos, zero exterior at each pass,
exact 0/1 masks, singleton axes and slab seams. Include radii 0 (identity),
1, 3, 5 and 32, and rejection of 33. The [earlier timings](CHUNKPROCESSING_DELEGATION.md#verification-and-limits)
used a different driver. Compare throughput and peak live bytes at equal worker
counts before retiring the host loops.

### Short dense replay

Only explicit dense Int16/UInt16 spans below 8,192 samples use the F#
[shortDense16](../src/Chunk/ChunkReplay.fs) loop. Rust prepares the prefix,
but its application call rechecks 65,536 bins each time. The map produced by
`imageHistogramDense` uses exact-key replay and does not take this path.

Request [prepared dense replay](CHUNKPROCESSING_REQUIREMENTS.md#ordered-equalization)
with safe one-time validation and work proportional to active samples per call.
Keep ordered ranks across chunks and reset them per enumeration. Test mixed
lengths around 8,192, signed offsets, zero counts, ties, rank wrap and invalid
state. Compare with the [small-span baseline](CHUNKPROCESSING_RESULTS.md#ordered-replay-and-noise)
before removing the host loop. Never concatenate chunks to amortize validation.

### Keypoint windows

[StackPoints.fs](../src/StackProcessing.Core/StackPoints.fs) materializes a
Float32 volume and six tensor arrays per Harris/Forstner window. Measure
overlapping smoothing work and temporary bytes, including allocations outside
the chunk pool. Try reusing existing Gaussian, gradient and tensor operations
before proposing response or peak-selection bindings. Keep scale, stride,
halo scheduling and global coordinates in F#. Compare scores, tie handling
and selected points across partitions. Review Hessian and DoG/SIFT separately.
A whole-array Python implementation alone does not establish a streaming .NET
contract or matching boundary conditions.

## Remaining direct chunk work

See the [numerical audit](CHUNKFUNCTIONS_AUDIT.md#remaining-numerical-work)
for callers and the reasons these are not drop-in substitutions.

- **Threshold:** the DSL already returns a Rust-computed UInt8 mask. The
  separate `thresholdNativeChunk` writes 0/1 in the input type. Review users
  of both direct stages before retiring them or asking for typed destinations.
  Do not introduce a byte temporary followed by a cast.
- **Counts:** compare `addDenseInto` and `addLeftEdgesInto` with
  `Native.MergeCounts`. The latter checks overflow before writing. Define
  aliasing, empty input, mismatched lengths/edges and failure atomicity first.
- **Statistics:** direct `addStats` reconstructs M2 from sample variance;
  streaming merges use ordered partial moments. Check empty and singleton
  inputs, large offsets, merge order and precision before sharing code.

## Proposed 64-bit pixel support

The common binding set is signed and unsigned 8/16/32-bit integers plus
Float32 and Float64. Some operations support fewer types. Rust `i64`/`u64`,
NumPy `int64`/`uint64` and .NET `Int64`/`UInt64` exist, but that does not
establish support for those pixels in a particular kernel. UInt64 counts,
offsets, seeds and object IDs are separate contracts.

1. Prioritize operations that can preserve integer values exactly: comparisons
   with typed bounds, extrema, median, sparse keys and relabeling. Avoid
   Float64 keys and dense tables indexed by the entire domain.
2. Specify rounding, saturation, overflow and accumulator precision for casts,
   statistics, binned replay, noise and filters individually. Keep existing
   F# cases until replaced. Seeded noise currently covers the eight bound types.
   Test both limits, adjacent values around 2^53 and direct integer-to-Float32
   rounding near midpoints where conversion via Float64 can change the result.
3. Treat label capacity separately. The DSL `connectedComponents` uses UInt32
   SAUF labels. The [UInt64 helper](../src/StackProcessing.Core/StackConnectedComponents.fs)
   widens the result after labeling. Supporting more labels would require
   checking local IDs, equivalence tables, global mappings and overflow,
   not simply changing the destination. Streaming object IDs are independent.

## Other candidates to investigate

| Area | Potential numerical work | What stays in StackProcessing |
|---|---|---|
| Bias correction | Masked and unmasked sufficient statistics, correction | Ordered merges, fitting policy and two-sweep replay |
| Connected objects and holes | Local labeling, face equivalences, relabeling | Cross-slab identity, connectivity, frontier retirement and ordered emission |
| Mesh and measurements | Marching cubes cells, area and voxel reductions | Global Z, spacing, seam ownership and output order |
| Registration and resampling | Matching, scoring supplied RANSAC draws, interpolation | Sampling, transform conventions, origins, bounds and scheduling |
| Complex64 and thresholds | Pointwise complex operations, Otsu/moments on compact histograms | Stream reduction and metadata; no FFT change |

Revisit [multi-plane convolution](CHUNKPROCESSING_REQUIREMENTS.md#optional-batch-experiment)
only if measured call overhead warrants it. Compare batches of 1, 2, 4 and 8
with independent destinations and partial tails, including the cost of retaining
additional inputs and outputs.

## When to close an item

StackProcessing owns the DSL, Studio, I/O, scheduling, budgeting, cancellation,
metadata, active spans, pooled storage and reference counts. ChunkProcessing
defines numerical behavior and required support, borrows input synchronously
and writes caller-owned output. Do not trade bounded streaming for repacking,
nested parallelism or unbudgeted workspace.

- Specify the contract and regression cases first. Verify actual dispatch,
  exact integer results and the agreed floating-point rules. Record intentional
  changes separately from errors.
- Test non-cubic and singleton shapes, internal boundaries, uneven tails,
  oversized rentals, multiple workers, cancellation, errors and balanced returns.
- Measure complete equivalent outputs, steady-state throughput, peak live chunk
  bytes, RSS, allocations and copies under the same scheduler. Verify matching
  managed and native builds on supported platforms or record outstanding gaps.
- Update the routing table and [results](CHUNKPROCESSING_RESULTS.md), then
  remove the completed item from this queue or document the remaining exception.
