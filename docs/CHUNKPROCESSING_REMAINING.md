# What remains in the ChunkProcessing migration?

Use this page to prioritize remaining work. The [routing table](CHUNKPROCESSING.md#what-is-wired-up)
records what actually runs, the [caller audit](CHUNKFUNCTIONS_AUDIT.md) covers the direct API,
and the [binding handover](CHUNKPROCESSING_REQUIREMENTS.md) includes historical requests as
well as open ones. Check the current .NET binding before requesting a new function.

Snapshot: StackProcessing `8761ca98`, ChunkProcessing `366d8a7`.
The priorities below are recommendations, not commitments from ChunkProcessing.

## What is complete

- Rust is required and defines the numerical standard for delegated operations.
  There is no production backend switch. All 33 custom computational C++ exports
  have been retired. **TIFF and FFTW stay in lowlevel. FFT migration is on hold.**
- The five recent groups are integrated for the supported types: accumulating
  binned histograms, statistics and projections, conversions and intensity
  stretch, ordered histogram equalization, and noise. Exceptions are listed below.
- [Seventeen direct APIs](CHUNKFUNCTIONS_AUDIT.md#api-review) were retired.
  This did not retire `Chunk.Core`, its public chunk types or the remaining
  `ChunkCore.ChunkFunctions` API. Removing the assembly is not a migration goal.
- Binary morphology, TIFF RGB split/join, direct count merges, Float32
  inversion and the fused [structure tensor product](CHUNKPROCESSING.md#structure-tensor)
  now dispatch to Rust. Rebuild the local bindings before building this revision.
- Independent managed median, fixed convolution, same-type threshold
  and SIMD callback benchmarks now use [reference-only sources](../benchmarks/ReferenceKernels/).
  The public DSL routes are unchanged. See the [production audit](STACKPROCESSING_CORE_AUDIT.md#production-cleanup-audit).
- [Float32 clamp](CHUNKPROCESSING.md#float32-clamp) dispatches to Rust for
  every bound pair. The last production F# SIMD fallback is gone.

## Recommended next steps

The [first host fixes](STACKPROCESSING_CORE_AUDIT.md#host-fixes) are in place
for window coordinates and support, serial state, partial consumption,
label replay and affine output streaming. Measure temporary storage and
replay throughput for multi-slab labels. Budget data-dependent equivalences,
detector scratch and the dense pair-distance result separately; the planner
cannot infer point count from input image size.

| Order | Work | Who can act now? | Decision |
|---|---|---|---|
| 1 | Harris and Forstner | StackProcessing | Compose the delivered tensor, response and peak bindings in a rolling pipeline. |
| 2 | UInt32 and Float64 geometry | StackProcessing | [Six overloads are available](STACKPROCESSING_CORE_AUDIT.md#binding-coverage). Separate geometry dispatch from convolution. |
| 3 | Short dense 16-bit equalization | ChunkProcessing, binding improvement needed | Validate once per replay, not once per chunk. |
| 4 | Direct stats | StackProcessing, API review | Decide whether to retain reconstruction from sample variance before requesting a new merge contract. |
| 5 | Int64 and UInt64 pixels | Both projects, proposed extension | Specify individual operations, not blanket support. |

### Binary morphology

[Integrated](CHUNKPROCESSING.md#binary-passes-rgb-and-direct-count-merges).
See the [comparison with the previous SIMD stages](CHUNKPROCESSING_RESULTS.md#binary-line-pipelines).
Continue checking other architectures and larger volumes. Neither the line
table nor the pixel loops need a second host implementation.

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

The [re-audit](STACKPROCESSING_CORE_AUDIT.md#current-audit) measured
4.89 GB of allocation traffic per detector for just 64 x 64 x 16 voxels.
Prioritize shared ChunkProcessing kernels over tuning two local loops.

1. Stream Float32 planes through Gaussian smoothing at sigma, central
   differences, `OuterProduct3Into` and Gaussian smoothing at rho.
   Use [the existing tensor composition](../src/StackProcessing.Core/StackChunk.fs#L1428)
   as the starting point. Do not copy windows into contiguous arrays.
2. Check both radii (`ceil(3*scale)`), coefficients and edges. The local
   path clamps XY coordinates and pads the source in Z before smoothing.
   Zero exterior at each intermediate step is not equivalent. Test the
   physical ends independently of internal seams. Record intentional
   numerical changes separately from scheduling errors.
3. [Delegate response and strict maxima](CHUNKPROCESSING_REQUIREMENTS.md#harris-and-forstner-delivered-host-integration-pending).
   Keep three response planes; schedule enough support for both blurs,
   one derivative neighbor and one peak neighbor on each side. Preserve
   emit groups, global sample indices, order and `max(sigma,rho)` scale.
4. Compare tensor components, scores and selected points for constant,
   corner, border, tied and near-threshold cases across strides, workers
   and partial tails. Check cancellation, balanced returns, managed bytes,
   peak live buffers and throughput as depth increases. Budget all active
   tensor planes and scratch. See the [next detector requests](CHUNKPROCESSING_REQUIREMENTS.md#hessian-log-and-dog-proposed).

Studio now starts Harris at k = 0.005. For a positive semidefinite 3D
tensor, det <= trace^3 / 27, so the former 0.04 cannot give a positive
response in exact arithmetic. Explicit k values are still honored.
Before Rust detector integration, the UInt8 TIFF stacks below gave these
point counts at rho = 1.5, with zero live chunks after each run:

| Dataset | Sigma | Threshold | Stride | k = 0.04 | k = 0.005 |
|---|---:|---:|---:|---:|---:|
| objects | 3 | 0.1 | 16 | 0 | 8 |
| rotatingBoxes | 1 | 0.03 | 8 | 0 | 34 |

These are detection checks, not a quality ranking. Thresholds depend
on intensity units: scaling input by c scales the Harris response by c^6.

### DoG scheduling

Replace [whole-window scale arrays](../src/StackProcessing.Core/StackPoints.fs#L647)
with a rolling schedule **in StackProcessing**. This also covers the
current SIFT candidate stage, not descriptors or orientation.

- Choose the scale sequence and output groups. Use each Gaussian's
  support plus one Z neighbor for extrema. Retain real source halos
  across groups and pad only outside the physical stack.
- Schedule ChunkProcessing blur calls and subtraction
  `D[i] = G[i+1] - G[i]`. Reuse shared blurs. StackProcessing rents,
  retains, advances and releases all planes, including across workers.
- Supply one complete neighborhood to the [stateless selector](CHUNKPROCESSING_REQUIREMENTS.md#hessian-log-and-dog-proposed).
  Read signed scores at the returned offsets before recycling the center.
  Associate scale `sigma[i]`, restore global coordinates and emit in
  scale/Z/Y/X order within each group.
- Budget live source support, intermediates, selector indices and output
  separately. At fixed scales, stride and worker count, verify bounded
  peak storage as depth grows, partition-independent results, and balanced
  returns on completion, failure and cancellation.

## Remaining direct chunk work

See the [numerical audit](CHUNKFUNCTIONS_AUDIT.md#remaining-numerical-work)
for callers and the reasons these are not drop-in substitutions.

- **Median:** Int16 is available for contiguous volumes. Only request a
  signed 16-bit plane binding if adding streaming support. Do not copy
  a stack into a contiguous buffer for this purpose.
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
