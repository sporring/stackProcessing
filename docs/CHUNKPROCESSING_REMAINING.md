# What remains in the ChunkProcessing migration?

Use this page to prioritize remaining work. The [routing table](CHUNKPROCESSING.md#what-is-wired-up)
records what actually runs, the [caller audit](CHUNKFUNCTIONS_AUDIT.md) covers the direct API,
and the [binding handover](CHUNKPROCESSING_REQUIREMENTS.md) includes historical requests as
well as open ones. Check the current .NET binding before requesting a new function.

## Storage follow-up

[Native I/O](CHUNKPROCESSING_STORAGE.md) uses ChunkProcessing 78da364 for
rank-3 HDF5 pixels and, by default, supported local scalar Zarr blocks,
slices and thick chunks. Keep Zarr.NET for OME metadata, unsupported
profiles, encoded passthrough and complex/FFT storage. Before retiring
Zarr.NET, replace these capabilities and validate the metadata round trip.
The [tile scheduling trial](../benchmarks/ZarrPathBench/README.md#tile-scheduling)
uses ChunkProcessing 761d2b3. Native plane paths now schedule independent
XY keys. Remaining work includes accounting for simultaneous live buffers
and codec workspace across stages, especially for split layers. Compare
storage-aligned HDF5 slab reads versus single frames on compressed
detector files, test crash recovery on target filesystems,
and repeat the [block trial](../benchmarks/ZarrPathBench/README.md) on Linux
and Windows. The managed missing-key path still needs nonzero-fill handling.

## Audit snapshot

StackProcessing `chunkProcessingBackend` after `fa4ee514`, ChunkProcessing
`main` at `1ac3f94`. The counts below predate the
[FFT retirement and tensor/replay update](CHUNKPROCESSING_NUMERICS.md)
with `a6a1ef9` and [issue #8](CHUNKPROCESSING_INTEGER64.md) with `1b2cb73`.
**StackProcessing owns data movement, lifetime
and scheduling. ChunkProcessing owns numerical operations, including SIMD.**

- The [Release call-site audit](STACKPROCESSING_CORE_AUDIT.md#binding-coverage)
  found **57 of 68 method families and 230 of 302 signatures** in use.
  All ten rolling detector additions and all 24 geometry signatures are
  referenced. The remaining 72 comprise 56 in unused families and 16
  convenience overloads of operations using caller workspace.
  These counts do not measure throughput
  or the fraction of computation migrated.
- The [direct caller inventory](CHUNKFUNCTIONS_AUDIT.md#current-callers)
  found 62 production entry points and 56 helpers among 155 bindings.
  Rolling detectors now use `castChunkToFloat32`. The other 37 bindings
  all have local test, benchmark or sibling callers. No further deletion
  is justified solely by the counts.
- Reran the sequenced Release StackProcessing suite: **185/185 passed**.
  See [detector results](CHUNKPROCESSING_RESULTS.md#rolling-detectors)
  for numerical differences, memory measurements and platform limits.

## What is complete

- Rust is required and defines the numerical standard for delegated operations.
  There is no backend switch. The 33 custom C++ kernel exports and
  21 FFTW exports are retired. The production library no longer ships `lowlevel`.
  The optional [ChunkProcessing TIFF binding](../benchmarks/TiffPathBench/CHUNKPROCESSING.md)
  now handles scalar strips and new outputs. Keep BitMiracle as default;
  recheck large reads, exclusive writer cost, Deflate after the fork update,
  and cross-platform deployment. The [file-backed read-into trial](../benchmarks/TiffPathBench/READ_INTO.md)
  eliminated the adapter copy without the [mapped reader's](../benchmarks/TiffPathBench/README.md)
  multipage RSS growth in this test. Prefer the borrowed API for further
  scalar trials; large-stack and write-pipeline timings varied by run.
  Keep TIFF I/O here and preserve the
  [buffer and streaming contract](../notes/NativeTiffLowLevelNotes.md).
  [FFT](FFT_INTEGRATION.md) uses Rust. Repeat on Linux and Windows,
  profile larger-than-memory Zarr jobs and budget scratch and plan tables
  separately from chunk payloads.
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
- [Geometry](CHUNKPROCESSING_RESULTS.md#geometry-and-phase-follow-up)
  now uses UInt32 and Float64 directly for resampling, resize and Euler
  transforms. All eight scalar types are covered. Fixed and axis convolution
  include UInt32 via the generic window binding (seven types total).
- The [phase approximation](#phase-approximation) uses the rolling detector
  scheduler. No managed Double volume detector remains.

## Recommended next steps

The [first host fixes](STACKPROCESSING_CORE_AUDIT.md#host-fixes) are in place
for window coordinates and support, serial state, partial consumption,
label replay and affine output streaming. Measure temporary storage and
replay throughput for multi-slab labels. Budget equivalences, variable-length point lists
and dense pair-distance results separately from fixed scratch storage.

### Batched eigensystems and prepared dense replay

[Integrated](CHUNKPROCESSING_NUMERICS.md). All three Float32 tensor
stages now call Rust once per chunk. Explicit dense Int8/UInt8/Int16/UInt16
replay uses a checked prefix for all span sizes. The exact-key map from
`imageHistogramDense` remains distinct. No open binding request for these
two groups. Direct statistics and exact 64-bit support are separate decisions.

### Binary morphology

[Integrated](CHUNKPROCESSING.md#binary-passes-rgb-and-direct-count-merges).
See the [comparison with the previous SIMD stages](CHUNKPROCESSING_RESULTS.md#binary-line-pipelines).
Continue checking other architectures and larger volumes. Neither the line
table nor the pixel loops need a second host implementation.

### Keypoint windows

[Integrated](CHUNKPROCESSING.md#rolling-keypoints): Harris, Forstner,
LoG, Hessian and DoG (including SIFT candidates). See [measurements and
selection changes](CHUNKPROCESSING_RESULTS.md#rolling-detectors).
Peak active chunk bytes stayed constant at depths 16, 32 and 128 for fixed settings. This does not bound emitted
points or total RSS. Each stream advances sequentially; concurrent
enumerations were tested, not multi-worker acceleration within a stream.
Repeat on Windows and Linux and with representative scientific data.

On the four Float32 fixtures LoG and DoG retained all 17 and 51 selected
points respectively, in order. Near a strict threshold the Float32 scores
can change selection. Hessian Blob moved one symmetric peak from X=4 to
X=5. Keep these cases as numerical regressions, not reasons to loosen ties.

Studio now starts Harris at k = 0.005. For a positive semidefinite 3D
tensor, det <= trace^3 / 27, so the former 0.04 cannot give a positive
response in exact arithmetic. Explicit k values are still honored.
UInt8 TIFF checks at rho = 1.5 and k = 0.005:

| Dataset | Sigma | Threshold | Stride | Before | Rolling |
|---|---:|---:|---:|---:|---:|
| objects | 3 | 0.1 | 16 | 8 | 9 |
| rotatingBoxes | 1 | 0.03 | 8 | 34 | 34 |

The additional point in `objects` was (7,6,7), also at strides 1, 7 and 64.
These are detection checks, not a quality ranking. Thresholds depend
on intensity units: scaling input by c scales the Harris response by c^6.

### DoG scheduling

The [rolling schedule](../src/StackProcessing.Core/StackKeypoints.fs#L159)
is implemented **in StackProcessing**. This also covers the
current SIFT candidate stage, not descriptors or orientation.

- Choose the scale sequence and output groups. Use each Gaussian's
  support plus one Z neighbor for extrema. Retain real source halos
  across groups and pad only outside the physical stack.
- Schedule ChunkProcessing blur calls and subtraction
  `D[i] = G[i+1] - G[i]`. Reuse shared blurs. StackProcessing rents,
  retains, advances and releases the planes across output groups.
- Supply one complete neighborhood to the [stateless selector](CHUNKPROCESSING_REQUIREMENTS.md#hessian-log-and-dog-integrated).
  Read signed scores at the returned offsets before recycling the center.
  Associate scale `sigma[i]`, restore global coordinates and emit in
  scale/Z/Y/X order within each group.
- For Gaussian radii `r[i]` and maximum `R`, keep `R + r[i] + 1` planes
  per scale to align the Z positions. Add two shared blur planes and
  three planes per difference scale, plus XY scratch, padding, selector
  indices and point groups. Plane storage depends on scale count and
  radii, not total depth. Check returns on completion, failure and cancellation.

### Phase approximation

[Integrated](../src/StackProcessing.Core/StackPoints.fs#L440) with existing
plane bindings. This preserves `abs(Laplacian) / (gradient magnitude + 1e-6)`,
not a standard phase congruency algorithm. The [Float32 comparison](CHUNKPROCESSING_RESULTS.md#geometry-and-phase-follow-up)
matched all selected coordinates on four fixtures. Recheck near-zero
gradients on representative inputs before considering any fusion. No
phase-specific binding is required. A new definition is a separate decision.

## Remaining direct chunk work

See the [numerical audit](CHUNKFUNCTIONS_AUDIT.md#remaining-numerical-work)
for callers and the reasons these are not drop-in substitutions.

- **Median:** streaming Int16 and the other previously missing types now
  use `MedianWindowInto` without stacking. No additional binding needed.
- **Statistics:** direct `addStats` reconstructs M2 from sample variance;
  streaming merges use ordered partial moments. Check empty and singleton
  inputs, large offsets, merge order and precision before sharing code.

## 64-bit pixel support

[Issue #8 integrated](CHUNKPROCESSING_INTEGER64.md): inclusive threshold,
six pairwise relations, reflected local extrema, median and exact sparse
equalization. These additions do not widen the general eight-type gate.

1. Nonzero labeling, EDT and coordinate sampling have Rust/Python
   implementations, not new .NET plane bindings. Keep the existing host
   contracts and streaming label joins. Relabeling is separate.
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

The [module audit](STACKPROCESSING_CORE_AUDIT.md#delegation-by-module)
details the call paths. These are candidates for profiling, not measured
bottlenecks. A Rust implementation alone does not establish a usable .NET
binding or equivalent behavior.

| Area | Remaining work or mismatch | Keep in StackProcessing |
|---|---|---|
| Pointwise and vector math | Generic cases still run in F#. Spatial min/max is not pairwise min/max. Two-field XYZ cross is native for both floats. | Type dispatch, vector layout and plane lifetime |
| Range, shift and clamp | Ranges covering the type maximum on 8/16-bit integers now use a typed threshold. Other non-Float32 paths use Float32 temporaries. Specify precision around 2^24 before fusing. Vector stretch extrapolates; scalar stretch clamps. | Active spans and destinations |
| Bias correction | Avoid per-pixel basis allocations with masked/unmasked normal equations and correction into a supplied slice. | Ordered merges, fitting policy and two-sweep replay |
| Connected objects and holes | Dense Rust labeling cannot replace a streaming frontier. Investigate local labeling, face equivalences and relabeling on borrowed planes. | Cross-slab identity, frontier retirement, boundary protection and ordered emission |
| Mesh and measurements | Avoid copying each plane pair. Preserve the six-tetrahedra split and winding; support bounded output or just area. Voxel counting must reject bytes other than 0 and 1. | Global Z, spacing, seam ownership and output order |
| Registration and resampling | Rust matching, slice shift and affine sampling need suitable .NET bindings. Check ties, sign, origins and independent input planes. | Draws, iteration, transform conventions, bounds and scheduling |
| Complex64 | Check .NET support for complex component operations and layout. Otsu and moments already use the Rust histogram queries. | FFT plan lifetime |

The [thick-owner trial](../benchmarks/ChunkBackend/Fields.md) found no
consistent benefit in batching Float32 convolution. Keep plane scheduling.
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
