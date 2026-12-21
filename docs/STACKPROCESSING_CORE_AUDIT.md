# StackProcessing.Core audit

## Detector migration

The [rolling detectors](CHUNKPROCESSING.md#rolling-keypoints) supersede the
Harris, Forstner, Hessian, LoG and DoG implementation findings below.
[Follow-up measurements](CHUNKPROCESSING_RESULTS.md#rolling-detectors)
distinguish pooled peak bytes from allocation traffic. The [phase approximation](CHUNKPROCESSING_RESULTS.md#geometry-and-phase-follow-up)
now shares that scheduler and the last managed detector volumes are gone.

## Current audit

StackProcessing after `fa4ee514`, ChunkProcessing `1ac3f94`. Rechecked 21 Core
source files (15,308 lines), including `StackKeypoints.fs`, and the three
production assemblies below. Reran the sequenced Release suite: 185/185
passed. The [remaining work](CHUNKPROCESSING_REMAINING.md#recommended-next-steps)
now separates host dispatch from new binding requests. See the updated
[binding coverage](#binding-coverage) and [direct callers](CHUNKFUNCTIONS_AUDIT.md#current-callers).

## Historical detector baseline

StackProcessing `8761ca98`, ChunkProcessing `83bbf98` including local changes.
Follow-up: `366d8a7` changed morphology and numerical policy, not the .NET
bindings or detector kernels. The tests below use the original build.
Audited the 20 Core files and the Release call sites in `Chunk.Core`,
`StackProcessing.Core` and `StackProcessing`. The sequenced Release
StackProcessing tests passed again (169/169). No production code was changed.

### Harris and Forstner before migration

At the audit revision Harris and Forstner each implemented
the same Float32 tensor calculation in F#. Neither uses the existing
[streaming structure tensor](../src/StackProcessing.Core/StackChunk.fs#L1428).
They differ only at the response calculation. These are numerical kernels,
not scheduling logic.

Measured on macOS arm64, .NET 10 Release assemblies, using FSI to apply
each built stage to zero-filled UInt8 slices and drain every point set.
Parameters: sigma 3, rho 1.5, threshold 0.1, stride 16, Harris k 0.04.
Warm up at 8 x 8 x 16, then measure twice at depth 16 (second result shown)
and once at 32. Reset chunk counters before each run.

| Detector | 64 x 64 x 16 managed bytes | 64 x 64 x 32 managed bytes | Peak live chunk bytes | Final live chunks |
| --- | ---: | ---: | ---: | ---: |
| Harris | 4,888,009,352 | 9,775,308,504 | 196,608 | 0 |
| Forstner | 4,888,006,464 | 9,775,311,352 | 196,608 | 0 |

These are **cumulative allocations, not resident memory**. The process-wide
`GC.GetTotalAllocatedBytes(true)` delta includes source and async overhead.
No points were found. The [window cost](../src/StackProcessing.Core/StackCore.fs#L570)
and pool counters cannot capture this managed work:

- A full window has 16 output planes and 16 halo planes on each side.
  It allocates 29 Float32 volumes (input, seven three-pass blurs, six
  products, response), 21.75 MiB of payload in total, not all live together.
- Each full window makes 51,314,688 calls to the generic
  coordinate clamp
  across smoothing and central differences. Release IL uses generic
  comparisons. This is unrelated to the Rust pixel clamp.
- Isolated the former Float32 blur
  in optimized FSI, sigma 3, 16 x 16 x 48, values `x + 23*y + 7*z`.
  Warmed both variants, then measured one call with
  `GC.GetAllocatedBytesForCurrentThread()`. Specializing just the coordinate
  helper to `int` reduced 63,516,920 bytes to 147,704 with bit-identical
  output. This identifies a major source of traffic, not a measured
  end-to-end speedup. Input conversion also boxes pixels.

**Implemented since this baseline:** one shared, streaming tensor calculation using ChunkProcessing
axis smoothing, gradient and `OuterProduct3Into`, then integration smoothing
of the six components. Rust also computes responses and selects strict peaks.
StackProcessing owns buffers, support, stride, emission and global indices.
See the [migration criteria](CHUNKPROCESSING_REMAINING.md#keypoint-windows).
Avoid investing in two optimized F# detectors.

## Binding coverage

Matched distinct Release method references in `Chunk.Core`,
`StackProcessing.Core` and `StackProcessing` to
public non-special methods on the .NET wrapper's `Native` and `BinaryPass`.
The Release wrapper built from `0fffbca` has the same audited public
signatures as `1ac3f94`. Count families by declaring type and method name.
**57 of 68 families, 230 of 302 signatures** are referenced, up from
51 of 62 and 214 of 292. The six new families plan Gaussian and tensor
support, compute tensor and Hessian responses, and select spatial maxima
and scale extrema. Four additional signatures cover boundary options
for axis convolution, gradient, Hessian and Laplacian. Six more add
UInt32 and Float64 geometry. This
is static linkage, not execution frequency or a percentage of work migrated.
No explicit SIMD types appeared in those assemblies. The 21 P/Invoke
declarations in Chunk.Core target lowlevel (TIFF and FFTW).

- **Integrated:** `Resample2DInto`, `ResizePairInto` and `Euler2DInto`
  each use all eight scalar overloads. The [geometry gate](../src/StackProcessing.Core/KernelBackend.fs#L54)
  is independent of convolution. [Tests](CHUNKPROCESSING_RESULTS.md#geometry-and-phase-follow-up)
  cover identity, fractional transforms, borders, ties, precision,
  metadata and pool balance.
- The partially used families are plane convolution, axis convolution
  and plane median. The host uses workspace overloads; the other 6, 6 and 4
  signatures respectively are convenience alternatives.
- The 11 unused families (56 signatures) include alternatives to extended clamp, accumulating
  histograms and shape-aware median planning; whole-volume operations;
  spatial min/max; and RGB table mapping. They do not imply missing
  streaming equivalents. In particular grayscale morphology is not a
  replacement for directional binary passes.

## Production cleanup audit

Rechecked after StackProcessing `36d54f54` against ChunkProcessing
`83bbf98`. Since `021b75a9` the 20 compiled Core files fell from 19,328
to 15,697 lines. Across Core and Chunk.Core the net reduction was
3,821 lines. This measures production source, not a
runtime speedup.

- [Reference kernels](../benchmarks/ReferenceKernels/) are linked into the
  benchmark executable; tests link the three files they use. Neither
  production project compiles them. Direct users of the removed low-level
  names must migrate; the public StackProcessing DSL has not changed.
- The production scan for F#/C# `Vector<T>`, `Vector.*`, fixed-width
  vectors and hardware intrinsics found no remaining explicit SIMD.
  [Float32 clamp](CHUNKPROCESSING.md#float32-clamp) now uses Rust for
  all bounds. This scan does not detect automatic compiler vectorization.
- Removed unused private helpers for vector unpacking, cost and storage
  handling, binary labels, bias evaluation and serial registration. A
  single-occurrence scan of private lets still flags six TIFF helpers
  and one FFT cost helper. Those subsystems were left alone. This is
  a candidate list, not proof of dead code.
- Release builds of StackProcessing.Tests and StackProcessing.Benchmarks
  passed with zero warnings and errors. The sequenced Expecto runner
  passed 169/169 tests, none ignored. The two new clamp regressions
  first failed on the old fallback: no native dispatch and no rejection
  of a short input. Existing assertions are preserved. No cross-platform
  run or new timing comparison was performed.

## Original baseline

The following host findings and measurements are historical regression
cases. The delegation tables below have been updated for this cleanup.

Scope: StackProcessing `fae4b768` on `chunkProcessingBackend`, ChunkProcessing
`81f978d` including local changes. Reviewed all 20 F# files compiled by
[StackProcessing.Core.fsproj](../src/StackProcessing.Core/StackProcessing.Core.fsproj)
(19,918 lines), the [public DSL](../src/StackProcessing/StackProcessing.fs),
direct chunk calls, compiled test sources, benchmarks, Rust modules and
`bindings/dotnet`. This is a source audit with focused stage probes, not a
performance comparison. See also the
[direct API audit](CHUNKFUNCTIONS_AUDIT.md), [routing table](CHUNKPROCESSING.md#what-is-wired-up)
and [prioritized backlog](CHUNKPROCESSING_REMAINING.md).

## Host fixes

- [Keypoints](../src/StackProcessing.Core/StackPoints.fs) use the emitting
  plane's XYZ index, or the zero-based stream ordinal for unindexed Z.
  Harris and Forstner now include both smoothing radii, the derivative and
  the peak neighborhood. This increases overlap; it does not eliminate
  repeated smoothing. The tests compare exact point lists against one large
  window, not an independent reference implementation of the detectors.
- [Mesh](../src/StackProcessing.Core/StackMesh.fs) uses the same fallback
  ordinals and pads at the first Z minus one and last Z plus one. Both
  stages use StackCore's resource-aware window collector, with batch size
  one and the original window profile for scheduling.
- [Serial estimation](../src/StackProcessing.Core/StackSerialSections.fs)
  owns its predecessor per enumeration. Finalization releases the last
  reference. The choice of registration method is unchanged.
- [Binary line passes](../src/StackProcessing.Core/StackBinaryMorphology.fs)
  release unconsumed results in the current batch. The subsequent binary
  migration also eliminated padded plane rentals.
- [Affine resampling](../src/StackProcessing.Core/StackAffineResampler.fs)
  still needs random access to the full input but generates one output
  plane per pull. The eight-slice identity regression caps live rentals at
  nine with an immediately releasing consumer. The list API still returns
  a complete list.
- [Connected components](../src/StackProcessing.Core/StackConnectedComponents.fs)
  keeps one completed slab while labeling the next. Parallel workers borrow
  inputs. The host stitches adjacent faces and assigns final compact IDs in
  scan order after EOF. The serial helper uses eight-plane slabs. A single
  slab requires no file. For depth D and slab size S, earlier slabs use
  `4 * W * H * S * floor((D-1)/S)` temporary bytes for D > 0, excluding
  filesystem overhead. Only active bytes are written. A private, delete-on-close
  file in the system temp directory is disposed on completion, failure or
  early stop. Ensure the directory is writable and has space. I/O errors
  propagate; there is no fallback to buffering the volume in RAM.

The labeling estimate covers up to `9 * W * H * S` active plane bytes
(one byte input and two UInt32 slabs), not downstream retention, pool
rounding, stream buffering, offsets or union-find and compact maps. The
latter still scale with provisional labels. Check disk throughput before
assuming that smaller slabs improve performance. Managed detector scratch
and the dense pair-distance result remain outside reliable plan budgeting.
Input slice size does not tell the planner how many points will be detected.

## Confirmed findings

### 1. Keypoint coordinates and support depend on stride

At the original baseline, LoG, phase, Float32 detectors and DoG stored the array index
`z`. [EmitRange](../src/SlimPipeline/SlimPipeline.fs#L633) selects which
window elements to emit; it is not an absolute position. The returned
`PointSet` carries no window origin. The DSL forwards these results directly.
SIFT uses the DoG implementation.

On 18 indexed 9 x 9 byte planes, with only two center impulses of 255 at
Z=3 and 13, `logBlobKeypoints<uint8> 0.5 1.0 stride` returned:

| Stride | Reported center Z values | Expected stack Z |
|---:|---|---|
| 1 | 4, 4 | 3, 13 |
| 4 | 7, 5 | 3, 13 |
| 18 | 7, 17 | 3, 13 |

There is a second problem even after correcting the origin. On 36 byte planes
of 16 x 16 (`Random(z).NextBytes` on each active span), Forstner with
sigma=rho=1 and threshold 0 returned **35 points at stride 1 versus 36 at
stride 36**. After subtracting pad 5 and adding the window start, all 35
shared positions differed in score. At (1,5,18): 714.4818115 vs 713.5880127.

At that revision Harris and Forstner used
`ceil(3 * max(sigma,rho)) + 2` padding. Their actual dependency chain is
initial Gaussian, central difference, integration Gaussian and a 3-wide
peak test. For a self-contained interior window the required radius is
`ceil(3*sigma) + 1 + ceil(3*rho) + 1`, i.e. 8, not 5 in this example.
Clamping at an internal window edge can change the answer. This is not
a tolerance adjustment or a change introduced by Rust.

**Acceptance:** determine the coordinate convention for indexed, cropped,
strided and unindexed input. Use the actual emitting slice's origin when
appropriate, otherwise track a logical offset per enumeration. Test nonzero
origins, late impulses, unequal scales, ties and short tails against an
independent full-stack reference. Check coordinates, scores and multiplicity.
Prefer streaming each pass once over increasing every overlapping window.

### 2. Serial registration retains state across runs

[serialEstTransChunk](../src/StackProcessing.Core/StackSerialSections.fs)
captures `previous` and `sliceIndex` outside enumeration. Each new slice
releases its predecessor but the last extra reference is never released.
Building and draining the same stage twice over three slices produced
ordinals **0,1,2 then 3,4,5**. After releasing all returned chunks, one
81-byte input was still live after each run. The second run also starts
against the previous run's last image. The method and scale arguments are
ignored: the implementation searches sampled SSD translations.

**Acceptance:** initialize state per enumeration, release the last retained
owner in a finalizer on success, error or disposal, and test two runs plus
interleaved consumers. Each run must start at zero with identity. Decide
which method names are supported separately from any numerical migration.

### 3. Early termination leaves pooled chunks outstanding

Each row is a separate stage probe with a lazy 9 x 9 byte source. Stop with
`AsyncSeq.take 1` on the stage output. Release every received chunk; point
and triangle sets have no chunk ownership. Counts are outstanding logical
rentals from `ChunkStats`, not GC heap size, pool bucket sizes or RSS.

| Stage | Depth | Live after stop | Active bytes | Likely retained owners |
|---|---:|---:|---:|---|
| [Slab labeling](../src/StackProcessing.Core/StackConnectedComponents.fs), window 4, workers 2 | 8 | 7 | 2,268 | Unsent UInt32 labels |
| [Affine](../src/StackProcessing.Core/StackAffineResampler.fs#L241), identity, same shape | 8 | 7 | 567 | Unsent outputs, inputs released |
| LoG, sigma 0.5, stride 1 | 18 | 8 | 648 | Remaining window incl. padding |
| [Mesh](../src/StackProcessing.Core/StackMesh.fs#L166), level 127.5 | 8 | 2 | 162 | Overlap and prefetched input |
| [Dilation](../src/StackProcessing.Core/StackBinaryMorphology.fs#L522), radius 3, batch 3 | 8 | 5 | 405 | Computed but unsent batch results across passes |
| Same dilation, serial | 8 | 0 | 0 | Control |

Full drains of slab labeling, affine, LoG and batched dilation returned to
zero. These are **early disposal** results, not tests of every exception or
cancellation path. The dilation probe uses the lower-level parallel stage;
[plain DSL dilation](../src/StackProcessing/StackProcessing.fs#L836) is serial.

**Acceptance:** track pending input and output ownership per enumeration,
transfer before yielding and release only untransferred owners on disposal.
Use [parallelCollectPlanes](../src/StackProcessing.Core/StackCore.fs#L420)
and [parallelCollectWithResourceWindow](../src/StackProcessing.Core/StackCore.fs#L476)
as patterns where their contracts fit. Do not put chunk semantics into
SlimPipeline. Test first output, mid-batch, tail, upstream failure and
worker failure, including a consumer retaining the handed-off result.

### 4. A slab parameter does not bound total memory

- [connectedComponents](../src/StackProcessing.Core/StackConnectedComponents.fs)
  bounds local work but stores **all** slabs before final stitching. At
  depths 8 and 32 the first output required 8 and 32 reads respectively,
  with that many live label planes. Budget at least `4 * W * H * D` bytes
  for labels plus equivalences, input and scratch. The stitch stage's
  `Reduce id` estimate does not express this. Global final labels may be
  merged by a later bridge: use an explicit resident budget or spool
  provisional labels and replay a checked mapping. Do not emit premature
  final IDs or replace this API silently with object batches.
- [resampleAffine](../src/StackProcessing.Core/StackAffineResampler.fs#L225)
  budgets both volumes and builds both before yielding. The eight-slice
  identity probe peaked at 16 chunks. Compute one destination at a time
  first. Keeping only required source slices needs a monotone-access proof
  or a seekable/spooled source for arbitrary transforms. The separate
  `resize` pair stage is not this path.
- [pointPairDistances](../src/StackProcessing.Core/StackPoints.fs#L281)
  retains points and builds a dense N x N Double matrix, then vectorizes it.
  The reducer declares zero bytes. The matrix alone needs `8*N*N` bytes;
  budget the returned representation too. A faster kernel cannot make a
  dense output subquadratic.

## Delegation by module

**Available** means a public .NET method exists, not that it is faster.
**Rust only** means a related Rust implementation was found, but no matching
public .NET method. **Proposed** means a new contract, not a binding request
already agreed with ChunkProcessing. Keep lifetime, active lengths, ordering,
geometry metadata, scratch budgets and parallelism on the host in all cases.

### Existing bindings and reference paths

| Module | Assessment and action |
|---|---|
| [StackBinaryMorphology](../src/StackProcessing.Core/StackBinaryMorphology.fs) | **Integrated:** Rust plans and applies each line; the host supplies real planes, schedules workers and releases chunks. [Measurements](CHUNKPROCESSING_RESULTS.md#binary-line-pipelines). |
| [StackIO](../src/StackProcessing.Core/StackIO.fs) | **Integrated:** RGB TIFF reads and vector writes use `SplitRgbInto` and `JoinRgbInto`. Packed passthrough, codecs, Zarr, HDF, sampling and spectral layout stay here. |
| [StackConvolve](../src/StackProcessing.Core/StackConvolve.fs) | Fixed, axis, Gaussian, box, finite difference and directional Sobel arithmetic use Rust. Validate odd, positive dimensions and flatten XYZ weights once; no managed tap plan is built. Serial and parallel F# comparisons are in [ReferenceConvolve](../benchmarks/ReferenceKernels/ReferenceConvolve.fs). |
| [StackMedian](../src/StackProcessing.Core/StackMedian.fs) | All four DSL medians use Rust on borrowed planes. The 17 PH, nth-element, quickselect and sort stages now live in [ReferenceMedian](../benchmarks/ReferenceKernels/ReferenceMedian.fs). Keep the independent total-order and singleton tests. |
| [KernelBackend](../src/StackProcessing.Core/KernelBackend.fs#L19) | Keep dispatch checks, errors, counter snapshots and typed adapters. Share direct kernels with [NativeKernels](../src/Chunk/NativeKernels.fs). Require a native call delta in isolated tests of new routes. No second backend selector. |

Int16 median **exists** in Rust and .NET for resident volumes:
`Volumes.g.cs` has `MedianInto(... ReadOnlySpan<short> ...)`. The separate
`Median.cs` plane API accepts byte, ushort, int and float only. An Int16
streaming stage would need a matching `MedianPlaneInto` overload and ABI,
not an assembled volume. There is no existing Int16 DSL stage to replace.

The old same-type and scalar threshold stages live in
[ReferenceThreshold](../benchmarks/ReferenceKernels/ReferenceThreshold.fs);
production threshold returns a Rust-computed byte mask. Both SIMD callbacks
are [benchmark-only](../benchmarks/ReferenceKernels/ReferencePointwise.fs).
Do not use reference timings as measurements of production dispatch.

### StackChunk: trace the overload, not the name

[StackChunk](../src/StackProcessing.Core/StackChunk.fs) mixes stage adapters,
host arithmetic and direct aliases. In addition to the [integrated operations](CHUNKPROCESSING.md#what-is-wired-up):

- [Pointwise operations](../src/StackProcessing.Core/StackChunk.fs):
  scalar/pair arithmetic and pair min/max dispatch for Float32; comparisons
  for UInt8, UInt16 and Float32. Other generic cases still map in F#.
  `MinimumInto` and `MaximumInto` in `Volumes.g.cs` are spatial filters,
  not pairwise replacements. Integer division, overflow, signed minima and
  NaN policy must be explicit before widening the pointwise bindings.
- [Range, shift and clamp](../src/StackProcessing.Core/StackChunk.fs):
  non-Float32 inputs go through Float32; shift and clamp cast back. A
  fused typed call could remove temporary planes. Specify whether the
  Float32 narrowing is intentional, especially around 2^24. Scalar stretch
  is fused already. [Vector stretch](../src/Chunk/Chunk.fs#L711) extrapolates
  and can use Float64; scalar Rust stretch clamps and works in Float32.
  Do not redirect one to the other without a numerical decision.
- [Tensor and PCA](../src/StackProcessing.Core/StackChunk.fs):
  gradient, axis passes, three-component Float32 magnitude, covariance and
  basis projection and the [six products](CHUNKPROCESSING.md#structure-tensor)
  are delegated. The per-voxel eigensystem remains managed. The DSL `pcaFloat32` aliases covariance, not the generic
  `PCAFloat32` reducer. Keep small matrix-level solves separate. Rust
  `tensor.rs` has `TensorPlan`, `Pca` and `eigen3`; request batched spans,
  not a call per voxel. Compare eigenvectors up to sign and degenerate
  subspaces by projector.
- [Vector geometry](../src/StackProcessing.Core/StackChunk.fs):
  `components.rs` dot/cross/angle use three Float32 planes and a **constant**
  reference. Pairwise dot and cross take two fields here, and some routes
  are Float64 or variable-width. Only consider compatible specializations.
- [Histogram estimation](../src/StackProcessing.Core/StackChunk.fs):
  keep random reads, alternating sample parity, holdout and stopping logic
  here. Ordinary dense accumulation does not split a strided sample stream.
  Sparse maps, quantiles and generic callbacks need no blanket migration.
  [objectVolume](../src/StackProcessing.Core/StackChunk.fs) validates
  0/1 bytes as it counts. A plain nonzero count would change error behavior.
- Keep source generation, axis/layout metadata, crop bounds and adaptors
  here. Profile [polygon filling](../src/StackProcessing.Core/StackChunk.fs)
  separately. Coordinate fields could be filled directly into borrowed
  destinations if materialization is necessary.

### Higher-level numerical stages

| Module | Host work and binding assessment |
|---|---|
| [StackPoints](../src/StackProcessing.Core/StackPoints.fs#L322) | **Integrated:** pooled rolling Float32 detector planes and strict local peaks. The phase approximation shares one blur between both derivative stencils. |
| [StackConnectedComponents](../src/StackProcessing.Core/StackConnectedComponents.fs) | **Rust only:** `objects::connected_components_into` requires the full six-connected domain and contiguous labels. Use [local labels, face pairs and relabeling](CHUNKPROCESSING_REQUIREMENTS.md#later-requests-not-drop-in-replacements) instead. Keep global identity, deterministic compaction and spill policy here. |
| [StackObjects](../src/StackProcessing.Core/StackObjects.fs#L264) | **Proposed:** local labels/runs on borrowed planes. The separate 6/26 frontier copies each plane, compares active/local pairs and keeps positions for unfinished objects. Edits also [copy original bytes](../src/StackProcessing.Core/StackObjects.fs#L504) but prune uneditable positions. A long component can still grow with depth in the object stream. Keep completion order, boundary protection, disk ordering and empty slices. Consider a counts-only route for size statistics. |
| [StackMesh](../src/StackProcessing.Core/StackMesh.fs#L113) | **Proposed:** use two borrowed planes and bounded triangle batches or an area-only reducer. Currently both planes are copied and each cube is split into six tetrahedra with per-cell arrays. Preserve topology, winding, origins, boundary caps and anisotropic units. Test unindexed origins as well as indexed planes. Keep OBJ/STL output on the host. |
| [StackBias](../src/StackProcessing.Core/StackBias.fs) | **Proposed:** accumulate masked/unmasked normal equations into caller state and correct into a provided slice. [basisValues](../src/StackProcessing.Core/StackBias.fs) allocates per observed pixel. Keep sampled Z, term order, ordered merges, model lifetime and two sweeps here. Distinguish serial 2D and global 3D fitting. |
| [StackSerialSections](../src/StackProcessing.Core/StackSerialSections.fs) | **Rust only:** `registration::slice_shift` is a Float32 SSD candidate after fixing state. Test step rounding, sign, ties and overlap. Applying the manifest uses inverse nearest sampling with an origin and background; not automatically Euler or linear resize. The duplicate private polynomial solver was unused and is gone. Active fitting remains in StackBias. |
| [StackRegistration](../src/StackProcessing.Core/StackRegistration.fs#L145) and [StackRansac](../src/StackProcessing.Core/StackRansac.fs#L61) | **Rust only:** `registration.rs` has distances, matching, registration and RANSAC. Verify equal-size Hungarian vs unequal greedy matching, fit direction, ties and degeneracy before binding. Budget pairwise workspace. Keep seed/draw order, generic fit callbacks, iteration policy and manifests here. |
| [StackAffineResampler](../src/StackProcessing.Core/StackAffineResampler.fs#L58) | **Rust only:** `geometry::affine_into` is Float32 with explicit output coordinates. A specialized trilinear plane binding could use independent source planes. Preserve the existing generic interpolation callback, physical-to-index mapping and full-footprint background policy. |
| [StackFFT](../src/StackProcessing.Core/StackFFT.fs#L57) | **On hold:** keep FFTW, plans and Zarr scheduling. Rust `spectra.rs` has separate complex assembly, component and conjugation kernels, not current .NET routes. These could be considered independently of transforms. |

### Host infrastructure to retain

- [StackCore](../src/StackProcessing.Core/StackCore.fs#L400): resource
  adapters, fan-out, window retention, worker control, stream-level reducers,
  callbacks and plan execution. Keep `SlimPipeline` independent of chunk
  reference counting.
- [StackOptimizer](../src/StackProcessing.Core/StackOptimizer.fs#L14):
  cost and budget decisions. Model retained outputs, scratch, managed
  temporaries and variable-size results, not just live input windows.
- [StackManifest](../src/StackProcessing.Core/StackManifest.fs) and
  [StackCharts](../src/StackProcessing.Core/StackCharts.fs): metadata,
  transform bookkeeping, serialization and presentation. No kernel request.

## Historical verification and next action

Probes used .NET SDK 10.0.203 and F# Interactive loading the current F#
sources directly, not existing application binaries. As in the
[test stage runner](../tests/StackProcessing.Tests/ChunkTests.fs#L33),
apply `(stage.Build()).Apply false` to `AsyncSeq.ofSeq (Seq.init depth makeSlice)`.
Set `Chunk.Index` to `(0,0,z)`, clear the active bytes and place the
two impulses described above when in range. For the affine ownership probe
use unit spacing, zero origins, identity directions, background 0uy and
`let lerp a b t = if t < 0.5f then a else b`. Reset chunk counters before
each case and snapshot after enumeration and consumer releases. For serial
registration use `serialEstTransChunk<byte> 1 "SSDAffine" 0.5 1.0`.
These observations are not end-to-end timings or a full test run.

The [compiled regression suite](../tests/StackProcessing.Tests/StreamingTests.fs)
is registered in StackProcessing.Tests. The initial 18 cases reproduced
17 failures before the host changes. Additional tests cover exact label
numbering across worker/slab combinations, failed workers, mesh origins and
scheduler profiles. The Release build had no warnings or errors and the
sequenced StackProcessing.Tests runner passed all 161 tests, including the
22 new cases. Run the "Streaming ownership" test list alone or run
the whole test project. The older StackProcessingSupportTests.fs is not
compiled by that project.

Next: measure RGB throughput and label replay with realistic storage. Do not equate
balanced chunk counters with a hard process memory limit.
