# StackProcessing.Core audit

**Status:** The first host-side fixes are now implemented. The findings
below describe the original snapshot, including its line numbers and
measurements. They are retained as regression cases.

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
  release unconsumed results in the current batch. No SIMD kernels changed.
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

[LoG and phase](../src/StackProcessing.Core/StackPoints.fs#L548),
[Float32 detectors](../src/StackProcessing.Core/StackPoints.fs#L572) and
[DoG](../src/StackProcessing.Core/StackPoints.fs#L721) store the array index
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

[Harris](../src/StackProcessing.Core/StackPoints.fs#L893) and
[Forstner](../src/StackProcessing.Core/StackPoints.fs#L956) use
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

[serialEstTransChunk](../src/StackProcessing.Core/StackSerialSections.fs#L303)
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
| [Slab labeling](../src/StackProcessing.Core/StackConnectedComponents.fs#L386), window 4, workers 2 | 8 | 7 | 2,268 | Unsent UInt32 labels |
| [Affine](../src/StackProcessing.Core/StackAffineResampler.fs#L241), identity, same shape | 8 | 7 | 567 | Unsent outputs, inputs released |
| [LoG](../src/StackProcessing.Core/StackPoints.fs#L609), sigma 0.5, stride 1 | 18 | 8 | 648 | Remaining window incl. padding |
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

- [connectedComponents](../src/StackProcessing.Core/StackConnectedComponents.fs#L362)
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
| [StackBinaryMorphology](../src/StackProcessing.Core/StackBinaryMorphology.fs#L406) | **Available:** `Native.BinaryPlan`, `BinaryPass.InputRange`, `ApplyInto` in `Spatial.cs`. Replace the F# line operation only after solving unyielded results. Use the actual asymmetric before/after support, not symmetric radius or padded planes passed as real input. Preserve exact masks, order, anchors and zero exterior. Compound final differences already use Rust. Compare with the [same scheduler](CHUNKPROCESSING_REMAINING.md#binary-morphology). |
| [StackIO](../src/StackProcessing.Core/StackIO.fs#L809) | **Available:** `SplitRgbInto` and `JoinRgbInto` can replace the UInt8 unpack loop and the RGB specialization of [toChunk](../src/Chunk/Chunk.fs#L635). Reuse the packed page and three existing active spans. Test channel order, oversized buffers, both TIFF reader strategies and actual read/write throughput. Leave packed passthrough, codecs, Zarr, HDF, sampling and spectral layout here. |
| [StackConvolve](../src/StackProcessing.Core/StackConvolve.fs#L420) | DSL fixed, axis, Gaussian, box, finite difference and directional Sobel arithmetic already use Rust. Keep planning, kernel orientation and composition. The separate [managed fixed path](../src/StackProcessing.Core/StackConvolve.fs#L304) handles four types. Its serial and parallel names are test/benchmark dependencies, not an automatic fallback. |
| [StackMedian](../src/StackProcessing.Core/StackMedian.fs#L2202) | All four [DSL medians](../src/StackProcessing/StackProcessing.fs#L816) use Rust. The 17 non-native public stage definitions (PH variants, nth-element, quickselect and sort) have corresponding [StackChunk aliases](../src/StackProcessing.Core/StackChunk.fs#L2815). All 17 appear in [compiled tests](../tests/StackProcessing.Tests/ChunkTests.fs#L1786), nine in the [benchmark driver](../benchmarks/StackProcessing.Benchmarks/Program.fs#L1506). Move reference code only after checking external users; keep independent singleton and total-order tests. |
| [KernelBackend](../src/StackProcessing.Core/KernelBackend.fs#L19) | Keep dispatch checks, errors, counter snapshots and typed adapters. Share direct kernels with [NativeKernels](../src/Chunk/NativeKernels.fs). Require a native call delta in isolated tests of new routes. No second backend selector. |

The large managed median module is primarily a **maintenance** opportunity.
Moving it out of the production assembly would not speed up the public median
stage. No production call to the non-native median or fixed-convolution stages
was found outside their definitions and forwarding wrappers in the inspected
F# sources. This is not proof of no external callers.

### StackChunk: trace the overload, not the name

[StackChunk](../src/StackProcessing.Core/StackChunk.fs) mixes stage adapters,
host arithmetic and direct aliases. In addition to the [integrated operations](CHUNKPROCESSING.md#what-is-wired-up):

- [Pointwise operations](../src/StackProcessing.Core/StackChunk.fs#L1595):
  scalar/pair arithmetic and pair min/max dispatch for Float32; comparisons
  for UInt8, UInt16 and Float32. Other generic cases still map in F#.
  `MinimumInto` and `MaximumInto` in `Volumes.g.cs` are spatial filters,
  not pairwise replacements. Integer division, overflow, signed minima and
  NaN policy must be explicit before widening the pointwise bindings.
- [Range, shift and clamp](../src/StackProcessing.Core/StackChunk.fs#L2149):
  non-Float32 inputs go through Float32; shift and clamp cast back. A
  fused typed call could remove temporary planes. Specify whether the
  Float32 narrowing is intentional, especially around 2^24. Scalar stretch
  is fused already. [Vector stretch](../src/Chunk/Chunk.fs#L711) extrapolates
  and can use Float64; scalar Rust stretch clamps and works in Float32.
  Do not redirect one to the other without a numerical decision.
- [Tensor and PCA](../src/StackProcessing.Core/StackChunk.fs#L1463):
  gradient, axis passes, three-component Float32 magnitude, covariance and
  basis projection are delegated. The six [products](../src/StackProcessing.Core/StackChunk.fs#L1008)
  and [per-voxel eigensystem](../src/StackProcessing.Core/StackChunk.fs#L1253)
  remain managed. The DSL `pcaFloat32` aliases covariance, not the generic
  `PCAFloat32` reducer. Keep small matrix-level solves separate. Rust
  `tensor.rs` has `TensorPlan`, `Pca` and `eigen3`; request batched spans,
  not a call per voxel. Compare eigenvectors up to sign and degenerate
  subspaces by projector.
- [Vector geometry](../src/StackProcessing.Core/StackChunk.fs#L729):
  `components.rs` dot/cross/angle use three Float32 planes and a **constant**
  reference. Pairwise dot and cross take two fields here, and some routes
  are Float64 or variable-width. Only consider compatible specializations.
- [Histogram estimation](../src/StackProcessing.Core/StackChunk.fs#L2459):
  keep random reads, alternating sample parity, holdout and stopping logic
  here. Ordinary dense accumulation does not split a strided sample stream.
  Sparse maps, quantiles and generic callbacks need no blanket migration.
  [objectVolume](../src/StackProcessing.Core/StackChunk.fs#L2343) validates
  0/1 bytes as it counts. A plain nonzero count would change error behavior.
- Keep source generation, axis/layout metadata, crop bounds and adaptors
  here. Profile [polygon filling](../src/StackProcessing.Core/StackChunk.fs#L118)
  separately. Coordinate fields could be filled directly into borrowed
  destinations if materialization is necessary.

### Higher-level numerical stages

| Module | Host work and binding assessment |
|---|---|
| [StackPoints](../src/StackProcessing.Core/StackPoints.fs#L348) | **Proposed:** streamed responses and strict local peaks. Harris/Forstner materialize Float32 XYZ arrays; seven separable blurs each allocate three arrays, plus input, six products and response: 29 full-window arrays allocated per full window, **not** 29 simultaneously live. LoG and DoG use Double; DoG retains scales. Track managed allocations separately. The current Gaussian clamps locally, unlike a zero-exterior axis pass. Hessian Blob uses a determinant; Tube/Sheet use eigenvalues. |
| [StackConnectedComponents](../src/StackProcessing.Core/StackConnectedComponents.fs#L129) | **Rust only:** `objects::connected_components_into` requires the full six-connected domain and contiguous labels. Use [local labels, face pairs and relabeling](CHUNKPROCESSING_REQUIREMENTS.md#later-requests-not-drop-in-replacements) instead. Keep global identity, deterministic compaction and spill policy here. |
| [StackObjects](../src/StackProcessing.Core/StackObjects.fs#L264) | **Proposed:** local labels/runs on borrowed planes. The separate 6/26 frontier copies each plane, compares active/local pairs and keeps positions for unfinished objects. Edits also [copy original bytes](../src/StackProcessing.Core/StackObjects.fs#L504) but prune uneditable positions. A long component can still grow with depth in the object stream. Keep completion order, boundary protection, disk ordering and empty slices. Consider a counts-only route for size statistics. |
| [StackMesh](../src/StackProcessing.Core/StackMesh.fs#L113) | **Proposed:** use two borrowed planes and bounded triangle batches or an area-only reducer. Currently both planes are copied and each cube is split into six tetrahedra with per-cell arrays. Preserve topology, winding, origins, boundary caps and anisotropic units. Test unindexed origins as well as indexed planes. Keep OBJ/STL output on the host. |
| [StackBias](../src/StackProcessing.Core/StackBias.fs#L257) | **Proposed:** accumulate masked/unmasked normal equations into caller state and correct into a provided slice. [basisValues](../src/StackProcessing.Core/StackBias.fs#L73) allocates per observed pixel. Keep sampled Z, term order, ordered merges, model lifetime and two sweeps here. Distinguish serial 2D and global 3D fitting. |
| [StackSerialSections](../src/StackProcessing.Core/StackSerialSections.fs#L252) | **Rust only:** `registration::slice_shift` is a Float32 SSD candidate after fixing state. Test step rounding, sign, ties and overlap. Applying the manifest uses inverse nearest sampling with an origin and background; not automatically Euler or linear resize. Review private polynomial/solver helpers separately from active [StackBias](../src/StackProcessing.Core/StackBias.fs#L483). |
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

## Verification and next action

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

Next: benchmark binary line and RGB bindings against the same scheduler
and I/O, and measure label replay with realistic storage. Do not equate
balanced chunk counters with a hard process memory limit.
