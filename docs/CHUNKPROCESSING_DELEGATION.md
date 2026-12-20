# How much computation can move to ChunkProcessing?

**Current status:** see [routed operations](CHUNKPROCESSING.md#what-is-wired-up).
ChunkProcessing `a782057` supplies all eight numeric threshold overloads.
Both the scalar DSL and located byte Zarr stage now use this route.
The [other dense calls](CHUNKPROCESSING.md#scalar-binding-update-34aff6c)
are not substitutes for the streaming kernels below.
The updated working tree adds dedicated axes, pointwise operations,
ordered reductions, Gaussian planning and all four typed medians.
Fused Float32 gradient, Hessian, Laplacian and Sobel magnitude now bypass
the axis compositions on the Rust route. The dense image reducers use
additive histograms and checked merges. The Rust backend also handles
geometry on macOS arm64 and streamed banded signed distance. The counts and fixed-plane
failures in the historical audit below describe earlier snapshots.
Run AxisProbe with `--fixed-plane` for that comparison; its default now
checks the dedicated axis binding. TIFF and FFTW are out of scope.

## Retiring computational C++ calls

**Keep both `lowlevel` and `Chunk.Core` for now.** The
[test run without lowlevel](CHUNKPROCESSING_RESULTS.md#dependency-check-without-lowlevel)
shows why the focused Rust tests alone are insufficient. Send only the
[binding requests](CHUNKPROCESSING_REQUIREMENTS.md#next-requests-replace-computational-c-calls)
to ChunkProcessing. The following migration work belongs to StackProcessing.

| Priority | Remaining dependency | StackProcessing action |
|---|---|---|
| 1. Convolution | [Fixed](../src/StackProcessing.Core/StackConvolve.fs#L493) and [axis](../src/Chunk/ChunkFunctions.fs#L3029) calls still serve the default backend, unsupported types and unverified targets. | Start with UInt8. Check intermediate bytes, rounding witnesses and real pipelines on each target before retiring a route. |
| 2. Geometry | [Original chunk functions](../src/Chunk/ChunkFunctions.fs#L2684) remain C++ references and fallback. DSL and stage calls route through StackProcessing.Core. | Validate fractional interpolation, integer ties and both Euler directions on additional targets before extending dispatch. |
| 3. Banded signed distance | [Original chunk function](../src/Chunk/ChunkFunctions.fs#L3288) remains the C++ reference and default. The Rust stage uses clipped real masks and pooled workspace. | Compare peak memory and runtime on representative strides before switching defaults. |
| Later | C++ median remains the default and fallback. FFTW is called directly. The native build links LibTIFF. | Keep these paths. Do not remove the shared library or its build and packaging rules when individual kernels move. |

For UInt8 and Int8, both fixed XY and X/Y passes now use Rust when
Float32 and Float64 arithmetic are provably identical. Int16 fixed XY
also qualifies. This borrows a single plane as a depth-one dense volume.
For independent multi-plane fixed and axis convolution
the .NET binding still covers only UInt16 and Float32. UInt8, Int8, Int16
and Int32 need compatible arithmetic and plane entry points. Even with
Rust selected, eligibility probes can use C++ when available.

The four `sp_convolve_float32_vector_components*` exports and
`sp_convolve_float32_slab` have declarations
but no active managed callers found in this audit. Check external ABI users
and benchmark callers before removing them. No replacement binding is
needed just for name parity.

For each migration, compare identical pipelines in `stack` and `require`
mode, assert dispatch counts, check full outputs and balanced rentals, and
measure time and peak live bytes. Repeat the migrated cases with no
`lowlevel` in the loader path. Keep reference tests with C++ installed
separate from that check. Before deleting code, account for the default
backend, fallback, platform checks, direct callers and numerical probes.

## Future of Chunk.Core

Both [StackProcessing](../src/StackProcessing/StackProcessing.fsproj) and
[StackProcessing.Core](../src/StackProcessing.Core/StackProcessing.Core.fsproj)
reference [Chunk.Core](../src/Chunk/Chunk.Core.fsproj). Replacing numerical
kernels does not replace the types or their ownership contract.

Direct references to `ChunkCore.ChunkFunctions` (including the `ChunkKernel`
alias) remain in five production files, all in StackProcessing.Core.
The DSL now calls the same Euler dispatcher as the stage. This is a source dependency inventory,
not a count of kernels executed at runtime:

| File | Remaining uses |
|---|---|
| StackChunk.fs | Layout, crop, copy, padding, casts, map operations, noise, transforms, distance, reference derivatives, vector convolution, stats, histogram domains, sparse and binned counts, equalization |
| StackConvolve.fs | Fixed convolution imports, finite difference taps, reference axes, arithmetic probes and fallback |
| StackMedian.fs | Original four C++ slab kernels and availability check |
| StackFFT.fs | FFT plan caches, transforms and shifts; FFTW imports themselves are in Chunk.fs |
| StackIO.fs | Byte-to-Float32 span conversion |

Replacing `lowlevel` alone would not eliminate the need for managed
storage and layout code. Conversely, moving the managed helpers would
not eliminate the FFTW dependency.

1. Retain the [chunk representation](../src/Chunk/Chunk.fs), pooled storage,
   active lengths, metadata, spans and reference counting in StackProcessing.
   Rust borrows the buffers; it does not manage their lifetime.
2. Reduce [ChunkFunctions.fs](../src/Chunk/ChunkFunctions.fs) operation by
   operation. Audit remaining callers including layout operations, histogram
   and reduction helpers, FFTW interop and direct chunk APIs before deletion.
3. Only then consider moving the remaining host code into StackProcessing.Core.
   Check public type and assembly identity, downstream binaries, project
   references, tests and packaging before retiring the separate project.
   This is independent of whether the native library is still needed.

## Deferred median follow-up

**StackProcessing only.** The current ChunkProcessing singleton policy is
acceptable. No upstream change is requested. When adopting the shape-aware
binding, review [the host adapter](../src/StackProcessing.Core/KernelBackend.fs#L158):
it currently describes a padded local Z window. Neither the padded count
nor the depth of one streamed slice establishes the logical image depth.
Use the logical shape for support and scratch planning where available.
Test a single voxel, a single XY image, singleton X or Y, and genuine 3D
data streamed one plane at a time, including a one-plane final batch.
Keep this separate from the C++ retirement work.

## Historical audit

Earlier update for ChunkProcessing `78d0449`: the four mask operations, the final
difference of eight compound morphology stages, both Float32 norms on three
components and basis projection now have [dispatch paths](CHUNKPROCESSING.md).
The line passes are still on the host. This moves four names from Rust-only
to routed and eight from partial binding coverage to complete binding
coverage with partial routing. The original 77-name snapshot below therefore
becomes **8 routed, 23 with routing work, 8 with only substeps available,
33 Rust-only and 5 gaps**. The three vector names are outside that block.
The fixed-plane probe still fails on the same samples; the dedicated
axis binding resolves them without changing fixed-plane arithmetic.

Original audit: StackProcessing `05a9e98d`, ChunkProcessing `6b3bec8`, both clean at
inspection. The [binding requests](CHUNKPROCESSING_REQUIREMENTS.md)
are for the separate ChunkProcessing repository.

**Recommendation:** give Rust the numerical definition of a pass, not the
stream. Start with three-component magnitude and the existing binary line
plan. The next binding work should be byte logic, planar vector math and
pointwise spans, then reductions and derivative planes. Do not replace the
window scheduler or switch the default backend on the strength of Rust-only
coverage.

## Inventory

The [DSL](../src/StackProcessing/StackProcessing.fs) has 364 named public
top-level values/functions, excluding operators. This matches the count in
ChunkProcessing's `spec/stackprocessing.md`, which is a specification index,
not an implementation or binding inventory. Many names are IO, graph, UI,
metadata, aliases or compositions. Counting them as kernels overstates the job.

Here is a reproducible narrower denominator: the **77** public names from
`threshold` through `binaryContourWindowed` inclusive (lines 598-872).
Each name appears once, classified by its best available route for at least
one dtype/configuration. A candidate is not a guarantee of parity or speed.

| Status | Names | What is covered |
|---|---:|---|
| Host dispatch exists | 4 | threshold, convolve, gaussianFilter, gaussianFilterXYZ; see constraints below |
| Existing binding, routing needed | 15 | convolveX/Y/Z, finiteDiffX/Y/Z, separableConvolve, boxFilter, sobelX/Y/Z (11); binaryDilate/Erode/Opening/Closing (4) |
| Existing binding for part of the work | 16 | Initial smoothing of gradientVector, gradientMagnitudeSquared, hessianUpper and laplacian, each isotropic and XYZ (8); line passes of both top hats, gradient and contour, ordinary and Windowed (8) |
| Rust counterpart, no corresponding .NET call | 37 | thresholdRange; sqrt, abs, log, squareFloat32, clamp, shiftScale, cast; eight scalar and six pair operators; six comparisons; four mask operators; sobelMagnitude; four medians |
| No direct matching kernel identified | 5 | thresholdZarrChunksUInt8 (needs byte threshold, not a Zarr API), intensityStretch, addNormalNoise, addSaltAndPepperNoise, addPoissonNoise |

Thus **19/77** have a route for the main computation using today's bindings
(including the four already routed), another **16/77** can reuse a bound
substep. The 37 require export work and sometimes numerical changes. These
are not percentages of CPU time, lines removable, or complete type coverage.

The check used the sibling's `crates/chunkprocessing/src/*.rs`, then
`crates/chunkprocessing-ffi/src/{lib,spatial}.rs`, then
`bindings/dotnet/{Native,Spatial}.cs`. The latter is the usable API, not
everything in `spec/operations/cpu-extension.md`. A C export alone is not
a reason to write a second set of P/Invokes in F#.

## Original migration order

1. **Vector magnitude and RGB.** Outside the 77, `Native.MagnitudeInto`
   matches [vectorMagnitudeFloat32](../src/Chunk/Chunk.fs#L954) for exactly
   three components, not squared magnitude, arbitrary component count or
   Float64. Borrow the three active component spans directly. Replace only
   the unpack loop in [color reads](../src/StackProcessing.Core/StackIO.fs#L809)
   (ordinary, range, random) with `SplitRgbInto`, and the vector writer's
   packing with `JoinRgbInto` into the one required TIFF payload. Leave the
   already packed writer alone. `MapRgbInto` takes three byte LUTs; it is not
   general intensity stretching. `MaximumPlaneInto` is a reflected UInt16
   spatial maximum, not pairwise max or binary dilation.
2. **Morphology.** [StackChunk](../src/StackProcessing.Core/StackChunk.fs#L3043)
   still declares dilate/erode unsupported. Compounds bypass those wrappers;
   changing only these two checks would miss most callers. Select once when
   building the [line chain](../src/StackProcessing.Core/StackBinaryMorphology.fs#L406).
   Use `Native.BinaryPlan(filter,radius)` for the Rust route, including its
   pass order and asymmetric Before/After. Feed each pass through the same
   bounded queue and worker policy used today. Call `ApplyInto` once per
   output plane, with one pooled destination. First reuse the existing
   zero-padded window (local depth = Before+1+After, z = Before, local plane
   numbers starting at zero). With known logical depth, `InputRange` can
   instead clip at physical ends. Do not mix the two conventions or treat
   a sparse file Index as stream position. Test the two routes against
   one another. Keep identity at radius zero and fallback outside supported
   cases. For the other eight names keep the fork and alignment; export
   `Logic::Difference` for the [last byte loop](../src/StackProcessing.Core/StackBinaryMorphology.fs#L629).
3. **Axis filters.** [convolveAxisStage](../src/StackProcessing.Core/StackConvolve.fs#L791)
   already supports a Rust implementation, but the standalone axis entry
   passes `false`. A common eligibility decision there reaches differences,
   box and directional Sobel via existing composition. Supply current taps
   as a singleton-axis 3D kernel. Keep one X/Y slice, rolling Z, XYZ order,
   no repeated smoothing and one typed intermediate per pass. Do **not**
   enable all taps indiscriminately (see probe below). [Gradient, Hessian,
   Laplacian and structure tensor](../src/StackProcessing.Core/StackChunk.fs#L1674)
   use a separate smoothing helper, not the public Gaussian dispatch.
   Preserve disabled-axis behavior. Derivatives on the already smoothed
   window are a separate operation, not three more Gaussian runs.

Limits at the time of this audit: UInt16 threshold to 0/1 with host ceiling and clamp; Float32
or UInt16 convolution with finite odd kernels and Z support up to 11,
subject to the existing numerical checks. UInt16 Gaussian X/Y longer than
three taps remain on the host even when Z can run in Rust. Keep the existing
fast path for any unsupported or slower case. A missed candidate in strict
mode should be visible before consumption, never retried after a native error.

## Beyond the filter block

| Family and Rust source | Delegate | Retain or resolve in StackProcessing |
|---|---|---|
| Pointwise, `intensity.rs` | Matched typed spans, no packing or scalar expansion | Convert parameters once. Rust rejects zero divisors; host Float32 uses IEEE division. Check NaN, signed-zero min/max selection, integer overflow and casts before enabling. |
| Histograms/statistics, `reductions.rs` | Per-chunk statistics, dense counts, binned counts, projection, ordered CDF application; thresholds on compact sorted bins | Sampling, confidence, stopping, replay, sparse keys/interpolation, deterministic merge order. Do not expand an image to doubles for a histogram. Dense equalization needs per-job occurrence state. |
| Vector/PCA, `components.rs`, `tensor.rs` | Squared norm, basis projection, covariance updates, outer products, eigen calculations | Independent component buffers, crop, ordered reduction, second read. Fixed-reference dot is not two vector fields. TensorPlan uses overlapping expanded slabs; compare with existing streamed reuse before considering it. |
| Stencils, `filters.rs` | Float32 Sobel magnitude, typed finite median | Caller-supplied selection scratch, existing zero exterior and scheduling. Benchmark against native nth-element, not a naive sort. |
| Geometry, `geometry.rs` | Region copy, nearest/linear resize, affine trilinear interpolation | Resolve DSL bounds, spacing, physical transform, global output origin, input coverage and metadata. No extra copy for a metadata-only view. |
| Distance, `objects.rs` | Banded signed distance per emitted slab | Existing stride, partial EmitRange, halo retention and independent outputs. Current Rust owns a Float64 field plus line scratch and uses one destination view. Require explicit budget and scattered writes first. |
| Labels and edits, `objects.rs` | Eventually local labeling, face equivalences, relabeling | Current Rust wants full-domain UInt32 labels plus parent table and only six neighbors. Not a replacement for bounded frontier processing, 26-connectivity, configurable colors or ordered object release. Keep cross-slab resolution, finalization and any spill policy in F#. |
| Complex and FFT, `spectra.rs` | Interleaved Float32 component operations first, then XY transforms | Keep original real width, Hermitian layout, plans per worker, Z batching, tiles and IO. Rust inverse mutates input; do not borrow shared storage mutably or assemble a whole volume. Retain FFTW until verified. |
| Registration, `registration.rs` | Point distances, transforms, matching, affine fit, slice shift, scoring supplied RANSAC draws | Coordinate conventions, random draws, manifests, selection, work limits. Unequal matching may need quadratic storage. |
| Remaining algorithms | Reuse the above substeps where useful | No complete equivalent found for the keypoint pipelines, bias fitting/correction, noise, polygon/object painting, marching cubes or mesh measurements. Preserve existing algorithms. |

For example, in [pcaGradientDirection](../samples/pcaGradientDirection/pcaGradientDirection.fs),
F# should still choose the sample, compose three smoothing passes, hold a
three-slice derivative window, crop, reduce, then reread for projection.
Rust should see only one pass at a time: taps and planes, a smoothed triplet
and three destinations, three spans and a covariance accumulator, or three
spans and a basis. No Rust reader, pipeline, ref count, or second scheduler.

## Verification and limits

Local macOS arm64, .NET 10 Release StackProcessing test assemblies, paired
fresh Release Rust library and wrapper at the revision above. The existing
suite passed 84/84 in each of stack and chunk modes and 12/12 Backend tests
in require mode. This includes expected fallbacks; it does not exercise new
production dispatch. The sibling's `bindings/dotnet/spatial.fsx` passed.

Local exploratory medians in ms (trial 0 excluded, trials 1-5, .NET tiering
off). Each candidate compared complete results on every trial.

| Probe | Reference | Candidate | Ratio |
|---|---:|---:|---:|
| Three-component magnitude, 1024 x 1024 | 3.4608 | 0.3337 | 10.37x |
| Dilate, radius 3 | 3.5148 | 0.8081 | 4.35x |
| Erode, radius 3 | 3.8090 | 1.2340 | 3.09x |
| Open, radius 3 | 7.6778 | 1.9704 | 3.90x |
| Close, radius 3 | 7.8480 | 1.6840 | 4.66x |

Magnitude compared the pooled Chunk implementation with a direct call.
Morphology compared the actual one-worker stages with a **different**
single-threaded F# ring driver on 129 x 97 x 47 masks, radii 1/3/5, four
filters, six trials each (72 exact comparisons). It exercised interrupted
execution too. These are not isolated kernel speedups or pipeline forecasts.
At radius 3 the ring reserved 12 intermediate planes for dilation/erosion,
25 for opening/closing, excluding source and final results. Measure again
with identical scheduling, pool counters, RSS and I/O before switching.

**Negative result:** [AxisProbe.fsx](../benchmarks/ChunkBackend/AxisProbe.fsx)
compared orders 1-6 on every axis using the actual Float32 stages against
the bound plane kernel. 504 output planes across 31x17x11, 1x5x2, 7x1x1
and 1/3 workers. At each worker count six Y6 and seven Z6 samples on the
largest fixture exceeded the existing absolute-plus-relative tolerance.
All 13 matched separate multiply/add in Rust and fused multiply-add in the
reference. No misses on the other tested orders. The probe deliberately
returns failure for these builds. Keep sixth-order derivatives on the
reference route pending compatibility; the passing cases do not certify
other taps, architectures, or every input. No change to production behavior.

Reproduce after the [scratch release build](CHUNKPROCESSING.md#local-release-experiment)
with the new wrapper and native library together in the test output. From
the StackProcessing root (macOS, use LD_LIBRARY_PATH on Linux):

```sh
export DYLD_LIBRARY_PATH="$tests"
export DOTNET_TieredCompilation=0
dotnet fsi --lib:"$tests" --reference:"$tests/ChunkProcessing.dll" --exec "$cpRepo/bindings/dotnet/spatial.fsx"
dotnet fsi --lib:"$tests" --reference:"$tests/ChunkProcessing.dll" --exec "$cpRepo/benchmarks/components.fsx"
dotnet fsi --lib:"$tests" --reference:"$tests/ChunkProcessing.dll" --exec "$cpRepo/benchmarks/morphology.fsx"
STACKPROCESSING_BACKEND=stack dotnet fsi --lib:"$tests" --exec benchmarks/ChunkBackend/AxisProbe.fsx
```
