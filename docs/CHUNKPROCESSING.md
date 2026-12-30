# ChunkProcessing integration contract

For proposed changes and unresolved decisions, see [what remains](CHUNKPROCESSING_REMAINING.md).

Default builds use [ChunkProcessing from source](CHUNKPROCESSING_NUGET.md).
The alternative local NuGet feed supplies `0.2.0-dev.1` for numerical kernels,
FFT and native storage. Zarr.NET remains required for
metadata. See [storage](CHUNKPROCESSING_STORAGE.md) and
[exact integer support](CHUNKPROCESSING_INTEGER64.md).

## FFT and tensor plans

[FFT](FFT_INTEGRATION.md) uses ChunkProcessing throughout: XY, windowed 3D,
Zarr Z and direct calls. There is no FFT selector. [Symmetric 3x3 stages](CHUNKPROCESSING_NUMERICS.md)
borrow six planes and request just the eigenvalues, one vector or the complete
eigensystem. The host still controls workers, rentals, and lifetimes.

## Rolling keypoints

[Results and reproduction](CHUNKPROCESSING_RESULTS.md#rolling-detectors).
[Host stages](../src/StackProcessing.Core/StackPoints.fs#L322) schedule
[plane kernels](../src/StackProcessing.Core/StackKeypoints.fs). Each stage
has one sequential lane per enumeration. Its native dispatch counter counts
logical advances (real planes plus the right flush), not individual interop
calls. Conversions count independently. These stages preserve grouping (including the existing empty tail at an
exact stride), indexed XYZ coordinates and scale/Z/Y/X order within groups.
StackProcessing owns one workspace per enumeration. Feed each input once,
borrowing Float32 or converting once. Release slices after their last use.
Pad only the physical Z source with zeros; replicate XY at each Gaussian
and stencil. Process real intermediate halo planes even beyond physical Z.
Never pack input planes or store a stack. Budget the rolling buffers,
conversion and index scratch separately from data-dependent point lists.

- LoG and Hessian need r+2 neighbors at each end. Use planned XYZ blurs,
  three smoothed planes, Laplacian/absolute value/sigma squared or six
  Hessian components and a Blob, Tube or Sheet response, then three scores
  for strict spatial maxima.
- Preserve the phase detector's approximation, not a new phase congruency
  algorithm: `abs(Laplacian) / (gradient magnitude + 1e-6)`. Use the same
  r+2 support and strict selector as LoG, without sigma scaling. Compute
  both stencils from the same three smoothed planes. Rent three additional
  Float32 planes for the gradient and reuse them and XY scratch for the
  ratio. No Double volumes, packed halos or per-window reprocessing.
  Keep the Double threshold inclusive. Require exact stride invariance.
  Compare normalized fixtures against the previous Double build: for
  gradient magnitudes >= 0.01 allow 1e-3 * (1 + abs(score)) (Float32
  stencil errors amplified by division). Check the zero-gradient impulse
  separately against its analytical score within 1e-5 relative. Report
  near-zero, threshold and tie changes separately, never soften selection.
- Harris and Forstner use the tensor plan's source radius, gradient, outer
  product, six integration blurs, tensor response and the same selector.
- DoG and SIFT candidates need max(r)+1. Delay smaller passes by max(r)-r
  source planes to align all blurred centers. Reuse adjacent Gaussian
  outputs for higher minus lower. Retain three differences per scale;
  pass matching triples to the stateless selector. Omit only true scale
  endpoints. Preserve signed scores and the lower Gaussian scale.

LoG and DoG now use Float32 instead of Float64. DoG requires finite,
nonnegative contrast. For comparison with the old profile use normalized inputs (radii <= 9) against the
old implementations: absolute score budgets 3e-4*sigma^2 and 4e-5,
respectively. Record changes at ties and thresholds separately. No fuzzy
comparisons in production. Require exact same-build scores and coordinates
across strides. Check empty, singleton, sparse indices, short tails,
physical ends, early disposal, failure, cancellation and depth scaling.

## Float32 clamp

Narrow the two DSL bounds once when constructing the stage. Use the same
unary path for all bounds: one `ClampExtendedInto` per nonempty active span,
one pooled destination, no scratch. Empty spans retain the host fast path.
As with other unary Float32 passes the new result is unindexed. Preserve the
input shape and leave the source and inactive bytes untouched. Other pixel
types retain the existing casts through Float32.

Propagate NaN from any operand. Otherwise reversed bounds return the upper
bound. Apply lower then upper, ordering -0 before +0 for ties. Infinities
are valid. Require identical non-NaN bits and NaN classification for whole
and split inputs. This deliberately replaces the old platform-dependent
SIMD and scalar-tail behavior. Test dispatch and pool balance on success
and cleanup on rejected spans.

## Typed spans and stage names

Target: StackProcessing `37b8a8a7` with the ChunkProcessing typed-span
delivery (`4df8344`, including `TypedSpans.g.cs`). Rebuild both binaries together.
The stage module is `StackChunk` (formerly global `ChunkFunctions`).
The `StackProcessing` DSL is unchanged. Direct users of the old stage
module must requalify and rebuild. For the 14 retired entry points in
`ChunkCore.ChunkFunctions`, see the [migration table](CHUNKFUNCTIONS_AUDIT.md#api-review).

For signed and unsigned 8/16/32-bit integers, Float32 and Float64:

- `Native.StatisticsOf(src)` returns one partial per chunk. Keep centered
  moments through ordered `Native.Merge`, sample variance, neutral empty
  state, exact count/extrema and 1e-10 absolute plus relative tolerance
  for ordinary finite moments. Include NaN in counts, not extrema.
- `Native.AccumulateProjection(plane, op, sum)` updates a single pooled
  Float32 result in Z order. Round each transformed term to Float32 before
  addition. Use exact simple sums and 1e-6 absolute plus relative tolerance
  for transcendental cases. Reject mismatched or thick slices and empty
  streams. Release the accumulator on error or cancellation.
- `Native.AccumulateBinnedInto(src, edges, counts)` increments one array
  per enumeration. Validate finite increasing left edges, clamp both tails,
  skip nonfinite values, reject overflow. Keep exact sparse keys separate.
- Direct dense 8/16-bit counts and streaming partials share
  `Native.AccumulateHistogramInto(src, counts)` for the whole integer domain.
  Start new counts at zero, add into existing arrays without clearing,
  accept empty spans and offset signed samples by the domain minimum.
  Keep the public general count-array addition contract distinct from
  the checked, disjoint partial merges in the parallel reducer.
- `Native.CastInto(src, dst)` handles 56 distinct pairs in one pass on
  active spans, including individual vector components and reader subranges.
  Keep same-type copies, 64-bit integer conversions and ownership in F#.
  Require exact saturated nearest-even integers (NaN to zero) and IEEE
  floating conversion. No staging, boxing of pixels or per-pixel interop.
- `Native.StretchInto(src, inLo, inHi, outLo, outHi, dst)` writes one
  scalar result directly, no intermediate Float32 rentals. Input must
  increase in working precision; endpoints, scale and width must be finite.
  Compute scale before narrowing. Int32, UInt32 or Float64 on either side selects Float64;
  other supported types use Float32. Allow constant and inverted output.
  Use explicit FMA, clamp and round only at final store.
  Reversed inputs are rejected; changed half ties are intentional.
  Use `intensityStretchTo<_,uint8> lo hi 0.0 255.0` or
  `vectorIntensityStretchTo<_,uint8> lo hi 0.0 255.0` for direct display
  conversion. Both support all 64 pairs of the eight scalar types.
  Int64/UInt64 remain separate. Existing vector `intensityStretch`
  extrapolates, whereas the new vector stage clips each component.
  Do not silently fuse explicit casts: stretching a byte to 500 before
  casting to UInt16 gives 255; stretching directly to UInt16 gives 500.
- `vectorCross3D` infers Float32 or Float64. One `Native.Cross3Into`
  call borrows both fields in XYZ order and writes three independent
  pooled components. Products round separately before subtraction.

Check dispatch deltas, tails and metadata, multi-chunk reuse, pool balance,
failure cleanup and the existing large-offset regression. Compare against
independent fixtures, not a second invocation of the same kernel.

## Ordered replay and noise

Baseline: StackProcessing `b9f7a42b`, ChunkProcessing working tree based
on `4df8344`, including `Replay.g.cs`. Rebuild both binaries together.
All eight scalar types above use one borrowed active span per nonempty
chunk and one owned result with the input size, index and source depth.
No halo, concatenation, nested workers, extra image or per-sample interop.

* Equalization: preserve the first sweep and model selection below.
  `Native.PrepareEqualization(counts, prefix, rank)` checks the total and
  initializes B+1 prefixes and B ranks. Use independent ranks on each
  enumeration, even after cancellation. Explicit dense 8/16-bit models use
  `EqualizePreparedDenseInto` for every span, including empty spans. Prepare
  once at stage construction. Budget 16B+8 bytes for B bins, plus 8B for
  each additional concurrent replay. Keys and bins use `EqualizeKeysInto` or
  `EqualizeBinsInto` with 24B+8 bytes plus keys or edges, excluding input
  maps. Never merge independently rented chunks to amortize validation.
  Float64 FMA and final nearest-even saturation supersede dense Float32
  intermediate rounding. Missing keys interpolate without consuming ranks.
  Test exact fixtures, signed offsets, zero counts, wrapping and nonfinite
  samples. Int64/UInt64 sparse keys use exact native replay; their binned
  models still use Float64 edges on the host.
* Noise: `addNormalNoiseWithSeed seed mean stddev`,
  `addPoissonNoiseWithSeed seed lambda` and
  `addSaltAndPepperNoiseWithSeed seed probability pepper salt` accept a
  UInt64 seed. Existing stages choose a fresh seed per enumeration.
  Call `Native.AddNormalInto`, `AddPoissonInto` or `SaltAndPepperInto`
  with that seed and checked cumulative active sample offset (X fastest).
  Inputs are contiguous in logical stream order, not arbitrary located
  tiles. Repartitioning must preserve bits on the same build. No guarantee
  for transcendental math across platforms. Reject nonfinite parameters
  and lambda above 2^40 before reading. Nonpositive strength copies bits
  into a separate owner. Default replacements are the type extrema.
  Poisson adds counts, not intensity-scaled shot noise. Philox and exact
  Poisson sampling replace Random.Shared draws and the approximation at
  lambda >= 30. Existing unseeded Int64/UInt64 normal and Poisson stay on
  the host; seeded calls require a supported type.

### Equalization dispatch

`imageHistogramLeftEdges` and `imageHistogramFixedBins` emit
`Histogram<float>` with `Some(FixedEdges(first,last,bins))` regardless of
pixel type. For `histogramEqualization`, these keys are left edges, not
exact samples. Use the ordered keys and all counts, including zeros;
never infer uniform spacing from the endpoints. Reject inconsistent
metadata before streaming. Rank samples within their bin in stream order,
clamping finite tails to the outer bins. Untagged histograms and raw maps
remain exact-key models and must match the pixel type.

## Current migration contract (supersedes earlier experiments)

BitMiracle.LibTiff.NET is still the default for TIFF. The optional
[ChunkProcessing scalar TIFF path](../benchmarks/TiffPathBench/CHUNKPROCESSING.md)
is independent of the numerical backend. StackProcessing no longer
ships the optional `lowlevel` benchmark helper. ChunkProcessing
is required for fixed and axis convolution (including vector components,
Gaussian planning and finite differences), fused stencils, native median,
planar geometry and banded signed distance. Direct chunk calls and stages
share the same adapter. No C++ retries or replacement F# kernels. Reject
unsupported types, nonfinite coefficients and a missing runtime before
enumerating inputs. Preserve the existing DSL, ownership and clipped
window scheduling. The general backend switch is retired. Use Rust for supported inputs and F#
for host-only cases such as non-three-component magnitude. Compare mandatory routes with independent
oracles, not a second invocation labelled as legacy. Earlier performance
tables are historical comparisons with the retired kernels.

### Convolution and derivatives

Revision 11 uses mathematical convolution: a tap at centered offset
`d` weights the sample at `p - d`, not `p + d`. Pass F# kernels in XYZ
order as written; do not flip them inside the adapter. To reproduce an
old correlation, reverse the supplied coefficients on every active axis
**once**. Symmetric Gaussian and box kernels need no migration.
The first derivative uses `[0.5; 0; -0.5]`, hence `(next - previous)/2`.
On a rising unit ramp the interior result is +1. Odd derivatives and
gradient directions change sign from the old convention; second derivatives
and gradient magnitudes do not. Zero exterior still affects the ends.

* convolve -> Native.ConvolvePlaneInto; convolveX/Y/Z, finite differences,
  box and Gaussian passes -> Native.ConvolveAxisPlaneInto. Both accept
  UInt8, Int8, UInt16, Int16, Int32 and Float32. Use the supplied finite
  Float32 taps, positive odd extents, increasing input ZYX traversal (X fastest),
  +0 and one FMA per in-bounds tap. No renormalization. UInt32 uses
  Native.ConvolveWindowInto or Native.ConvolveAxisWindowInto with the
  same borrowed planes, one destination plane and the window workspace
  budget. Both Int32 and UInt32 accumulate in Float64 with widened taps
  (16777217 survives identity); the others use Float32. Round integer
  stores once per pass (nearest even, saturating, NaN to zero).
* Native.PlanGaussianAxis validates all three axes before streaming.
  Zero exterior, typed X then Y then Z, skip only identity axes, retain
  original owner for all-disabled, never disable following derivatives.
  Not the reflected wide Gaussian. Native gradient/Hessian/Laplacian/Sobel
  use the stack-plane stencil contract, including mixed Float32 stores,
  component order and trace order.
* [Keypoint stages](#rolling-keypoints) use dedicated replicated XY
  overloads, explicit Z padding and their own rolling storage model.
* Native.MedianPlaneInto: UInt8/UInt16/Int32/Float32, total float order,
  count exterior zeros, collapse only singleton logical axes. Explicit
  algorithm selections remain explicit.
* One stage invocation per real output plane. For B outputs at z with
  Z radius r borrow [max(0,z-r), min(D,z+B+r)), in stream coordinates,
  not source-file indices. Until EOF the received prefix is a sufficient
  depth because it contains every requested right neighbor. No padding
  allocations. Bound input by B+2r, output by B. Keep owners through worker
  join, release expired inputs before publishing and reclaim unpublished
  outputs and pending input on failure, cancellation or disposal. At EOF
  drop the entire spent halo before handing the last batch to the writer.
  Fixed, median and scalar stencil outputs retain their unindexed contract;
  axis outputs and gradient/Hessian components inherit center metadata.
* Check AxisInputRange (fixed: Z, kz), MedianRequirementsFor and
  PlaneWorkspaceBytes against actual support. Per concurrent call: typed
  median scratch of at least (2r+1)^activeAxes and separate aligned descriptor space
  above 64 real planes. Check sizes before renting. Pin only during the
  synchronous call. Preserve active byte lengths, center metadata where
  the stage carries it and input storage; no image assembly or conversion.
* Require bitwise agreement with independent MathF.FusedMultiplyAdd for
  fixed/axis and exact integer witnesses; retain 1e-6 + 1e-6 |reference|
  as a C++ diagnostic only. Test across boundaries, workers, long supports,
  faults and pool reuse. Measure matched TIFF and Zarr pipelines separately.

See the [host migration handover](CHUNKPROCESSING_DELEGATION.md#retiring-computational-c-calls),
[measurements and decisions](CHUNKPROCESSING_RESULTS.md) and
[requests for the Rust project](CHUNKPROCESSING_REQUIREMENTS.md).

## Boundary and selection

> StackProcessing owns the movement, lifetime and scheduling of data. ChunkProcessing owns numerical operations on that data, including SIMD optimization.

This is the design rule for new work. Remaining F# numerical kernels are
[migration items](CHUNKPROCESSING_REMAINING.md), not a second backend.

**Borrow planes by default.** For a window of independently allocated XY
planes, pass the logical Z, original storage and active byte length via
`NativeKernels.borrowPlane`. Use `parallelCollectPlanes` for clipped
per-output windows and `withBorrowedPlanes` for scoped descriptor tables.
Specialized rings and multi-output stages may reuse their own tables.
The owner keeps all inputs live through the synchronous calls; workers
neither retain nor release the borrowed buffers. Never concatenate a halo
for convenience. An in-place operation still requires exclusive ownership.
Storage layout conversion, algorithm scratch and disjoint output buffers
are separate requirements. See the [paired window measurements](../benchmarks/ChunkBackend/Windows.md).
StackProcessing controls stream order, pooled storage, cancellation and
release. Calls borrow active spans or plane descriptors synchronously;
no cross-call pinning, halo packing or nested worker pool. Select by
operation, type and shape, never by environment. Unsupported cases only
use F# where a separate host implementation is documented. Never retry
a failed native call against a possibly modified destination.

## Structure tensor

`structureTensor` consumes the existing three Float32 gradient components.
Before integration smoothing, call `Native.OuterProduct3Into` once per
nonempty plane with active spans and the six existing pooled destinations
in XX, XY, XZ, YY, YZ, ZZ order. No halo, repacking, extra gradients or
changed smoothing schedule. Empty components require no call. Compare
exact Float32 products at zero integration sigma, verify native dispatch
and check balanced rentals with and without smoothing.

## Binary passes, RGB and direct count merges

- For binary erosion and dilation, plan once with `Native.BinaryPlan`.
  Radius zero is identity; reject radii above 32. For each pass and logical
  Z, call `BinaryPass.ApplyInto` once with exactly the real planes in
  `InputRange`. Until EOF, the observed depth suffices once the complete
  right halo has arrived. At EOF clip to the final depth. Do not pad,
  pack or use file coordinates. StackProcessing owns the queue through
  worker completion, the pooled destinations and cleanup of unsent results.
  Require exact mask equality across partitions, including asymmetric
  supports. Compound operators keep the existing pass order and fan-out.
- TIFF color reads split packed bytes into three independent channel rentals
  with `SplitRgbInto`. Vector writes use `JoinRgbInto` in RGB order. Packed
  writes need neither call. Preserve codec, dimensions and active byte counts.
- Direct histogram merges use the same checked `MergeCounts` as parallel
  reductions. Equal empty arrays are a no-op. Reject nonempty aliasing,
  mismatched lengths and overflow before mutating any bin. This replaces
  unchecked wrapping and self-addition in the old direct implementation.

## Byte and vector pass contract (ChunkProcessing 78d0449)

Use the matching wrapper and native library. For shared stage values resolve
the backend at pipe build, not F# module initialization. Use one synchronous
call per nonempty item; borrow only active spans. Preserve the existing
shape checks, output metadata, paired releases and pool rentals. No extra
image scratch or copies. Keep unsupported empty chunks and non-three-channel
norms on the host.

- maskAnd/Or/Xor are bitwise on all bytes. maskNot returns one for zero.
  The difference in the eight compound morphology stages returns one for
  nonzero left and zero right. Both the line passes and difference are
  delegated. Require exact bytes.
- vectorMagnitudeFloat32 and vectorMagnitudeSquaredFloat32 use separate XYZ
  components and one result. projectVectorBasis uses nine Float32 row weights
  converted once and three independent destinations. No interleaving. Use
  finite inputs with representable intermediates, exact simple fixtures and
  the Float32 tolerance below. Check shared components, non-symmetric rows,
  active tails, dispatch counts, exceptions and balanced references.

## Pointwise and reduction extension

- Use Native.ThresholdInto for byte as for UInt16; use ArithmeticInto,
  UnaryInto, ShiftScaleInto, RangeInto, CompareInto and CastInto on
  compatible active spans. No extra image or conversion pass. Preserve
  operand order, IEEE division, exact masks and saturated even rounding.
- Reduce all eight scalar types via StatisticsOf/Merge (sample variance)
  and AccumulateProjection in Z order. Three-component covariance remains
  Float32 via UpdateCovariance3/Covariance3Into (population, row-major). State is private to one enumeration. Preserve
  empty-stream behavior. Use 1e-10 absolute plus relative tolerance for
  ordinary finite double statistics and covariance and the existing 1e-6
  Float32 criterion for projections and derivatives. Count each call.
  Do not replace in-place histogram accumulation with per-slice work arrays.

## Gaussian planning and median


- Pass each original sigma and optional **width** to
  `Native.PlanGaussianAxis(double, uint?)` at stage construction. Use
  IsIdentity, not tap count or radius, to omit an axis. Validate all axes,
  even disabled ones. Both signs of zero disable smoothing; reject negative
  or nonfinite sigma and invalid widths. With no active axes, forward
  the owner unchanged: no pins, rentals, metadata changes or kernel calls.
  Keep downstream derivatives and their windows. Count computations, not
  planning queries. Keep XYZ order for active axes and use dedicated
  UInt16 passes, never the resident XYZ routine: [46155,32012,29087] at
  sigma 1, width 3 must give center 35087 after X, not 35086.
- For median use shape-aware support, not a local padded cube. See
  [singleton policy](CHUNKPROCESSING_DELEGATION.md#median-follow-up).
  Float32 Rust total order distinguishes signed zeros and NaN encodings;
  do not infer a C++ NaN policy.
- With ChunkProcessing 04f8934, use the preferred typed scratch length for
  UInt8 and UInt16. On true 3D inputs the 3^3 network needs 27 elements;
  for 5^3 and 7^3 the UInt8 rolling histogram needs 16 KiB and the UInt16
  two-level histogram needs 64 and 128 KiB respectively, per worker.
  The plan budgets pooled capacity for three active axes because it only
  knows the plane area. Pass exactly the requested prefix of each rental;
  singleton axes and unspecialized cases use the minimum. No histogram
  state crosses planes. Keep the existing worker count, zero exterior,
  clipped support, independent planes and descriptor lifetime.

## Scalar binding update (34aff6c)

Use the matching library and .NET wrapper, including `Volumes.g.cs`.
The new overloads take contiguous spans, not lists of borrowed planes.

- `threshold level` selects `Native.ThresholdInto(ReadOnlySpan<T>, T, Span<byte>)`
  once at stage construction for signed and unsigned 8/16/32/64-bit integers,
  Float32 and Float64. Pass wide levels as `L` or `UL` literals for exactness. Round integer levels upward and clamp to T; convert
  floating levels to T without rounding to integers. Compare inclusively,
  with NaN comparisons false. Return exactly 0 or 1. Preserve metadata, read only active bytes, rent one
  output and make one call per chunk regardless of depth. No halo or copy.
- `thresholdZarrChunksUInt8` uses that byte kernel on the located chunk.
  Keep the index, layout and original host release path. Range semantics
  are unchanged. Same-type thresholds are now test/benchmark references
  only; see the [production cleanup audit](STACKPROCESSING_CORE_AUDIT.md#production-cleanup-audit).
- Dense minimum and maximum are reflected spatial filters, not pairwise
  comparisons. Dense median and endpoint resize do not accept independently
  held planes. Dense Gaussian uses reflected ZYX passes, not zero-padded XYZ.
  Streamed Int32 convolution now widens inputs and Float32 taps to Float64;
  8/16-bit integer passes use Float32. Keep the streamed paths; do not pack a volume, treat
  internal seams as exterior or infer new plane support from dense overloads.

## Fused planes and accumulating histograms

- After any scheduled Gaussian passes borrow the clipped radius-one
  Float32 interval. Use `Native.GradientPlaneInto` (X,Y,Z),
  `HessianPlaneInto` (XX,XY,XZ,YY,YZ,ZZ) or `LaplacianPlaneInto` (trace).
  `SobelMagnitudePlaneInto` takes the unsmoothed window. One synchronous
  call per output position; rent only 3, 6, 1 or 1 final planes respectively.
  Vector components inherit center metadata; scalar results stay unindexed.
  Return partial outputs on failure; the scheduler still owns input release.
  Compare finite differences exactly on representable fixtures, including
  mixed terms, and Sobel within 1e-6 absolute plus 1e-6 relative.
- For serial and parallel dense image histograms, call
  `Native.AccumulateHistogramInto(activeSamples, counts)` once per chunk.
  UInt8/Int8 and UInt16/Int16 use 256 and 65536 UInt64 bins respectively,
  indexed from the type minimum. Preserve existing counters, worker-private
  tables, merge order and exact nonzero map entries. Use `Native.MergeCounts`
  once per additional worker at completion. Propagate overflow;
  never reuse a failed table. No per-chunk count array or pixel copies.
  Sparse, estimated and user-binned histograms have different contracts.

## Geometry and banded distance (a782057)

- Use `Native.Resample2DInto` on a borrowed plane and `ResizePairInto`
  on the scheduler's lower and upper planes (possibly identical). Keep
  explicit XY spacing, Z fractions, endpoint repetition and interpolation
  mode. `Euler2DInto` uses linear sampling, inverse mapping for transforms
  (including the public chunk function), forward mapping for rotation.
  Supply H,W, radians and XY coordinates. Rent one unindexed result per
  call; do not copy, preconvert, or retain sources. Support UInt8, Int8,
  UInt16, Int16, UInt32, Int32, Float32 and Float64. Do not widen the
  convolution gate. Require exact integer results, exact representable
  identity samples, and absolute plus relative tolerance of 1e-6 for
  finite Float32 and 1e-12 for Float64 interpolation. Test UInt32 values
  beyond 2^24, Z ties, singleton axes, both Euler directions and pool balance.
  Verification so far is on macOS arm64.
- Keep the radius r, stride B and shared-window ownership for
  `signedDistanceBand`. Represent exterior Z slots with empty markers on
  the Rust route only. Exclude them from the descriptors: Rust supplies
  virtual Z background, not an XY frame. Rebase real planes locally;
  internal edges have r real neighbors, so local exterior cannot affect
  the strict cutoff. Use `Native.DistanceScratchFor` and one
  `Native.SignedDistanceSlabInto` per nonempty emit range. Borrow UInt8
  mask planes, rent independent Float32 outputs and private pooled field
  and line scratch per concurrent call. Return scratch even on failure.
  Allow for up to B+2r planes of doubles per worker plus line and table
  storage. Check nonzero foreground, negative inside, exact NaN mask at
  distance >= r, finite tolerance as above, short slabs and uneven tails.

## Acceptance

Use an independent voxel oracle, seams, fractional signed weights, singleton
axes, non-cubic images, kernels wider than input, partial final batches and
worker counts 1,2,3,4,6,8. Require exact integers and exactly representable
small examples. For migrated plane kernels require exact FMA results
for finite Float32 with representable partials. Do not apply C++ tolerance
to the new contract or require equality to a differently rounded backend.

Assert original storage, inactive tails, balanced ownership on completion,
early disposal and failure, output lengths and complete values. Keep overlap
alive before workers can release shared inputs. Stop between synchronous
calls/batches, not mid-pin. Compare complete outputs outside timing, in fresh
processes. Report first call, warm-up, repeated steady median and throughput,
RSS, live active bytes, managed allocation, rentals/returns and calls. Do not
equate allocation with RSS. Only address/descriptor traffic is allowed at
interop. Recheck TIFF and Zarr separately from resident stages. Keep timings
out of routine tests.

## Borrowed windows and histogram queries

The DSL and direct helpers share Rust's `MomentsThreshold`, `OtsuThreshold`
and `Quantile`. Histogram estimates use the same path as full histograms.
Dense arrays borrow consecutive counts with the signed or unsigned origin.
Left-edge arrays borrow their actual coordinates. Ordered maps (including
maps produced by dense reducers) materialize keys and counts once per query
batch, without reflection or sorting. Empty bins do not define a split.
The lower median uses integer ranks even above 2^53 samples. Explicit
coordinates are Float64: reject inexact Int64/UInt64 keys rather than
collapsing adjacent bins. Large offsets can still affect Float64 scores.

Median and extrema retain the specialized plane calls where available.
Other types use borrowed Z windows, one output plane per call. The planner
reads stateless per-call bounds from the loaded assembly's memory table
once, adding any incremental heap peak to typed scratch and descriptor
pool buckets per worker. The current filters have zero incremental heap
payload. This does not account for runtime overhead or opaque FFT plans.
Erosion follows the binding's reflected offsets. Gaussian smoothing keeps
the existing XYZ passes and zero exterior; the reflected ZYX API is not
an interchangeable optimization. Streamed labelling still uses slab joins.

### Development verification

StackProcessing `6e30887f` plus the working integration changes, ChunkProcessing
`66b1e13` with only `docs/CONSUMER_PROMPTS.md` modified. Used the
[source build](CHUNKPROCESSING_NUGET.md#source-development), Cargo release,
.NET 10 Release, macOS ARM64, `DOTNET_TieredCompilation=0`, no
`CHUNKPROCESSING_LIB` override. The argument order change is Rust-only. In particular,
.NET still takes the median destination **before** scratch and the
histogram accumulator **before** the read-only partial counts.
StackProcessing needs no adapter or additional buffer. All 394 solution
tests passed (232 StackProcessing, including 83 backend tests also run
separately). The loader probe confirmed both files under
`tmp/verify-66b1e13/host/bin/StackProcessing.Tests/release/`;
a dyld trace of the test executable confirmed the numerical dylib.
The copies staged in `lib/` matched these SHA-256 checksums:

- `ChunkProcessing.dll`: `89adc024f228c51e0a1e8392b5bcd369b28b306e9dd389ec0aeb97b97dca755f`
- `libchunkprocessing_ffi.dylib`: `b280dafa37ac07495aede9124e2e78d87032b564d1638fd1a1f48641ba604116`

These digests describe the local build before the
[LLVM toolchain repair](CHUNKPROCESSING_NUGET.md#development-verification-2026-12-28),
not a package.
All 556 `cp_` export names matched `01a8ad7`. In separate processes the
same single-worker probe produced byte-identical results (25,568 bytes)
for RGB round trips, projection, squared magnitude, prepared dense replay,
symmetric eigensystems, convolution, Z derivatives and real/complex XY
plus Z FFT spectra and inverses on odd and even shapes. With 16 warm-up
iterations, 100 iterations of the RGB, vector and replay subset (700 calls)
allocated zero managed bytes on the calling thread in either build.

The streamed radius-one erosion, opening and closing check uses direct
directional votes across uneven owners at widths 63, 64 and 65. Both
byte and packed paths must match exactly. This does not impose equality
between a zonohedral approximation and a Euclidean ball. Repeated opening
and closing of the centered block did not translate it.

All 21 managed binding scripts and the isolated missing-library test passed.
The separate `stream.fsx --long` probe checked 1,100,000 planes with one
`ConvolvePlaneInto` call per output, seven live chunks at peak, 224 KiB
peak rented capacity and 2,200,000 rentals returned. Cumulative managed
allocation was 1,127,872,504 bytes, not peak memory. Forced cancellation
returned all nine rentals. These are binding controls, not DSL timings.

## What is wired up

Use `median radius` instead of the former type-suffixed stages. The following dispatch counts apply to eligible inputs:

| DSL | Eligible | Successful calls |
|---|---|---|
| threshold | Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32, Float64 to byte | One per input |
| thresholdRange | For 8/16-bit integers if the Float32 range contains the type maximum, use typed threshold directly | One per input in that case, no Float32 rental |
| thresholdZarrChunksUInt8 | Located byte chunks | One per input |
| intensityStretchTo, vectorIntensityStretchTo | All 64 scalar pairs | One per nonempty component |
| vectorCross3D | Two three-component Float32 or Float64 fields | One per vector chunk pair |
| convolve | Int8, UInt8, Int16, UInt16, Int32, UInt32, Float32; finite odd kernels | One per output |
| convolveX/Y/Z, finite differences, boxFilter | Same seven types | One per output per axis |
| gaussianFilter, gaussianFilterXYZ | Same seven types and dedicated axis passes | One per active axis per output, zero for identity |
| median | All ten numeric types; nonnegative radius, clipped support | One per output |
| minimumFilter3D, maximumFilter3D | All ten numeric types; reflected 3x3x3 | One per output |
| momentsThreshold, otsuThreshold, quantiles | Dense, explicit or mapped histogram coordinates | One per threshold or quantile |
| gradientVector, hessianUpper, laplacian (including XYZ), sobelMagnitude | Float32 planes | One per output, in addition to any preceding Gaussian passes |
| imageHistogramDense and parallel dense image reducer | Int8, UInt8, Int16, UInt16 | One per input plus one merge per additional worker |
| resize, resample, resample2DNative, euler2DTransform and Euler stages | Eight scalar types | One per emitted plane, including repeated end pairs |
| [Rolling keypoints](#rolling-keypoints), including phase | Float32 planes or cast once on input | One logical advance per slice plus right flush; conversion counted separately |
| signedDistanceBand | UInt8 mask to Float32 | One per nonempty slab, including a partial final slab |
| Pointwise arithmetic, comparisons and ranges | Compatible typed spans (see KernelBackend) | One per operation per chunk |
| [clamp](#float32-clamp) | Float32, including reversed and non-finite bounds | One per nonempty input |
| cast, vectorCast, scalar intensityStretch | Eight scalar types above | One per nonempty component or scalar chunk; zero for same-type copy |
| computeStats, sumProjection, imageHistogramLeftEdges/FixedBins | Eight scalar types | One per chunk plus ordered statistics merges |
| histogramEqualization | Ten types for keys, eight for left edges, 8/16-bit integers for dense | Dense: one preparation per model and one call per chunk. Keys/bins: one preparation per enumeration and one call per nonempty chunk |
| symmetricMatrixEigenvalues, symmetricMatrixEigenvector, symmetricMatrixEigensystem | Six Float32 components | One per tensor chunk |
| FFT | Full and packed XY, windowed XYZ, Zarr | One per XY plane and one per Z window or tile per direction |
| addNormalNoise, addPoissonNoise, addSaltAndPepperNoise and WithSeed variants | Eight scalar types | One per active nonempty chunk; no-op copies on host |
| Three-component covariance | Float32 inputs | Ordered accumulation plus finalization |
| maskAnd, maskOr, maskXor, maskNot | Nonempty byte chunks | One per output |
| binaryWhiteTopHat, binaryBlackTopHat, binaryGradient, binaryContour and Windowed variants | Nonempty byte masks | One difference per output in addition to the line passes |
| vectorMagnitudeFloat32, vectorMagnitudeSquaredFloat32, projectVectorBasis | Three nonempty Float32 components | One per vector chunk, including all three projection outputs |
| Other convolution and Gaussian types | No compatible binding | Rejected |
| binaryErode, binaryDilate, binaryOpening, binaryClosing | UInt8 masks, radius 0..32 | One per directional pass per plane; zero for identity |
| readColor, writeColor | Vector RGB TIFF | One split or join per plane; zero for packed writes |
| structureTensor | Float32 gradients | One product per nonempty plane in addition to gradient and smoothing |
| Direct dense and left-edge merges | Equal disjoint UInt64 arrays | One per nonempty merge |
| StackChunk.invertIntensityFloat32 | Float32 | One scalar-minus-image call per nonempty plane |

The Gaussian route uses Rust planning and separate convolution calls, not
the resident XYZ kernel.
Float32 convolution assumes finite samples and representable partials;
the host does not scan images for eligibility. Median has its own total order.

[NativeKernels.fs](../src/Chunk/NativeKernels.fs) shares plane kernels,
thresholding and typed spans across direct chunk calls and stages. [KernelBackend.fs](../src/StackProcessing.Core/KernelBackend.fs)
adapts additional operations to the pipeline. At first numerical selection,
require managed API revision 11 or later and a ready native backend. The
binding checks ABI, native revision and required exports; the host caches
the result and includes the reason on failure. No retries or per-pixel checks.
Counters are process-wide; check deltas in isolated tests and benchmarks.

### Logical planes and volumes

Use `Shape2(height,width)` for a logical YX image. A planar window's
`Plane.Z` is its first global row. Use `Shape3(depth,height,width)` for
ZYX, even at depth one or when producing one plane per call. A chunk's
depth cannot select the mathematical rank: the same corner hole at the
inclusive limit closes in YX but stays open on a physical Z face in ZYX.
The existing volume DSL keeps its rank. See the [planar acceptance
probe](../benchmarks/ChunkBackend/Planar.md) for support, scratch,
memory measurements and mesh migration findings.

### Ownership correction (legacy padded windows)

Before integration, taking just the first output left five live rentals;
an interrupted input left four. Stress also exposed a race: a worker
could release its prefix before an earlier worker retained that overlap.
Neither problem is specific to Rust. The StackCore resource-window helper
now tracks pending inputs and padding around the same SlimPipeline window
generator. Before Parallel.For it reserves the part of the batch's released
prefix that other windows might still read. Items retained for the next
batch already have an owner. Mappers still release their own consumed
prefixes in finally blocks. The helper handles skipped workers, unpublished
outputs, incomplete inputs and early enumerator disposal. Non-resource
streams keep SlimPipeline.parallelCollect. No pin survives a kernel call.
Cancellation is cooperative between synchronous calls, not preemptive.

## Local build and verification

Use .NET 10 and Zarr.NET as in the [README](../README.md#install-and-run-studio).
For application tests and benchmarks, source mode and the
[development feed](CHUNKPROCESSING_NUGET.md#development-feed) are supported.
The standalone FSI probes below use the flat library layout from source
mode. To use that layout, first follow [source development](CHUNKPROCESSING_NUGET.md#source-development)
or point FSI at a RID-specific test publish.

```bash
dotnet build tests/StackProcessing.Tests -c Release
dotnet tests/StackProcessing.Tests/bin/Release/net10.0/StackProcessing.Tests.dll --sequenced
dotnet fsi --lib:tests/StackProcessing.Tests/bin/Release/net10.0 --exec benchmarks/ChunkBackend/AxisProbe.fsx
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:tests/StackProcessing.Tests/bin/Release/net10.0 --exec benchmarks/ChunkBackend/TypedSpans.fsx
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:tests/StackProcessing.Tests/bin/Release/net10.0 --exec benchmarks/ChunkBackend/Replay.fsx
dotnet build benchmarks/ChunkBackend -c Release
.venv-benchmarks/bin/python benchmarks/ChunkBackend/run.py benchmarks/ChunkBackend/bin/Release/net10.0/ChunkBackend.dll tmp/migration.csv --migration
```

In isolated copies of the Release test output, run the test DLL with
`--sequenced --filter-test-list Backend`, then separately
omit either the wrapper or Rust library and run with `SP_TEST_MISSING=1`
and `--sequenced --filter-test-case "missing wrapper"`. This variable only
selects a test. Keep copies isolated from other native search paths.
See [results](CHUNKPROCESSING_RESULTS.md) for measurements and historical
comparisons. For old implementations use a separate checkout at `1cec8cd0`.
