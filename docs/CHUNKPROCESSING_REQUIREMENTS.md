# Requests for the ChunkProcessing development thread

Start with the [migration backlog](CHUNKPROCESSING_REMAINING.md) to distinguish open binding requests from work StackProcessing can do now.

## Histogram threshold regression to keep (not a Rust defect)

For `HistogramView.Explicit` with keys `[0, 2, 10]` and counts `[3, 0, 3]`,
both moments and Otsu should return **5**, the midpoint of the two occupied
bins, just as for keys `[0, 10]` and counts `[3, 3]`. Please keep both
forms in the binding regression tests. The development Rust library passed
both cases. It was StackProcessing's former F# moments implementation that
returned **1** by using the empty bin as the upper endpoint.

## CPU follow-up (bbe6819)

See the [consumer measurements](../benchmarks/ChunkBackend/CpuAudit/README.md).
These are requests for synchronous numerical bindings, not for pipeline changes.

1. Expose mixed-type `Native.StretchInto(ReadOnlySpan<S> src, double lo, double hi, double start, double end, Span<D> dst)`
   for Float32 to UInt8/UInt16 and UInt16 to UInt8 first. Use the existing
   Rust `stretch_into<S,D>` contract: working precision by pair, one final
   saturating nearest-even store, inverted outputs, explicit endpoint and
   nonfinite behavior. Test tails, ties, NaN, infinities and out-of-domain
   values. Show when this is bit-identical to stretch then cast; intermediate
   integer saturation can make fusion a different operation. Measure against
   two calls at 256 squared and 1024 squared. No scratch image or heap.
2. Delivered via `Native.MinimumWindowInto` and `MaximumWindowInto`.
   StackProcessing can borrow independent planes for all ten numeric types.
3. For `vectorCross3D`, add `Native.Cross3Into(ax,ay,az,bx,by,bz,x,y,z)`
   with six equal-length read-only component spans and three disjoint writable
   spans, Float64 first, Float32 if useful. Two fields, not one constant
   reference vector. Preserve operand order and separate product rounding.
   Test antisymmetry, aligned vectors, cancellation and tails. No packing.
4. Expose UInt32 fixed and axis convolution in .NET when available, with
   the same plane and workspace signatures as Int32. Verify identity at
   UInt32.MaxValue, cancellation above 2^24, ties and per-pass saturation.

For all requests validate before writing, borrow only for the call, leave
scheduling to StackProcessing and include allocation and native dispatch checks.

## Plane views and XY operators: delivered

ChunkProcessing ceaf0e2 delivered both in source. StackProcessing now
uses the [plane contract](PACKED_BINARY.md#plane-contract-chunkprocessing-ceaf0e2)
for fixed and axis convolution, median, extrema and binary morphology.
The following is the original acceptance brief, not an open request.

1. Extend the .NET input descriptor to
   `Plane(ulong Z, byte[] Storage, int ByteOffset, int ByteLength)`.
   Keep zero-offset construction convenient. Pin only for the synchronous
   call; advance the pointer before constructing the native descriptor.
   Check nonnegative offset and length, bounds without overflow, alignment
   and overlap with writable spans. Accept repeated owners at disjoint
   offsets and independent owners in the same window. Test poisoned guards,
   a partial last slab, mixed depths and equality against independent planes
   for convolution, median and packed morphology. No halo copy. Existing
   destination spans already support offsets.
2. Provide an explicit XY morphology plan (e.g. `BinaryPlanXY(filter,radius)`)
   with documented 2D support, directions, anchors and boundary rules,
   reusing byte and packed pass interfaces. Do not select XY based on
   input owner depth. Test a true 2D image, a one-plane volume with 3D
   exterior semantics, and a single plane inside a deeper split volume.
   Keep the existing 3D contract. Generalize to active-axis selection
   where appropriate; no new storage owner or separate 2D image type.

## Packed byte admission: performance follow-up

Profile `Native.PackMaskInto` separately from unpack, threshold and pass
execution. For 32 x 1024 squared pixels, single-worker packing + opening
+ unpack took 22.74 ms versus 12.39 ms for UInt16 threshold + packed
opening + unpack. See the [comparison](../benchmarks/ChunkBackend/Packed/README.md#managed-binary-integration).
Check the cost of the independent `Mask::canonical` scan, e.g. compare a
vectorizable validation reduction with the short-circuit scan. Keep strict
0/1 rejection, guard bytes and invalid-input destination guarantees.
Test invalid bytes at the start, middle and end. No extra image or
unchecked grayscale admission.

## Direct packed producers: requested

Extend the existing .NET UInt16 `ThresholdPackedInto` and `ComparePackedInto`
signatures to the other supported scalar inputs, starting with UInt8 and
Float32. Add `RangePackedInto(ReadOnlySpan<float> src, float lower, float upper,
ulong width, Span<ulong> words)` matching the inclusive Float32 range kernel.
This removes the temporary full byte mask used for admission, particularly
on the path from byte images to morphology. Keep typed thresholds (including
exact Int64/UInt64), borrowed inputs, caller-owned words and bounded scratch.
Compare unpacked results with the byte kernels at ties, NaNs, integer limits,
and odd widths over multiple rows and planes. Check guards and allocations.

## Packed morphology: delivered in source

The [StackProcessing trial](../benchmarks/ChunkBackend/Packed/README.md)
used an experimental bridge to benchmarks/packed/bits.rs. The new
[packed DSL](PACKED_BINARY.md) uses the .NET binding directly, including
comparison, logic, complement and foreground counts. Delivered contract:

- `Native.PackMaskInto(ReadOnlySpan<byte> mask, ulong width, Span<ulong> words)`
  and `UnpackMaskInto(ReadOnlySpan<ulong> words, ulong width, Span<byte> mask)`.
  Canonical 0/1 input and output, little X first, zero high tail bits in
  every row, height derived from whole active rows. Define how invalid mask
  bytes are handled; don't silently assume arbitrary grayscale is canonical.
- `Native.ThresholdPackedInto(ReadOnlySpan<ushort> src, ushort level, ulong width, Span<ulong> words)`.
  Inclusive comparison, at most 1 KiB of stack scratch for blocked encoding.
- `BinaryPass.ApplyPackedInto(ulong depth, ulong height, ulong width, ulong z,
  ReadOnlySpan<Plane> planes, Span<ulong> output)`. Reuse BinaryPlan and
  InputRange, same signed directions, even anchors and clipped support. Width
  in pixels, 8 * ceil(width/64) active bytes per row. Validate descriptors,
  alignment, dimensions, missing support and aliases before writes. Avoid
  mirroring prototype coefficients, limiting support to four owners or
  silently treating unsupported radii as identities. Report supported
  radii at plan time. Test all supported plans against decoded byte passes.

One synchronous single-worker call per plane per pass; no heap or retained
pins, no internal queue. StackProcessing decides when to pack, owns all
buffers and schedules forks. Require exact edges, singleton dimensions,
63/64/65 and 1023/1024/1025 widths, poisoned buffers, inactive guards,
threshold ties and zero allocations. Keep byte kernels for byte consumers.

## Earlier handover

Host update: the required Rust binding replaces all custom computational
C++ exports. No further upstream work is needed to remove those exports.
See [current routing](CHUNKPROCESSING.md#what-is-wired-up) before treating
older requests below as outstanding. TIFF I/O is host-owned. The
optional `lowlevel` helper is outside the production build.
[Batched symmetric eigensystems and prepared replay](CHUNKPROCESSING_NUMERICS.md)
are integrated as of ChunkProcessing `a6a1ef9`. [Issue #8](CHUNKPROCESSING_INTEGER64.md)
is integrated for the .NET operations delivered in `1b2cb73`.

Handover baseline: ChunkProcessing `68f9e20` with its working-tree
handover, StackProcessing `92a533c0`. Check the current bindings before adding
APIs. See the [StackProcessing migration plan](CHUNKPROCESSING_DELEGATION.md#retiring-computational-c-calls)
for the host side. See section 9 for the historical FFT request.
Mirror new calls in a versioned
C ABI with checked element counts and status codes. Ship and test matching
wrapper/native builds; verify exports at build time, not by runtime operation
discovery. Don't change existing v1 semantics. Provide
64-bit Windows, Linux and macOS builds. Rust remains synchronous, single
threaded, without IO, pool management or callbacks. Host supplies all memory.

Use the existing Plane(ulong Z, byte[] Storage, int ByteLength) convention,
ascending contiguous Z, full native-endian XY planes, X fastest. Accept
independent oversized rentals. Validate active lengths, alignment, products,
weights, coverage and disjoint output before writing. Release all pins on
errors, including partial setup. No hidden copies, conversions, scratch images
or heap allocations during application. Test guard bytes, pointer identity,
missing interior planes, aliasing, invalid shapes, concurrent disjoint calls,
and weak-reference/pin cleanup in every wrapper. Compare against pinned
StackProcessing API behavior; ChunkProcessing defines migrated arithmetic.
Preserve MPL and applicable Gorpho/pygorpho MIT attribution.

## Harris and Forstner (integrated)

[Audit and allocation baseline](STACKPROCESSING_CORE_AUDIT.md#current-audit),
Integrated with ChunkProcessing `0fffbca`.
Use `PlanTensorKeypoints(sigma, rho)` and the rolling composition in
ChunkProcessing's `benchmarks/keypoints/Streaming.cs`, not a packed volume.
The benchmark favors composition over the resident Rust `TensorPlan`.
Rebuild wrapper and native library together before integration.

Delivered .NET operations, synchronous, single worker:

```csharp
void TensorResponse3Into(ReadOnlySpan<float> xx, ReadOnlySpan<float> xy,
    ReadOnlySpan<float> xz, ReadOnlySpan<float> yy, ReadOnlySpan<float> yz,
    ReadOnlySpan<float> zz, TensorResponse kind, float k, Span<float> dst);

int StrictMaximaPlaneInto(Shape2 shape, ReadOnlySpan<float> previous,
    ReadOnlySpan<float> center, ReadOnlySpan<float> next,
    double threshold, Span<int> indices);
```

- Use the existing six-component order. Compute Float32 determinant and
  trace directly, without eigendecomposition. Harris: `det - k*trace^3`.
  Forstner: zero for `trace <= 1e-12f`, otherwise `det/trace`; ignore k.
  Allow arbitrary equal active span lengths. Reject mismatches and output
  aliasing before writing. No hidden allocations.
- For each interior XY sample, promote the center value to double for
  `>= threshold`. Reject if any of the 26 neighbors is greater or equal
  (test NaNs explicitly against the F# reference). Return the number of
  increasing row-major XY offsets written. Caller supplies capacity for
  at most `max(width-2,0)*max(height-2,0)` offsets. Check shape, capacity,
  offset range and aliasing before writing. No points if either extent
  is below three. Reuse one index buffer per worker.
- Use `PlaneBoundary.Replicate` for XY axis passes and central differences.
  Keep supplied Z halo planes as real inputs, including zero source padding.
  Do not reset intermediate results at internal chunk boundaries.
- Set Float32 error budgets in advance using analytic or higher-precision
  expectations, independent of the old F# loops. Test diagonal, singular
  and mixed tensors, the trace cutoff, equal
  neighbors, threshold equality, partial planes, borders, degenerate
  shapes, invalid buffers, untouched tails and partition invariance.
  Benchmark the composed streaming path before adding a fused detector.
  See [host acceptance criteria](CHUNKPROCESSING_REMAINING.md#keypoint-windows).

## Hessian, LoG and DoG (integrated)

Delivered in ChunkProcessing `0fffbca` and [integrated in the host](CHUNKPROCESSING_RESULTS.md#rolling-detectors).
The following records the contract, not an open request.
Reuse Gaussian axis passes and independent full XY planes. The host manages
scale and Z scheduling, buffer reuse, halo availability, output grouping
and global coordinates. ChunkProcessing owns numerical kernels, required
support and local selection. Do not require a contiguous volume or pyramid.

1. **LoG and Hessian stencils.** Add `PlaneBoundary` overloads to
   `LaplacianPlaneInto` and `HessianPlaneInto` like `GradientPlaneInto`.
   Keep zero as the existing default. Replicate XY including diagonal
   accesses; use supplied Z neighbors. With Gaussian radius r, source
   support is r+2 per side including strict spatial maxima. Reuse
   `StrictMaximaPlaneInto`. [LoG](../src/StackProcessing.Core/StackKeypoints.fs#L109)
   scores are sigma^2 * abs(laplacian), not signed Laplacian. Float32
   can compose existing Abs and Multiply calls; consider a fused score
   only if it saves significant traffic. No tensor or eigenvalues needed.
2. **Hessian scores.** Provide `HessianResponse3Into(xx, xy, xz, yy, yz,
   zz, kind, sigma, dst)` on six borrowed Float32 spans and one caller
   output, or benchmark a fused plane stencil that avoids six rentals.
   [Current formulas](../src/StackProcessing.Core/StackKeypoints.fs#L125):
   scale all three by sigma^6. Blob uses abs(det H), no eigensolver.
   With a >= b >= c the absolute eigenvalues in descending order, Tube
   uses b*c/(a+1e-12), Sheet a*c/(b+1e-12). Preserve these definitions
   unless explicitly revising the numerical contract. No eigenvector output.
3. **DoG: one stateless extrema kernel, not a rolling detector.**
   Reuse Gaussian axis passes and pointwise subtraction for the agreed
   precision. The new operation is:

   ```text
   StrictScaleExtremaPlaneInto(shape, lower, current, upper, contrast, indices) -> count
   ```

   Each present argument among lower/current/upper describes three
   independently borrowed, **already differenced** planes at Z-1, Z, Z+1
   for that DoG scale. Evaluate only the middle plane of current. At the
   first or last scale the caller explicitly omits lower or upper,
   respectively. A missing interior neighbor is not an endpoint.

   Require abs(center) >= contrast. Select strict maxima **and** minima
   against all 80 neighbors (53 at scale endpoints). Reject ties and
   skip XY borders. Write increasing flat XY offsets into caller-owned
   indices and return the count. No input packing, allocation, retained
   pointers, callbacks, iterator, ring buffer or state between calls.
   The same inputs must give the same result in any call order.

   **StackProcessing alone rolls Z and scale.** It selects scales, schedules
   the blur and subtraction calls, supplies neighbors and owns every buffer
   and its lifetime. ChunkProcessing must not advance a window, construct
   a pyramid or emit point sets. See the [host responsibilities](CHUNKPROCESSING_REMAINING.md#dog-scheduling).

Historical LoG and DoG used Float64. For Float32 comparisons, set error
budgets against independent high-precision references, including nearly
equal blurs, threshold crossings and ties. Separate arithmetic differences
from partitioning: require identical results for the same arithmetic
across strides, partial tails and worker counts. Test quadratic fields,
diagonal and rotated Hessians, repeated eigenvalues, bright and dark blobs,
adjacent-scale vetoes, first/last scales, physical edges and singleton
axes. Check failed calls leave buffers unchanged and successful calls
allocate nothing. Test the selector with hand-built neighborhoods in
shuffled order. Test rolling memory and cancellation in StackProcessing.

## Extended Float32 clamp (delivered and integrated)

Delivered in ChunkProcessing `83bbf98` and used for all bounds via
[KernelBackend](../src/StackProcessing.Core/KernelBackend.fs):

```csharp
Native.ClampExtendedInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst)
```

The original `ClampInto` remains strict. StackProcessing uses the new
`cp_v1_clamp_extended_f32` binding through the existing unary scheduler.
[Contract and intentional changes](CHUNKPROCESSING.md#float32-clamp):

- For finite ordered bounds match `ClampInto` exactly, including equal
  bounds and both orders of signed zero. Apply the lower bound first and
  the upper bound last. Permit infinities (including one-sided limits).
- For reversed bounds return the upper bound for non-NaN inputs. Propagate
  NaN if the input or either bound is NaN. Require identical non-NaN bits
  and NaN classification for scalar tails, vector lanes and split inputs.
  Historical F# scalar min/max and hardware vector min/max need not agree
  on these cases. Record intentional changes rather than replicating
  platform-dependent results.
- Equal active lengths, disjoint borrowed input and caller-owned output.
  No halo, intermediate image, conversions, allocations, retained pointers
  or internal threads. Reject overlap or length mismatch before writing.
- Test empty spans, singletons, lengths around SIMD widths, uneven splits,
  oversized guarded rentals, infinities, NaNs, signed zeros, equal and
  reversed bounds. Compare ordered cases with the current API and benchmark
  the ordinary path to guard against regression.

[Backend tests](../tests/StackProcessing.Tests/BackendTests.fs) cover
dispatch, indexed sources, uneven splits and pool balance on success and
failure. The managed SIMD callbacks live only in
[ReferencePointwise](../benchmarks/ReferenceKernels/ReferencePointwise.fs).
No further binding request is open for Float32 clamp.

## Fused Float32 outer product (delivered and integrated)

Delivered in ChunkProcessing `09357b2`, including
`Logic.cs` and `cp_v1_outer_product3_f32`. Rebuild both libraries together.
See the [streamed comparison](CHUNKPROCESSING_RESULTS.md#streamed-structure-tensor).
The binding operates on an existing three-component gradient field.
The consumer is [structureTensorOuterProductFloat32](../src/StackProcessing.Core/StackChunk.fs#L1008).
StackProcessing already schedules the gradient and subsequent Gaussian
passes. Calling the full Rust `TensorPlan` would recompute the gradients.
Only the pointwise product belongs in this call.

Method on `Native`, following `Project3Into`:

```csharp
public static void OuterProduct3Into(
    ReadOnlySpan<float> gx, ReadOnlySpan<float> gy, ReadOnlySpan<float> gz,
    Span<float> xx, Span<float> xy, Span<float> xz,
    Span<float> yy, Span<float> yz, Span<float> zz);
```

- For each sample `(x,y,z)`, write `(x*x, x*y, x*z, y*y, y*z, z*z)` in
  exactly that order, using Float32 multiplication. No normalization,
  smoothing, reduction or conversion. No halo or shape arguments.
- All nine spans have the same positive active element count. Inputs may alias each
  other. Reject overlap involving any destination and mismatched lengths
  before writing anything. Pass separate pointer/count pairs through the
  private ABI. Never touch unused capacity in oversized rentals.
- Read three independently allocated components and write six caller-owned
  components in one traversal. Use constant workspace, no packed temporary,
  no heap allocation, no internal workers and no pins beyond the call.
  StackProcessing supplies the six pooled outputs and handles release.

Acceptance:

1. Check `(2,-3,5) -> (4,-6,10,9,-15,25)`, repeated inputs, singleton
   spans, SIMD tails and partitioned versus whole-volume results. Compare
   all six outputs to scalar Float32 products, including signed zeros,
   infinities and NaNs (compare NaNs by classification).
2. Verify immutable inputs, guard bytes, rejection without partial writes,
   concurrent disjoint calls and zero warmed managed allocations.
3. Benchmark the .NET call including pinning against the existing F# SIMD
   loop on small and large planes, with identical preallocated buffers and
   one worker. Report warm median throughput and allocations. StackProcessing
   tests the complete streamed tensor pipeline and dispatch counts.

## Remaining ChunkFunctions bindings

**Delivered and integrated** from the typed-span update (`4df8344`) with
`TypedSpans.g.cs`: statistics and ordered projection, accumulating binned
histograms, all 56 distinct scalar conversions and fused intensity stretch.
See [host contract](CHUNKPROCESSING.md#typed-spans-and-stage-names) and
[results](CHUNKPROCESSING_RESULTS.md#typed-span-stages). No further binding
requests for these routes. The eight types are signed/unsigned 8-, 16- and
32-bit integers, Float32 and Float64. Keep 64-bit integer conversions on
the host until precision and saturation around 2^53 and the limits are
specified. Reversed stretch input is invalid; inverted output is supported.

**Delivered and integrated**: ordered equalization and noise (`Replay.g.cs`).
All five priorities are now connected. See the [host contract](CHUNKPROCESSING.md#ordered-replay-and-noise)
and [measurements](CHUNKPROCESSING_RESULTS.md#ordered-replay-and-noise).
The signatures below describe the delivered overloads for T, including
the [prepared dense optimization](CHUNKPROCESSING_NUMERICS.md).

### Ordered equalization

```csharp
void PrepareEqualization(ReadOnlySpan<ulong> counts, Span<ulong> prefix,
                         Span<ulong> rank);
void EqualizeDenseInto(ReadOnlySpan<T> src, ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix, Span<ulong> rank, Span<T> dst);
void EqualizeKeysInto(ReadOnlySpan<T> src, ReadOnlySpan<T> keys,
    ReadOnlySpan<ulong> counts, ReadOnlySpan<ulong> prefix,
    Span<ulong> rank, Span<T> dst);
void EqualizeBinsInto(ReadOnlySpan<T> src, ReadOnlySpan<double> leftEdges,
    ReadOnlySpan<ulong> counts, ReadOnlySpan<ulong> prefix,
    Span<ulong> rank, Span<T> dst);
```

Dense supports signed and unsigned 8/16-bit domains. Keys and bins
support all eight types. StackProcessing owns the first sweep, ordered
replay and per-enumeration state. For historical comparisons use host
`b9f7a42b`: the current direct mapper factories also call Rust.

**Integrated: prepared dense replay (issue #3).** The following overload is used for
models built by PrepareEqualization:

```csharp
void EqualizePreparedDenseInto(ReadOnlySpan<T> src,
    ReadOnlySpan<ulong> prefix, Span<ulong> rank, Span<T> dst);
```

Check shapes, disjointness, initial zero and positive total on each call.
Derive each count from adjacent prefixes. Validate accessed bounds and
rank before use, including empty bins; do not assume other bins have
been checked by this call. Document that callers must preserve the prepared
prefix and discard partial output/state on error. Keep signed offsets,
rank wrap, overflow safety and rounding identical to EqualizeDenseInto.
No retained pointers, allocations or concatenated chunks. Target O(samples)
application after O(bins) preparation.

Compare full and prepared outputs and ranks for both 16-bit types at
257, 8,192, 65,536 and 262,144 samples. Mix calls sharing the same ranks;
cover zero counts, ties, extreme counts, malformed shapes and corrupt
accessed entries. Benchmark small spans against the host shortcut before
removing it.

### Noise

```csharp
void AddNormalInto(ReadOnlySpan<T> src, double mean, double stddev,
                   ulong seed, ulong firstSample, Span<T> dst);
void AddPoissonInto(ReadOnlySpan<T> src, double lambda,
                    ulong seed, ulong firstSample, Span<T> dst);
void SaltAndPepperInto(ReadOnlySpan<T> src, double probability,
                       double pepper, double salt, ulong seed,
                       ulong firstSample, Span<T> dst);
```

All eight types are connected. StackProcessing selects defaults, a seed
per enumeration and cumulative logical offsets. Poisson adds counts up to
a supported mean of 2^40; the historical normal approximation is not the
reference. Flat ranges are sufficient for ordered contiguous streams.
A noncontiguous tile scheduler would need explicit logical row offsets
before claiming equivalence under reordering. No new noise binding needed now.

### Not requested now

No FFT changes. Keep generic maps, typed folds, geometry metadata, sampling
policy and arbitrary exact dictionaries in F#. Rust `geometry::crop_into`
could support a future crop binding, but first compare direct row copies;
avoid a second layout API without a measured need. The six finite difference
tables do not justify another call per plane. Do not duplicate existing
axis, median, dense accumulation, geometry, distance or stencil bindings.

Both sibling check scripts now reference the compiled host pair.
The frozen threshold fixture passes with the rebuilt assemblies.
For comparisons in ChunkProcessing's `benchmarks/typed.fsx`, use a saved
StackProcessing `37b8a8a7` build for the old SIMD helpers. Current
`ChunkCore.ChunkFunctions.computeStats` and `castUInt8SpanToFloat32`
already call the Rust binding, so those comparisons would measure adapter
overhead, not F# versus Rust.

## Delivered computational C++ replacements

**Delivered:** six-type fixed and axis convolution, shape-aware median,
and bounded descriptor workspace. No request for C++ rounding emulation.
Next: validate native assets and pair wrapper builds on Windows, Linux
and macOS. A v1 version probe alone cannot identify every kernel revision.

Use dense views, singleton lists (dense fast path) and independent slabs
where applicable, disjoint outputs and caller scratch. Never treat a storage
seam as a physical boundary. Test the same logical input with all layouts.

**Delivered and integrated:** explicit-scale 2D
resampling, paired resize, Euler transforms and banded signed distance
(section 8), accumulating dense counts and checked merges (section 6),
Float32 Sobel magnitude and fused derivatives (section 7). General affine
and full resize queries remain separate extensions.

Vector fields already have independent components. Reuse scalar axis calls
per component first. Only request a batched component binding if measurements
justify it. Do not mirror unused C++ exports just for symbol parity.

## 1. Fixed kernels (integrated)

Use ConvolvePlaneInto for UInt8, Int8, UInt16, Int16, Int32 and Float32.
No dense wide correlation workaround. See the [host contract](CHUNKPROCESSING.md)
and ChunkProcessing spec/numerics.md. Require bit-exact ordered Float32
FMA, per-pass saturating nearest-even integer stores and unchanged tails.
Retain the Int32 precision and UInt8/Int8 half-tie fixtures.

## 2. Axis passes (integrated)

ConvolveAxisPlaneInto uses the same standard. Keep AxisInputRange,
MedianRequirementsFor and PlaneWorkspaceBytes stable. Exercise clipped
supports above 64 actual inputs with a distinct table per simultaneous call.
Do not restore the old 11/63 support limits. Keep X6 and historical Y6 and Z6
as fused-oracle tests, not compiler-profile selection. Require the seven-tap
UInt16 Gaussian X/Y centers 25501 and 31816, not 25500 and 31817.


### Gaussian identity and planning (delivered and integrated)

`Native.PlanGaussianAxis(double sigma, uint? windowSize)` is now called
before any host width default, queue construction or output rental in the
ChunkProcessing route. Both signs of zero omit the corresponding pass,
even with explicit support. All inactive means forwarding the original
owner with its metadata and exact bits. Width one at positive sigma is
still an active pass. Derivatives retain their own windows.

Preserve [46155,32012,29087], sigma 1, three taps -> center 35087.
The historic resident 35086 is not a target. StackProcessing continues
to schedule individual XYZ passes rather than the resident implementation.


## 3. Binary zonohedral lines (integrated)

```csharp
BinaryPass[] Native.BinaryPlan(BinaryFilter filter, uint radius);
(ulong First, int Count) BinaryPass.InputRange(ulong depth, ulong z);
void BinaryPass.ApplyInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, Span<byte> output);
```

No new line API is needed. The pass exposes Before and After; signed XYZ
direction and length L are internal. Allocate the plan once, not per slice.
Use the existing 0..32 table (0 identity, omit lengths <=1), never reorder
or reverse lines. Parameter t runs from -floor((L-1)/2) to floor(L/2);
the min/max of t*dz determine the clipped halo. Dilate by OR and erode
by AND of shifted 0/1 bytes with zero exterior even for erosion. No persistent
state. Test signed even anchors, diagonal faces and corners, radii 0,1,3,5,32
and reject 33. Compare every pass with StackProcessing and benchmark radii
1,3,5 end-to-end including intermediate rentals.

## 4. Byte logic and three-component math (implemented)

Delivered in `bindings/dotnet/Logic.cs` alongside MagnitudeInto. These are bindings of existing
Rust kernels in intensity.rs and components.rs, not new algorithms.

```csharp
void LogicInto(Logic op, ReadOnlySpan<byte> a, ReadOnlySpan<byte> b, Span<byte> dst);
void NotInto(ReadOnlySpan<byte> src, Span<byte> dst);
void SquaredMagnitudeInto(ReadOnlySpan<float> x, ReadOnlySpan<float> y,
    ReadOnlySpan<float> z, Span<float> dst);
void Project3Into(ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> z,
    ReadOnlySpan<float> rows, Span<float> a, Span<float> b, Span<float> c);
```

Equal active lengths N, except nine row-major weights. Constant scratch.
And/Or/Xor are bitwise; Difference is 1 iff a is nonzero and b zero, not
subtraction. Not tests zero. Difference completes eight composite morphology
stages after the pass integration. Keep forks and pairing in StackProcessing.
Test all 256 x 256 byte pairs, repeated read-only components, output overlap
rejection, (3,4,0) -> 25, non-symmetric basis, singleton and vector tails.
Do not implement squared norm by squaring a rounded square root. A future
field-field dot product needs two sets of component spans, not a constant
reference vector. No packed vector temporary.

## 5. Pointwise passes (delivered)

```csharp
void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst);
void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, float b, Span<float> dst);
void ArithmeticInto(Arithmetic op, float a, ReadOnlySpan<float> b, Span<float> dst);
void UnaryInto(Unary op, ReadOnlySpan<float> src, Span<float> dst);
void ShiftScaleInto(ReadOnlySpan<float> src, float shift, float scale, Span<float> dst);
void ClampInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst);
void CompareInto(Relation op, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<byte> dst);
void RangeInto(ReadOnlySpan<float> src, float lo, float hi, Span<byte> dst);
void ThresholdInto(ReadOnlySpan<T> src, T level, Span<byte> dst); // eight concrete overloads
void CastInto(ReadOnlySpan<ushort> src, Span<float> dst);
void CastInto(ReadOnlySpan<float> src, Span<ushort> dst);
```

Expose concrete byte and ushort comparison overloads and byte/float casts
as well. All use flat active spans, including thick chunks. No scratch.
Use explicit ABI operation codes, not Rust enum layout. Start with Add,
Subtract, Multiply, Abs, Square, Sqrt, Log and inclusive Range. Keep operand
order; F# resolves double parameters once. ShiftScale = (x + shift) * scale.
Threshold is integrated for signed and unsigned 8/16/32-bit integers,
Float32 and Float64. The .NET comparison is inclusive with 0/1 byte output.
The host also uses the byte overload for located Zarr chunks. No file
format, layout or LocatedChunk is needed in the binding.

Do not silently substitute Rust's checked division for IEEE Float32. Either
add an explicit IEEE operation without a divisor pre-scan or leave division
in F#. Match the selected operand for equality, NaN and +/-0 in min/max.
Test scalar-left subtraction/division, zero divisors, NaNs, infinities,
threshold endpoints, integer half ties, saturation and scalar/SIMD tails
against the actual cast path. Keep incompatible combinations on the host.
StretchInto now handles inverted output ranges in one pass.

## 6. Ordered reductions (typed spans delivered)

**Integrated:** `AccumulateHistogramInto(ReadOnlySpan<T> src, Span<ulong> bins)`
for byte, sbyte, ushort and short. Increment existing bins directly
in sample order; no clearing, partial histogram, allocation or parallelism.
Preserve HistogramInto's overwrite semantics separately. Same offsets and
length checks. Reject aliases before mutation. Check count overflow; discard
the accumulator on execution failure. Test seeded nonzero bins, repeated
calls, empty spans, signed minima, short tails, overflow and equality to
HistogramInto on the concatenated samples. Benchmark many small slices
against the current F# in-place loop, especially 65536 bins.

**Binding follow-up (a782057):** `cp_v1_merge_counts` maps every core
error to INVALID, so checked overflow reaches .NET as ArgumentException,
unlike AccumulateHistogramInto's OverflowException. Preserve rejection
before mutation; distinguish ImageError::Overflow as status 4 if compatible
with the ABI. Test an overflowing last bin with a nonzero first increment:
the whole target must remain unchanged.

```csharp
Statistics StatisticsOf(ReadOnlySpan<float> src);
Statistics Merge(Statistics earlier, Statistics later);
void HistogramInto(ReadOnlySpan<byte> src, Span<ulong> bins);
void HistogramInto(ReadOnlySpan<ushort> src, Span<ulong> bins);
void MergeCounts(Span<ulong> counts, ReadOnlySpan<ulong> partial);
void AccumulateProjection(ReadOnlySpan<float> plane, Projection op, Span<float> sum);
void UpdateCovariance3(ref Moments3 state, ReadOnlySpan<float> x,
    ReadOnlySpan<float> y, ReadOnlySpan<float> z);
void Covariance3Into(in Moments3 state, Span<double> rows);
```

Use small value records, not handles retaining inputs. Statistics has UInt64
count, Float64 min/max/sum/mean and centered sum of squares. Keep sample
variance distinct from population covariance. HistogramInto **overwrites**
256/65536 counters (2/512 KiB per concurrent partial). Include signed
overloads indexed from the type minimum. Merge with checked addition.
One zero-initialized WH accumulator per projection, updated in Z order.
Only count emitted pixels, never halos. F# decides sample selection,
parallelism, merge order, end of stream and estimator stopping criteria.

Moments3 is a fixed specialization: count, three
sums and six symmetric products in Float64. Update in traversal order with
no per-call allocations. Return nine row-major population covariance entries.
Test across uneven splits, constant data, empty partials, empty final input,
count overflow and known covariance. Match the reference before regrouping
floating sums. Compare eigenvectors up to sign and repeated eigenspaces by
projector. For ordered equalization, request separate prefix and mutable
occurrence spans per job; test sampled-count wraparound and empty bins.
Do not use the dense policy for sparse interpolation.

## 7. Stencils on borrowed planes

For the implemented signatures below, Shape3 is three UInt64 extents (D,H,W).
Planes are independent, with explicit Z. Restrict these initial calls to
full XY and a single output Z, unless explicitly returning a slab.

```csharp
void SobelMagnitudePlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, Span<float> dst);
void GradientPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
    Span<float> dx, Span<float> dy, Span<float> dz);
void HessianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
    Span<float> xx, Span<float> xy, Span<float> xz, Span<float> yy, Span<float> yz, Span<float> zz);
void LaplacianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed, Span<float> dst);
```

**Delivered:** typed median. No further ChunkProcessing work requested.

**Integrated:** Float32 Sobel magnitude needs radius one
and constant scratch. Compare all faces and edges, support larger than the
image, missing interior planes and the current composed implementation.

The last three are integrated fused derivatives. Input has
already been smoothed once. Use radius one, Float32, zero exterior, the
host's [sign, mixed-derivative order and component order](../tests/StackProcessing.Tests/BackendTests.fs#L739).
Return components separately; avoid temporary images for mixed derivatives
or trace. Test asymmetric ramps, impulses, quadratic polynomials, cross terms,
per-component parity and Laplacian vs trace. Benchmark against the historical
C++ stages at `1cec8cd0` and the Rust axis composition including pinning. Match the
Float32 intermediate rounding in XY, XZ and YZ, not just the analytic
derivative. For one output plane the composed Hessian takes 13 axis calls;
target one call and six final planes with bounded line scratch only.
Do not start a scale-space scheduler in Rust.

## 8. Bounded workspaces and geometry

The two distance calls in `Planes.cs` are integrated. The resize and affine
region queries and plane calls below remain proposals.

```csharp
DistanceScratch DistanceScratchFor(Shape3 shape, uint maxOutputDepth, uint radius);
void SignedDistanceSlabInto(Shape3 shape, uint radius, ReadOnlySpan<Plane> masks,
    ReadOnlySpan<Plane> outputs, Span<double> field, Span<byte> lineScratch);
ZRange RequiredZForResize(Shape3 input, Shape3 output, ulong z, Interpolation mode);
void ResizePlaneInto(Shape3 input, Shape3 output, ulong z, Interpolation mode,
    ReadOnlySpan<Plane> src, Span<float> dst);
ZRange RequiredZForAffine(Shape3 input, Shape3 output, ulong z, ReadOnlySpan<double> xyzRows);
void AffinePlaneInto(Shape3 input, Shape3 output, ulong z, ReadOnlySpan<double> xyzRows,
    float background, ReadOnlySpan<Plane> src, Span<float> dst);
```

DistanceScratch gives checked element count for the field, byte count and
alignment for the line. Use the returned LineBytes including descriptor
storage for large plane tables, and disjoint Float32 output planes (descriptor order
defines consecutive output Z). For B outputs the field uses at most
min(D,B+2r)*H*W doubles, plus one line sized to the longest working axis.
No copy from a contiguous destination. Test stride 1 and B>1, short tail,
physical Z vs internal slab edges, negative foreground, NaN at or beyond
the band, missing neighbors, and repeated parallel use with private scratch.

ZRange is (first,count), possibly empty for all-background output.
**Rust determines the required input region; F# decides how to fetch,
retain and evict it.** Use the same mapping for query and execution; no
duplicate interpolation math in F#. Global XYZ output-to-input affine rows
(12 doubles), ZYX storage, Float32 samples, constant scratch. Check exact
last coordinates, singleton axes, half ties, nonzero origins, oblique
transforms and out-of-bounds fill. Keep physical metadata in the host.

### Explicit geometry kernels (integrated on macOS arm64)

Match [the sampling contract](CHUNKPROCESSING.md#geometry-and-banded-distance-a782057) for
Float32, Float64, byte, sbyte, UInt16, Int16, UInt32 and Int32. Concrete overloads:

```csharp
void Resample2DInto(Shape2 input, Shape2 output, double sx, double sy,
    Interpolation mode, ReadOnlySpan<T> src, Span<T> dst);
void ResizePairInto(Shape2 input, Shape2 output, double sx, double sy,
    double zFraction, Interpolation mode, ReadOnlySpan<T> lower,
    ReadOnlySpan<T> upper, Span<T> dst);
void Euler2DInto(Shape2 shape, double cx, double cy, double radians,
    double dx, double dy, bool inverse, Interpolation mode,
    ReadOnlySpan<T> src, Span<T> dst);
```

Shape2 = (height,width). Resample at (x*sx,y*sy); pair resize uses the
same coordinates. Nearest uses floor(p+0.5), upper plane at zFraction >= 0.5.
Linear returns zero beyond closed XY bounds. Interpolate in double through
Z and round only once (saturating nearest-even for integers, NaN to zero).
Euler maps output coordinates p to R(angle)(p-center)+center+translation;
inverse subtracts translation before inverse rotation. Use one or two
borrowed planes, allowing the same source twice; one disjoint output and
constant scratch. Test identity, fractional shifts, both angle signs,
noncentral rotations, edge ties, degenerate axes, repeated end planes,
anisotropic spacing and exact integer agreement with the native exports.

## 9. Packed real FFTs

**Integrated, FFTW retired.** See the [host comparison](FFT_INTEGRATION.md)
with ChunkProcessing `14dcd12`. The original request below is a design
reference. StackProcessing uses split XY and Z without assembling a
contiguous volume. The dense XYZ bindings are not required for this path.
Grid support and cross-platform validation are not implied by this trial.

**Request:** prototype RealFFT for real X and RustFFT for complex Y and Z.
Provide **both in-memory XYZ and independently callable XY + Z**, forward
and inverse, for a single volume, a singleton list and a list of chunks.
Transform selection and storage layout must be independent. Share plans
and kernels across Python, .NET and Zarr. Start with **Z**
so StackProcessing can test the layout change using its existing FFTW XY
plans. Then add XY and compose the one-call XYZ API. Keep dependencies
experimental until measured against both FFTW and the existing Rust FftPlan.
See ChunkProcessing's `notes/fft-comparison.md` and `spec/operations/spectra.md`.
The archived dense forward timings are motivation, not evidence for the
split StackProcessing stages, scattered buffers, inverse or disk throughput.

### Consumers and layouts

Use native-endian, X-fastest Float32 real data [D,H,W] and packed Complex64
[D,H,K], K = floor(W/2)+1, real then imaginary (2K Float32 values per row).
Keep W explicitly: 4 and 5 both pack to 3. No shift, forward negative sign
and unscaled, inverse positive sign with 1/D on Z and 1/(WH) on XY.

| Numerical request | One dense volume | Singleton list | Multiple chunks |
|---|---|---|---|
| XYZ in one call | One 3D transform | Same dense path | One 3D transform across all chunks |
| XY only | Transform each plane | Same dense path | Transform every complete XY plane, including inside thick chunks |
| Z only | Transform each column | Same dense path | Transform complete columns across chunk boundaries |

XYZ may internally compose XY then Z; do not require a separate algorithm.
The split route must also work entirely in memory, without Zarr. It exposes
the packed XY result so the host can choose when and where to do Z. Inverse
composition runs Z then XY. **Chunk count is never transform count.**

Follow ChunkProcessing's `spec/windows.md`: use `Window::whole` for one
volume and `Window::slabs` for ordered abutting views. A list containing
one thick chunk is not a depth-one image. Dispatch it to the same dense
kernel without copying or expanding it to plane descriptors. First support
full-XY Z slabs of arbitrary positive depths, including independent slices
and a short final slab. Support regular clipped `Window::grid` lists as the
next layout, gathering only bounded groups of lines crossing cells. Reject
unsupported layouts explicitly until implemented. Provide an equivalent
exclusive writable view of disjoint destinations. Input and output may
have different splits; match by logical coordinates, not list position.
Validate full coverage on every transformed axis before writing. No
concatenation, boundary padding or implicit FFT per chunk.

| Consumer | Forward | Inverse |
|---|---|---|
| qim3d and small resident StackProcessing volumes | One dense call: XY directly into each plane of the final packed destination, then Z in place over that destination | Inverse Z, then inverse XY into the real destination. Preserve borrowed spectra unless explicitly consuming exclusive storage. |
| Resident StackProcessing with independent pooled slices | Same XY plan per incoming slice, release the real input after its last use, then Z across the unpublished packed planes. No contiguous spectral batch. | Inverse Z on exclusive planes, then inverse XY into pooled real planes. Shared input needs a budgeted writable destination or fallback. |
| StackProcessing larger than RAM | Stream packed XY planes to temporary Zarr. Read a bounded XY tile spanning **all D** planes, transform Z in place, write the tile, reuse the buffer. | Inverse Z over full-depth tiles, store results, then stream complete planes through inverse XY. |

For the existing [windowed stages](../src/StackProcessing.Core/StackFFT.fs),
use the actual batch depth B instead of D, including a short final batch.
Those are independent transforms; never split a global transform at storage
chunk boundaries. A Zarr tile is [D,validY,validX] **complex** values, not
a smaller real image to pack again. No halo, padding to chunk depth or
second XY transform. Keep the existing [tile](../src/StackProcessing.Core/StackIO.fs#L6179),
[raw](../src/StackProcessing.Core/StackIO.fs#L6251) and
[subchunk](../src/StackProcessing.Core/StackIO.fs#L6307) paths. Prefer the
bounded tile/subchunk paths for large volumes. Only replace their numerical
calls, not storage, decoding, edge trimming or reassembly.

### Proposed bindings

Expose equivalent typed Rust methods and private checked C exports. Example
.NET instance methods below; plans are reusable, disposable and independent
of buffer addresses. Each reports required scratch bytes and alignment for
its selected operation before execution. Scratch here means caller-owned
execution workspace, not a plan-owned volume.

```csharp
// ComplexZPlan(depth): infer column count from the view, including edge tiles.
void ForwardZInPlace(WritableVolume complex, Span<byte> scratch);
void InverseZInPlace(WritableVolume complex, Span<byte> scratch);

// RealXYPlan(height, width): one or many complete planes per call.
void ForwardRealXYInto(BorrowedVolume src, WritableVolume packed, Span<byte> scratch);
void InverseRealXYInto(BorrowedVolume packed, WritableVolume dst, Span<byte> scratch);

// RealVolumePlan(depth, height, width): one XYZ call, no managed loop.
void ForwardRealXYZInto(BorrowedVolume src, WritableVolume packed, Span<byte> scratch);
void InverseRealXYZInto(BorrowedVolume packed, WritableVolume dst, Span<byte> scratch);
void InverseRealXYZConsume(WritableVolume packed, WritableVolume dst, Span<byte> scratch);
```

BorrowedVolume and WritableVolume are proposed call-scoped views, not
owning image types. Accept a shaped dense span directly or a borrowed list
of descriptors (ZYX origin, extent, buffer offset, active byte length and
row/plane pitches). Use checked element counts in Rust and byte ranges at
the boundary. Reuse existing plane descriptors for depth-one slabs where
possible. Shape counts complex samples for spectral views, not Float32
scalars. Preserve the dense fast path without allocating a descriptor list.

For qim3d provide private array adapters to XYZ, XY and Z accepting one
array or an ordered sequence under the same coverage rules. Start with
contiguous Float32 input, Complex64 output, explicit real shape for inverse,
caller destinations or one final allocation. Preserve input by default;
in-place Z and consuming inverse require explicit exclusive buffers. Reject
unsupported strides/dtypes before execution; no implicit transpose, packing
copy or conversion. No new public Python or F# API required. Full-complex
DSL stages are a separate contract; do not silently change their layout.

For Z, columns = validX * validY. The dense span has exactly 2*D*columns
active floats. A contiguous slab of depth b has 8*b*columns active bytes;
the slab depths sum to D. Only writable views require exclusive buffers.
Check extents, lengths, alignment, coverage,
disjointness and scratch before mutation. Pin only for the synchronous call.
No pooled capacity or stale tile edges are part of the transform. Do not
publish partly transformed outputs or retry after a native execution error.

### Memory and ownership

- ChunkProcessing plans the numerical transforms and gathers/scatters bounded
  groups of complete columns. Reuse a real X row if required to protect input,
  a small group of Y or Z lines, and library scratch. Tune group size inside
  Rust. No per-line interop, internal worker pool, full-volume transpose or
  allocation during execution. Account for plan storage separately.
- Forward writes directly to the final packed storage. Consuming inverse may
  overwrite exclusive spectra. For a preserving inverse, report any required
  writable copy explicitly in the workspace query (up to one packed plane
  for XY or one packed volume for preserving XYZ); reject insufficient scratch.
  No extra packed volume for forward XYZ, split in-place Z or consuming
  inverse, even for chunk lists. No staging copy just to change layout.
  Never mutate a shared fork input. Reuse scratch between sequential passes.
- StackProcessing owns plan lifetime, worker budget, pooled buffers, pins
  via the managed wrapper, spectral metadata, cancellation, temporary stores
  and cleanup. A bounded tile needs 8*D*validY*validX active bytes plus scratch
  and host IO buffers. Reduce XY tile size to fit the budget, not D. If one
  complete column and scratch cannot fit, report that constraint.
- Compare against the [current batch cache](../src/Chunk/ChunkFunctions.fs):
  remove the 8*K*H*B-byte pinned intermediate and final batch copy, not the
  final packed output. Measure actual rented capacity separately from active
  bytes and RSS. Do not require dense callers to build a plane table.

### Acceptance and rollout

1. Compare existing planned FFTW XY+Z with FFTW XY plus Rust Z, then the
   complete Rust route. Test dense, independent and tiled Z on identical
   spectra, with the same worker budget. Verify strict dispatch per pass.
2. Compare complete forward spectra to a small Float64 DFT and the current
   reference, not just checksums or round trips. Test inverse separately.
   Start with absolute plus relative tolerance 1e-5 each on small normalized
   cases; establish size-dependent limits before timing larger cases. Include
   DC, off-center impulses, Nyquist, singleton axes, odd/even widths, primes,
   non-cubic shapes and normalization. For five all-one planes, batch 3 has
   DC values 3WH and 2WH; the global transform has one DC value 5WH.
3. Cross-check one-call XYZ against split XY + Z and their inverses for
   the same depth-five image stored as a volume, [5], [2,1,2], [4,1] and
   five separate planes. Mix input/output partitions. Include an impulse
   beside a seam and a constant image to detect accidental per-chunk FFTs.
   Verify singleton-list dense dispatch, original addresses, no extra pixel
   allocations, and rejection of empty, gapped, reordered or overlapping
   slabs before mutation. Repeat with clipped grid cells when supported.
4. Check dense vs Zarr global parity with uneven XY tiles and partial final
   storage chunks in Z. Test repeated plan reuse, oversized rentals, missing
   or aliased planes, guard bytes, preserved inputs, cancellation between
   calls and balanced release on errors. Verify bounded tile residency.
5. Report planning, first call, warm medians, throughput, peak live and
   reserved bytes, scratch, RSS, copies, pinning and temporary IO separately.
   Include 256 cubed, 512 x 512 x 32, odd/prime widths, and a Zarr volume
   exceeding the job budget. Check Apple arm64 and Linux x64; verify Windows
   compatibility before rollout. Keep FFTW available until correctness,
   memory and throughput are demonstrated for each route.

## Later requests, not drop-in replacements

- Spectra: start with ComponentInto(component, interleaved, dst) and
  ConjugateInto(interleaved, dst) on active Float32 spans, two floats per
  complex value. Test signed-zero phase and ordering. These component
  operations are independent of the packed FFT request above.
- Six-connected UInt32 slab labels: integrated `LabelParentLength`,
  `TryLabelPlaneInto`, `MergeLabelFaces`, `CompactLabels` and `RemapLabels`.
  StackProcessing retains scheduling, pooled workspace and spool replay.
  The separate 26-neighbour frontier remains out of scope. Test split/merge
  across diagonal seams, public numbering, long-lived components and bounded
  memory as depth grows. Do not replace the streaming frontier with a
  whole-volume parent array.

## Optional batch experiment

```csharp
void ConvolvePlanesInto(ulong depth, ulong height, ulong width,
    ReadOnlySpan<Plane> inputs, ulong kz, ulong ky, ulong kx,
    ReadOnlySpan<float> weights, ReadOnlySpan<Plane> outputs);
```

Use consecutive independent Float32 destinations carrying Z. For B outputs
pin at most B+kz-1 distinct source planes and B destinations once, check all
overlap and coverage first. Test B=1,2,4,8 and a short final batch. Compare
time, pin counts and retained bytes at fixed worker budget with B=1;
don't multiply workers or introduce a contiguous staging allocation. A
StackProcessing scheduler change is not justified by API availability alone.

Before wider Float32 deployment specify nonfinite samples and overflow
(including zero coefficients), and report supported kernel depth and entry
points independently of ABI version. The host cannot afford a pixel scan to
decide eligibility.
