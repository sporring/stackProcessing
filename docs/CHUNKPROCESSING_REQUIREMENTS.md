# Requests for the ChunkProcessing development thread

Reviewed at ChunkProcessing `6b3bec8` against StackProcessing `05a9e98d`.
See the [delegation audit](CHUNKPROCESSING_DELEGATION.md) for evidence.
Sections 1 and 3 record delivered APIs. Other signatures below are proposed
.NET contracts, not claims about available methods. Mirror them in a versioned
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
StackProcessing 05a9e98d behavior, not a translation of unreviewed C++.
Preserve MPL and applicable Gorpho/pygorpho MIT attribution.

## 1. UInt16 fixed kernel (implemented)

```csharp
void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
    ReadOnlySpan<float> weights, Span<ushort> output);
```

Keep the u16 source and output specialization, not a cast around the f32
interface. Support positive odd lengths including 1 and at least kz through
11. Advertise the actual limit. Match the fixed native StackProcessing
cross-correlation in Z,Y,X iteration order. Use Float32 products and sum.
Once per output map NaN and nonpositive to 0, >=65535 to 65535, otherwise
nearest integer, ties to even. Check target compiler contraction at half
integers against the real C++ baseline. Any integer discrepancy blocks
dispatch on that configuration. Test negative taps, both saturation limits,
0.5/1.5/2.5, 65534.5, singleton axes, uneven windows, clipped boundaries,
seam impulses, nonsymmetric and non-cubic kernels, and 3,5,7,11 cubes.
Only the clipped radius kz/2 and WH output are needed.

## 2. Axis passes for streaming Gaussian (rounding blocker)

The fused UInt16 plane overload works for fixed 3D and Z and the tested
short X/Y passes. Do not silently change its arithmetic. The optimized
Apple arm64 C++ axis kernels can round a vector block's products separately
and fuse the tail. A fused-only replacement differs by one at some voxels.
For sigma 1, seven StackProcessing taps, check the following center samples
against the actual X and Y passes (before further smoothing):

- X row [12070,64950,5757,24685,29366,62365,49555]: 25500 vs fused 25501.
- Y column, width 1, [41578,18487,40871,38259,12279,44097,27252]:
  31817 vs fused 31816.

Add a tested compatibility profile for the axis interface below, including
truncated rows at both physical borders. Compare every intermediate byte
against the target C++ release across widths 1, 3, 128 and 131, lengths
3, 5, 7, 9 and 11 and mixed supports. Document compiler/CPU limits and
decline unsupported cases before writing. Until then StackProcessing uses
the original X/Y stage for each UInt16 axis wider than three taps.

No new whole-volume Gaussian call is needed. Keep using plane convolution
with two singleton dimensions for compatible axes. Prioritize ushort for:

```csharp
void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
    Span<float> output); // also Span<ushort>, matching source
```

Accept already normalized StackProcessing taps, no recomputation. Support
odd lengths including Z > 11 with explicitly bounded descriptors. X or Y
borrows one plane. Z borrows radius taps.Length/2 on each side, clipped only
at domain ends. Zero exterior without renormalization. One typed WH output.
Test X, Y, Z intermediate outputs independently and composed, anisotropic
support, sigma=1 length=3 singleton, half ties and exact u16 intermediates.
Use the Float32 tolerance in [the contract](CHUNKPROCESSING.md). Benchmark
the chain including pins, compared with existing axis C++ and the plane API.

Float32 also needs a compatibility check before extending this route to
arbitrary taps. Run [AxisProbe.fsx](../benchmarks/ChunkBackend/AxisProbe.fsx).
At 31x17x11 on arm64, order-six taps [1,-6,15,-20,15,-6,1] produce
Y(z=2, linear XY index=249) -0.163706020 vs reference -0.163707688,
Z(z=4, index=98) 0.336082399 vs 0.336084247. Resolve the contraction
profile for each target without changing the existing fixed-plane API.
Require all three axes and orders 1-6 to pass the original tolerance.

## 3. Binary zonohedral lines (implemented)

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

## 4. First request: finish byte logic and three-component math

Use the same Native class as MagnitudeInto. These are bindings of existing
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

## 5. Pointwise passes

```csharp
void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst);
void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, float b, Span<float> dst);
void ArithmeticInto(Arithmetic op, float a, ReadOnlySpan<float> b, Span<float> dst);
void UnaryInto(Unary op, ReadOnlySpan<float> src, Span<float> dst);
void ShiftScaleInto(ReadOnlySpan<float> src, float shift, float scale, Span<float> dst);
void ClampInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst);
void CompareInto(Relation op, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<byte> dst);
void RangeInto(ReadOnlySpan<float> src, float lo, float hi, Span<byte> dst);
void ThresholdInto(ReadOnlySpan<byte> src, byte level, Span<byte> dst);
void CastInto(ReadOnlySpan<ushort> src, Span<float> dst);
void CastInto(ReadOnlySpan<float> src, Span<ushort> dst);
```

Expose concrete byte and ushort comparison overloads and byte/float casts
as well. All use flat active spans, including thick chunks. No scratch.
Use explicit ABI operation codes, not Rust enum layout. Start with Add,
Subtract, Multiply, Abs, Square, Sqrt, Log and inclusive Range. Keep operand
order; F# resolves double parameters once. ShiftScale = (x + shift) * scale.
Use 0/1 byte outputs and >= for Threshold. The byte threshold specialization
is new; no file format, layout or LocatedChunk in its interface.

Do not silently substitute Rust's checked division for IEEE Float32. Either
add an explicit IEEE operation without a divisor pre-scan or leave division
in F#. Match the selected operand for equality, NaN and +/-0 in min/max.
Test scalar-left subtraction/division, zero divisors, NaNs, infinities,
threshold endpoints, integer half ties, saturation and scalar/SIMD tails
against the actual cast path. Keep incompatible combinations on the host.
A later StretchInto(src, inLo, inHi, outLo, outHi, dst) should use one loop,
including inverted output ranges, not three calls with image temporaries.

## 6. Ordered reductions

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

Moments3 is a proposed fixed specialization of tensor::Pca: count, three
sums and six symmetric products in Float64. Update in traversal order with
no per-call allocations. Return nine row-major population covariance entries.
Test across uneven splits, constant data, empty partials, empty final input,
count overflow and known covariance. Match the reference before regrouping
floating sums. Compare eigenvectors up to sign and repeated eigenspaces by
projector. For ordered equalization, request separate prefix and mutable
occurrence spans per job; test sampled-count wraparound and empty bins.
Do not use the dense policy for sparse interpolation.

## 7. Stencils on borrowed planes

For the proposed signatures below, Shape3 is three UInt64 extents (D,H,W).
Planes are independent, with explicit Z. Restrict these initial calls to
full XY and a single output Z, unless explicitly returning a slab.

```csharp
void SobelMagnitudePlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, Span<float> dst);
void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
    Span<ushort> dst, Span<ushort> scratch);
void GradientPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
    Span<float> dx, Span<float> dy, Span<float> dz);
void HessianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
    Span<float> xx, Span<float> xy, Span<float> xz, Span<float> yy, Span<float> yz, Span<float> zz);
void LaplacianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed, Span<float> dst);
```

Bind filters::sobel_into and median_into first. Median also needs byte,
Int32 and finite Float32 specializations, (2r+1)^3 typed scratch per worker,
radius r in Z and zero exterior. Sobel magnitude needs radius one and
constant scratch. Compare all faces and edges, radius larger than image,
missing interior planes, and exact median against the existing native path.

The last three are proposed **new compositions** of derivatives. Input has
already been smoothed once. Use radius one, Float32, zero exterior, the
host's [sign, mixed-derivative order and component order](../src/Chunk/ChunkFunctions.fs#L3378).
Return components separately; avoid temporary images for mixed derivatives
or trace. Test asymmetric ramps, impulses, quadratic polynomials, cross terms,
per-component parity and Laplacian vs trace. Benchmark against the existing
C++ stages including pinning. Do not start a scale-space scheduler in Rust.

## 8. Bounded workspaces and geometry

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
alignment for the line. This needs a borrowed-workspace variant of
DistanceWorkspace and disjoint Float32 output planes (descriptor order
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

## Later requests, not drop-in replacements

- Spectra: start with ComponentInto(component, interleaved, dst) and
  ConjugateInto(interleaved, dst) on active Float32 spans, two floats per
  complex value. Test signed-zero phase and ordering. Before FFT adoption
  request a disposable XY plan with explicit workspace size and non-mutating
  ForwardRealInto(src, packed) / InverseRealInto(packed, dst). Require
  original width, normalized inverse, odd/even packed round trips, no
  retained managed pointers, and a separate independent-plane Z interface.
- Components: request LabelSlabInto(maskPlanes, connectivity, labels, parents),
  FacePairsInto(previous, next, connectivity, pairs) and
  RelabelInto(labels, lookup, dst) with checked capacity queries for local
  labels, pairs and scratch. Support 6 and 26 neighbors. Test split/merge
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
