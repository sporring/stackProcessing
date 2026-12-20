# Requests for the ChunkProcessing development thread

Updated for ChunkProcessing `78d0449` against StackProcessing `cfdd1b93`.
See the [delegation audit](CHUNKPROCESSING_DELEGATION.md) for evidence.
Includes the uncommitted Axis, Pointwise and Reductions additions.
Sections 1-6 record delivered APIs and remaining gaps. Later interfaces
are proposals. TIFF I/O and FFTW are out of scope; section 9 is on hold.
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
StackProcessing 05a9e98d behavior, not a translation of unreviewed C++.
Preserve MPL and applicable Gorpho/pygorpho MIT attribution.

## Next requests: replace computational C++ calls

Priority order for the ChunkProcessing thread. Provide both the Rust
implementation and matching C/.NET bindings. Do not port scheduling or IO.
Use dense views, singleton lists (dense fast path) and independent slabs
where applicable, disjoint outputs and caller scratch. Never treat a storage
seam as a physical boundary. Test the same logical input with all layouts.

1. **Make zero sigma an identity in the public Rust Gaussian API** and
   expose the same pass plan to .NET (section 2). ChunkProcessing owns
   the decision to omit a pass.
2. **Bind existing kernels**: typed median and Float32 Sobel magnitude
   (section 7). Median replaces four nth-element exports directly.
3. **Add fused gradient, Hessian and Laplacian plane kernels** (section 7).
   The axis binding already permits composition. Improve on that baseline
   by eliminating intermediate planes and repeated pins, not by introducing
   a second Gaussian or worker pool. Measure full stages before switching.
4. **Extend integer convolution** (below). This closes the remaining dtype
   gap without routing masks or labels through Float32 images.
5. **Expose signed distance and geometry** (section 8), starting with
   caller-owned workspace and independently allocated output planes.
6. **Add accumulating dense counts** (section 6). No new histogram
   representation or scheduler required.

Vector fields already have independent components. Reuse scalar axis calls
per component first. Only request a batched component binding if measurements
justify it. Do not mirror unused C++ exports just for symbol parity.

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

### Additional integer overloads requested

Extend ConvolvePlaneInto and ConvolveAxisPlaneInto with matching input and
output T for byte, sbyte, Int16 and Int32 (concrete overloads). Start with
byte. Preserve tap order, zero exterior, per-pass saturation and rounding of
the corresponding lowlevel export. Check actual accumulator precision by
type, especially Int32 near +/-2^24, extrema and cancellation; do not assume
the UInt16 profile. Test signed kernels, ties, clipped tails, impulse seams,
singleton axes, mixed widths and intermediate XYZ bytes. Require exact
results and no conversion image. Report unsupported type/axis combinations
explicitly rather than enabling a numerically different implementation.

## 2. Axis passes for streaming Gaussian (delivered on M1)

The fused UInt16 plane overload works for fixed 3D and Z and the tested
short X/Y passes. Do not silently change its arithmetic. The optimized
Apple arm64 C++ axis kernels can round a vector block's products separately
and fuse the tail. A fused-only replacement differs by one at some voxels.
For sigma 1, seven StackProcessing taps, check the following center samples
against the actual X and Y passes (before further smoothing):

- X row [12070,64950,5757,24685,29366,62365,49555]: 25500 vs fused 25501.
- Y column, width 1, [41578,18487,40871,38259,12279,44097,27252]:
  31817 vs fused 31816.

The dedicated binding supports 1-63 odd taps. Recheck its profile including
truncated rows at both physical borders. Compare every intermediate byte
against the target C++ release across widths 1, 3, 128 and 131, lengths
3, 5, 7, 9 and 11 and mixed supports. Document compiler/CPU limits and
decline unsupported cases before writing. The two witnesses now pass with
the dedicated axis kernel, not the general fixed-plane call.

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

Repeat [AxisProbe.fsx](../benchmarks/ChunkBackend/AxisProbe.fsx) on each
target. The historical failures below apply to the fixed-plane API only.
At 31x17x11 on arm64, order-six taps [1,-6,15,-20,15,-6,1] produce
Y(z=2, linear XY index=249) -0.163706020 vs reference -0.163707688,
Z(z=4, index=98) 0.336082399 vs 0.336084247. Resolve the contraction
profile for each target without changing the existing fixed-plane API.
Require all three axes and orders 1-6 to pass the original tolerance.

### New request: zero sigma is identity, decided by ChunkProcessing

Change the **public** `Gaussian::new(sigma, radius, mode)` contract in
`crates/chunkprocessing/src/gaussian.rs`, not just the .NET adapter.
The current shared `weights` helper rejects zero. For both `XyzZero` and
`ZyxReflect`, classify each zero sigma as an inactive axis before computing
weights. Preserve the Rust API's ZYX parameter order and each mode's active
pass order. Update `spec/operations/gaussian-3d.md` to distinguish this new
contract from the historical StackProcessing rejection.

Expose the decision on the reusable Rust plan, for example
`Gaussian::is_identity(&self) -> bool`. An all-zero plan must report
`workspace_len(domain) == 0`. Both `apply_f32` and `apply_u16` must accept
empty scratch for that plan and populate an explicit destination from
the requested region without arithmetic or halo reads. Test these public
Rust calls directly in both modes, including a nonzero output Z origin.

The delivered axis binding only sees taps. Expose the same Rust planning
logic through the C ABI and .NET, for example once per axis at stage creation:

```csharp
GaussianPass Native.PlanGaussianAxis(double sigma, uint? windowSize);
// GaussianPass: IsIdentity, Radius, normalized Float32 Taps for active passes.
```

- In the StackProcessing XYZ zero-exterior profile, +0 and -0 mean no
  smoothing, with default or valid explicit width. Return identity, zero
  halo, empty taps and zero workspace. Validate explicit widths as usual.
  Reject negative or nonfinite sigma. Preserve positive-sigma normalization,
  default width, pass order and typed rounding. Do not change qim3d defaults.
- Use the same rule for resident Gaussian and split passes, including
  Gaussian preprocessing of derivatives. Omit only inactive axes. With
  all axes inactive the logical result is the **original input**, not
  convolution with [1]. Do not allocate a destination, copy, pin, process
  samples or return retained pointers. An explicit disjoint out-buffer
  API must still populate its destination when called; expose the plan
  before allocation so the caller can avoid that call entirely.
- Once the binding is available, route `gaussianFilter` and `gaussianFilterXYZ`
  through the planner **before** `defaultGaussianWindowSize` or
  `gaussianKernel` can reject zero. Pass the original optional widths.
  StackProcessing forwards existing owners for identity and schedules only
  active passes. It must not infer identity from taps, calculate a radius
  before the query, or duplicate the sigma rule. Keep
  subsequent derivatives active: laplacian 0. None is unsmoothed Laplacian,
  not an identity pipeline. No change to arbitrary convolution kernels.
- Test zero with default and explicit widths, mixed (0,1,0) vs Y alone,
  disabled Z across uneven slabs, singleton lists, all-zero XYZ, rejected
  arguments and unchanged positive cases. Verify original addresses,
  signed zero and NaN bits, metadata, balanced references, zero additional
  image rentals and no convolution calls for identity. This is a request,
  not a capability of the current wrapper.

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

## 5. Pointwise passes (delivered except stretch)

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

## 6. Ordered reductions (delivered except additive counts)

**New request:** AccumulateHistogramInto(ReadOnlySpan<T> src, Span<ulong>
bins) for byte, sbyte, ushort and short. Increment existing bins directly
in sample order; no clearing, partial histogram, allocation or parallelism.
Preserve HistogramInto's overwrite semantics separately. Same offsets and
length checks. Reject aliases before mutation. Check count overflow; discard
the accumulator on execution failure. Test seeded nonzero bins, repeated
calls, empty spans, signed minima, short tails, overflow and equality to
HistogramInto on the concatenated samples. Benchmark many small slices
against the current F# in-place loop, especially 65536 bins.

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
C++ stages and the Rust axis composition including pinning. Match the
Float32 intermediate rounding in XY, XZ and YZ, not just the analytic
derivative. For one output plane the composed Hessian takes 13 axis calls;
target one call and six final planes with bounded line scratch only.
Do not start a scale-space scheduler in Rust.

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

### Additional geometry kernels requested

Match [the native sampling rules](../lowlevel/lowlevel.cpp#L2684) for
Float32, byte, sbyte, UInt16, Int16 and Int32. Concrete overloads:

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

For the existing [windowed stages](../src/StackProcessing.Core/StackFFT.fs#L504),
use the actual batch depth B instead of D, including a short final batch.
Those are independent transforms; never split a global transform at storage
chunk boundaries. A Zarr tile is [D,validY,validX] **complex** values, not
a smaller real image to pack again. No halo, padding to chunk depth or
second XY transform. Keep the existing [tile](../src/StackProcessing.Core/StackIO.fs#L5832),
[raw](../src/StackProcessing.Core/StackIO.fs#L5981) and
[subchunk](../src/StackProcessing.Core/StackIO.fs#L6144) paths. Prefer the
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
- Compare against the [current batch cache](../src/Chunk/ChunkFunctions.fs#L937):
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
