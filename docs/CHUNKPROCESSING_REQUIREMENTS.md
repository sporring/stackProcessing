# Requests for the ChunkProcessing development thread

Initially against private v1 at 639aeebe. The UInt16 plane overload is now
available at 75ed471. Remaining requests below are proposals. Mirror them
in a versioned C ABI with checked element counts, status
codes and feature detection. Don't change existing v1 semantics. Provide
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
StackProcessing 27da9d61 behavior, not a translation of unreviewed C++.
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

## 3. Binary zonohedral lines

```csharp
int BinaryLines(uint radius, Span<BinaryLine> destination); // up to 13 entries
void BinaryLineInto(BinaryOp op, BinaryLine line, ulong depth, ulong height,
    ulong width, ulong z, ReadOnlySpan<Plane> planes, Span<byte> output);
```

Expose binary_lines and BinaryLine.apply_into as a plan and one ordered
pass. BinaryLine contains signed XYZ direction and positive length L.
Use the existing 0..32 table (0 identity, omit lengths <=1), never reorder
or reverse lines. Parameter t runs from -floor((L-1)/2) to floor(L/2);
the min/max of t*dz determine the clipped halo. Dilate by OR and erode
by AND of shifted 0/1 bytes with zero exterior even for erosion. No persistent
state. Test signed even anchors, diagonal faces and corners, radii 0,1,3,5,32
and reject 33. Compare every pass with StackProcessing and benchmark radii
1,3,5 end-to-end including intermediate rentals.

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
