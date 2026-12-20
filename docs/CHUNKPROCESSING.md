# Experimental computational backend: integration contract

Baseline: clean StackProcessing `chunkProcessingBackend` at
`27da9d61b87eb19ef5c9a8c1eab36496ef986897`. The read-only ChunkProcessing
checkout was clean on main at `639aeebe388c25ec0ba3de93bf9c6280362d7a36`
(including untracked-file check). Use its working files, not a package or a
different commit. No qim3d code is needed.

See the [host migration handover](CHUNKPROCESSING_DELEGATION.md#retiring-computational-c-calls),
[measurements and decisions](CHUNKPROCESSING_RESULTS.md) and
[requests for the Rust project](CHUNKPROCESSING_REQUIREMENTS.md).

## Boundary and selection

Keep DSL types, optimizer, costs, stages, IO, pool, window geometry and workers
in StackProcessing. In StackProcessing.Core select once at stage construction
using process setting `STACKPROCESSING_BACKEND`:

- unset or `stack`: original implementation. No Rust probe.
- `chunk`: prefer the experimental kernels. Unsupported type/support is
  intentional fallback. Missing binding or failed ABI probe is separately
  reported, before any input is consumed.
- `require`: reject both forms of fallback for the candidate stages. Use in
  dedicated processes and check successful calls equal expected work. Unrelated
  stages aren't replacements. Unknown settings are errors.

Use the unmodified net10 wrapper via opt-in `-p:ChunkProcessingAssembly=...`
and a matching private v1 64-bit release library in the application directory.
The normal build needs neither. Retain the same application binary between
timed runs. Record dispatch counters (success per native call, unsupported and
unavailable per selection, failure per thrown call). Propagate wrapper errors,
including partial pin failures, and discard the destination. Never retry a
started kernel. No async native work, retained pins, pixel marshaling, nested
worker pool or backend-owned allocations of image storage.

## Byte and vector pass contract (ChunkProcessing 78d0449)

Use the matching wrapper and native library. For shared stage values resolve
the backend at pipe build, not F# module initialization. Use one synchronous
call per nonempty item; borrow only active spans. Preserve the existing
shape checks, output metadata, paired releases and pool rentals. No extra
image scratch or copies. Keep unsupported empty chunks and non-three-channel
norms on the host in preferred mode; reject in strict mode when encountered.

- maskAnd/Or/Xor are bitwise on all bytes. maskNot returns one for zero.
  The difference in the eight compound morphology stages returns one for
  nonzero left and zero right. Only the difference is delegated, not the
  preceding line passes. Require exact bytes.
- vectorMagnitudeFloat32 and vectorMagnitudeSquaredFloat32 use separate XYZ
  components and one result. projectVectorBasis uses nine Float32 row weights
  converted once and three independent destinations. No interleaving. Use
  finite inputs with representable intermediates, exact simple fixtures and
  the Float32 tolerance below. Check shared components, non-symmetric rows,
  active tails, dispatch counts, exceptions and balanced references.

## Axis, pointwise and reduction extension (78d0449 working tree)

Require the matching private wrapper and library including Axis, Pointwise
and Reductions. Preserve stage names, metadata, ordering and release paths.

- Use Native.ConvolveAxisPlaneInto(depth,h,w,z,planes,axis,taps,dst)
  on macOS arm64 for verified Float32 and UInt16 axis stages (including
  derivatives), odd finite taps through 63. Keep local padded Z windows;
  X/Y see one plane. Check the C++ rounding witnesses if liblowlevel is
  installed; otherwise rely on the previously verified target profile.
  Keep the faster fixed-plane Float32 Gaussian route for Z <= 11; use
  dedicated axes for longer Z and UInt16. Retain the original path for
  unsupported profiles. No change to fixed 3D convolution.
- Use Native.ThresholdInto for byte as for UInt16; use ArithmeticInto,
  UnaryInto, ShiftScaleInto, RangeInto, CompareInto and CastInto on
  compatible active spans. No extra image or conversion pass. Preserve
  operand order, IEEE division, exact masks and saturated even rounding.
- Reduce finite Float32 samples via StatisticsOf/Merge (sample variance),
  AccumulateProjection in Z order and UpdateCovariance3/Covariance3Into
  (population, row-major). State is private to one enumeration. Preserve
  empty-stream behavior. Use 1e-10 absolute plus relative tolerance for
  ordinary finite double statistics and covariance and the existing 1e-6
  Float32 criterion for projections and derivatives. Count each call.
  Do not replace in-place histogram accumulation with per-slice work arrays.

## Gaussian planning and median (89ccc84)

Starting from StackProcessing b7886c24, use the matching wrapper and native
library. Keep the unbound build and original backend independent of Rust.

- Pass each original sigma and optional **width** to
  `Native.PlanGaussianAxis(double, uint?)` at stage construction. Use
  IsIdentity, not tap count or radius, to omit an axis. Validate all axes,
  even disabled ones. Both signs of zero disable smoothing; reject negative
  or nonfinite sigma and invalid widths. Give the original backend the same
  contract when running without the planner. With no active axes, forward
  the owner unchanged: no pins, rentals, metadata changes or kernel calls.
  Keep downstream derivatives and their windows. Count computations, not
  planning queries. Keep XYZ order for active axes and use dedicated
  UInt16 passes, never the resident XYZ routine: [46155,32012,29087] at
  sigma 1, width 3 must give center 35087 after X, not 35086.
- For medianUInt8, medianUInt16, medianInt32 and medianFloat32 use
  `Native.MedianRequirements` once for a padded local window and
  `Native.MedianPlaneInto` once per output. Retain the host's queue,
  zero exterior, batch scheduling, metadata and pooled plane ownership.
  Borrow (2r+1) independently allocated planes, center r; rent one
  (2r+1)^3 typed scratch span per concurrent call, returned on failure too.
  Radius 0-31; unsupported radii fall back or fail in strict mode. Require
  exact numeric equality to sorted cubes for integer and finite Float32
  samples. Rust uses total ordering for NaNs, unlike the C++ comparator;
  use stack for unverified Float32 inputs. No image scan to check eligibility.

The median description above records the integration at `89ccc84`.
Tracking logical singleton dimensions with the newer binding is a
[deferred StackProcessing task](CHUNKPROCESSING_DELEGATION.md#deferred-median-follow-up).

## Scalar binding update (34aff6c)

Use the matching library and .NET wrapper, including `Volumes.g.cs`.
The new overloads take contiguous spans, not lists of borrowed planes.

- `threshold level` selects `Native.ThresholdInto(ReadOnlySpan<T>, T, Span<byte>)`
  once at stage construction for signed and unsigned 8/16/32-bit integers,
  Float32 and Float64. Round integer levels upward and clamp to T; convert
  floating levels to T without rounding to integers. Compare inclusively,
  with NaN comparisons false. Return exactly 0 or 1. Add UInt32 to the
  original backend too. Preserve metadata, read only active bytes, rent one
  output and make one call per chunk regardless of depth. No halo or copy.
- `thresholdZarrChunksUInt8` uses that byte kernel on the located chunk.
  Keep the index, layout and original host release path. Do not change
  same-type threshold helpers or range semantics.
- Dense minimum and maximum are reflected spatial filters, not pairwise
  comparisons. Dense median and endpoint resize do not accept independently
  held planes. Dense Gaussian uses reflected ZYX passes, not zero-padded XYZ.
  Dense integer correlation accumulates in Float64, not the current Float32
  profile. Keep the existing streamed paths; do not pack a volume, treat
  internal seams as exterior or infer new plane support from dense overloads.

## Integer convolution on a single plane (a782057)

Use the dense `Native.CorrelateInto` overload only where no packing or
precision change is needed. A single streamed XY slice is already a dense
volume of depth one. Keep the existing centered, unflipped Float32 taps
and zero exterior. Use active spans and one pooled result per call.

- Fixed XY: UInt8, Int8, Int16. Axis passes: UInt8 and Int8 X/Y and
  one-tap Z. There is no Int16 axis reference. Preserve center metadata
  for axis calls only. Do not change the existing UInt16/Float32 routes.
- At construction find a common power-of-two denominator S (up to 2^24)
  making every tap times S integral. Require
  `maxAbsPixel * sum(abs(tap * S)) <= 2^24`. Every product and partial
  sum, including clipped support, is then exactly representable in Float32
  and Float64. Both implementations saturate and round ties to even.
  Keep the checked taps immutable for the lifetime of the stage.
- Otherwise fall back or reject before enumeration. For example, Float32
  rounds 5 times 0.1f to exactly 0.5, while Float64 retains the excess.
  Never use the dense call to read across independently allocated slices
  or for Int32 samples, which may lose precision before multiplication.

## Fused planes and accumulating histograms (a782057)

- After any scheduled Gaussian passes, borrow the same three Float32 XY
  chunks, including the host's exterior zero padding. Pass local shape
  `(3,height,width)`, Z=1 to `Native.GradientPlaneInto` (X,Y,Z),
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
- Original implementations remain the default. Use a matched wrapper and
  native build with these entry points for the opt-in backend.

## Geometry and banded distance (a782057)

- Use `Native.Resample2DInto` on a borrowed plane and `ResizePairInto`
  on the scheduler's lower and upper planes (possibly identical). Keep
  explicit XY spacing, Z fractions, endpoint repetition and interpolation
  mode. `Euler2DInto` uses linear sampling, inverse mapping for transforms
  (including the public chunk function), forward mapping for rotation.
  Supply H,W, radians and XY coordinates. Rent one unindexed result per
  call; do not copy, preconvert, or retain sources. Gate the six existing
  types (UInt8, Int8, UInt16, Int16, Int32, Float32) on verified macOS
  arm64 rounding. Integer results must be exact; use 1e-6 absolute plus
  relative error for finite Float32. Keep other targets on the reference
  route or reject in strict mode.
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

## Operation contracts (before implementation)

1. `threshold (level:double) : Stage<Chunk<'T>,Chunk<byte>>` in StackProcessing
   calls ChunkFunctions.threshold in StackChunk, then
   ChunkCore.ChunkFunctions.thresholdToUInt8Chunk. For UInt16 only replace the
   stage's computational helper with
   `Native.ThresholdInto(ReadOnlySpan<ushort>, ushort, Span<byte>)`.
   Use the same UInt16 conversion of clamp(ceil(level),0,65535), including
   high levels selecting 65535. Require byte-exact inclusive 0/1. Dense WHD,
   X fastest, no halo, 2N input + N output active bytes. One call per chunk.
   Keep withSameIndex (Index and SourceDepth) and decRef in the mapper.
   Same-type thresholdNative, thresholdRange and raw reference kernel stay
   independent. Expect memory-bandwidth limits on large chunks.
2. `convolve (kernel:float32[,,]) : Stage<Chunk<'T>,Chunk<'T>>` calls
   convolveFixedKernelNativeParallel, chunkConvolveFixedKernelNativeStage,
   convolveNativeFixedKernelSlices and sp_convolve_float32_slices. Substitute
   `Native.ConvolvePlaneInto(ulong depth,height,width,z, ReadOnlySpan<Plane>,
   ulong kz,ky,kx, ReadOnlySpan<float> taps, Span<float> dst)` for Float32.
   Positive odd dimensions, kz <= 11, finite weights. Same flattenKernelForNative
   (kernel[x,y,z], X fastest), cross-correlation, no reversal or renormalization.
   For this opt-in experiment the caller supplies finite samples and finite sums
   as specified by v1. Don't scan or stage pixels to infer eligibility.
   Pass each independently rented full XY plane as Plane(localZ,Bytes,ByteLength)
   in the already zero-padded local domain, depth=kz, center=kz/2. XY clipping
   is native. Never infer physical borders from the source file index.
   Borrow exactly kz planes, allocate one disjoint WH Float32 output, no
   extra pixel scratch. Preserve current native output metadata (new slice,
   Index and SourceDepth unset). At B concurrent stride-one windows budget
   up to kz+B-1 inputs including padding and B outputs, plus descriptors and
   shared weights. A partial non-emitting cleanup window never calls native.
   C++ accepts outputCount > 1 but the current stride is 1, so both backends
   make D calls, not ceil(D/B). Expect better row throughput, especially
   for wider planes. Measure pin overhead separately before proposing batching.
3. UInt16 `convolve`: same path/halo with 2-byte samples and
   sp_convolve_uint16_slices. No compatible binding. Retain C++; no casting
   through a Float32 image. See [requirements](CHUNKPROCESSING_REQUIREMENTS.md).
4. `gaussianFilter sigma windowSize` and `gaussianFilterXYZ` use
   gaussianFilterNativeParallelCollectXYZ, gaussianKernel and three
   convolveNativeAxisParallelCollect stages. Keep X then Y then Z, Float32
   normalization of rounded exponential weights, odd explicit support or
   ceil(2 sigma + 1) rounded up to odd. Evaluate Float32 via the same plane
   call with XYZ sizes (kx,1,1), (1,ky,1), (1,1,kz), no kernel expansion or
   repeated XY work. Keep each typed intermediate, zero exterior each pass,
   single-slice X/Y and rolling Z. Dispatch all three or none. Do not change
   unrelated axis operators. Require evidence before recommending adoption.
   UInt16 needs nearest-even saturation at every pass. The complete Rust
   Gaussian plan has no .NET entry and applying it independently per slice
   repeats XY work and adds a workspace ring per worker.
5. `binaryErode radius` / `binaryDilate radius` use zonohedralBestLines,
   chunkZonohedralLineStage and erodeLineChunkSlice/dilateLineChunkSlice.
   The binding now exists at ChunkProcessing `6b3bec8`; keep the existing
   SIMD code until the same-scheduler comparison is complete. Preserve
   signed offsets, asymmetric Z halo, exact 0/1 bytes and zero exterior at
   every pass. StackProcessing owns each intermediate and the queues. No
   staged volume. Compare the entire chain, not a single line.

## Acceptance

Use an independent voxel oracle, seams, fractional signed weights, singleton
axes, non-cubic images, kernels wider than input, partial final batches and
worker counts 1,2,3,4,6,8. Require exact integers and exactly representable
small examples. For general finite normalized Float32 fixtures use
`abs(actual-reference) <= 1e-6 + 1e-6*abs(reference)`, matching the upstream
convolution and Gaussian specifications for Float32 accumulation and possible
fused multiply-add differences. Reject nonfinite results. This is not a bound
for arbitrary ill-conditioned inputs.

Assert original storage, inactive tails, balanced ownership on completion,
early disposal and failure, output lengths and complete values. Keep overlap
alive before workers can release shared inputs. Stop between synchronous
calls/batches, not mid-pin. Compare complete outputs outside timing, in fresh
processes. Report first call, warm-up, repeated steady median and throughput,
RSS, live active bytes, managed allocation, rentals/returns and calls. Do not
equate allocation with RSS. Only address/descriptor traffic is allowed at
interop. Recheck TIFF and Zarr separately from resident stages. Keep timings
out of routine tests.

## UInt16 extension, 20 December 2026

Starting StackProcessing 597b5a66, ChunkProcessing 75ed471 (including
the working tree with its untracked Zarr optimization note), Zarr.NET
4375831. This supersedes the original missing-binding note in item 3.
Rebuild **both** wrapper and Rust library: older ABI v1 pairs lack
`cp_v1_convolve_u16`. The current `Native.ConvolvePlaneInto` overload
takes the same arguments as Float32 except for a `Span<ushort>` destination.

Use the existing fixed and axis stage paths for UInt16 with the same
odd finite taps, depth limit, order, halo, physical borders and metadata.
ZYX tap order, fused Float32 multiply-add, then saturating nearest-even
conversion to UInt16 (NaN maps to zero). Gaussian uses exactly the original
normalized taps and writes a pooled UInt16 plane **after each axis**.
No Float32 image, extra halo storage or full-volume scratch. The Rust kernel
uses at most 128 Float32 partial sums on the stack per worker.

Before dispatch, check the installed C++ arithmetic once per process using
the ChunkProcessing contraction witness: [1,7,10] with taps [-0.5,1/7,0]
must give center 1 (separate rounding yields 0). Check fixed and each axis.
An incompatible build keeps the original implementation or rejects strict
selection. Require exact whole-volume comparison with C++ including signed
fractional kernels, half ties, row tails, short windows and singleton axes.
Check X, XY and XYZ separately and count all three native calls per slice.

**Historical fixed-plane limitation:** a 7-tap
Gaussian differed by one despite matching the three-tap probe. The local
optimized C++ X pass uses separately rounded vector products and a fused
tail. Y can do so on a one-column image. Fixed 3D and Z did not exhibit
this difference. The dedicated axis binding now models this rounding.
Select it for all three UInt16 passes together or keep the whole stage
on the original backend (reject in strict mode). Never change taps,
tolerate a one-unit discrepancy or round only the final volume.

## What is wired up

The public DSL has no new parameters. Set the environment variable **before**
constructing any stages and don't change it during a run. In a build with
the binding, `chunk` and `require` dispatch:

| DSL | Eligible | Successful calls |
|---|---|---|
| threshold | Int8, UInt8, Int16, UInt16, Int32, UInt32, Float32, Float64 to byte | One per input |
| thresholdZarrChunksUInt8 | Located byte chunks | One per input |
| convolve | UInt16 or Float32 slices, finite odd kernel, Z length up to 11 | One per output |
| convolve | UInt8, Int8 or Int16, depth-one kernels passing the [exactness check](#integer-convolution-on-a-single-plane-a782057) | One per output |
| convolveX/Y, finiteDiffX/Y, one-tap convolveZ | UInt8 or Int8, same exactness check | One per output per axis |
| gaussianFilter, gaussianFilterXYZ | Float32 fixed-plane for Z up to 11; otherwise verified Float32 and UInt16 dedicated axes up to 63 taps each | One per active axis per output, zero for identity |
| medianUInt8, medianUInt16, medianInt32, medianFloat32 | Radius 0-31, finite Float32 | One per output |
| Axis convolution and finite differences | Verified Float32 and UInt16 axes, odd finite kernels up to 63 taps | One per output per axis |
| gradientVector, hessianUpper, laplacian (including XYZ), sobelMagnitude | Float32 planes | One per output, in addition to any preceding Gaussian passes |
| imageHistogramDense and parallel dense image reducer | Int8, UInt8, Int16, UInt16 | One per input plus one merge per additional worker |
| resize, resample, resample2DNative, euler2DTransform and Euler stages | Int8, UInt8, Int16, UInt16, Int32, Float32 on macOS arm64 | One per emitted plane, including repeated end pairs |
| signedDistanceBand | UInt8 mask to Float32 | One per nonempty slab, including a partial final slab |
| Pointwise arithmetic, comparisons, ranges and casts | Compatible typed spans (see KernelBackend) | One per operation per chunk |
| Statistics, projections and three-component covariance | Finite Float32 inputs | Ordered accumulation plus applicable merges or finalization |
| maskAnd, maskOr, maskXor, maskNot | Nonempty byte chunks | One per output |
| binaryWhiteTopHat, binaryBlackTopHat, binaryGradient, binaryContour and Windowed variants | Final difference only, nonempty byte chunks | One per output; line passes still use StackProcessing |
| vectorMagnitudeFloat32, vectorMagnitudeSquaredFloat32, projectVectorBasis | Three nonempty Float32 components | One per vector chunk, including all three projection outputs |
| Other convolution and Gaussian types | No compatible binding | Explicit fallback or strict rejection |
| binaryErode, binaryDilate | Bound upstream, not routed here | Explicit fallback or strict rejection |

The Gaussian route uses Rust planning and separate convolution calls, not
the resident XYZ kernel.
Keep `stack` for nonfinite samples or potentially overflowing sums. The
Float32 v1 precondition is not checked pixel by pixel. The selector applies
to the listed stage entry points and callers that compose them, not every
operation in the library. The DSL's direct Euler function selects on
invocation. The underlying Chunk.Core reference kernels and e.g. binary
opening are not converted. Strict mode is not proof of dispatch
for an arbitrary graph: check the per-trial call delta as well.

[KernelBackend.fs](../src/StackProcessing.Core/KernelBackend.fs) resolves
the implementation and counts stage calls. Unsupported selections and
unavailable bindings log separate reasons in preferred mode. Strict mode
throws NotSupportedException and PlatformNotSupportedException respectively.
V1 probes ABI version, not each symbol. A missing operation symbol or
failed invocation is a runtime error, never a reason to run the old kernel
on a possibly modified destination. Counters are process-wide; compare
snapshots only in isolated tests/benchmarks.

### Ownership correction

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

## Local release experiment

Example from this repository root, using a POSIX shell and a local SDK 10,
Rust toolchain, CMake and the usual [native prerequisites](../README.md).
Use fresh scratch directories. Copy Zarr.NET sources to avoid MSBuild writing
to a sibling project. No ChunkProcessing project reference, package install,
or change to a neighboring checkout is required.

```sh
out=$(mktemp -d)
cpRepo=../ChunkProcessing
rsync -a --exclude=.git --exclude=bin --exclude=obj ../Zarr.NET/ "$out/Zarr.NET/"
cargo build --locked --release --manifest-path "$cpRepo/Cargo.toml" \
  -p chunkprocessing-ffi --target-dir "$out/rust"
dotnet build "$cpRepo/bindings/dotnet/ChunkProcessing.csproj" -c Release \
  --artifacts-path "$out/wrapper"
binding="$out/wrapper/bin/ChunkProcessing/release/ChunkProcessing.dll"
cmake -S lowlevel -B "$out/cpp" -DCMAKE_BUILD_TYPE=Release \
  -DSTACKPROCESSING_NATIVE_OUTPUT_DIR="$out/cpp"
cmake --build "$out/cpp" --config Release
for project in tests/StackProcessing.Tests benchmarks/ChunkBackend; do
  dotnet build "$project" -c Release --artifacts-path "$out/art" \
    -p:ZarrNetProject="$out/Zarr.NET/Zarr.NET.csproj" \
    -p:ChunkProcessingAssembly="$binding" -p:CollectCoverage=false
done
tests="$out/art/bin/StackProcessing.Tests/release"
bench="$out/art/bin/ChunkBackend/release"
ext=dylib  # so on Linux
for dir in "$tests" "$bench"; do
  cp "$out/cpp/liblowlevel.$ext" "$out/rust/release/libchunkprocessing_ffi.$ext" "$dir/"
done
STACKPROCESSING_BACKEND=stack dotnet "$tests/StackProcessing.Tests.dll" --sequenced
STACKPROCESSING_BACKEND=chunk dotnet "$tests/StackProcessing.Tests.dll" --sequenced
STACKPROCESSING_BACKEND=require dotnet "$tests/StackProcessing.Tests.dll" --sequenced --filter-test-list Backend
STACKPROCESSING_BACKEND=require dotnet "$tests/StackProcessing.Tests.dll" --sequenced --filter-test-case "matches managed float32 convolution"
.venv-benchmarks/bin/python benchmarks/ChunkBackend/run.py "$bench/ChunkBackend.dll" "$out/paired.csv"
.venv-benchmarks/bin/python benchmarks/ChunkBackend/run.py "$bench/ChunkBackend.dll" "$out/reverse.csv" --reverse
.venv-benchmarks/bin/python benchmarks/ChunkBackend/run.py "$bench/ChunkBackend.dll" "$out/uint16.csv" --uint16
DOTNET_TieredCompilation=0 dotnet "$bench/ChunkBackend.dll" batch
```

For the unavailable case, use a separate copy of the test output without
the Rust library on its search path and run the following in a fresh process
for each of `chunk` and `require`:

```sh
SP_TEST_MISSING=1 STACKPROCESSING_BACKEND=require dotnet "$tests/StackProcessing.Tests.dll" --sequenced --filter-test-case "missing wrapper"
```

For a normal build omit ChunkProcessingAssembly and use a separate artifacts
directory. For another application pass the same property when building it
and place the matching native library next to its executable. On Windows
the native files are lowlevel.dll and chunkprocessing_ffi.dll. This experiment
is local only. Before distribution, test each OS/architecture and load the
matching native assets from a versioned package (runtimes/<rid>/native).
Retain source notices, MPL terms and [existing third-party
requirements](../THIRD_PARTY_NOTICES.md) including those for lowlevel.
No native libraries or wrapper binaries are vendored here.
