# Experimental computational backend: integration contract

## Current migration contract (supersedes earlier experiments)

Host baseline 92a533c0, ChunkProcessing working tree at 68f9e20 including
the untracked handover. This is the numerical standard for the migrated
routes, not a change to the process default. Historical results below
describe earlier builds. The legacy and unavailable-library fallback
paths can produce different answers; use require for reproducibility.

* convolve -> Native.ConvolvePlaneInto; convolveX/Y/Z, finite differences,
  box and Gaussian passes -> Native.ConvolveAxisPlaneInto. Both accept
  UInt8, Int8, UInt16, Int16, Int32 and Float32. Use the supplied finite
  Float32 taps, positive odd extents, unflipped ZYX traversal (X fastest),
  +0 and one binary32 FMA per in-bounds tap. No renormalization. Convert
  each sample directly to Float32; 16777217 becomes 16777216. Round integer
  stores once per pass (nearest even, saturating, NaN to zero). No wide
  correlation or CPU-dependent contraction probes.
* Native.PlanGaussianAxis validates all three axes before streaming.
  Zero exterior, typed X then Y then Z, skip only identity axes, retain
  original owner for all-disabled, never disable following derivatives.
  Not the reflected wide Gaussian. Native gradient/Hessian/Laplacian/Sobel
  use the stack-plane stencil contract, including mixed Float32 stores,
  component order and trace order. No changes to geometry or reductions.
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
  median scratch (2r+1)^activeAxes and separate aligned descriptor space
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

## Pointwise and reduction extension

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

## Gaussian planning and median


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
- For median use shape-aware support, not a local padded cube. See
  [singleton policy](CHUNKPROCESSING_DELEGATION.md#median-follow-up).
  Float32 Rust total order distinguishes signed zeros and NaN encodings;
  do not infer a C++ NaN policy.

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

## Other operations

- `binaryErode radius` / `binaryDilate radius` use zonohedralBestLines,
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

## What is wired up

The public DSL has no new parameters. Set the environment variable **before**
constructing any stages and don't change it during a run. In a build with
the binding, `chunk` and `require` dispatch:

| DSL | Eligible | Successful calls |
|---|---|---|
| threshold | Int8, UInt8, Int16, UInt16, Int32, UInt32, Float32, Float64 to byte | One per input |
| thresholdZarrChunksUInt8 | Located byte chunks | One per input |
| convolve | Six plane types above, finite odd kernels | One per output |
| convolveX/Y/Z, finite differences, boxFilter | Same six types | One per output per axis |
| gaussianFilter, gaussianFilterXYZ | Same six types and dedicated axis passes | One per active axis per output, zero for identity |
| medianUInt8, medianUInt16, medianInt32, medianFloat32 | Nonnegative radius with feasible clipped input and scratch | One per output |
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
Float32 convolution assumes finite samples and representable partials;
the host does not scan images for eligibility. Median has its own total order. The selector applies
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
.venv-benchmarks/bin/python benchmarks/ChunkBackend/run.py "$bench/ChunkBackend.dll" "$out/migration.csv" --migration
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
