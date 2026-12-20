# Can we retire ChunkFunctions.fs?

**Not yet.** The typed-span migration from StackProcessing `37b8a8a7`
reduced [ChunkFunctions.fs](../src/Chunk/ChunkFunctions.fs) from 3,236 to
2,429 lines. The global stage module has been renamed to
[StackChunk](../src/StackProcessing.Core/StackChunk.fs). Only
`ChunkCore.ChunkFunctions` retains the name. The public DSL is unchanged;
direct users of the old stage module must requalify and rebuild.

- Direct and streaming statistics, all 56 distinct typed casts, reader
  widening, dense accumulation and binned counts now share
  [NativeKernels](../src/Chunk/NativeKernels.fs). Scalar stretch is fused;
  sum projection updates the pooled result directly. The old specialized
  cast and statistics loops and two unused private helpers were removed.
- Keep layout and metadata, arbitrary callbacks, sparse keys, 64-bit integer
  paths and FFTW on the host. The direct in-type threshold is **not** the
  DSL byte-mask threshold. Do not remove the former as a duplicate.
- Next: [ordered equalization and noise](CHUNKPROCESSING_REQUIREMENTS.md#remaining-chunkfunctions-bindings).
  Account for the sparse representation returned by the dense image stage,
  per-enumeration rank state, and random-stream reproducibility.
  See [current routing](CHUNKPROCESSING.md#what-is-wired-up) and
  [measurements](CHUNKPROCESSING_RESULTS.md#typed-span-stages).
- The sibling now references compiled assemblies. Its frozen UInt16 fixture
  passed against this build. Its stencil benchmark calls `addDenseChunkInto`,
  which now also uses Rust. Use a separate older build for historical baselines.

## Historical audit: StackProcessing 52fae2c6

The counts, line numbers and recommendations below describe that revision
against ChunkProcessing `68f9e20` before the typed-span delivery. They are
not a current backlog. In particular, the stage name and routing changed.

## Callers and scope

Count **module-level let bindings** (including aliases and two nested
interpolation helpers), not lines of numerical code. Exclude types, union
cases, class members and local lets. Count an exported forwarding function
in production source as a caller even if it is not on a normal DSL path.

| Reachability in this repository | Bindings |
|---|---:|
| Directly named from other production files | 63 |
| Additional helpers reached inside the module | 71 |
| Reached only from tests or benchmarks, including helpers | 21 |
| Not reached from any of the above | 14 |
| **Total** | **169** |

The 63 direct references by distinct name are 56 from
[StackChunk](../src/StackProcessing.Core/StackChunk.fs#L16), five from
[StackFFT](../src/StackProcessing.Core/StackFFT.fs#L10), one from
[StackConvolve](../src/StackProcessing.Core/StackConvolve.fs#L485) and one
from [StackIO](../src/StackProcessing.Core/StackIO.fs#L646).
The FFT consumer also uses three plan cache classes. Published histogram,
statistics and interpolation types matter even though they are not lets.

Method: type-check `Chunk.fs`, `NativeKernels.fs` and `ChunkFunctions.fs`
in project order with the matching wrapper and SDK F# Compiler Service.
Associate symbol uses with declaring lets and follow references transitively.
Collect external roots with `rg` for `ChunkCore.ChunkFunctions`, module aliases,
open directives and source loads in production, tests and benchmarks. Check
the sibling's reference and benchmark sources separately. In particular,
unqualified `ChunkFunctions` often means the **stage module** in
`StackProcessing.Core/StackChunk.fs`, not `ChunkCore.ChunkFunctions`.
Counts are conservative source reachability, not execution frequency or
proof of absence of external binary, script or reflection clients.

## Removal candidates

The 14 bindings without a local root break down as follows:

| Count | Names in ChunkCore.ChunkFunctions | Decision |
|---:|---|---|
| 2 | [createTypedLike](../src/Chunk/ChunkFunctions.fs#L118), [computeStatsFloat32VectorAccurate](../src/Chunk/ChunkFunctions.fs#L1267) | Private, no incoming references. First cleanup candidates. Keep the **Stable** implementation used by direct Float32 statistics. |
| 3 | `ResampleInterpolation.toNative`, `finiteDiffKernel`, `getMinMax` | Unused public conversion/aliases. Check API consumers before removal. Keep `parse`, `finiteDiffKernel1D`, `minMax`. |
| 5 | `convolveVectorComponentsNativeXFloat32`, `...YFloat32`, `...ZFloat32`, their private `convolveVectorComponentsNativeAxisFloat32` and internal `nativeAxes` | One isolated group, three public entry points. Do **not** remove [convolveVectorComponentsWith](../src/Chunk/ChunkFunctions.fs#L2475) or `FloatAxes`: [vectorPass](../src/StackProcessing.Core/StackChunk.fs#L1065) supplies region-aware callbacks. |
| 3 | `histogramEqualizationDense`, `histogramEqualizationSparse`, `histogramEqualizationLeftEdges` | Public aliases, not the three live `...Mapper` factories or their same-named stage counterparts. |
| 1 | `thresholdToUInt8Chunk` | External caller confirmed in ChunkProcessing. Already calls Rust. Do not remove while the sibling depends on it. |

The 21 test/benchmark-only bindings cover fixed vs dedicated axis paths
(`convolveNativeUInt8Kernel`, six byte wrappers, three generic axes,
`flattenKernel`, `kernelX/Y/Z`, `singlePlane`), the direct distance wrapper,
four stencil wrappers and `stencil`. Keep the coverage in
[ChunkTests](../tests/StackProcessing.Tests/ChunkTests.fs#L1346),
[BackendTests](../tests/StackProcessing.Tests/BackendTests.fs#L661) and
[the axis benchmark](../benchmarks/StackProcessing.Benchmarks/Program.fs#L7099).
These are mostly different entry points to Rust, not duplicate numerical
implementations. A comparison between two wrappers is not an independent oracle.

## What remains

Line spans refer to the audited revision. Each row includes local helpers,
comments and declarations. The direct column counts only externally named
production lets, not all transitive uses.

| Lines | Direct | Responsibility and disposition |
|---|---:|---|
| [1–73](../src/Chunk/ChunkFunctions.fs#L13) | 2 | Public types, interpolation names, six finite difference tap tables, noise helpers. The taps are stage parameters, not a pixel loop. Keep in F# until shared planning is useful. |
| [74–309](../src/Chunk/ChunkFunctions.fs#L74) | 6 | Copy, pad, crop, squeeze, concatenate and permute. Retain shape, ownership and metadata on the host. Rust `geometry::crop_into` exists but is not bound in .NET. Do not replace simple row copies or add staging buffers without measurements. |
| [310–930](../src/Chunk/ChunkFunctions.fs#L310) | 5 | FFTW transforms, shifts and three plan caches. Isolate later without changing the FFT path, plan lifetimes or public names. FFT migration is on hold. |
| [931–1031](../src/Chunk/ChunkFunctions.fs#L931) | 7 | Generic operations, SIMD delegates, size checks and typed folds. Keep arbitrary F# callbacks local. A typed sum/product is not interchangeable with double statistics. |
| [1032–1505](../src/Chunk/ChunkFunctions.fs#L1033) | 3 | Statistics records, ordered merge and typed loops. [computeStats](../src/StackProcessing.Core/StackChunk.fs#L2327) delegates Float32 only; direct calls still use F#. Extend typed statistics before removing other implementations. |
| [1506–2180](../src/Chunk/ChunkFunctions.fs#L1506) | 6 | Conversion, saturation and typed thresholds. The DSL threshold returns a **byte** mask via Rust. The benchmark-oriented `thresholdNativeChunk` returns **T**, not byte. Don't substitute a mask plus cast without accounting for the extra owner. |
| [2181–2271](../src/Chunk/ChunkFunctions.fs#L2181) | 3 | Additive normal/Poisson and replacement salt-and-pepper noise. New Rust kernels and an explicit randomness contract needed. |
| [2272–2584](../src/Chunk/ChunkFunctions.fs#L2272) | 5 | Resampling/Euler and vector orchestration plus direct wrappers for filters, stencils and distance. Already borrow through [NativeKernels](../src/Chunk/NativeKernels.fs). Keep the scheduler and releases in F#. |
| [2585–2909](../src/Chunk/ChunkFunctions.fs#L2585) | 23 | Sparse dictionaries, dense counts, binned counts, merge and conversion. Many direct roots are [forwarders](../src/StackProcessing.Core/StackChunk.fs#L2292). Dense stage accumulation and merges are already Rust. Exact sparse keys and result maps are host data structures. |
| [2910–3236](../src/Chunk/ChunkFunctions.fs#L2910) | 3 | Three stateful equalization models. Rust has unsigned dense equalization, not a drop-in .NET API for all three. Keep rank state per enumeration in stream order. |
