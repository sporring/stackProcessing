# Can we retire ChunkFunctions.fs?

**The implementation is split; retain the public module.** The split
reduces [ChunkFunctions.fs](../src/Chunk/ChunkFunctions.fs) from 2,346
lines at `c4b6ad3b` to 1,262. This is a separation of responsibilities,
not a deletion of 1,084 lines of numerical code. It changes neither
the public chunk API nor the Rust bindings. Of the remaining lines, 621
are the unchanged [FFTW transforms and plan caches](../src/Chunk/ChunkFunctions.fs#L96).
FFT migration is still on hold.

## Current callers

The inventory covers the original module and the five files extracted
from it on `chunkProcessingBackend`. Sibling check: ChunkProcessing
`81f978d` including local changes. Each entry counts module-level lets,
not types, source lines or number of calls.

| Module | Direct production | Production helpers | Local tests/benchmarks only | No local root | Total |
|---|---:|---:|---:|---:|---:|
| [ChunkFunctions](../src/Chunk/ChunkFunctions.fs) | 57 | 4 | 16 | 15 | 92 |
| [ChunkLayoutOps](../src/Chunk/ChunkLayoutOps.fs) | 0 | 13 | 0 | 0 | 13 |
| [ChunkScalarOps](../src/Chunk/ChunkScalarOps.fs) | 4 | 19 | 0 | 1 | 24 |
| [ChunkHistogram](../src/Chunk/ChunkHistogram.fs) | 1 | 9 | 0 | 0 | 10 |
| [ChunkReplay](../src/Chunk/ChunkReplay.fs) | 0 | 13 | 0 | 0 | 13 |
| [ChunkFilters](../src/Chunk/ChunkFilters.fs) | 1 | 3 | 21 | 5 | 30 |
| **Total** | **63** | **61** | **37** | **21** | **182** |

Before the split the totals were 63, 43, 23 and 17 (146). The extra
bindings mostly reflect forwarding functions. The 63 distinct production
references still come from four files:

- [StackChunk](../src/StackProcessing.Core/StackChunk.fs#L16): 56,
  including [forwarders](../src/StackProcessing.Core/StackChunk.fs#L2274).
  Six now refer to internals directly: vector convolution with supplied
  axes, noise validation, seed selection, application, replacement levels
  and binned accumulation.
- [StackFFT](../src/StackProcessing.Core/StackFFT.fs#L260): five transforms
  and shifts, plus three plan cache classes excluded from the count.
- [StackConvolve](../src/StackProcessing.Core/StackConvolve.fs#L485): one,
  `finiteDiffKernel1D`.
- [StackIO](../src/StackProcessing.Core/StackIO.fs#L646): one,
  `castUInt8SpanToFloat32`, used for reader widening.

**13 direct names also occur in ChunkProcessing.** Its reference script
and `benchmarks/StackBench.fs` use `thresholdToUInt8Chunk`. Its
`benchmarks/{typed,stencils,replay}.fsx` use statistics, conversion,
histogram accumulation and merging, the four stencil wrappers and the
three equalization mapper factories. Eight names overlap local production,
four overlap test/benchmark-only code and one has no local caller.
A current wrapper calling Rust is not an independent F# oracle. For
historical comparisons use a separate pre-migration build, e.g.
`b9f7a42b` for replay, `37b8a8a7` for typed spans.

## Responsibility map

- **ChunkFunctions** preserves the public module, nested types and F#
  inline folds. It still owns FFTW, callback maps, statistics records,
  histogram representation and conversions between those types and spans.
- **ChunkLayoutOps** owns shape checks, copy, pad, crop, squeeze,
  concatenate and permute. Inputs are borrowed. Raw results are independent
  unlocated rentals; the stages decide which metadata to propagate.
- **ChunkScalarOps** owns same-type thresholding, conversion and noise
  dispatch. This includes the host Int64/UInt64 paths. Same-type casts
  copy; all 56 distinct bound casts use Rust.
- **ChunkHistogram** owns the shared sparse dictionary counter, direct
  count addition, edge validation and binned accumulation.
- **ChunkReplay** prepares ordered equalization and holds per-mapper
  ranks. Bound types bypass the host sparse conversion branches, which
  have been removed. The host still supports unbound numeric paths.
- **ChunkFilters** owns direct kernel adapters, vector component validation,
  assembly and failure cleanup. [StackChunk](../src/StackProcessing.Core/StackChunk.fs#L1067)
  still supplies region-aware axis callbacks and schedules the windows.
- [NativeKernels](../src/Chunk/NativeKernels.fs) remains the common
  binding adapter and is outside the inventory above. No new Rust
  dependency, dispatch switch or parallel scheduling was added.

The eight bound types are signed and unsigned 8/16/32-bit integers,
Float32 and Float64. Dense histograms are limited to the four 8/16-bit
integer types. See [current routing](CHUNKPROCESSING.md#what-is-wired-up)
and [measurements](CHUNKPROCESSING_RESULTS.md#ordered-replay-and-noise).

## Remaining numerical work

- **Thresholds have different output contracts.** The [DSL threshold](../src/StackProcessing.Core/StackChunk.fs#L1876)
  uses Rust and returns a UInt8 mask. The [in-type implementation](../src/Chunk/ChunkScalarOps.fs#L139)
  returns 0 or 1 in the input type for six types. It serves
  `StackChunk.thresholdNative` and `thresholdNativeParallelCollect`,
  [tests](../tests/StackProcessing.Tests/ChunkTests.fs#L858) and
  [benchmarks](../benchmarks/StackProcessing.Benchmarks/Program.fs#L1352).
  Decide whether to retain those APIs before requesting a same-type Rust
  destination. A byte mask followed by a cast would add a temporary owner.
- **Direct and streaming merges differ.** [Streaming statistics](../src/StackProcessing.Core/KernelBackend.fs#L142)
  use Rust partial moments and ordered merges. Direct `addStats` reconstructs
  M2 from sample variance in F#; generic statistics also use it.
  [Parallel dense reduction](../src/StackProcessing.Core/StackChunk.fs#L2551)
  uses Rust `MergeCounts`, while direct `addDenseInto` and `addLeftEdgesInto`
  call [host SIMD addition](../src/Chunk/ChunkHistogram.fs#L12).
  Rust checks overflow before changing the destination; the SIMD loop does
  not. Test overflow, aliasing and mismatched shapes before consolidating.
- **Replay is not a second general-purpose backend.** The [dense reducer](../src/StackProcessing.Core/StackChunk.fs#L2573)
  returns a map, so its replay uses exact keys. Tagged left edges use
  bins, including zero counts. Only explicit dense 16-bit spans below
  8,192 samples use [shortDense16](../src/Chunk/ChunkReplay.fs#L13),
  with Rust-prepared prefixes and shared ranks. Keep it until the
  [prepared dense request](CHUNKPROCESSING_REQUIREMENTS.md#ordered-equalization)
  matches mixed-size results and small-span timings. Do not join chunks.
- **64-bit integers are not Float64.** Preserve direct Int64/UInt64 to
  Float32 conversion, saturation, sparse and binned replay, and the
  unseeded samplers until their contracts are replaced or explicitly
  retired. Test around 2^53 and both integer limits. Seeded noise uses
  only the eight bound types. The [stage](../src/StackProcessing.Core/StackChunk.fs#L2223)
  owns per-enumeration state and advances by active samples, not chunk ID.

## API review

The 21 bindings without a local root comprise 15 public names and six
internal or private helpers. After the sibling check, **14 public names**
remain candidates for consumer review. Keep all of them for now: local
absence does not justify breaking downstream callers.

| Public names | Decision |
|---|---|
| `thresholdToUInt8Chunk` | Keep: external fixture and benchmark callers confirmed. |
| `ResampleInterpolation.toNative`, `finiteDiffKernel`, `getMinMax`, `castChunkToUInt8` | Check external clients before retiring. Keep `parse`, `finiteDiffKernel1D`, `minMax`, `castChunk` and the separate DSL names. |
| `addNormalNoiseChunk`, `addPoissonNoiseChunk`, `addSaltAndPepperNoiseChunk` | Direct single-chunk APIs share the internal `noiseChunk`. Stages use `noiseAt` with a stream seed and offset; calling a direct wrapper per slice is not equivalent. |
| `convolveNativeUInt8Kernel` | Public forwarder no longer used by the axis wrappers after extraction. Its internal implementation is still needed for fixed-kernel comparisons. |
| `convolveVectorComponentsNativeXFloat32`, `...YFloat32`, `...ZFloat32` | The three internal counterparts, `convolveVectorComponentsNativeAxisFloat32` and `nativeAxes` support only this group. Keep `FloatAxes` and `convolveVectorComponentsWith` for the vector stage. |
| `histogramEqualizationDense`, `histogramEqualizationSparse`, `histogramEqualizationLeftEdges` | Aliases, not the live `...Mapper` factories or the stage functions in StackChunk. |

The 37 local test/benchmark-only bindings comprise 16 directly named
wrappers and 21 filter helpers. They cover generic and byte axis paths,
distance, four stencils and two cast conveniences. Preserve the
[kernel tests](../tests/StackProcessing.Tests/ChunkTests.fs#L1401),
[backend tests](../tests/StackProcessing.Tests/BackendTests.fs#L1099) and
[axis benchmark](../benchmarks/StackProcessing.Benchmarks/Program.fs#L7102).

## Verification

- Release build: zero warnings or errors. 139/139 StackProcessing tests,
  62/62 backend tests without lowlevel and the frozen ChunkProcessing
  UInt16 reference fixture passed. [New tests](../tests/StackProcessing.Tests/BackendTests.fs#L120)
  cover thick indexed input, active lengths, rental balance, an invalid
  crop, sparse Int64 interpolation and UInt64 rank cycling.
- Compared reflected exported types, declared public members, method
  parameter names and generic constraints in Chunk.Core against the
  pre-split assembly. No differences. This does not test every external
  binary or F# source caller.
- Apple M1, .NET 10 Release, tiering off, identical native and managed
  ChunkProcessing binaries. The final [typed spans](../benchmarks/ChunkBackend/TypedSpans.fsx)
  and [replay](../benchmarks/ChunkBackend/Replay.fsx) comparisons matched
  managed allocation medians and pool counts across all 16 cases.
  Four earlier fresh-process pairs showed slower dense UInt16 replay at
  262,144 samples x 4. In a shared-process check with the same input
  buffer, four applications including preparation took 2.43 vs 2.45 ms
  and 2.41 vs 2.38 ms (old vs new, alternating load order). The final
  fresh-process pair took 2.71 vs 2.63 ms. Timing remains variable;
  recheck before drawing performance conclusions.

## Counting method

Type-check the files in [Chunk.Core project order](../src/Chunk/Chunk.Core.fsproj)
with the matching wrapper and SDK F# Compiler Service. Count module-level
lets in the six listed files, including aliases and the two nested
interpolation helpers. Exclude local lets, types, cases and class members.
Trace symbol uses by declaring file and binding. Search production, samples,
tests and benchmarks for qualified names, aliases, opens and script loads.
Check sibling sources separately, including the `K` aliases. Assign each
binding to the first applicable local group in table order. A production
forwarder counts even if the main DSL bypasses it. These are source
reachability counts, not execution frequency or cost.
