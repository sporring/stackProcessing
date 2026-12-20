# Can we retire ChunkFunctions.fs?

See the [migration backlog](CHUNKPROCESSING_REMAINING.md) for priorities across both core projects.

**The public module stays. The initial 14 retirements are now joined by
two comparison-only APIs.** This is a breaking change for direct callers of those names,
not for the StackProcessing DSL. See the [migration table](#api-review).
The split and cleanup reduced [ChunkFunctions.fs](../src/Chunk/ChunkFunctions.fs)
from 2,346 lines at `c4b6ad3b` to 1,185 after the cleanup based on `021b75a9`. Most of the
implementation moved to internal modules. The 621 lines of
[FFTW transforms and plan caches](../src/Chunk/ChunkFunctions.fs#L90)
remain unchanged. FFT migration is still on hold.

## Current callers

The inventory covers the original module and the five files extracted
from it on `chunkProcessingBackend`. Sibling check: ChunkProcessing
`09357b2` including local changes. Each entry counts module-level lets,
not types, source lines or number of calls.

| Module | Direct production | Production helpers | Local tests/benchmarks only | No local root | Total |
|---|---:|---:|---:|---:|---:|
| [ChunkFunctions](../src/Chunk/ChunkFunctions.fs) | 55 | 4 | 16 | 1 | 76 |
| [ChunkLayoutOps](../src/Chunk/ChunkLayoutOps.fs) | 0 | 13 | 0 | 0 | 13 |
| [ChunkScalarOps](../src/Chunk/ChunkScalarOps.fs) | 4 | 15 | 0 | 0 | 19 |
| [ChunkHistogram](../src/Chunk/ChunkHistogram.fs) | 2 | 8 | 0 | 0 | 10 |
| [ChunkReplay](../src/Chunk/ChunkReplay.fs) | 0 | 13 | 0 | 0 | 13 |
| [ChunkFilters](../src/Chunk/ChunkFilters.fs) | 1 | 3 | 21 | 0 | 25 |
| **Total** | **62** | **56** | **37** | **1** | **156** |

Before the split the totals were 63, 43, 23 and 17 (146). The extra
bindings mostly reflect forwarding functions. The 62 distinct production
references now come from five files:

- [StackChunk](../src/StackProcessing.Core/StackChunk.fs): 54,
  including [forwarders](../src/StackProcessing.Core/StackChunk.fs).
  Six now refer to internals directly: vector convolution with supplied
  axes, noise validation, seed selection, application, replacement levels
  and binned accumulation.
- [StackFFT](../src/StackProcessing.Core/StackFFT.fs#L260): five transforms
  and shifts, plus three plan cache classes excluded from the count.
- [StackConvolve](../src/StackProcessing.Core/StackConvolve.fs#L97): one,
  `finiteDiffKernel1D`.
- [StackIO](../src/StackProcessing.Core/StackIO.fs): one,
  `castUInt8SpanToFloat32`, used for reader widening.
- [KernelBackend](../src/StackProcessing.Core/KernelBackend.fs#L147): one,
  `ChunkHistogram.addCountsInto` for direct native count merges.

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
- **ChunkScalarOps** owns conversion and noise
  dispatch. This includes the host Int64/UInt64 paths. Same-type casts
  copy; all 56 distinct bound casts use Rust.
- **ChunkHistogram** owns the shared sparse dictionary counter, direct
  count addition, edge validation and binned accumulation.
- **ChunkReplay** prepares ordered equalization and holds per-mapper
  ranks. Bound types bypass the host sparse conversion branches, which
  have been removed. The host still supports unbound numeric paths.
- **ChunkFilters** owns direct kernel adapters, vector component validation,
  assembly and failure cleanup. [StackChunk](../src/StackProcessing.Core/StackChunk.fs)
  still supplies region-aware axis callbacks and schedules the windows.
- [NativeKernels](../src/Chunk/NativeKernels.fs) remains the common
  binding adapter and is outside the inventory above. No new Rust
  dependency, dispatch switch or parallel scheduling was added.

The eight bound types are signed and unsigned 8/16/32-bit integers,
Float32 and Float64. Dense histograms are limited to the four 8/16-bit
integer types. See [current routing](CHUNKPROCESSING.md#what-is-wired-up)
and [measurements](CHUNKPROCESSING_RESULTS.md#ordered-replay-and-noise).

## Remaining numerical work

- **Clamp:** the remaining unary SIMD callback serves reversed or
  non-finite Float32 bounds and benchmark comparisons. See the
  [upstream request](CHUNKPROCESSING_REQUIREMENTS.md#extended-float32-clamp-requested).
  Once integrated, move the unary benchmark baseline alongside the binary one.
- **Direct and streaming merges differ.** [Streaming statistics](../src/StackProcessing.Core/KernelBackend.fs#L142)
  use Rust partial moments and ordered merges. Direct `addStats` reconstructs
  M2 from sample variance in F#; generic statistics also use it.
  The [parallel dense reducer](../src/StackProcessing.Core/StackChunk.fs)
  and direct `addDenseInto` and `addLeftEdgesInto` now share
  [checked Rust merges](../src/Chunk/ChunkHistogram.fs#L11).
  Nonempty aliasing and overflow fail without mutating the destination.
- **Replay is not a second general-purpose backend.** The [dense reducer](../src/StackProcessing.Core/StackChunk.fs)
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
  only the eight bound types. The [stage](../src/StackProcessing.Core/StackChunk.fs)
  owns per-enumeration state and advances by active samples, not chunk ID.

## API review

The 16 retired names below belong to `ChunkCore.ChunkFunctions`.
Rebuild any external clients that used them. The only binding without
a local root is now `thresholdToUInt8Chunk`, retained for ChunkProcessing's
reference fixture and benchmark.

| Retired names | Migration |
|---|---|
| `thresholdNativeChunk` | Use `thresholdToUInt8Chunk` for a byte mask. This is not a same-type replacement. The historical in-type algorithm remains in [ReferenceThreshold](../benchmarks/ReferenceKernels/ReferenceThreshold.fs). |
| `map2Float32Vector` | For arbitrary pair callbacks use `map2Chunk`; the SIMD comparison lives in [ReferencePointwise](../benchmarks/ReferenceKernels/ReferencePointwise.fs). |
| `ResampleInterpolation.toNative` | Pass the interpolation case to the resampler. The old integer adapter is no longer needed. |
| `finiteDiffKernel`, `getMinMax`, `castChunkToUInt8` | Use `finiteDiffKernel1D`, `minMax`, `castChunk<_, uint8>` respectively. |
| `addNormalNoiseChunk`, `addPoissonNoiseChunk`, `addSaltAndPepperNoiseChunk` | Use the [noise stages](../src/StackProcessing/StackProcessing.fs#L824) or their seeded variants. Run one stage over the stream so sample offsets advance across slices. |
| `convolveNativeUInt8Kernel` | Use the [convolve stage](../src/StackProcessing/StackProcessing.fs#L762) for the full input stream. The private fixed-window routine remains for byte axis comparisons. |
| `convolveVectorComponentsNativeXFloat32`, `convolveVectorComponentsNativeYFloat32`, `convolveVectorComponentsNativeZFloat32` | Use `StackChunk.convolveVectorComponentsFloat32NativeParallelCollect` with identity taps on unused axes. The stage owns scheduling and window selection; it is not a direct chunk call. |
| `histogramEqualizationDense`, `histogramEqualizationSparse`, `histogramEqualizationLeftEdges` | Append `Mapper` to the direct name. Create the mapper once per ordered replay. The same-named StackChunk stages remain. |

Also removed six supporting bindings: `noiseChunk`, the three internal
vector-axis wrappers, `convolveVectorComponentsNativeAxisFloat32` and
`nativeAxes`. The stage still uses `FloatAxes` and
`convolveVectorComponentsWith`.

The 37 local test/benchmark-only bindings comprise 16 directly named
wrappers and 21 filter helpers. They cover generic and byte axis paths,
distance, four stencils and two cast conveniences. Preserve the
[kernel tests](../tests/StackProcessing.Tests/ChunkTests.fs#L1401),
[backend tests](../tests/StackProcessing.Tests/BackendTests.fs#L1099) and
[axis benchmark](../benchmarks/StackProcessing.Benchmarks/Program.fs#L7102).

## Verification

See the [current cleanup verification](STACKPROCESSING_CORE_AUDIT.md#production-cleanup-audit).
The following results refer to the earlier split and initial 14 retirements:

- Release solution and standalone StackProcessing.Benchmarks builds:
  zero warnings or errors. All 296 tests across seven projects passed,
  including 139 StackProcessing tests. Separately, 62/62 backend tests
  without lowlevel, the frozen ChunkProcessing UInt16 reference fixture
  and the replay benchmark's output and pool checks passed. [New tests](../tests/StackProcessing.Tests/BackendTests.fs#L120)
  cover thick indexed input, active lengths, rental balance, an invalid
  crop, sparse Int64 interpolation and UInt64 rank cycling.
- Compared reflected exported types, declared public members, method
  parameter names and generic constraints in Chunk.Core against the
  pre-split assembly. The only differences were the 14 removals above
  (15 reflected members including the getter for `finiteDiffKernel`).
  This does not test every external binary or F# source caller.
- Before API retirement: Apple M1, .NET 10 Release, tiering off, identical native and managed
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

This update reconciles the previous symbol inventory with the six
deleted bindings (two direct names and four scalar helpers) and the
new direct count merge. Rechecked source declarations, aliases, callers
and the nested parser. The original symbol-analysis procedure was:

Type-check the files in [Chunk.Core project order](../src/Chunk/Chunk.Core.fsproj)
with the matching wrapper and SDK F# Compiler Service. Count module-level
lets in the six listed files, including aliases and the nested
interpolation parser. Exclude local lets, types, cases and class members.
Trace symbol uses by declaring file and binding. Search production, samples,
tests and benchmarks for qualified names, aliases, opens and script loads.
Check sibling sources separately, including the `K` aliases. Assign each
binding to the first applicable local group in table order. A production
forwarder counts even if the main DSL bypasses it. These are source
reachability counts, not execution frequency or cost.
