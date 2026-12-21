# Zarr storage replacement trial

Compare Zarr.NET and a proposed ChunkProcessing zarrs adapter in the same
StackProcessing streaming pipeline. No production changes. At cf0ed66
ChunkProcessing has no Zarr ABI. The probe here is a stand-in for that
boundary, not evidence that such a binding exists. Threshold uses the
actual ChunkProcessing kernel for all storage variants.

## Acceptance contract

- Local Zarr v3, /0, TCZYX, T=C=1, UInt16 input, uncompressed, Zstd
  and Blosc-LZ4. Traverse in Z,Y,X block order, one pooled full storage
  block at a time. Compare elapsed first and warm passes, logical MiB/s,
  managed allocations, pool peak and balance, storage calls, RSS and
  payload bytes. Include opening, traversal and close, not synthetic
  metadata generation, test data generation or verification.
- Read/discard, write a resident template, decoded copy, and threshold
  >= 128 to UInt8 0/1. Compare stock zarrs sync-on-write separately from
  a close-only filesystem control. Do not equate different durability
  policies. Require the selected backend, no retries or fallback.
- Independently verify ordered reads and all written logical values,
  dtype, dimensions and chunk shapes in Python before accepting results.
  Exercise missing chunks, nonzero fill, partial edges, oversize rentals
  and changing depth. Use fresh temporary stores; no user output paths.

## Decision

Prototype **compressed reads first** in ChunkProcessing. Do not replace
Zarr.NET wholesale. Stock Rust writes are slower in every case below.
For uncompressed small blocks, address Zarr.NET's stream buffering first;
for 4 MiB blocks its reader already beats Rust. Ask for explicit write
durability semantics before migrating any writer. A faster close-only
store is not a substitute for a durability guarantee.

## How to run

From StackProcessing root with matching ChunkProcessing libraries in
`lib/`, sibling Zarr.NET, .NET 10, Rust/Cargo, a C/C++ toolchain, and
a Python environment with NumPy and Zarr 3:

```sh
export CARGO_TARGET_DIR="$PWD/tmp/zarr-probe/cargo"
cargo build --locked --release --manifest-path benchmarks/ZarrPathBench/rust/Cargo.toml
dotnet build benchmarks/ZarrPathBench -c Release --artifacts-path tmp/fft
python benchmarks/ZarrPathBench/compare.py --repeat 1
python benchmarks/ZarrPathBench/compare.py --cases edges small medium large deep thick zstd blosc noisy --repeat 5 > results.jsonl
```

The first invocation is an edge-case smoke test. Use `--ops read copy`
or `--backends net zarrs` to narrow the matrix. Override `ZARR_BENCH_DLL`
if using a different build path. Run on a local disk with at least 1 GiB
free in the temporary directory for the thick case. The runner creates
one input and a fresh destination per pass and removes them after validation.
The command-line helper and its private ABI are only for these fixtures.

## Method

The F# harness drives the same serial SlimPipeline source and sink for
each store. It uses the decoded chunk APIs behind StackProcessing's located
chunk path, not the entire OME metadata/ROI or slice reconstruction path.
Each read rents a full UInt16 storage block. Copy writes that same block;
threshold calls the real DSL `threshold 128.0` (ChunkProcessing
`Native.ThresholdInto`) and writes a pooled UInt8 mask. Write-only copies
one preloaded UInt16 block into each rental, so it includes one explicit
memory copy. Read-only discards the block and verifies its ordered SHA-256
on a separate untimed traversal. Python independently checks every output
pass, including shape, dtype, chunk grid and every logical pixel, ignoring
physical padding. A failed check aborts before emitting that row.

- **net**: Zarr.NET LocalFileSystemStore, async calls awaited serially,
  borrowed-buffer overloads, 1 MiB FileStream buffer setting.
- **direct**: same Zarr.NET codecs and metadata, local store control with
  FileStream buffer size 1 (no managed buffering) on caller-memory reads
  and writes. Byte-array reads still use the original store. Inspired by
  ChunkProcessing's standalone storage control. This is not OS direct I/O.
- **zarrs**: one handle per array per pass, one synchronous P/Invoke per
  block, pinned active bytes only for that call. Rust uses
  `retrieve_array_subset_into_opt` with a disjoint destination view and
  `store_chunk_opt`, concurrency target 1 and empty chunks stored. Stock
  zarrs_filesystem 0.3.15 calls `sync_all` for each write.
- **close**: same Rust reads, codec and chunk API, but a write-only store
  using ordinary file creation/write/close, like the .NET durability policy.
  This changes store bookkeeping too; not a pure measurement of sync cost.
  Only default v3 full chunk keys are supported. No second read-only row.

The probe does not assemble volumes. It adds no interop pixel copy, but
internal codec, storage and filesystem allocations/copies are not ruled
out. Managed allocation is cumulative GC traffic, not native allocation
or peak live memory. Peak RSS includes runtime, loading, first and repeated
passes, not Python. Pool statistics exclude internal storage buffers.
`mib_s` is logical UInt16 volume MiB per second even for copy and threshold;
`input_stored` and `output_stored` count chunk file payloads, not metadata
or physical device traffic. Read/write counters are successful block API
calls, not filesystem calls.

## Apple M1 results

[Raw records](m1.jsonl): StackProcessing 735c18df plus this probe,
Zarr.NET 4375831, ChunkProcessing checkout cf0ed66 with local changes,
macOS arm64, 16 GiB, SDK 10.0.203, rustc 1.100.1, zarrs 0.23.15,
Python Zarr 3.2.1, NumPy 2.4.6. Release, local temporary files, one
process per case/operation/backend. First pass recorded separately
(includes lazy loading and JIT, **not** a cold disk). Tables show median
wall time in ms of the next five passes. No cache eviction; fixtures were
just written. The direct control ran separately after the other backends.
No interleaved randomization; small timing differences are inconclusive.
All 135 combinations passed (810 timed passes, 29,526 balanced rentals).
Speedup = stock .NET time divided by the indicated Rust time.

| Case | ZYX shape | ZYX block | Input block | Codec |
|---|---|---|---:|---|
| edges | 7x39x67 | 3x17x29 | 2,958 B | raw, first chunk missing, zero fill |
| small | 16x128x256 | 4x64x64 | 32 KiB | raw |
| medium | 16x512x512 | 8x128x128 | 256 KiB | raw |
| large | 16x512x512 | 8x256x256 | 1 MiB | raw |
| deep | 64x512x512 | 8x256x256 | 1 MiB | raw |
| thick | 64x1024x1024 | 8x512x512 | 4 MiB | raw |
| zstd | 16x512x512 | 8x128x128 | 256 KiB | Zstd 3 |
| blosc | 16x512x512 | 8x128x128 | 256 KiB | Blosc LZ4 3, shuffle |
| noisy | 16x512x512 | 8x128x128 | 256 KiB | Zstd 3, uniform UInt16 |

The default image is a modular ramp. Noisy input is nearly incompressible,
but its threshold at 128 produces mostly ones. Blosc payloads differ even
when decoded results agree: the Rust threshold output occupied 299,846 B
versus .NET's 190,242 B. Compare storage as well as time.

### Read

| Case | .NET | Direct | Stock Rust | Speedup vs .NET |
|---|---:|---:|---:|---:|
| edges | 6.57 | 1.75 | 0.61 | 10.79x |
| small | 6.84 | 2.29 | 0.81 | 8.42x |
| medium | 7.94 | 2.76 | 1.64 | 4.83x |
| large | 1.31 | 3.74 | 1.08 | 1.21x |
| deep | 6.13 | 4.67 | 4.57 | 1.34x |
| zstd | 10.91 | 11.44 | 1.62 | 6.74x |
| blosc | 37.19 | 23.40 | 6.54 | 5.69x |
| thick | 18.62 | 18.11 | 25.27 | 0.74x |
| noisy | 11.13 | 10.47 | 1.66 | 6.73x |

### Write

| Case | .NET | Direct | Stock Rust | Close Rust | Close speedup vs .NET |
|---|---:|---:|---:|---:|---:|
| edges | 16.55 | 12.47 | 153.23 | 6.52 | 2.54x |
| small | 29.09 | 32.11 | 198.91 | 14.52 | 2.00x |
| medium | 32.79 | 24.29 | 203.52 | 18.46 | 1.78x |
| large | 10.98 | 8.64 | 62.02 | 7.55 | 1.45x |
| deep | 39.15 | 27.31 | 291.65 | 40.30 | 0.97x |
| zstd | 34.86 | 32.15 | 193.86 | 9.78 | 3.56x |
| blosc | 45.78 | 48.01 | 208.82 | 21.91 | 2.09x |
| thick | 126.92 | 60.86 | 344.41 | 152.72 | 0.83x |
| noisy | 46.66 | 41.77 | 205.12 | 18.19 | 2.56x |

### Copy

| Case | .NET | Direct | Stock Rust | Close Rust | Close speedup vs .NET |
|---|---:|---:|---:|---:|---:|
| edges | 20.53 | 15.20 | 195.79 | 16.59 | 1.24x |
| small | 29.32 | 22.19 | 211.05 | 16.59 | 1.77x |
| medium | 39.98 | 22.71 | 194.82 | 18.03 | 2.22x |
| large | 13.19 | 11.21 | 92.30 | 14.89 | 0.89x |
| deep | 37.06 | 37.67 | 282.77 | 27.89 | 1.33x |
| zstd | 56.98 | 54.43 | 244.55 | 10.68 | 5.33x |
| blosc | 81.50 | 75.52 | 245.60 | 25.03 | 3.26x |
| thick | 88.66 | 96.30 | 375.72 | 80.16 | 1.11x |
| noisy | 53.18 | 56.02 | 228.64 | 21.46 | 2.48x |

### Threshold

| Case | .NET | Direct | Stock Rust | Close Rust | Close speedup vs .NET |
|---|---:|---:|---:|---:|---:|
| edges | 29.24 | 19.30 | 199.03 | 12.75 | 2.29x |
| small | 37.57 | 20.38 | 269.46 | 25.26 | 1.49x |
| medium | 36.95 | 41.68 | 235.14 | 26.70 | 1.38x |
| large | 14.67 | 11.50 | 73.66 | 9.58 | 1.53x |
| deep | 47.82 | 38.98 | 244.67 | 24.62 | 1.94x |
| zstd | 59.40 | 36.86 | 190.01 | 12.78 | 4.65x |
| blosc | 45.05 | 43.89 | 227.46 | 20.60 | 2.19x |
| thick | 101.74 | 75.59 | 311.79 | 63.10 | 1.61x |
| noisy | 36.22 | 42.48 | 191.95 | 12.21 | 2.97x |

### Memory

Warm median managed allocation / process peak RSS, MiB, threshold pipeline:

| Case | .NET | Direct | Close Rust | Live pooled input + output |
|---|---:|---:|---:|---:|
| medium | 67.67 / 67 | 0.19 / 62 | 0.07 / 58 | 384 KiB |
| zstd | 54.94 / 72 | 21.53 / 71 | 0.07 / 60 | 384 KiB |
| deep | 37.75 / 70 | 0.19 / 65 | 0.07 / 61 | 1.5 MiB |
| thick | 0.20 / 74 | 0.21 / 74 | 0.07 / 72 | 6 MiB |

Threshold peaked at two pooled blocks, all other modes at one. Increasing
depth from 16 to 64 at fixed 1 MiB block size did not increase the live
pool peak. The small raw read allocated 32.16 MiB managed on .NET versus
0.10 MiB direct and 0.04 MiB Rust. Much of the apparent raw benefit is
therefore avoidable in .NET without changing codecs or languages.

## Compatibility and next experiment

The separate nonzero-fill regression is intentionally not timed for the
comparison. Both Rust variants passed. With Zarr.NET 4375831 the read
digest fails: `ZarrArray.BuildFillValueChunk` constructs zeroes instead
of the declared 7. Keep this as a failing check until fixed upstream:

```sh
python benchmarks/ZarrPathBench/compare.py --cases fill7 --backends zarrs close --repeat 1
python benchmarks/ZarrPathBench/compare.py --cases fill7 --backends net --ops read --repeat 1
```

For ChunkProcessing, request a reusable array handle with metadata and
synchronous `ReadChunkInto(indices, Span<byte>)` and
`WriteChunk(indices, ReadOnlySpan<byte>)`, explicit fill/edge behavior,
codec concurrency and documented durability. Keep scheduling, pin lifetime
and block ownership in StackProcessing. Re-run through the real binding
before deciding. This experiment does not cover OME creation, remote
stores, v2, sharding, encoded passthrough, parallel requests, slicing,
complex FFT layouts, cancellation, or volumes exceeding RAM.
