# Zarr storage replacement trial

The current runner compares Zarr.NET with the real ChunkProcessing
`ZarrArray` binding. The initial Rust probe and its original results
are historical; they are not required to run the benchmark. See
[StackProcessing integration](../../docs/CHUNKPROCESSING_STORAGE.md).

## Native binding results

[44 verified records](m1-binding.jsonl), macOS arm64, .NET 10 Release,
ChunkProcessing 78da364, Zarr.NET 4375831. Median milliseconds of three
warm trials after a cold pass. Read speedup is net/native. Copy includes
reading and writing. All passes balanced pool rentals and returns.

| UInt16, block | Read net | Read native | Speedup | Copy net | Copy Close | Copy SyncAll |
|---|---:|---:|---:|---:|---:|---:|
| Raw 256 KiB | 8.24 | 2.07 | 3.97x | 70.83 | 23.38 | 230.78 |
| Zstd 256 KiB | 16.46 | 1.36 | 12.12x | 56.65 | 24.83 | 255.34 |
| Blosc-LZ4 256 KiB | 30.39 | 7.25 | 4.19x | 101.29 | 35.54 | 278.50 |
| Raw 4 MiB | 15.93 | 14.92 | 1.07x | 83.69 | 70.79 | 327.64 |

The first three datasets are 8 MiB each; the last is 128 MiB. Managed
allocations for the last warm Zstd read fell from 16.20 to 0.04 MiB,
process peak RSS from 67 to 54 MiB. Compressed reads look promising.
Use Close by default for supported scalar writes; keep SyncAll opt-in: SyncAll adds a barrier per key, Blosc payloads
can differ in size, and even Close did not improve every workload
(Blosc threshold 58.21 vs 58.01 ms). These are local block pipelines
without OME creation, staging-directory publication or cropping costs,
not timings of the complete public DSL. Verify on deployment hardware.

## Tile scheduling

Public DSL copy, macOS arm64, .NET 10 Release, ChunkProcessing 761d2b3.
Read Zstd and write Blosc-LZ4, including opening, metadata, assembly and
publication. Each 512 x 512 x 16 UInt16 image uses 128 x 128 x 8 XYZ
blocks (256 KiB, 16 keys per layer). The ramp uses the block benchmark
formula; noise is uniform 12-bit data. Thick chunks are eight planes deep.
One process per image and path, rotating worker limits over eight rounds.
Median ms of the last six rounds. Python Zarr verified all 128 stores.

| Input and path | Serial | Auto | 2 | 4 | Serial / auto |
|---|---:|---:|---:|---:|---:|
| Ramp slices | 47.66 | 29.97 | 29.73 | 29.12 | 1.59x |
| Ramp thick | 42.25 | 24.29 | 27.77 | 23.25 | 1.74x |
| Noise slices | 51.57 | 30.25 | 30.39 | 24.09 | 1.70x |
| Noise thick | 55.26 | 36.17 | 35.93 | 31.50 | 1.53x |

Auto selects two here, so differences from explicit two reflect run
variation. Four helped noisy images more than smooth ones. Keep two as
the conservative automatic limit until other storage and CPUs are tested.
All runs balanced the chunk pool and peaked at 4 MiB of live image chunks.
This excludes codec state and pooled byte scratch: reads need 256 KiB
per lane here, as do whole-layer tiled writes. Slice writes accumulate
4 MiB of unfinished blocks regardless of worker count. Cumulative managed
allocations vary with pool reuse; these figures are not peak RSS.

```sh
dotnet build benchmarks/ZarrPathBench -c Release --artifacts-path tmp/fft
python benchmarks/ZarrPathBench/pipelines.py tmp/fft/bin/ZarrPathBench/release/ZarrPathBench.dll 1 0 2 4
```

## Public pipeline check (before tile scheduling)

Same machine and versions, 512 x 512 x 16 UInt16 ramp as in the Zstd block
case, 128 x 128 x 8 XYZ blocks, OME metadata, fresh output per run.
Five separate Release processes per path. Times are internal milliseconds,
including first use, excluding process launch. Python Zarr verified every
logical output sample. Run the StackProcessing.Benchmarks commands with
`STACKPROCESSING_ZARR` unset (native Close) or set to `net` (managed).

| Command and output | Native | Managed | Median speedup |
|---|---|---|---:|
| `run-zarr-chunk-copy` (range slices to Blosc-LZ4) | 175.4, 172.5, 175.4, 169.1, 180.5 | 897.1, 850.5, 888.8, 881.5, 907.4 | 5.07x |
| `run-zarr --operation copyThickThin` (thick, split, regroup, raw) | 362.5, 206.0, 186.2, 202.2, 197.5 | 215.9, 213.1, 220.3, 229.1, 232.0 | 1.09x |

Use `--pixel-type UInt16 --shape 512x512x16 --input INPUT --output OUTPUT`
and a disposable output path. The earlier three-process thick trial
had medians of 266.5 ms native and 228.1 ms managed. Treat thick throughput
as inconclusive. The block allocation figures above are not measurements
of these public pipeline runs.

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

## How to run

From StackProcessing root with matching ChunkProcessing libraries in
`lib/`, sibling Zarr.NET, .NET 10, Rust/Cargo, a C/C++ toolchain, and
a Python environment with NumPy and Zarr 3:

```sh
dotnet msbuild scripts/ChunkProcessing.proj
dotnet build benchmarks/ZarrPathBench -c Release --artifacts-path tmp/fft
python benchmarks/ZarrPathBench/compare.py --repeat 1
python benchmarks/ZarrPathBench/compare.py --cases medium zstd blosc thick --backends net close zarrs --repeat 3 > results.jsonl
```

The first invocation is an edge-case smoke test. The additional 14 native
checks for partial edges and fill values passed separately with
`--cases fill7 edges --backends zarrs close --repeat 1`. Use `--ops read copy`
or `--backends net zarrs` to narrow the matrix. Override `ZARR_BENCH_DLL`
if using a different build path. Run on a local disk with at least 1 GiB
free in the temporary directory for the thick case. The runner creates
one input and a fresh destination per pass and removes them after validation.
Run the separate storage interoperability checks for full OME round trips.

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
- **zarrs**: one ChunkProcessing handle per array per pass, one synchronous
  call per block, pinned active bytes only for that call. Writes use SyncAll.
- **close**: identical, but Close omits the per-key file sync before rename.
  Both policies stage keys; neither syncs the parent directory. Read-only
  is identical, so there is no duplicate read row.

The probe does not assemble volumes. It adds no interop pixel copy, but
internal codec, storage and filesystem allocations/copies are not ruled
out. Managed allocation is cumulative GC traffic, not native allocation
or peak live memory. Peak RSS includes runtime, loading, first and repeated
passes, not Python. Pool statistics exclude internal storage buffers.
`mib_s` is logical UInt16 volume MiB per second even for copy and threshold;
`input_stored` and `output_stored` count chunk file payloads, not metadata
or physical device traffic. Read/write counters are successful block API
calls, not filesystem calls.

## Historical Apple M1 results (private Rust probe)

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

## Historical compatibility and next experiment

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
