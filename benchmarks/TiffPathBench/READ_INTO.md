# File-backed read-into comparison

## Recommendation

Propose the borrowed API upstream. Prefer it for the next production
trial of scalar, stripped TIFFs. Keep BitMiracle in production for now.
The fork avoids the adapter's full-plane copy, delivers faster reads
on most cases and avoids the mapped reader's multipage RSS growth here.
There is no general end-to-end speedup or evidence yet for replacing
all production formats. Do not select a reader by a size cutoff.

- UInt16 512 x 512 x 64 read: **1.77x over cache-matched stock in both
  orders**. Threshold plus write beat BitMiracle by about 19-20%. Copy
  reversed direction between runs. Gaussian plus write was slower in
  the first order (55-106 ms warm range) and tied in the second.
- On 4 GiB Float32 the fork beat BitMiracle by 10-18% in throughput,
  eliminating 4 GiB of adapter copies per traversal versus either stock
  variant. Peak RSS was 57 MiB vs 64 MiB for cache-matched stock in the
  first order. Both allocated about 1.68 MiB managed vs 140 MiB for
  BitMiracle, and all peaked at one 4 MiB chunk.
- On 2 GiB UInt16 the ranking flipped. The fork took 905 and 1,414 ms
  vs 1,265 and 575 ms for BitMiracle. These are uncontrolled file-cache
  and system conditions. Repeat interleaved trials on real stacks larger
  than memory before drawing conclusions about the largest inputs.
- On 256 pages the fork took **11.22 ms vs 26.02 ms** with cache-matched
  stock. All five peaked at one 512 KiB chunk. Process RSS (64 to 256
  pages, MiB): BitMiracle 64 to 65, mapped 84 to 182, stock 70 to 73,
  stock off 53 to 55, fork 52 to 54. Disabling the block cache explains
  most of the RSS difference from stock; the time gain persists.
- Deflate is a highly compressible ramp. Codec buffers and block copies
  remain. The extra tiled test verifies the allocating fallback separately;
  production rejects this layout. No production or writer changes.

Next check real microscopy data, all production scalar, RGB and complex
layouts, malformed-input handling, cancellation, Linux and Windows, and
compare with a persistent BitMiracle volume handle. Do not equate reader
API calls with zero internal copies, or a stable pool peak with flat RSS.

## Verified timings

[Raw measurements](m1-into.jsonl): 19 cases plus nine reverse-order
repeats, five configurations each. All 140 records matched the original
ordered output digests. All traversals balanced chunk ownership. Every
fork traversal called the new API once per page; zero adapter copy bytes
and no tiled fallbacks in the timed matrix. The two fixture tests also
cover BigTIFF, endian conversion, Deflate, partial groups, tiled fallback
and exact Float32 bit patterns including signed zero and NaN payloads.

Warm median milliseconds. Ratios divide the respective baseline time by
the fork time. Named pipeline rows use UInt16 512 x 512 x 64, cubes are
read-only and volumes are UInt16 512 x 512. The reversed pipeline and
2 GiB repeats were added after seeing noisy timings, not substituted for
the first measurements.

| Case | BitMiracle | Mapped | Stock | Stock off | Into | vs BitMiracle | vs Stock off |
|---|---:|---:|---:|---:|---:|---:|---:|
| read | 12.05 | 3.72 | 6.90 | 7.11 | 4.01 | 3.01x | 1.77x |
| thick | 9.74 | 4.07 | 7.22 | 7.57 | 4.23 | 2.30x | 1.79x |
| random | 8.48 | 3.89 | 7.10 | 7.47 | 4.00 | 2.12x | 1.87x |
| copy | 44.54 | 42.47 | 43.99 | 40.12 | 48.20 | 0.92x | 0.83x |
| thick-copy | 33.16 | 28.69 | 33.34 | 32.31 | 28.10 | 1.18x | 1.15x |
| threshold | 28.95 | 25.56 | 32.35 | 30.74 | 24.25 | 1.19x | 1.27x |
| gaussian | 60.26 | 66.93 | 64.08 | 69.56 | 94.34 | 0.64x | 0.74x |
| UInt8 256^3 | 19.20 | 8.11 | 11.30 | 10.17 | 7.79 | 2.46x | 1.31x |
| UInt16 256^3 | 20.60 | 8.87 | 12.35 | 12.66 | 8.93 | 2.31x | 1.42x |
| Float32 256^3 | 25.99 | 11.51 | 17.89 | 17.16 | 11.15 | 2.33x | 1.54x |
| UInt8 512^3 | 103.32 | 87.11 | 88.01 | 93.04 | 73.31 | 1.41x | 1.27x |
| UInt16 512^3 | 155.07 | 85.34 | 109.39 | 110.23 | 83.26 | 1.86x | 1.32x |
| Float32 512^3 | 272.23 | 135.90 | 303.43 | 240.05 | 102.24 | 2.66x | 2.35x |
| UInt8 1024^3 | 594.71 | 229.32 | 645.35 | 727.13 | 205.51 | 2.89x | 3.54x |
| UInt16 1024^3 | 1265.13 | 729.77 | 1011.01 | 770.11 | 904.90 | 1.40x | 0.85x |
| Float32 1024^3 | 3220.00 | 7911.65 | 3290.86 | 3447.31 | 2917.74 | 1.10x | 1.18x |
| Deflate | 49.03 | 6.45 | 10.36 | 11.26 | 10.05 | 4.88x | 1.12x |
| 64 pages | 10.16 | 2.49 | 6.89 | 6.63 | 2.91 | 3.49x | 2.28x |
| 256 pages | 53.82 | 11.25 | 27.42 | 26.02 | 11.22 | 4.79x | 2.32x |
| Float32 1024^3 (R) | 3390.05 | 8256.29 | 3210.75 | 3140.55 | 2876.42 | 1.18x | 1.09x |
| UInt16 1024^3 (R) | 575.17 | 618.86 | 1571.87 | 1609.91 | 1414.29 | 0.41x | 1.14x |
| read (R) | 9.61 | 4.05 | 7.32 | 7.30 | 4.12 | 2.33x | 1.77x |
| thick (R) | 13.20 | 5.63 | 7.63 | 8.02 | 4.23 | 3.12x | 1.90x |
| random (R) | 10.09 | 4.20 | 7.32 | 7.79 | 4.55 | 2.22x | 1.71x |
| copy (R) | 53.13 | 54.75 | 49.21 | 45.39 | 39.11 | 1.36x | 1.16x |
| thick-copy (R) | 47.02 | 33.01 | 40.02 | 35.02 | 29.88 | 1.57x | 1.17x |
| threshold (R) | 35.60 | 32.60 | 31.28 | 34.74 | 29.67 | 1.20x | 1.17x |
| gaussian (R) | 61.37 | 59.37 | 75.19 | 66.85 | 61.37 | 1.00x | 1.09x |

## Contract

Compare the current BitMiracle pipeline, mapped fast-tiff-lib, registry
tiff-reader with the original cache, the same registry reader with both
cache limits zero (`file-uncached`), and the geotiff-rust checkout with
both limits zero (`into`). Use two distinct Cargo sources; no registry
patch. Only the experimental benchmark may depend on the fork.

Use the same file ordering, open lifetime, type checks, active destination
subspan and downstream stages for the three file-backed runs. Require
one successful read_image_bytes_into call per input page on the fork.
No retry with the old API. Report adapter copies separately from tiled
fallback page payloads. Compressed and byte-swapped strips can allocate
codec blocks; an into call is not proof of direct uncompressed dispatch.

Compare exact ordered bytes and input lengths, including a partial thick
tail and multipage BigTIFF. Check pool balance throughout. Reproduce the
original scale, pipeline and layout matrix, then reverse reader order on
the largest Float32 case. Do not select a new production reader here.

## Reproduction

Follow the [build and fixture instructions](README.md#reproduce). The
benchmark shim uses both registry 0.11.1 and the local working tree of
`../geotiff-rust` (fork commit `b848415f6ebded13c277c4b4c5800f55c718eb14`).
Cargo.lock distinguishes the two sources but does not freeze local edits.
Neither dependency enters the production StackProcessing build.

From the StackProcessing root with the documented environment set:

```sh
bench=benchmarks/TiffPathBench
inputs=tmp/benchmarks/input
python3 "$bench/test_probe.py"
python3 "$bench/matrix.py"
python3 "$bench/compare.py" "$inputs/Float32_1024x1024x1024" Float32 read --reverse
python3 "$bench/compare.py" "$inputs/UInt16_1024x1024x1024" UInt16 read --reverse
python3 "$bench/compare.py" "$inputs/UInt16_512x512x64" UInt16 read thick random copy thick-copy threshold gaussian --repeat 5 --reverse
```

Each comparison launches fresh processes in table order (or reversed,
marked R). Release build on Apple M1 with 16 GiB RAM, .NET SDK 10.0.203,
Rust 1.100.1, StackProcessing base `735c18df`. Same [protocol](README.md#protocol)
and input stacks as the historical run. Times include enumeration, opening,
metadata, pipeline setup, decode, downstream stages and teardown. No cache
purge. "Stock off" disables the reader's decoded block cache, not the OS
file cache. Both stock variants and the fork keep the file open for a
multipage traversal. BitMiracle reopens per page; comparing against stock
off better isolates the API change. This is not a codec-only timing.

The private native ABI reports completed calls (`into_pages`), actual
adapter copies (`copied`) and the logical payload of the fork's allocating
tile fallback (`tile_fallback_bytes`) for the median traversal. The latter
is derived from tiled IFDs, not an allocator trace. `scratch` only measures
mapped decoder scratch or the capacity of stock's returned plane. It does
not measure native heap usage by the fork. `allocated` is managed only.
Peak RSS covers the process through the timed passes, before output checks.
