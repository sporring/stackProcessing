# TIFF reader experiment

Benchmark-only, not a production dependency. Compare the production
BitMiracle source and Rust on identical scalar UInt8, UInt16 and Float32
stacks. Keep StackProcessing in charge of file order, chunk ownership,
scheduling, downstream computation and writing. Use native-endian stored
samples without display scaling. Pin only the active destination for each
synchronous call. Never read a whole dataset into an intermediate buffer.

Measure thin and thick stacks (including a short tail), deterministic
random access and one multipage volume. Compare read/discard, copy,
threshold/write and Gaussian/write. Validate the full ordered byte stream
separately before accepting timings. Use a fresh process per reader and
case, with separate first and warm passes, peak RSS, managed allocations,
and chunk counts/bytes. Include opening and planning in timings. Compare
like-for-like outputs with the same BitMiracle sink. Never clean user data.

## Current experiment

The [read-into comparison](READ_INTO.md) adds the local geotiff-rust
reader and a cache-matched registry control. The original measurements
below predate these additions; keep them as a historical baseline.

## Initial decision

Keep BitMiracle in production. Advance **fast-tiff-lib for immutable,
one-file-per-plane stacks** to a larger trial, not a blanket replacement.
On the UInt16 stack the 2.34x read gain became 1.33x for copy and 1.29x
for Gaussian plus write. The Deflate gain is promising but the input is
a highly compressible ramp. Two results matter for predictable streaming:

- On the 4 GiB Float32 stack the mapped reader took 8.16 s against 3.21 s.
  Reversing the reader order gave 8.03 s against 2.88 s. Both runs put
  mapped second. This is not a diagnosis of the filesystem cache, a
  Float32 arithmetic issue or evidence of a universal 4 GiB cutoff.
- Increasing a single file from 64 to 256 pages raised mapped peak RSS
  from 84 to 182 MiB, almost exactly the 96 MiB of added pixels. The
  pool peak stayed at **one 512 KiB plane**. File-backed pages may be
  reclaimable; this is not evidence of a chunk leak. The file reader
  stayed near 71-73 MiB and beat BitMiracle, but copied every plane.

The follow-up tests a file-backed read-into implementation. A persistent
BitMiracle volume handle remains untested. Vary depth at fixed plane size,
measure page faults and run on real data larger than RAM, network storage,
Linux and Windows. Test malformed files, tiled, RGB, complex, OME and
BigTIFF semantics before broadening coverage. No writer change proposed.

## Results

Apple M1, 16 GiB, macOS 26.7.4, .NET SDK 10.0.203, Rust 1.100.1, Release,
StackProcessing base `61b656a6`. [Raw runs](m1.jsonl) include first and
individual warm timings, logical input MiB/s, allocation and pool counters,
and SHA-256 digests. All three readers agreed for all 19 cases plus the
reverse run. Time is median wall time per traversal; values above 1x
favor Rust. RSS includes runtime and native memory. B/M/F follows column
order, even on the reverse run.

First seven rows: UInt16 512 x 512 x 64. Cubes: sequential read/discard.
Last layouts: same UInt16 samples re-encoded as Deflate strips or
uncompressed multipage files (repeat the 64 planes four times for 256).

| Dataset / pipeline | BitMiracle ms | Mapped ms | File ms | Mapped speedup | File speedup | Peak RSS MiB (B/M/F) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| read | 9.87 | 4.22 | 7.80 | 2.34x | 1.26x | 65/53/55 |
| thick | 11.79 | 4.85 | 7.80 | 2.43x | 1.51x | 69/56/59 |
| random | 10.11 | 5.08 | 8.24 | 1.99x | 1.23x | 65/54/56 |
| copy | 48.28 | 36.37 | 41.28 | 1.33x | 1.17x | 72/71/74 |
| thick-copy | 44.62 | 34.60 | 40.24 | 1.29x | 1.11x | 93/84/90 |
| threshold | 37.56 | 33.72 | 33.34 | 1.11x | 1.13x | 74/73/77 |
| gaussian | 77.38 | 59.87 | 64.82 | 1.29x | 1.19x | 80/79/82 |
| UInt8 256^3 | 23.37 | 8.45 | 10.39 | 2.76x | 2.25x | 65/54/54 |
| UInt16 256^3 | 25.56 | 9.74 | 13.38 | 2.63x | 1.91x | 65/54/55 |
| Float32 256^3 | 29.61 | 11.69 | 18.93 | 2.53x | 1.56x | 65/54/56 |
| UInt8 512^3 | 189.69 | 87.35 | 91.84 | 2.17x | 2.07x | 65/57/58 |
| UInt16 512^3 | 238.57 | 89.77 | 116.28 | 2.66x | 2.05x | 65/57/60 |
| Float32 512^3 | 280.99 | 165.27 | 249.27 | 1.70x | 1.13x | 66/58/63 |
| UInt8 1024^3 | 552.53 | 231.83 | 515.25 | 2.38x | 1.07x | 65/60/65 |
| UInt16 1024^3 | 1135.48 | 535.56 | 757.55 | 2.12x | 1.50x | 66/62/69 |
| Float32 1024^3 | 3211.86 | 8160.29 | 3229.50 | 0.39x | 0.99x | 68/60/66 |
| Deflate stack | 51.22 | 6.98 | 10.91 | 7.34x | 4.70x | 65/53/55 |
| 64 pages | 11.32 | 2.95 | 6.99 | 3.84x | 1.62x | 64/84/71 |
| 256 pages | 55.90 | 11.79 | 28.06 | 4.74x | 1.99x | 64/182/73 |
| Float32 1024^3 reversed | 2875.24 | 8034.18 | 3415.57 | 0.36x | 0.84x | 68/60/68 |

The UInt16 1024^3 traversal allocated 140 MiB managed on BitMiracle and
1.6 MiB on either Rust path. All rented and returned 1,024 chunks,
peaking at 2 MiB of live chunk payload. The file adapter additionally
copied 2 GiB from Rust-owned planes. On the smaller UInt16 stack, thick
reads reduced 64 rentals to eight and raised peak chunk payload from
512 KiB to 4 MiB. Gaussian peaked at 12 chunks / 6 MiB for all readers.

## Protocol

- **BitMiracle**: production LibTiff.NET 2.4.660 via `read`, `readThick`,
  `readAtIndices` or `readVolume`. **Mapped**: fast-tiff-lib 0.29.0,
  `TiffStack::open`, `Stored(ByteOrder::host())`, direct `read_into` and
  reusable `DecodeScratch`. **File**: tiff-reader 0.11.1 without default
  features, `TiffFile::open`, `read_image_bytes`, then one explicit copy.
  Serial decoders; StackProcessing schedules downstream work. The Rust
  source uses a benchmark-only `Stage.init` and opens one file at a time.
  It keeps a multipage file open; production opens per page. These are
  integrated source comparisons, not isolated codec timings.
- Stacks use sorted scalar .tif/.tiff slices of one type and size.
  Thick groups contain eight planes by default. Random visits every plane
  once using the same .NET shuffle (seed 42). Read-only runs discard
  chunks. Copy uses the current writer, including `writeThick` for groups.
  Threshold (128, byte mask) and Gaussian (sigma 1, seven taps) include
  writing. Temporary output cleanup is outside timing. No durability flush
  or cache purge. Only use trusted files that cannot change while mapped.
- One process per reader and case, tiered compilation and pipeline
  optimization off. First pass includes JIT, **not** guaranteed cold disk.
  Five subsequent passes (three for 1024^3). Run order B/M/F, then F/M/B
  on the 4 GiB repeat. Variability is visible in the raw rows; small
  differences, especially with writes, should not decide adoption.
- `allocated` is managed bytes across threads for the median pass.
  `peak_bytes` and `peak_chunks` are live payload and chunk peaks on that
  pass. Rentals must equal returns after each pass. `scratch` measures
  retained decode scratch or returned plane capacity, not all native
  allocations. `copied` counts only the extra adapter copy. Zero does
  not imply zero decoder workspace or zero data movement.
- RSS is the process high-water mark before verification. Hash all active
  bytes in order in a separate read, or read back the final written result
  via production I/O. Reject empty, mismatched or unbalanced runs.
  Independent 103 x 71 x 11 fixtures check multi-strip, opposite byte
  order, Deflate, partial groups of 4+4+3 and all eight modes.

## Reproduce

From repository root, with the usual [build prerequisites](../../README.md),
matching ChunkProcessing artifacts, Rust/Cargo, a C toolchain and Python
with NumPy and tifffile. No Rust TIFF library is needed by normal builds.
The experimental Cargo project requires a sibling `../geotiff-rust`
checkout with `tiff-reader`'s `read_image_bytes_into` (tested at `b848415`).
Cargo uses its working tree in addition to the pinned registry release.
Rebuild both the Rust probe and .NET benchmark together.
The native output directory below is the runner default; override it with
`TIFF_BENCH_NATIVE`. Use a fresh input directory for generation.

```sh
export CARGO_TARGET_DIR="$PWD/tmp/tiff-probe/cargo"
cargo build --locked --release --manifest-path benchmarks/TiffPathBench/rust/Cargo.toml
dotnet build benchmarks/TiffPathBench -c Release --artifacts-path tmp/fft
export TIFF_BENCH_DLL="$PWD/tmp/fft/bin/TiffPathBench/release/TiffPathBench.dll"
python3 benchmarks/TiffPathBench/test_probe.py
python3 benchmarks/TiffPathBench/compare.py tmp/benchmarks/input/UInt16_512x512x64 UInt16 read thick copy --repeat 5
python3 benchmarks/TiffPathBench/matrix.py
python3 benchmarks/TiffPathBench/compare.py tmp/benchmarks/input/Float32_1024x1024x1024 Float32 read --reverse
```

The matrix expects the existing [benchmark inputs](../tools/prepare_inputs.py)
under `tmp/benchmarks/input` or `--input-root`. Use `--suite pipeline`,
`scale` or `layouts` for a subset. The pipeline and layouts suites need
`UInt16_512x512x64`, generated separately from the cube cases. To create
the ramp stacks independently without the legacy benchmark generator, run
the following once in a **new** directory and pass that root to the runner
(about 8 GiB). TIFF tags may differ from the original fixtures.

```python
from pathlib import Path
import numpy as np
import tifffile

root = Path("tmp/tiff-probe/input")
root.mkdir(parents=True, exist_ok=False)
for dtype in ("UInt8", "UInt16", "Float32"):
    for n, depth in [(256, 256), (512, 512), (1024, 1024), (512, 64)]:
        if depth == 64 and dtype != "UInt16":
            continue
        folder = root / f"{dtype}_{n}x{n}x{depth}"
        folder.mkdir()
        y, x = np.ogrid[:n, :n]
        for z in range(depth):
            plane = ((3*x + 5*y + 11*z) % 256).astype(dtype.lower())
            tifffile.imwrite(folder / f"slice_{z:05}.tiff", plane, metadata=None,
                             rowsperstrip=min(n, 1048576 // plane.strides[0]))
```
