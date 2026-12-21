# ChunkProcessing TIFF trial

Contract: use the existing scalar TIFF DSL and StackProcessing scheduling.
`STACKPROCESSING_TIFF=chunkprocessing` requires the real binding, without
retry after inspection, decode or write errors. Default is BitMiracle.
Probe supported scalar strips, unchanged pixel layout, native memory order,
physical IFD order, selected indices and short groups. No hidden tile,
orientation or planar conversion. Borrow only active page spans, one
reader per open volume enumeration, return failed rentals and dispose
unfinished writers. Exclusive output: no overwrite or pre-deletion.
Raw and LZW first; measure Deflate separately. PackBits encoding, complex
and RGB are outside this migration. Keep existing numerical casts.

Acceptance: compare digests across implementations, check all samples and
tags independently with tifffile, test wrong layouts, unsupported tiles,
existing targets and multipage files. Check pooled chunk balance and
separate timings from output validation.

## Run

Use the current ChunkProcessing wrapper (tested 3f7f7e7) even for a
BitMiracle build. For native TIFF, put the compatible geotiff-rust fork
(tested b848415) next to ChunkProcessing, as required by its separate
`tiff/Cargo.toml`. From StackProcessing:

```sh
dotnet msbuild scripts/ChunkProcessing.proj -p:WithTiff=true
dotnet build benchmarks/TiffPathBench -c Release
export TIFF_BENCH_DLL="$PWD/benchmarks/TiffPathBench/bin/Release/net10.0/TiffPathBench.dll"
python benchmarks/TiffPathBench/test_chunkprocessing.py
python benchmarks/TiffPathBench/matrix.py --binding --suite pipeline
python benchmarks/TiffPathBench/matrix.py --binding --suite layouts
python benchmarks/TiffPathBench/compare.py tmp/benchmarks/input/UInt16_512x512x64 UInt16 read thick random copy deflate-copy thick-copy threshold gaussian --binding --repeat 5 --reverse
python benchmarks/TiffPathBench/compare.py tmp/benchmarks/input/Float32_1024x1024x1024 Float32 read --binding --repeat 3
```

The Python checks need NumPy, tifffile and imagecodecs. Matrix inputs
follow the [existing benchmark layout](README.md); the bridge from
the older `into` experiment is not needed. The probe selects the
backend before building a plan. For an ordinary application launch
with `STACKPROCESSING_TIFF=chunkprocessing` in the environment. Unset
or use `bitmiracle` to restore the default. Rebuild consumers after
preparing the binaries. The separate native library is copied from
`lib` when present; set `ChunkProcessingTiff` for a prebuilt path.

## Limits

The switch covers scalar stack, selected, grouped and volume I/O in
StackIO, not all TIFF consumers in the repository. The native reader
indexes physical pages; it does not interpret OME series. StackProcessing
keeps discovery, index metadata, pooling and ordering. Same-type pages
use exact spans within rentals. UInt8-to-Float32 grouped conversion
still uses the existing pooled byte scratch and numerical cast. Native
page and block defaults are 1 GiB and 64 MiB. No tiles. Multipage
volumes share one decode handle per enumeration; planning opens metadata
separately. Grouped reads reuse a handle within each contiguous file run
in a group. As before, ordinary read is one slice per file; use readVolume
for a single multipage input.

Write to a fresh directory on a filesystem supporting hard links.
The native scalar path rejects pre-existing numbered series and uses
exclusive staged creation. Finish is per file, not transactional for
the series; a later failure can leave completed files. The native path
supports raw, LZW and Deflate (tag 8, default level), including opposite
byte order. It rejects PackBits writes. Use the existing
`StackIO.writeChunkThickFiles` for one multipage file per thick chunk;
ordinary `writeThick` continues to split pages. RGB and complex pixel
I/O remain on BitMiracle.

## Results

Apple M1, macOS, 16 GiB, .NET 10 Release, local files. The
[records](m1-binding.jsonl) include first and warm passes, allocation,
RSS and pool peaks. The UInt16 fixture is 512 x 512 x 64. Times are
median ms after a first pass, five repeats (three for Float32). R runs
ChunkProcessing first. The large run preceded a grouped-reader reuse
refinement; it uses the one-file-per-slice path. No filesystem cache
purge. Numbers include planning, opens, decoding, processing and
writing where applicable. SHA-256 checks compare complete streams or
final rereads across backends outside timing. Legacy probe-only counters
such as into_pages and scratch are not instrumented by this binding.
Managed allocations do not count native metadata or codec workspace.

| Case | BitMiracle | Native | Speedup | Allocated MiB BM / native | Live chunks BM / native |
|---|---:|---:|---:|---:|---:|
| UInt16 read | 11.31 | 6.09 | 1.86x | 9.20 / 0.15 | 1 / 1 |
| UInt16 thick | 14.97 | 7.00 | 2.14x | 8.97 / 0.06 | 1 / 1 |
| UInt16 random | 10.67 | 5.57 | 1.91x | 9.39 / 0.21 | 1 / 1 |
| UInt16 copy | 36.43 | 51.41 | 0.71x | 25.63 / 0.35 | 1 / 1 |
| UInt16 deflate-copy | 234.45 | 258.35 | 0.91x | 96.14 / 0.34 | 1 / 1 |
| UInt16 thick-copy | 36.70 | 55.12 | 0.67x | 33.29 / 0.12 | 1 / 1 |
| UInt16 threshold | 36.41 | 58.69 | 0.62x | 26.45 / 0.40 | 2 / 2 |
| UInt16 gaussian | 81.72 | 168.01 | 0.49x | 28.24 / 2.94 | 12 / 12 |
| Deflate input read | 54.98 | 8.43 | 6.53x | 38.48 / 0.16 | 1 / 1 |
| 64 IFDs volume | 13.76 | 4.98 | 2.76x | 17.06 / 0.17 | 1 / 1 |
| 256 IFDs volume | 84.02 | 19.02 | 4.42x | 68.48 / 0.62 | 1 / 1 |
| UInt16 read R | 14.23 | 7.03 | 2.02x | 9.21 / 0.15 | 1 / 1 |
| UInt16 thick R | 18.37 | 7.19 | 2.56x | 8.98 / 0.05 | 1 / 1 |
| UInt16 random R | 17.69 | 14.36 | 1.23x | 9.40 / 0.20 | 1 / 1 |
| UInt16 copy R | 41.25 | 77.80 | 0.53x | 25.64 / 0.33 | 1 / 1 |
| UInt16 deflate-copy R | 253.34 | 108.40 | 2.34x | 96.65 / 0.33 | 1 / 1 |
| UInt16 thick-copy R | 42.28 | 60.82 | 0.70x | 33.31 / 0.12 | 1 / 1 |
| UInt16 threshold R | 41.86 | 74.73 | 0.56x | 25.70 / 0.38 | 2 / 2 |
| UInt16 gaussian R | 127.22 | 120.49 | 1.06x | 28.25 / 2.92 | 12 / 12 |
| Float32 4 GiB read | 3422.60 | 4480.61 | 0.76x | 140.29 / 2.13 | 1 / 1 |

**Keep opt-in.** Small reads improved, especially multipage reads, but
the 4 GiB case was slower despite lower managed allocation and one live
4 MiB chunk. Copy and threshold include native staging and finalization
versus BitMiracle's direct writes. They are not isolated codec timings.
Deflate read and write are separate: deflate-copy takes raw input and
compresses the output. Its relative performance changed direction
between runs. All decoded outputs matched. Recheck codec time, compressed
size, heap usage and representative microscopy inputs after the fork
update, and verify Windows/Linux before changing defaults.
