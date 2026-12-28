# Stretch and plane batching at ChunkProcessing f4dc423

Apple M1, macOS ARM64, Release source bindings, .NET 10 with tiering off.
These are StackProcessing consumer measurements, not storage benchmarks.
The [source build](../../docs/CHUNKPROCESSING_NUGET.md#source-development)
must supply matching managed and native libraries. The test output copies
matched the staged files (SHA-256):

- ChunkProcessing.dll: `3a130c385cea5da9db7a74537e646c69f9fa11975e966102ad450a5fd359f58d`
- libchunkprocessing_ffi.dylib: `3b53f01a956764cd0bf85c2211c6469ceb590819a4bf593895e5a925c2912ec6`

## Streamed scalar display

Eight independent 1024 x 1024 input planes, one worker, resident inputs,
real stage application and output release. Compare same-type stretch then
saturating cast against direct stretch. [Raw audit](Stretch.jsonl): three
fresh launches per case, reversing case order on launch two. Exclude the
first traversal of each process; median of the remaining 27 traversals.
The untimed replay hashes all active output bytes in order. All paired
hashes matched in every launch.

| Conversion | Staged ms | Direct ms | Speedup | Peak live MiB, staged / direct |
|---|---:|---:|---:|---:|
| Float32 to UInt8 | 2.502 | 1.038 | 2.41x | 37 / 33 |
| Float32 to UInt16 | 2.401 | 0.988 | 2.43x | 38 / 34 |
| UInt16 to UInt8 | 1.918 | 1.365 | 1.41x | 19 / 17 |

Peak includes the eight input chunks, not total process RSS. All three
cases went from 10 to 9 peak chunks, 16 to 8 native calls and 16 to 8
balanced rentals/returns per traversal. Median managed allocations fell
from 24,544 to 17,768 bytes. This measures the host stream, not just Rust.

For the gradientMagnitude and laplacian samples the direct and staged
outputs matched all 262,144 bytes each. For structureTensor and the
optional PCA projection/display path, all 786,432 component bytes each
matched before TIFF encoding. This does not establish general equivalence
of extrapolating vector stretch and clipped stretch.

## Borrowed Float32 convolution

[Driver](MultiPlane.fsx) and [raw trials](MultiPlane.csv). Compare current
plane calls with generic window calls on disjoint contiguous output ranges
within each owner. Input and output depths 8, 8, 8, 8, 3. Borrow offset
views into the same inputs with clipped halos. Three workers use cyclic
planes versus contiguous ranges. Each arm writes the same amount of data.
Calls per volume fall from 35 to 5 (one worker) or 15 (three workers).
No packing; both workspace queries returned zero. Prebuilt descriptors and
resident buffers isolate calls and work distribution, excluding AsyncSeq,
owner preparation, pool costs and I/O. This is not a full scheduler trial.

Three fresh launches, one warm traversal per arm followed by nine paired
trials per launch with alternating order. Each trial averages eight volumes
for 64 x 64 and one otherwise. Every output bit matched at warm-up and
after each pair. Median ms per volume across 27 trials:

| XY | Workers | Fixed 3x3x3 plane / range | Z7 plane / range |
|---|---:|---:|---:|
| 64 x 64 | 1 | 0.278 / 0.268 | 0.107 / 0.168 |
| 64 x 64 | 3 | 0.180 / 0.194 | 0.109 / 0.142 |
| 256 x 256 | 1 | 3.215 / 3.199 | 1.668 / 1.977 |
| 256 x 256 | 3 | 1.553 / 1.568 | 0.922 / 1.173 |
| 512 x 384 | 1 | 9.108 / 8.973 | 4.763 / 5.004 |
| 512 x 384 | 3 | 3.888 / 3.974 | 2.544 / 2.818 |

Keep the current scheduler. Fixed performance was close, and Z7 ranges
were slower throughout. This comparison changes the binding as well as
the call granularity. It says nothing about a future optimized range
implementation or a batch of independently allocated destinations.

## Reproduce

From the repository root after source preparation (set `ZarrNetProject`
if necessary). Repeat the two experiments three times as described above.
The CSV adds a launch number, and JSON lines add the case and launch.

```sh
export ChunkProcessingMode=Source ChunkProcessingStorageMode=Files DOTNET_TieredCompilation=0
unset CHUNKPROCESSING_LIB
dotnet build benchmarks/ChunkBackend -c Release
bin=benchmarks/ChunkBackend/bin/Release/net10.0
for op in stretchFloat stretchFloatToByte stretchFloatCastUInt16 stretchFloatToUInt16 stretchCast stretchUInt16ToByte
do
  dotnet "$bin/ChunkBackend.dll" cpu "$op" 1024 8 1 1
done
dotnet fsi --quiet --optimize+ --reference:"$PWD/$bin/ChunkProcessing.dll" --exec benchmarks/ChunkBackend/MultiPlane.fsx
```
