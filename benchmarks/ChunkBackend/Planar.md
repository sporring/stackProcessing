# Revision 11: logical planes and borrowed row strips

Source integration, Apple M1, macOS ARM64, .NET 10 Release. The pair was
rebuilt at ChunkProcessing `7942d17` (the subsequent `04471f3` changed
benchmarks only). The loader probe reported API 11, available, and both
files in `tmp/api11/host/bin/StackProcessing.Tests/release/`. SHA-256:

| File | Digest |
|---|---|
| ChunkProcessing.dll | `f605b9452efa512af88454aac16ecf1e0dbe5205c38267c664d6f7e0fcd4cb37` |
| libchunkprocessing_ffi.dylib | `0314d8a189aaf957c5ac9acb832811986a3f73c90f269546f6a551fc566dd1a1` |

Use the [source preparation instructions](../../docs/CHUNKPROCESSING_NUGET.md#source-development)
to build both halves together. The run here rebuilt numerics and reused
the existing storage libraries. From the repository root:

```sh
export ChunkProcessingMode=Source ChunkProcessingStorageMode=Files DOTNET_TieredCompilation=0
unset CHUNKPROCESSING_LIB
build="$PWD/tmp/api11/host"
dotnet test StackProcessing.sln -c Release --artifacts-path "$build" -m:2 -p:CollectCoverage=false
dotnet vstest "$build/bin/StackProcessing.Tests/release/StackProcessing.Tests.dll" --Tests:Backend
dotnet build benchmarks/ChunkBackend -c Release --artifacts-path "$build"
dotnet "$build/bin/ChunkBackend/release/ChunkBackend.dll" planar
```

Release results: 414/414 solution tests passed; the strict backend subset
also passed separately (103/103). The upstream managed planar script passed.
Two isolated negative controls passed: a revision 2 managed pair failed
selection with "Managed numerical API revision 2, need at least 11", and
an ABI 1 native library under the new wrapper with "Native ABI 1, expected 3".
The initial 13 historical failures concerned [correlation versus convolution](../../docs/CHUNKPROCESSING.md#convolution-and-derivatives).
The reference calculations now use mathematical convolution, retaining
the rounding witnesses and existing tolerances. No host reversal was added.

## What was measured

One worker, 256 rows by 512 columns. Dense: one call. Rows: five independent
full-width source loans (53, 64, 113, 17, 9 rows) and nine calls emitting up
to 31 rows, last call eight. Only owners intersecting the clipped support
are passed. Halos: one row for derivatives and Sobel; four for the tensor
(sigma 0.8 radius 2, derivative, rho 0.6 radius 1); three for banded distance.
The byte mask is used for distance, Float32 for the other five.
All components matched bitwise, including seams. The tests also cover one
row, a missing halo, nonzero offsets, guard bytes and source immutability.

Median of 15 warmed repetitions, excluding preparation, queries, test
copies, verification and I/O. Other work was running on the machine:
these are **diagnostic timings**, not evidence for a dispatch threshold.
Values are dense / rows; [raw CSV](Planar.csv).

| Operation | MPix/s | Peak live chunk bytes | Caller scratch bytes |
|---|---:|---:|---:|
| Gradient | 2856 / 2627 | 1572896 / 651360 | 0 / 0 |
| Hessian | 1415 / 1344 | 2097192 / 714856 | 0 / 0 |
| Sobel magnitude | 1628 / 1529 | 1048600 / 587864 | 0 / 0 |
| Laplacian | 2831 / 2765 | 1048600 / 587864 | 0 / 0 |
| Structure tensor | 105 / 97 | 2097192 / 714856 | 36864 / 36864 |
| Signed distance | 72 / 59 | 655384 / 194648 | 1077248 / 166016 |

The fixture keeps **all** input strips live and reuses one output group.
The peak is their simultaneous active byte lengths including guards, not
process RSS. The CSV separately counts the capacity of their actual pool
arrays. Guards push exact power-of-two payloads into larger buckets, so
capacity differences are not production savings. Caller scratch includes
queried descriptor loans and numerical workspaces, not the native table:
revision 11's `ChunkProcessing.Memory.csv` charges another 192 temporary
bytes for tensor coefficients (3 x (5 + 3) Float64 taps), zero for the
other measured calls. That is a model, not an allocator trace.

Uniform 16 by 16 four-connected labels, 1,000 calls per repetition:
0.485 microseconds per empty image and 0.791 per foreground image.
The results were respectively zero and one component, all labels checked.
Both used 1,280 live chunk bytes plus 516 bytes of parent storage.
Across the probe 62 rentals were returned out of 62. The measured loops
allocated zero managed bytes on the calling thread after warm-up.

## Dispatch decisions

* Preserve the rank of the operation. Vector results are X,Y; symmetric
  results XX,XY,YY. For a logical plane, the descriptor index is the
  first global row. Connected components and edits require full coverage,
  even across strips. A corner hole exactly at the limit closes in YX
  but remains open in a depth-one ZYX volume. Never infer YX from depth.
* Four- and eight-neighbor labels, half-open YX boxes, coordinate sampling,
  disk erosion, packed directional erosion at widths 63/64/65 and an
  odd-width RealXY round trip are separate acceptance checks. Compare
  packed results to the directional approximation, not an exact disk.
* On a 4 x 3 x 2 binary fixture, `MarchingTetrahedraPaddedPlaneInto`
  matched the DSL's `marchingCubes` triangle coordinates, order and
  winding across resumed 12-triangle batches, including exterior faces.
  This is a migration candidate, not a speed measurement. Before switching,
  verify nonbinary isovalues, ties, global offsets, cancellation and the
  cost of constructing the existing triangle lists. Keep batching and
  lifetime in StackProcessing. No production mesh or rank dispatch changed.
