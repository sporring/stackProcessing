# Numerical migration: FFT, symmetric tensors and dense replay

Baseline: StackProcessing 2d6d11a5, ChunkProcessing a6a1ef9.

- Retire FFTW. Keep the [FFT contract and comparison](FFT_INTEGRATION.md).
  Use the same ChunkProcessing XY and Z plans for direct borrowed calls,
  streaming, parallel XY and Zarr. Direct inputs remain caller-owned; copy
  before destructive inverse. Stages consume references and copy shared
  spectra only. No fallback or environment selector. Lowlevel is TIFF only.
- Send six equal Float32 planes (XX, XY, XZ, YY, YZ, ZZ) to one of
  SymmetricEigenvalues3Into, SymmetricEigenvector3Into (0..2) or
  SymmetricEigensystem3Into. Rent 3, 3 or 12 output components. Algebraic
  descending order, values followed by XYZ vectors. Keep the host worker
  limit. Compare eigenpairs with scale-relative residuals and repeated
  subspaces by projector (tolerance 2e-5), not arbitrary vector bases.
  Nonfinite samples yield NaNs locally. The general matrix and detector
  response paths are separate.
- Snapshot explicit dense signed and unsigned 8/16-bit counts once with
  PrepareEqualization. Keep an immutable prefix and separate zeroed ranks
  per enumeration. EqualizePreparedDenseInto runs on every ordered span
  including empty and partial spans. Require exact replay under splits,
  rank cycling and restart. Dense model state is 16*B+8 bytes for B bins
  with one active enumeration. Leave sparse and left-edge models alone.

## Host measurements

macOS arm64, .NET 10 Release, one worker. Run
`dotnet build benchmarks/ChunkBackend -c Release --artifacts-path tmp/fft`
then
`DOTNET_TieredCompilation=0 dotnet tmp/fft/bin/ChunkBackend/release/ChunkBackend.dll batched`.
The [benchmark](../benchmarks/ChunkBackend/Batched.fs) holds the same input
planes, lends references to a fresh enumeration, and releases every output.
Median of nine after one warm-up, milliseconds per stream. The baseline
is the same harness against the previous host code and the same new binding.
These are stage timings, not raw kernel or one-off job timings. They exclude
stage construction, including the new one-time dense prefix preparation;
the old stage prepared on each enumeration. The source owns its input
planes before the counter starts.

| Operation | Samples per chunk x chunks | Before ms | First integration ms | Final ms | Output rentals |
|---|---:|---:|---:|---:|---:|
| Eigenvalues | 16384 x 16 | 78.570 | 6.546 | 6.954 | 48 |
| First eigenvector | 16384 x 16 | 94.284 | 19.213 | 19.538 | 48 |
| Eigensystem | 16384 x 16 | 95.213 | 27.732 | 27.813 | 192 |
| UInt16 dense | 1 x 512 | 1.785 | 1.401 | 1.660 | 512 |
| UInt16 dense | 4096 x 128 | 1.948 | 1.984 | 2.299 | 128 |
| UInt16 dense | 65536 x 16 | 4.048 | 2.911 | 3.279 | 16 |

All after runs made one native application call per chunk. The 4096 case
was 2-18% slower than baseline; do not infer a uniform speedup. Scratch for dense
ranks is managed state, not an output rental. The final implementation
also transfers the already zeroed initial rank array to the first replay
instead of discarding it. Subsequent enumerations always get fresh ranks.

## Verification

- [Backend tests](../tests/StackProcessing.Tests/BackendTests.fs) check
  dispatch counts, pool balance, analytical spectra and residuals for tiny
  rotated and signed tensors, a rank-one projector, local NaNs, partial
  batches and independent dense rank sequences. Missing wrapper and
  missing native library are tested in separate process directories.
- [FFT tests](../tests/StackProcessing.Tests/FftTests.fs) run without
  lowlevel. The old three-route matrix is now a single set of numerical
  tests plus direct plan reuse and borrowing checks. After retirement the
  129x95x17 Zarr spectrum matched the resident one exactly (relative L2
  reconstruction error 2.53e-7); the 64 TIFFs from the FFT sample matched
  the earlier FFTW run byte for byte.
- The rebuilt macOS helper exports 13 TIFF functions and links no FFTW.
  The separately built C++ benchmark no longer directly calls FFTW, but
  the installed ITK configuration still links it. Linux and Windows were
  not tested here.
