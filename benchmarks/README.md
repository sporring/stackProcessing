# Comparative Benchmarks

This directory contains a report-facing benchmark harness for comparing StackProcessing with common image-processing environments on 3D TIFF-stack workflows.

The benchmark contract is deliberately simple:

```text
read TIFF slice stack -> assemble/process as a 3D volume -> write TIFF slice stack
```

Each backend should measure the same user-visible task, with the same input stack, and report wall-clock time plus peak resident memory through `tools/measure.py`. The raw results include both outer wall time, measured from launching `dotnet`, `python3`, `matlab`, or the C++ executable, and backend-reported internal time for the read-process-write work after backend setup.

## Backends

For Zarr.NET versus the ChunkProcessing Zarr binding, see the
[Zarr streaming comparison](ZarrPathBench/README.md). It includes separate
controls for .NET buffering and Rust write durability.

For the [ChunkProcessing TIFF integration](TiffPathBench/CHUNKPROCESSING.md) see the paired pipeline results.
For BitMiracle versus the earlier standalone Rust TIFF readers,
see the [read-into comparison](TiffPathBench/READ_INTO.md) and
[original streaming TIFF benchmark](TiffPathBench/README.md). They use the
StackProcessing pipeline and do not change the production reader or writer.

- `StackProcessing.Benchmarks`: F# StackProcessing executable.
- `python-skimage-scipy`: Python/scikit-image/SciPy implementation.
- `cpp-itk`: C++/ITK implementation skeleton and CMake project.
- `matlab`: MATLAB script using Image Processing Toolbox, invoked as `matlab -batch`.
- `python-dask-omezarr`: special-case chunk-native Dask/OME-Zarr implementation.

There is also a deliberately narrow `stackprocessing-libtiff-direct-copy`
backend for copy-only TIFF IO tests. It bypasses the normal streaming stage
stack, requires uncompressed scalar TIFF slices, rents one page buffer with
`ArrayPool<byte>`, lets LibTiff decode scanlines into that buffer when possible,
and writes uncompressed TIFF output. Use it to compare the lower bound of
StackProcessing-owned LibTiff slice IO against `python-skimage-scipy` copy.
The sibling `stackprocessing-libtiff-strip-copy` backend is stricter and faster:
it requires one uncompressed strip per slice and uses LibTiff
`ReadEncodedStrip`/`WriteEncodedStrip` to move a whole slice at a time.
The `stackprocessing-libtiff-raw-strip-copy` variant is narrower still: it
requires native-endian uncompressed stripped scalar TIFFs and uses
`ReadRawStrip`/`WriteRawStrip`, bypassing LibTiff's decoded pixel staging path.
The `stackprocessing-native-libtiff-raw-strip-copy` backend tests native
`libtiff` through a tiny fixed-signature C shim in `native-libtiff-shim/`.
`run_all.sh` builds that shim automatically on macOS/Linux when `pkg-config
libtiff-4` is available. Windows should use the same shim idea via a proper
CMake/vcpkg or per-RID native asset path before this graduates beyond
benchmarking.
The `stackprocessing-tifflibrary-raw-strip-copy` backend tests the MIT-licensed
managed TiffLibrary package. It uses TiffLibrary's low-level content reader and
writer APIs with a rented `ArrayPool<byte>` page buffer, bypassing decoded pixel
conversion for the same uncompressed scalar raw-copy case.
The `stackprocessing-imagesharp-copy` backend tests ImageSharp's high-level TIFF
load/save path with no compression for UInt8 and UInt16 grayscale slices. It is
included as a compatibility-oriented managed baseline, not as an ArrayPool/raw
buffer path. ImageSharp uses the Six Labors Split License; ImageSharp 4.0 and
newer direct dependencies also require a Six Labors license at build time, so
this benchmark currently pins a 3.x package.

## Initial Operation Set

The first benchmark set avoids operations that demonstrate StackProcessing-specific mechanics directly. It focuses on common image-analysis tasks:

- `copy`: IO baseline.
- `threshold`: scalar map producing a binary `UInt8` mask with values `0` and `1`.
- `convolve`: regular 3D convolution with an explicit uniform kernel.
- `median`: 3D median filter.
- `dilate`: binary 3D dilation of `UInt8` inputs producing a binary `UInt8` mask with values `0` and `1`.
- `connectedComponents`: 3D connected-component labelling.

The initial type set is:

- `UInt8`: values in the range `0..255`.
- `UInt16`: the same `0..255` values stored as `UInt16`.
- `Float32`: the same `0..255` values stored as `Float32`.

The baseline size sweep is:

- `256x256x256`
- `512x512x512`
- `1024x1024x1024`

For `median`, the benchmark uses radii `1`, `2`, and `3`, corresponding to `3x3x3`, `5x5x5`, and `7x7x7` neighbourhoods. For `dilate`, every backend reads `UInt8` inputs, interprets them as a binary mask using `input >= 128`, applies a 3D spherical structuring element or a library-native spherical approximation with radii `1`, `2`, and `3`, and writes a `UInt8` mask. For `convolve`, it uses explicit uniform kernels of size `3`, `5`, and `7` through each backend's regular convolution operator, with same-size output and zero padding.

The initial benchmark intentionally focuses on TIFF only. Format-specific behavior is large enough that TIFF should be understood before expanding to MHA, OME-Zarr, or HDF5/NeXus.

The fairness rule is that a case should read the same stack type, use the simplest native 3D operator available in that environment, and write the same output type across all backends. All generated inputs are deterministic ramps over the same value range `0..255`, regardless of storage type. `threshold` uses an inclusive lower threshold (`input >= 128`). `dilate` and `connectedComponents` are defined only for `UInt8` source stacks and use `input >= 128` to form their binary masks.

`convolve` is represented in StackProcessing by the Chunk-native fixed-kernel convolution path with `Float32` kernels. Typed integer chunks stay in their storage type across the DSL stage; the native hot loop reads the source type, accumulates in `Float32`, and clamps/rounds back to the same output type. `copy`, `convolve`, and `median` write the same pixel type they read (`UInt8`, `UInt16`, or `Float32`). StackProcessing calls ChunkProcessing on borrowed planes. For the measured 3D integer medians it uses a comparison network at radius 1 and rolling histograms at radii 2 and 3 (blocked columns for `UInt8`, two levels for `UInt16`). At these radii `Float32` uses exact sliding rank selection, replacing one YZ face per X step. The StackProcessing exterior is zero, whereas the archived MATLAB median runs used symmetric padding. The TIFF comparison measures workflows, not bit-identical borders. `threshold` and `dilate` write `UInt8` masks. `dilate` is kept to `UInt8` because the operation is binary morphology, not gray-value morphology over `UInt16` or `Float32` intensities. The dilation implementations are not identical internally: StackProcessing uses its streaming zonohedral/VHGW line approximation, Python/scikit-image/SciPy uses scikit-image's decomposed 3D ball sequence, MATLAB uses `strel("sphere", r)` with MATLAB's structuring-element decomposition machinery, and C++/ITK currently remains the exact binary-ball baseline. `connectedComponents` is included because it is an important dependency-sensitive operation. The semantic target for all TIFF-stack backends is 3D component labelling: StackProcessing may stream internally, while MATLAB, Python/scikit-image/SciPy, and C++/ITK read the full stack into a volume before processing.

The StackProcessing backend deliberately runs with the StackProcessing optimiser disabled. This keeps the benchmark focused on the current streaming implementation and avoids mixing benchmark results with experimental optimiser choices.

## Special-Case Chunk-Native Benchmark

OME-Zarr is an essential user-facing technology for microscopy and adjacent large-volume imaging communities, but it is not universally supported by the TIFF-stack tools in the baseline comparison. It therefore lives in a separate special-case matrix:

```text
read chunked OME-Zarr array -> process with Dask -> write chunked OME-Zarr array
```

This is intentionally not mixed into the TIFF-stack baseline. The special-case benchmarks answer a different user question: what happens if the workflow starts in a chunk-native ecosystem instead of a directory of TIFF slices?

The special cases are listed in `config/special-cases.csv`. The initial subset includes `copy`, `threshold`, convolution, and small-radius 3D neighbourhood operations implemented with Dask overlap. These require `dask`, `zarr`, `numpy`, and `scipy`; spherical dilation uses `scikit-image` when available and otherwise falls back to an equivalent NumPy footprint.

## Suggested Workflow

For repeatable full runs, use the top-level benchmark driver. Install python packages once:

```bash
python3 -m venv .venv-benchmarks
source .venv-benchmarks/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy scikit-image tifffile
python -m pip install dask zarr
source .venv-benchmarks/bin/activate
```
Then run:
```bash
source .venv-benchmarks/bin/activate
bash benchmarks/run_all.sh --repeat 3
source .venv-benchmarks/bin/activate
```

For the LMIP report, refresh **one participant** at a time. From the
repository root use the benchmark Python environment (including tifffile,
NumPy, Zarr and matplotlib). For packed masks use a matching
[source build](../docs/CHUNKPROCESSING_NUGET.md#source-development)
of the numerical and storage libraries, then:

```bash
dotnet build benchmarks/StackProcessing.Benchmarks -c Release -p:ChunkProcessingMode=Source
python benchmarks/tools/run_report.py --tool rust --out tmp/report --dry-run
python benchmarks/tools/run_report.py --tool rust --out tmp/report --prepare
python benchmarks/tools/render_report.py --tool rust --out tmp/report
```

Here `rust` means the complete StackProcessing pipeline with ChunkProcessing,
not the resident Rust microbenchmarks. Other choices are `itk`, `python`,
`matlab` (TIFF), and `dask` (OME-Zarr). Only the participant selected by
`--tool` runs. Supply `--stackprocessing-dll` for an isolated Release build.
Preparation generates missing inputs only and requires the .NET host for
TIFF ramps. Reuse prepared inputs for subsequent runs. Use a fresh output
directory for another build, machine or input set. An interrupted run resumes
by repeating the same command. Use `--suite tiff --operation dilate --side
256 --repeat 1` in a **different** directory for a trial.

The runner checkpoints verified launches under `OUT/TOOL`. Rendering requires
a complete grid, preserves the other participants in `benchmarks/results`
(override with `--baseline`), and stages CSVs, unrounded per-case rankings
and PDFs under `OUT/merged/TOOL`. Review before copying the corresponding
raw and summary CSVs to `benchmarks/results` and active PDFs to
`../stackProcessingReport/figures`. Update numerical text and tables in
`body.tex` from the staged results and run `latexmk -pdf main.tex` in the
report checkout. Neither command modifies the report checkout.

The focused Zarr chunk-size comparison is split from the main wrapper. Run the
fast-filesystem version locally:

```bash
bash benchmarks/run_zarr_chunk_comparison_fast.sh
```

It compares StackProcessing and Python/Dask/scikit-image on a fixed
`1024x1024x1024` `UInt8` uncompressed Zarr input with chunk sizes `64^3`,
`128^3`, and `256^3`. The operation grid is copy, one-way Zarr-to-TIFF
conversion, one-way TIFF-to-Zarr conversion, threshold, and convolution with
kernel sizes 3, 5, and 7. The TIFF conversion interface is an ordinary
full-width/full-height thin slice stack; internally, both implementations group
slices in depth-`n` thick chunks so that Zarr sub-volumes are not repeatedly accessed.
The script writes:

```text
benchmarks/results/raw.zarr-chunk-fast.csv
benchmarks/results/summary.zarr-chunk-fast.csv
benchmarks/results/figures/zarr-chunk-fast-internal.pdf
benchmarks/results/figures/zarr-chunk-fast-peak.pdf
```

and copies the figures into `notes/LMIP_Optimiser_and_Studio/figures`.

The slow-filesystem Zarr comparison is intentionally not part of the PDF
wrapper. Mount the slow filesystem yourself and run it separately while
supervising the mount:

```bash
SLOW_ROOT=/path/to/slow bash benchmarks/run_zarr_chunk_comparison_slow.sh
```

It uses the same operation grid, places both input and output data below
`$SLOW_ROOT`, writes `benchmarks/results/raw.zarr-chunk-slow.csv` and
`benchmarks/results/summary.zarr-chunk-slow.csv`, and copies
`zarr-chunk-slow-internal.pdf` into the LMIP figure directory.

`run_all.sh` prebuilds compiled benchmark backends before generating inputs or measuring cases. It builds the F# benchmark project when StackProcessing is selected, or when TIFF inputs need to be generated, and it configures/builds `cpp-itk` when that backend is selected. These build steps are outside the measured commands. StackProcessing benchmark commands then execute the already-built benchmark DLL with `dotnet`, avoiding the SDK/project-runner overhead from `dotnet run`. Use `--skip-builds` only when you intentionally want to trust existing binaries.

The runner also removes stale `benchmark-internal-*.txt` files in the results directory at the start and end of a non-dry run. Those files are temporary handoff files for backend-reported internal timing and normally disappear immediately.

Per-case output stacks are deleted after each timed command by default. This cleanup happens after `measure.py` has recorded `wallSeconds`, `internalSeconds`, and peak RSS, so cleanup time is not included in the benchmark timing. Use `--keep-outputs` only when you need to inspect output images; large runs can otherwise leave hundreds of gigabytes below `tmp/benchmarks/output`.

This generates deterministic TIFF inputs, runs the default regular TIFF-stack baseline backends, and writes:

```text
benchmarks/results/raw.csv
benchmarks/results/summary.csv
```

`raw.csv` contains `wallSeconds`, `internalSeconds`, and `peakRssKiB`. `summary.csv` reports median and mean wall time, internal time, wrapper overhead (`wallSeconds - internalSeconds`), and peak resident memory.

The 22 December 2026 windowed refresh used StackProcessing `74d0ea93`.
The 504 runs cover 198 TIFF cases including repeats, 252 worker-sweep
runs, 45 local Zarr convolution and grouped conversion runs, and nine
full-range median checks. No slow-filesystem run was included.

The subsequent [TIFF series comparison](TiffPathBench/CHUNKPROCESSING.md)
replaced the 18 StackProcessing copy and threshold cases with four repeats
each using ChunkProcessing `4811834` and one directory publication per
stack. The matched per-file controls are separate from the main grid:
[raw timings](results/raw.tiff-file.csv), [summary](results/summary.tiff-file.csv).
All other TIFF cases still have three repeats per backend.

The TIFF series refresh used the working tree based on `85c83381` and
ChunkProcessing `4811834`. Its 549 new measurements supersede the
earlier windowed runs: 198 StackProcessing TIFF runs, 27 external
connected-component runs, 252 worker measurements, 63 local Zarr runs
and nine full-range UInt16 median checks. The copy and threshold pairs
above were retained. No slow-filesystem measurements were substituted.
Of the 66 newly measured StackProcessing TIFF cases, 52 had lower
median internal time than the preceding per-file runs. These separate
sweeps do not isolate the effect of changing publication policy.

For the remaining December report runs, use the Release benchmark DLL with
`STACKPROCESSING_TIFF=chunkprocessing` and an absent output directory
under an existing trusted parent. The timer includes publication. For example:

```sh
export STACKPROCESSING_TIFF=chunkprocessing
dotnet benchmarks/StackProcessing.Benchmarks/bin/Release/net10.0/StackProcessing.Benchmarks.dll \
  run-tiff-series --operation connectedComponents --pixel-type UInt8 \
  --input tmp/benchmarks/input/UInt8_512x512x512 --output tmp/labels512 --window 64
```

Use the command fields in the raw CSVs with fresh output paths. The original
`run` and `run-chunk-*` TIFF writers still publish per file. For the report:

* `run-tiff-series` takes `convolve --kernel-size N`, `median --radius N`,
  `dilate --radius N` or `connectedComponents --window N` as operation
  and parameters. The worker sweeps use `convolve` and `dilate-zonohedral`
  with explicit `--workers`; the latter retains the byte threshold stage.
* `run-tiff-series --operation zarrToTiff --pixel-type UInt8 --shape WxHxD`
  splits thick chunks directly into numbered TIFF files. Only this direction
  in the local Zarr comparison uses the TIFF writer. Keep `run-zarr` for
  Zarr output and `run-chunk-histogram` for reductions without image output.

For `connectedComponents`, all four TIFF backends use 6-connectivity,
background 0 and uncompressed UInt32 output. ITK labels directly into
UInt32 and SciPy uses `ndimage.label(..., output=np.uint32)`. MATLAB
checks the count and widens the compact `labelmatrix` output per slice.
StackProcessing retains its existing slab schedule and global remapping.
Do not reuse the older UInt8 comparison results: those writers could
merge distinct labels or turn label 256 into background.

The final UInt32 comparison uses three repeats per size and backend.
The three external backends ran serially in rotating order; StackProcessing
ran separately with the other TIFF series cases. Outside timing, each output was read in slice
order, renumbered by first occurrence with zero reserved, and hashed.
All outputs agreed for each size (19, 38 and 76 components respectively).
The CSV window field identifies the StackProcessing schedule for the
comparison; the other backends process full volumes.

Rebuild the ITK and StackProcessing benchmark executables before checking
the on-disk contract. Run from the repository root with the benchmark
Python environment and MATLAB on PATH:

```sh
python benchmarks/tools/check_component_labels.py
```

The check spans two full slabs and a partial third. A bridge on the last
slice leaves 359 distinct labels; object numbering need not agree.

The integer median measurements used ChunkProcessing `4811834`. For
the subsequent Float32 refresh, rebuild the Release bindings with
ChunkProcessing `d5d67cd` and replay the nine `run-tiff-series` Float32 median
cases from [raw.csv](results/raw.csv) with fresh output directories.
The previous results are in StackProcessing `4f65f37d`. Both versions used three
workers and uncompressed TIFF stacks. Each of the 27 new runs was checked
outside timing against the exact sorted rank for each ramp phase and
zero-padded boundary configuration, comparing every output Float32 bitwise.
The median of the nine before/after time ratios was 1.95. At 1024 cubed,
the 5x5x5 time fell from 95.53 to 42.70 s with median peak RSS of 109.1 MiB.
This is a workflow comparison on the ramp, not a kernel-only measurement.

The main ramp spans 0 to 255 even
for UInt16. [Full-range UInt16](results/raw.median-uint16-full.csv) is a
separate check, not part of the main grid. Generate its 256 uncompressed
1024-square TIFF slices in order with NumPy `default_rng(20261222)`,
calling `rng.integers(0, 65536, (1024, 1024), dtype=np.uint16)` once per
slice. Median internal times for radii 1/2/3 were 2.50/10.01/13.49 s.

See the separate [borrowed versus packed windows experiment](ChunkBackend/Windows.md)
for in-memory measurements that hold the native kernels fixed.
The [window traversal audit](ChunkBackend/Traversal/README.md) compares
ChunkProcessing `d5d67cd` and `2574ee8`. It keeps paired TIFF controls and
resident extrema and Sobel probes separate from the ranked LMIP results.

Generate paper-oriented PDF figures from the summary table:

```bash
.venv-benchmarks/bin/python -m pip install matplotlib

.venv-benchmarks/bin/python benchmarks/tools/plot_results.py \
  --input benchmarks/results/summary.csv \
  --output-dir benchmarks/results/figures
```

The figure script writes tight-bounding-box PDFs for runtime scaling by image size, runtime scaling by neighbourhood complexity, runtime versus peak memory, and internal-versus-wall-time overhead.

## FFT Roundtrip Comparison

The FFT roundtrip benchmark is kept separate from the regular TIFF-stack
operation matrix because full-volume FFT has a very different memory shape from
local stencil operations. It compares:

```text
C++/ITK:          read TIFF slices -> full-volume FFT3D -> inverse FFT3D -> write TIFF slices
StackProcessing: read TIFF slices -> real-to-complex ChunkProcessing XY -> compact spectral Zarr
                 -> ChunkProcessing Z -> compact spectral Zarr
                 -> inverse ChunkProcessing Z -> compact spectral Zarr
                 -> complex-to-real inverse ChunkProcessing XY -> write TIFF slices
```

Build both binaries once:

```bash
dotnet build benchmarks/StackProcessing.Benchmarks/StackProcessing.Benchmarks.fsproj -c Release
cmake --build benchmarks/cpp-itk/build --config Release
```

Run through the normal measurement harness:

```bash
python3 benchmarks/tools/run_manifest.py \
  --cases benchmarks/config/fft-roundtrip-cases.csv \
  --backend stackprocessing \
  --stackprocessing-dll benchmarks/StackProcessing.Benchmarks/bin/Release/net10.0/StackProcessing.Benchmarks.dll \
  --results benchmarks/results/raw.fft-roundtrip.csv \
  --repeat 1

python3 benchmarks/tools/run_manifest.py \
  --cases benchmarks/config/fft-roundtrip-cases.csv \
  --backend cpp-itk \
  --itk-exe benchmarks/cpp-itk/build/benchmark_itk \
  --results benchmarks/results/raw.fft-roundtrip.csv \
  --repeat 1
```

For a direct smoke/manual run, use:

```bash
benchmarks/cpp-itk/build/benchmark_itk \
  --operation fftRoundtrip \
  --pixel-type Float32 \
  --input tmp/benchmarks/input/Float32_128x128x128 \
  --output tmp/benchmarks/output/cpp-itk/fftRoundtrip_Float32_128x128x128_none_r01

dotnet benchmarks/StackProcessing.Benchmarks/bin/Release/net10.0/StackProcessing.Benchmarks.dll \
  run-chunk-fft3d-zarr-roundtrip-io \
  --shape 128x128x128 \
  --input tmp/benchmarks/input/Float32_128x128x128 \
  --output tmp/benchmarks/output/stackprocessing/fftRoundtrip_Float32_128x128x128_none_r01
```

Use `--dry-run` to print the exact commands without executing them:

```bash
bash benchmarks/run_all.sh --repeat 3 --dry-run
```

Use `--backends` to run only selected implementations, and `--pixel-types` to restrict the case matrix while exploring:

```bash
bash benchmarks/run_all.sh \
  --repeat 3 \
  --backends python-skimage-scipy \
  --pixel-types UInt8
```

For the direct uncompressed LibTiff copy baseline against Python:

```bash
bash benchmarks/run_all.sh \
  --repeat 3 \
  --backends stackprocessing-libtiff-raw-strip-copy,python-skimage-scipy \
  --operations copy \
  --pixel-types UInt8,UInt16,Float32 \
  --shapes 256x256x256
```

The pixel-type filter is comma-separated, for example `--pixel-types UInt8,Float32`.

Use `--shapes` to restrict the size matrix:

```bash
bash benchmarks/run_all.sh \
  --repeat 3 \
  --backends stackprocessing,python-skimage-scipy,cpp-itk,matlab \
  --pixel-types UInt8 \
  --shapes 256x256x256
```

Interrupted runs can be resumed by combining shape, backend, pixel type, operation, parameter, and repeat-index filters. For example, to rerun only repeat 3 of median and dilation radius cases:

```bash
bash benchmarks/run_all.sh \
  --repeat 3 \
  --repeat-start 3 \
  --repeat-end 3 \
  --shapes 1024x1024x1024 \
  --backends cpp-itk \
  --pixel-types UInt16,Float32 \
  --operations median \
  --parameters radius=1,radius=2,radius=3
```

The shape filter is also comma-separated, for example `--shapes 256x256x256,512x512x512`.

A broader report-facing run can include all baseline backends and the OME-Zarr special case:

```bash
bash benchmarks/run_all.sh \
  --repeat 3 \
  --backends stackprocessing,python-skimage-scipy,cpp-itk,matlab \
  --include-special
```

## C++/ITK Setup

The C++ backend uses CMake and a local ITK installation. On macOS with Homebrew, the usual setup is:

```bash
brew install cmake itk
cmake -S benchmarks/cpp-itk -B benchmarks/cpp-itk/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(brew --prefix itk)"
cmake --build benchmarks/cpp-itk/build --config Release -j
```

The all-in-one runner performs the CMake configure/build automatically when `cpp-itk` is selected, but the explicit commands above are useful for installation checks or when calling `benchmarks/tools/run_manifest.py` directly.

Then include the backend:

```bash
bash benchmarks/run_all.sh \
  --repeat 3 \
  --backends cpp-itk \
  --itk-exe benchmarks/cpp-itk/build/benchmark_itk
```

If ITK was installed from source or another package manager, pass the installation prefix through `CMAKE_PREFIX_PATH`, or set `ITK_DIR` to the directory containing `ITKConfig.cmake`.

The default backend set is the full regular TIFF-stack comparison set:

```text
stackprocessing,python-skimage-scipy,cpp-itk,matlab
```

Use `--backends` to run a smaller subset while debugging, for example `--backends stackprocessing,python-skimage-scipy`. Add `--include-special` when the OME-Zarr/Dask special case should be included.

If MATLAB is not named `matlab` on the current shell `PATH`, pass it explicitly:

```bash
bash benchmarks/run_all.sh --backends matlab --matlab-exe /path/to/matlab
```

Generate a deterministic input stack with StackProcessing:

```bash
dotnet run --project benchmarks/StackProcessing.Benchmarks/StackProcessing.Benchmarks.fsproj -- \
  generate --output tmp/benchmarks/input/uint8_512x512x64 \
  --shape 512x512x64 --pixel-type UInt8 --pattern ramp
```

Run one measured StackProcessing case:

```bash
python3 benchmarks/tools/measure.py \
  --output benchmarks/results/raw.csv \
  --backend stackprocessing \
  --operation median \
  --pixel-type UInt8 \
  --shape 512x512x64 \
  --parameter radius=3 \
  -- \
  dotnet benchmarks/StackProcessing.Benchmarks/bin/Debug/net10.0/StackProcessing.Benchmarks.dll \
    run --operation median --pixel-type UInt8 \
    --input tmp/benchmarks/input/uint8_512x512x64 \
    --output tmp/benchmarks/output/stackprocessing/median_uint8_512x512x64_r3 \
    --radius 3
```

Aggregate results:

```bash
python3 benchmarks/tools/summarize_results.py \
  --input benchmarks/results/raw.csv \
  --output benchmarks/results/summary.csv

python3 benchmarks/tools/plot_results.py \
  --input benchmarks/results/summary.csv \
  --output-dir benchmarks/results/figures
```

For the full case matrix, generate the needed inputs once per shape/type, then run a backend through `run_manifest.py`:

```bash
python3 benchmarks/tools/prepare_inputs.py

python3 benchmarks/tools/run_manifest.py \
  --backend stackprocessing \
  --repeat 3
```

Use `--dry-run` to print the exact commands without executing them.

Run the focused StackProcessing-vs-Dask Zarr comparison with the dedicated
chunk-size scripts:

```bash
bash benchmarks/run_zarr_chunk_comparison_fast.sh
SLOW_ROOT=/path/to/slow bash benchmarks/run_zarr_chunk_comparison_slow.sh
```

The C++/ITK backend is built separately:

```bash
cmake -S benchmarks/cpp-itk -B benchmarks/cpp-itk/build
cmake --build benchmarks/cpp-itk/build --config Release
```

The report-facing Zarr figures use uncompressed Zarr v3 chunks (`bytes` codec
only) to stress raw chunk IO, task overhead, file-system behaviour, and stencil
work rather than compression. The fast-filesystem raw and summary files are:

```text
benchmarks/results/raw.zarr-chunk-fast.csv
benchmarks/results/summary.zarr-chunk-fast.csv
```

The corresponding figures are generated by the fast script. To regenerate only
the figures from an existing summary:

```bash
python3 benchmarks/tools/plot_zarr_chunk_comparison.py \
  --summary benchmarks/results/summary.zarr-chunk-fast.csv \
  --output-dir benchmarks/results/figures \
  --latex-dir notes/LMIP_Optimiser_and_Studio/figures \
  --prefix zarr-chunk-fast \
  --metrics internal,peak
```

The older `run_lmip_pdf_benchmarks.sh` targets the former in-tree report
and replaces active result files. Use `tools/run_report.py` instead.
Each Rust refresh measures 297 TIFF launches, 252 worker-sweep launches,
nine full-range median launches and 63 OME-Zarr launches. Another 54 byte
controls alternate order with packed dilation. These controls do not enter
the rankings. Hashing decoded pixels and deleting temporary output happen
outside the timer. Repeated hashes check consistency, not independent
algorithm correctness. Histogram reductions have no image output.

## Notes on Fairness

- All tools read the same TIFF stack and write a TIFF stack.
- The default operation semantics are 3D volume operations. Non-StackProcessing TIFF baselines read the full stack, process a 3D volume, and write the result as slices; StackProcessing is allowed to stream internally as long as the user-visible operation is the same 3D operation.
- Peak memory is measured at the process level by `tools/measure.py`.
- Wrapper overhead is included by default because one-shot command-line launch, runtime setup, and runtime teardown matter for user-facing workflows. For long-running batch studies, add separate warm-process measurements.
- MATLAB benchmarks assume Image Processing Toolbox.
- Python/scikit-image benchmarks assume `scikit-image`, `scipy`, and `numpy`.
- Python helper scripts use `tifffile` for TIFF stack generation and conversion.
- C++/ITK benchmarks assume a local ITK installation discoverable by CMake.
- Dask/OME-Zarr is reported as a special case because it uses a chunked array store instead of a TIFF stack.
