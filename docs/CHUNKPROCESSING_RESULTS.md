# ChunkProcessing experiment, 19 December 2026

**Keep the current default.** The Rust kernels are viable for finite Float32
convolution, Float32 Gaussian passes and UInt16 masks. The resident gains
survived TIFF convolution, not Zarr convolution. No case needed additional
live pixel buffers. This is not a general result about Rust versus F#:
the threshold baseline is a scalar UInt16-to-byte loop, fixed convolution
is the existing C++ scalar slice kernel, and Gaussian uses the existing
native axis stages. Both backends use the corrected StackCore window
lifetime logic, not two different schedulers. These comparisons do not
measure the cost of that fix relative to the old checkout.

[Integration contract, revisions and commands](CHUNKPROCESSING.md) ·
[Upstream requests](CHUNKPROCESSING_REQUIREMENTS.md) ·
[First launch](../benchmarks/ChunkBackend/results/paired.csv) ·
[Reverse launch](../benchmarks/ChunkBackend/results/paired-reverse.csv)

## Correctness

Release builds on macOS arm64, Darwin 25.6, .NET SDK 10.0.203,
Rust 1.100.1 release, AppleClang 21 C++17 -O3, NumPy 2.4.6.
The local binding and native artifacts were built outside the sibling
checkout. The Rust build reported a symbol-stripping tool warning;
the resulting release library loaded and executed. Tests were run directly
through the sequenced Expecto executable, not the entire Studio solution.

| Configuration | Passed |
|---|---:|
| Normal build, no wrapper reference, unset backend | 81/81 |
| Opt-in build, stack | 81/81 |
| Same build, chunk (including unsupported cases) | 81/81 |
| require, Backend suite with actual native call assertions | 9/9 |
| require, existing Float32 native vs managed convolution | 1/1 |
| Native library absent, chunk and require in separate processes | 2/2 |
| Managed wrapper absent, chunk and require in separate processes | 2/2 |

Strict tests are intentionally selective: the full suite includes operations
that must reject strict dispatch. [BackendTests](../tests/StackProcessing.Tests/BackendTests.fs)
checks clamping and fractional thresholds, original metadata, independent
oversized arrays, inactive bytes, asymmetric kernels, singletons, physical
edges, interior seams, uneven batches, anisotropic Gaussian, all listed
worker counts, source immutability, and pool balance. Native alias rejection
checks that the adapter passes actual storage. Truncated active length,
early disposal, a source raising OperationCanceledException during lookahead
and out-of-order overlapping workers test cleanup. This does not simulate
forcefully interrupting a native call.

## Paired timings

Each cell gives first / reversed launch. Milliseconds are medians of seven
post-warm-up pipeline runs. Speedup = stack time / require time, calculated
before rounding. Sizes are Z,Y,X. Convolution 5 means 5x5x5; Gaussian 7 means
three 7-tap passes. W is the requested host worker count, not a thread
utilization measurement. Both peak active chunk KiB and rentals per timed
trial matched across both modes and orders. All recorded rentals were
returned. Resident peaks include the input; resident rentals exclude its
one-time preparation.

| Scope | Operation | Shape | W | Stack ms | Rust ms | Speedup | Peak KiB | Rents |
|---|---|---|---:|---:|---:|---:|---:|---:|
| memory | threshold  | 17x32x48 | 1 | 0.180 / 0.193 | 0.056 / 0.049 | 3.22 / 3.98 | 52.5 | 17 |
| memory | convolve 3 | 17x32x48 | 1 | 7.691 / 7.482 | 0.835 / 0.827 | 9.22 / 9.05 | 114 | 19 |
| memory | threshold  | 64x96x128 | 1 | 5.071 / 5.048 | 0.169 / 0.174 | 29.97 / 29.05 | 1548 | 64 |
| memory | convolve 3 | 64x96x128 | 1 | 57.566 / 58.392 | 5.393 / 5.476 | 10.67 / 10.66 | 3168 | 66 |
| memory | threshold  | 48x256x320 | 1 | 24.569 / 24.617 | 0.436 / 0.430 | 56.32 / 57.18 | 7760 | 48 |
| memory | convolve 3 | 48x256x320 | 1 | 178.956 / 179.046 | 15.984 / 17.654 | 11.20 / 10.14 | 16000 | 50 |
| memory | convolve 5 | 64x96x128 | 1 | 176.239 / 181.857 | 16.268 / 16.090 | 10.83 / 11.30 | 3216 | 68 |
| memory | convolve 7 | 64x96x128 | 1 | 516.257 / 516.177 | 39.675 / 40.041 | 13.01 / 12.89 | 3264 | 70 |
| memory | convolve 11 | 64x96x128 | 1 | 2031.387 / 2030.331 | 140.444 / 140.561 | 14.46 / 14.44 | 3360 | 74 |
| memory | convolve 5 | 64x96x128 | 2 | 101.527 / 102.993 | 15.059 / 9.899 | 6.74 / 10.40 | 3264 | 68 |
| memory | convolve 5 | 64x96x128 | 3 | 79.338 / 79.085 | 7.434 / 7.313 | 10.67 / 10.81 | 3312 | 68 |
| memory | convolve 5 | 64x96x128 | 4 | 83.892 / 64.642 | 6.079 / 6.115 | 13.80 / 10.57 | 3360 | 68 |
| memory | convolve 5 | 64x96x128 | 6 | 59.501 / 59.197 | 6.296 / 6.180 | 9.45 / 9.58 | 3456 | 68 |
| memory | convolve 5 | 64x96x128 | 8 | 54.755 / 53.686 | 5.852 / 5.974 | 9.36 / 8.99 | 3552 | 68 |
| memory | gaussian 7 | 64x96x128 | 1 | 81.450 / 89.873 | 9.285 / 9.007 | 8.77 / 9.98 | 3456 | 198 |
| memory | gaussian 7 | 64x96x128 | 3 | 82.143 / 93.578 | 7.735 / 7.749 | 10.62 / 12.08 | 3648 | 198 |
| tiff | convolve 5 | 64x96x128 | 3 | 132.536 / 139.849 | 51.050 / 44.671 | 2.60 / 3.13 | 480 | 132 |
| tiff | threshold  | 64x96x128 | 1 | 44.689 / 53.851 | 36.469 / 63.892 | 1.23 / 0.84 | 36 | 128 |
| zarr | convolve 5 | 64x96x128 | 3 | 730.423 / 742.136 | 746.417 / 762.785 | 0.98 / 0.97 | 480 | 132 |
| zarr | threshold  | 64x96x128 | 1 | 358.010 / 340.321 | 337.199 / 344.345 | 1.06 / 0.99 | 36 | 128 |

Selected medium cases, first launch, **Stack / Rust**. One worker except
three for I/O convolution. Warm is the sum of trials 2 and 3. Rust calls
per trial were checked at runtime; stack made zero Rust calls. C++ call
counts are inferred from the same emitting windows (D fixed, 3D Gaussian),
not separately instrumented. The original threshold does not call native.

| Case | First ms | Warm ms | Mvox/s | Peak RSS MiB | Managed KiB/trial | Rust calls |
|---|---:|---:|---:|---:|---:|---:|
| memory threshold  | 54.46 / 49.01 | 10.25 / 0.44 | 155.07 / 4647.94 | 60.53 / 60.86 | 119.34 / 121.85 | 64 |
| memory convolve 5 | 311.42 / 139.68 | 365.77 / 32.67 | 4.46 / 48.34 | 70.16 / 69.73 | 2805.98 / 2800.98 | 64 |
| memory convolve 11 | 2161.76 / 263.91 | 4088.21 / 284.04 | 0.39 / 5.60 | 70.41 / 70.00 | 3013.68 / 3011.69 | 64 |
| memory convolve 5 | 229.54 / 144.91 | 158.94 / 18.41 | 9.91 / 105.80 | 70.48 / 70.23 | 2599.28 / 2594.23 | 64 |
| memory gaussian 7 | 239.50 / 134.00 | 182.55 / 17.92 | 9.66 / 84.70 | 70.70 / 70.36 | 8220.18 / 8081.45 | 192 |
| tiff convolve 5 | 377.26 / 236.64 | 333.07 / 97.30 | 5.93 / 15.41 | 76.67 / 76.05 | 28662.56 / 28651.82 | 64 |
| zarr convolve 5 | 1136.81 / 1094.37 | 1449.16 / 1575.27 | 1.08 / 1.05 | 81.34 / 80.17 | 462239.30 / 462487.72 | 64 |

## Method and limits

- [Driver](../benchmarks/ChunkBackend/run.py) and [F# harness](../benchmarks/ChunkBackend/Program.fs)
  use the existing benchmark Python environment and public DSL. The existing
  general benchmark's same-type threshold would not test this mask operation.
  Each case uses fresh child processes, alternating order then reversing it,
  tiered compilation disabled, same release binary. The first call includes
  stage construction, JIT and any first native load, not process startup.
- Inputs are seeded (20261219), uniform random UInt16 at threshold 32767.2,
  or Float32 in [-1,1] with signed asymmetric L1-normalized taps (seed + k),
  or Gaussian sigma 1. Threshold speedups depend on input distribution;
  the neighboring project's benchmarks/RESULTS.md reports strong ramp vs
  random sensitivity for the baseline.
- Memory trials include constructing and applying the real stage to rented
  slices, retaining and releasing the input, and releasing every output.
  I/O trials include read, compute and write to fresh destinations through
  the plan and sink. Input preparation is outside timing, filesystem cache
  not flushed. Zarr uses BloscLz4, XYZ tiles 64x64x4, one concurrent write.
  Small local datasets do not measure out-of-core or network throughput.
- Before accepting a pair, compare **all voxels** (extra resident pass or
  readback of last I/O output) to each other and to an independent reference:
  exact integer mask or Float64 zero-padded FFT correlation with reversed
  taps, including the Gaussian outer product. The [specified tolerance](CHUNKPROCESSING.md#acceptance)
  held: largest absolute reference error 1.413e-7 or less; largest pair
  difference 1.193e-7 or less. All hashes reproduced across launch orders.
- GC.GetTotalAllocatedBytes measures process managed allocation, not resident
  memory or native allocation. Peak RSS via wait4 includes setup and validation.
  Peak live bytes count active chunk lengths, not pool capacity. The adapter
  copies **zero pixel bytes** by construction (spans and descriptors, tested
  with aliasing); this is not a measurement of copies inside codecs or the OS.
  Zarr convolution allocated about 451 MiB managed per trial on both paths,
  despite just 480 KiB peak live chunks. Profile I/O separately.
- ChunkProcessing benchmarks/BINDINGS.md at 639aeebe reports one-caller
  direct Rust 2.919/12.885/33.987/126.307 ms and prebuilt pooled F# binding
  3.150/13.602/35.877/135.973 ms for 3/5/7/11 cubes. All four medium Rust
  output SHA-256 values here match its results/m1-bindings.csv. The additional
  cost here includes stage setup, stream scheduling, allocation and ownership,
  not just pins. Two launches are not confidence intervals.

## Should calls batch outputs?

The existing stage emits one plane per stride-one window on both backends.
[Batch probe](../benchmarks/ChunkBackend/Batch.fs) isolated the multi-plane
C++ entry with one caller, fresh pin tables per call, independent resident
planes, 65 outputs and a short last batch. Seven-run medians after checking
the entire result exactly against B=1. Plane pins and maximum simultaneously
pinned pixel bytes follow from the actual call sizes, excluding descriptors
and weights.

| ZYX / k | B | Calls | Plane pins | Peak pinned KiB | ms |
|---|---:|---:|---:|---:|---:|
| 65x32x48 / 3 | 1 | 65 | 260 | 24 | 4.106 |
| | 4 | 17 | 164 | 60 | 4.082 |
| | 8 | 9 | 148 | 108 | 4.095 |
| 65x96x128 / 5 | 1 | 65 | 390 | 288 | 161.476 |
| | 4 | 17 | 198 | 576 | 158.901 |
| | 8 | 9 | 166 | 960 | 155.228 |

Under 4% lower elapsed time in this probe at the expense of longer and
larger simultaneous borrows. This does **not** establish Rust multi-plane
performance: no such binding exists. Keep B=1 per native call and use host
workers. Measure a future Rust batch API at a fixed total worker budget
before changing the scheduler.

## Next steps

1. Repeat on Linux and Windows, x64 and arm64 as available, with production
   images, larger-than-memory inputs, other threshold distributions and JIT
   defaults. Establish Float32 nonfinite and overflow semantics and a stable
   native capability probe before considering a default change.
2. Prioritize UInt16 plane convolution. Verify exact ties and saturation
   against each target's C++ build, then reuse it for the three Gaussian
   passes with UInt16 intermediate rounding. Do not stage a Float32 volume.
3. Expose one binary line pass before migrating morphology. Measure the
   complete ordered chain including intermediate window memory. Keep the
   current implementation for unsupported inputs and unsupported platforms.
