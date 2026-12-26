# CPU audit: ChunkProcessing 262d89c to bbe6819

[Results, interpretation and migration requests](../../../docs/CHUNKPROCESSING_CPU.md).
Run from the StackProcessing root. No changes to sibling checkouts are required.
This is the macOS ARM64 procedure (dylib, wait4 RSS in bytes), not a portable
runner. Use a fresh tmp/cpu26 directory and a new results directory.

## Provenance

StackProcessing 713b95f35e92cb4ec67cf5f981ef6f75f42b93ee plus this change.
The optimized snapshot was taken with HEAD 262d89cd7a26946180091174597932d64c886475
and local edits to binary_morphology.rs, components.rs, intensity.rs,
reductions.rs and window.rs, tests, benchmarks and documentation. Compared
the kernel sources after upstream committed: no differences from
bbe681945a5a07fbaf71e124e8e5c4cae4808aaa. SHA256 of the git diff from
262d89c under crates/chunkprocessing/src:
`e845265ebf66e60ce09db5c10641876be1a0cea42b3ad3b64010c3b0b1175381`.

M1, 16 GiB, AC, Low Power Mode off. .NET SDK 10.0.203. rustc 1.100.1
(20ddd01716a87c0fcf06ae4752d85a4abc15bcdf), LLVM 23.1.5, standard
aarch64-apple-darwin release profile, no native CPU flags. Both expose
the same 535 cp_v1 symbols. Recorded libchunkprocessing_ffi.dylib SHA256:

- base: `a5ca7abedd30c47ed44f91733ae1a3965945cd53b2b7c50fac61187cc36b8957`
- current: `39e4fb35ae8875c929139a639c6f0399160824168bdacc4273b139367895acea`

All three host outputs had the second hash before variant substitution.
Fresh builds need not be byte reproducible. Use the same wrapper for both,
with app-local dylibs, no loader path overrides or other concurrent campaigns.
The test loader trace must point into the isolated deployment. Keep storage
libraries fixed (this run used the already prepared lib/ files).

## Build and verification

Use a populated Cargo cache for offline builds. Archive both revisions to
avoid generating lockfiles or outputs in the source checkout. During development
the second archive can instead be a copy of the actual working tree including
untracked sources, excluding .git, target, bin and obj.

```bash
set -eu
d="$PWD/tmp/cpu26"
mkdir -p "$d/base" "$d/current" "$d/Zarr.NET"
git -C ../ChunkProcessing archive 262d89c Cargo.toml Cargo.lock crates | tar -xf - -C "$d/base"
git -C ../ChunkProcessing archive bbe6819 Cargo.toml Cargo.lock crates bindings tests/support | tar -xf - -C "$d/current"
rsync -a --exclude=.git --exclude=bin --exclude=obj --exclude=tests ../Zarr.NET/ "$d/Zarr.NET/"
cargo build --offline --locked --release -p chunkprocessing-ffi --manifest-path "$d/base/Cargo.toml" --target-dir "$d/base/target"
cargo build --offline --locked --release -p chunkprocessing-ffi --manifest-path "$d/current/Cargo.toml" --target-dir "$d/current/optimized"
cargo test --offline --locked --release -p chunkprocessing --manifest-path "$d/current/Cargo.toml" --target-dir "$d/current/optimized" --test cpu_operators --test window_allocations
dotnet build "$d/current/bindings/dotnet/ChunkProcessing.csproj" -c Release -m:1 -p:UseSharedCompilation=false
export ChunkProcessingMode=Source
export ChunkProcessingAssembly="$d/current/bindings/dotnet/bin/Release/net10.0/ChunkProcessing.dll"
export ChunkProcessingNative="$d/current/optimized/release/libchunkprocessing_ffi.dylib"
export ChunkProcessingStorageDir="$PWD/lib"
export ZarrNetProject="$d/Zarr.NET/Zarr.NET.csproj"
dotnet test StackProcessing.sln -c Release --artifacts-path "$d/host" -p:CollectCoverage=false -m:3
for proj in ChunkBackend StackProcessing.Benchmarks; do
  dotnet build "benchmarks/$proj" -c Release --artifacts-path "$d/host" -m:3
done
host="$d/host/bin/StackProcessing.Tests/release"
shasum -a 256 "$d/base/target/release/libchunkprocessing_ffi.dylib" "$ChunkProcessingNative" "$host/libchunkprocessing_ffi.dylib"
DYLD_PRINT_LIBRARIES=1 dotnet "$host/StackProcessing.Tests.dll" --sequenced --filter-test-list Backend
for check in typed reductions logic spatial integer64 kernels planes pointwise stream; do
  args=()
  if [ "$check" = stream ]; then args=(--long); fi
  dotnet fsi --optimize+ --lib:"$PWD/src/Chunk" --reference:"$host/ChunkProcessing.dll" --exec "$d/current/bindings/dotnet/$check.fsx" "${args[@]}"
done
```

## Measurements

Use the benchmark Python environment (numpy and tifffile) for TIFF validation.
Reuse the existing ramp inputs. If absent, generate each once as below.
The raw files are exclusive-create. Run all three suites before summary.

```bash
driver=benchmarks/ChunkBackend/CpuAudit
out=tmp/cpu26/replay
py=.venv-benchmarks/bin/python
for n in 256 512 1024; do
  shape="${n}x${n}x${n}"
  input="tmp/benchmarks/input/UInt8_$shape"
  if [ ! -d "$input" ]; then
    dotnet "$d/host/bin/StackProcessing.Benchmarks/release/StackProcessing.Benchmarks.dll" generate --output "$input" --shape "$shape" --pixel-type UInt8 --pattern ramp
  fi
done
"$py" "$driver/run.py" tiff "$out/tiff.csv"
"$py" "$driver/run.py" resident "$out/resident.jsonl"
"$py" "$driver/run.py" main "$out/main.csv"
"$py" "$driver/summary.py" "$out"
```

Three fresh launches per revision per case, alternating which revision goes
first by case and repeat. No trial discarded. The resident harness disables
tiering for both. It builds stages and fills deterministic independent inputs
before timing. Each process times first use, two warm-ups and seven steady
trials. Direct casts and lines average 16 calls per warm trial; statistics
and direct projection eight; remaining cases one complete operation.
Summaries take the median within each launch, then across launches. Speedup
is the ratio of medians; faster_pairs counts paired wins. SHA256 includes
all active bytes or all statistic fields in an untimed replay. No approximate
float comparisons. Inputs are retained for replays, not allocated per trial.
Peak live bytes include those resident inputs and direct destinations. Use
the JSON resident field for the starting footprint. Power-of-two plane bytes
make active and rented pixel capacities coincide here. Chunk counters exclude
descriptor tables and non-chunk workspace. Calls count instrumented dispatches
(including merges); direct binding calls are counted by construction.
Managed bytes use process-wide GC deltas per operation; RSS includes startup,
JIT, hashing, pool and runtime. Returns are checked against rentals per trial;
input references must return to one and live chunks to zero on exit.

TIFF runs time the existing run-tiff-series process, including read and
publication, default 1 TiB planning budget, level 128, UInt8 to 0/1.
Each is a fresh launch, not a warm kernel trial. Wall time excludes the
subsequent independent read-back of every file. Validate shape, count, type,
mask and digest, including across worker counts and before/after routing.
The first tiff.csv captured the original dilate operation and separate
dilate-zonohedral worker sweep; main.csv repeats just dilate after routing.
For replay the benchmark-only dilate-range-control and resident range make
the former Float32 conversion explicit. No production backend switch.
