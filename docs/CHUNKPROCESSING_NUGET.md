# Using the ChunkProcessing numerical package

Source builds remain the default. `ChunkProcessingMode=NuGet` changes the
**build input**, not the computational backend. Both modes use the same
synchronous .NET interface and Rust kernels. There is no runtime switch,
new resolver, buffer conversion or scheduler change.

| ChunkProcessingMode | ChunkProcessingStorageMode | Inputs |
|---|---|---|
| Source (default) | Files (default) | Prepared wrapper, native numerical library and storage |
| NuGet | Files | Numerical package and prepared storage (original RC) |
| NuGet | NuGet | Numerical and selected storage packages from one build |

## Local feed trial (.NET 10)

Use a fresh shell in the StackProcessing root. The tested local package
contains only **osx-arm64** native code. Restore alone cannot prove that
a package has a native asset for your runtime.

1. Obtain `ChunkProcessing.0.1.0.nupkg` from the producer. Do not unpack it.
   The example copies it from the local build; the feed can instead be on
   any machine with the SDK. No public package is assumed.
2. Keep the existing Zarr.NET project. For a read-only sibling use a separate
   working copy outside the original checkout and set `ZarrNetProject` to
   its absolute project path. Studio's generated builds may also write
   intermediate files in referenced projects.
3. Stage the matching native storage libraries as described below. No Rust
   installation or ChunkProcessing source tree is required on the consumer.

```bash
set -eu
trial=$(mktemp -d)
mkdir "$trial/feed"
cp ../ChunkProcessing/build/packages/0.1.0/ChunkProcessing.0.1.0.nupkg "$trial/feed/"
export ChunkProcessingMode=NuGet
export NUGET_PACKAGES="$trial/cache"
export RestoreAdditionalProjectSources="$trial/feed"
export ChunkProcessingStorageDir="$PWD/lib"
# If not using the default sibling location:
# export ZarrNetProject=/absolute/path/to/Zarr.NET/Zarr.NET.csproj

dotnet restore StackProcessing.sln --artifacts-path "$trial/build"
dotnet test StackProcessing.sln -c Release --no-restore --artifacts-path "$trial/build"
dotnet build benchmarks/ChunkBackend -c Release --artifacts-path "$trial/build"
dotnet publish samples/convolve -c Release --self-contained false \
  --artifacts-path "$trial/build" -o "$trial/portable"
rid=osx-arm64
dotnet publish samples/convolve -c Release --self-contained false -r "$rid" \
  --artifacts-path "$trial/build" -o "$trial/native"
python3 scripts/check-chunkprocessing-nuget.py \
  "$trial/feed" "$rid" \
  "$trial/portable/convolve.dll" "$trial/native/convolve.dll"
mv "$trial/portable" "$trial/relocated"
dotnet "$trial/relocated/convolve.dll" "$PWD/samples/data/volume" "$trial/output"
```

Normal package sources are still needed for other dependencies. For an
offline run with a populated, trusted local cache of **other** packages,
replace `RestoreAdditionalProjectSources` with
`export RestoreSources="$trial/feed;$HOME/.nuget/packages"`. Avoid having
another build of the same ID/version in those sources. Use a fresh cache
and output directories for each candidate, and verify the resulting files
against that exact nupkg. The check compares the application's dependency
graph, NuGet SHA-512, wrapper and native bytes, and rejects duplicate or
missing numerical libraries. It is for ordinary, non-bundled outputs, not
arbitrarily rewritten assemblies. It does not authenticate the producer.

Use the same mode for restore, build, test and publish. A single build can
use `-p:ChunkProcessingMode=NuGet`; export the settings for tools starting
new dotnet processes (Studio, Probe, generated F# projects). Start a fresh
shell to return to the [default workflow](CHUNKPROCESSING.md#local-build-and-verification).
Do not reuse `--no-restore` across modes or mix publish directories.

## Resolution and storage

[Directory.Build.targets](../Directory.Build.targets) adds an exact
`PackageReference` (`[0.1.0]`) to Chunk.Core, StackProcessing.Core and the
standalone Traversal benchmark. The tests, applications and other
benchmarks inherit it. In Source mode the file references and matching
native copy remain; NuGet mode rejects overrides of
`ChunkProcessingAssembly` or `ChunkProcessingNative`. Generated JSON runs
reference the StackProcessing project, not a snapshot of Probe DLLs.

Deploy the **whole** application directory. Portable builds retain
`runtimes/<rid>/native/`; RID-specific publishes put the selected library
next to the application. Do not install a second copy into the executable
directory or set a library search path. For standalone FSI scripts that
load an assembly directly, use the matching RID-specific publish directory
(`dotnet fsi --reference:"$trial/native/ChunkProcessing.dll" --exec ...`).
FSI is not a test of transitive application dependency resolution.

The base package includes FFT and managed storage types, **not** native
storage. In Files mode StackProcessing.Core stages storage files into application
and publish outputs. Default lookup is `lib/` in NuGet mode and the
wrapper's directory in Source mode. Set `ChunkProcessingStorageDir` or
individual `ChunkProcessingZarr`, `ChunkProcessingTiff`, `ChunkProcessingHdf5`
absolute paths. Use libraries for the **target** OS and architecture.

- Keep native `chunkprocessing_zarr` for the default scalar Zarr path.
  Zarr.NET remains required for metadata and other profiles.
- TIFF defaults to BitMiracle. For native TIFF stage `chunkprocessing_tiff`
  and set `STACKPROCESSING_TIFF=chunkprocessing`. NeXus pixel transfers
  require `chunkprocessing_hdf5`. See [storage](CHUNKPROCESSING_STORAGE.md).
- On a **producer** with the checkout and Cargo, build just storage with
  `dotnet msbuild scripts/ChunkProcessing.proj -t:PrepareStorage`; add
  `-p:WithTiff=true -p:WithHdf5=true` as needed. The default preparation
  command also skips numerical compilation in NuGet mode. Do not run
  preparation on a machine using prebuilt storage. For an intentional
  managed-only Zarr build use `-p:WithZarr=false` during preparation and
  `STACKPROCESSING_ZARR=net` at runtime.

### Complete feed (optional)

When the matching storage packages are available, start in a fresh shell.
Use these commands **instead of** the single-package feed setup. Do not mix
the initial RC with add-ons from a different build of the same version.

```bash
trial=$(mktemp -d)
mkdir "$trial/feed"
cp ../ChunkProcessing/build/packages/0.1.0-all/*.nupkg "$trial/feed/"
export ChunkProcessingStorageMode=NuGet
export WithTiff=true WithHdf5=true  # optional
```

Resume at `export ChunkProcessingMode=NuGet` above. Skip the storage directory
setting and preparation. StackProcessing.Core now requests the exact
`ChunkProcessing.Zarr` package by default and optionally
`ChunkProcessing.Tiff` and `ChunkProcessing.Hdf5`. It ignores manual storage
paths, even if `lib/` is populated. To intentionally omit native Zarr
export `WithZarr=false` and `STACKPROCESSING_ZARR=net`. Keep settings
consistent across restore, build, generated projects and publish.

## GitHub Actions feed

This example pins the [verified candidate workflow](https://github.com/sporring/ChunkProcessing/blob/a2dbb1c6d888d6dc5ef4b95ac967d90e5d98e9f7/.github/workflows/packages.yml).
Use a reviewed full
commit containing that workflow, a trusted successful run, and the final
artifact only. Do not select the latest run or the intermediate
`candidate-feed`. The [GitHub CLI list](https://cli.github.com/manual/gh_run_list),
[view](https://cli.github.com/manual/gh_run_view) and
[download](https://cli.github.com/manual/gh_run_download) commands require
authenticated read access.

```bash
set -eu
repo=sporring/ChunkProcessing
sha=a2dbb1c6d888d6dc5ef4b95ac967d90e5d98e9f7
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || exit 1
gh run list -R "$repo" --workflow packages.yml --commit "$sha" \
  --json databaseId,headSha,workflowName,conclusion
run=51168803403
[[ "$run" =~ ^[0-9]+$ ]] || exit 1
test "$(gh run view "$run" -R "$repo" --json headSha,status,conclusion,workflowName \
  --jq '[.headSha,.status,.conclusion,.workflowName] | join(" ")')" \
  = "$sha completed success Candidate packages"
trial=$(mktemp -d)
gh run download "$run" -R "$repo" -n "chunkprocessing-$sha" -D "$trial/artifact"
test "$(cat "$trial/artifact/REVISION")" = "$sha"
(cd "$trial/artifact" && shasum -a 256 -c SHA256SUMS)
mkdir "$trial/feed"
cp "$trial/artifact/"*.nupkg "$trial/feed/"
export ChunkProcessingStorageMode=NuGet WithZarr=true WithTiff=true WithHdf5=true
```

Resume at `export ChunkProcessingMode=NuGet`, skipping the storage directory
setting. Require **four** verified packages per application. The manifest checks
integrity, not authenticity. With a trusted checkout of that exact SHA,
the producer's `GITHUB_SHA="$sha" python3.12 -B distribution/packages.py "$trial/artifact"`
also checks feed completeness. Keep the matching notices and source archive
for redistribution.

## Local verification, 2026-12-22

Apple M1, macOS arm64, .NET SDK 10.0.203, Release. StackProcessing started
at `51976c8b`. The original numerical RC from ChunkProcessing
`a26188c89cc9dbf25fc045f110299c30c0837e0b` had nupkg SHA-256
`d3e5afb2d184623f4abf269234ff7b0f00e4eda19b106bc2f3bc46625af70d40`.
Tests used an isolated local feed, empty package cache, separately staged
storage and a working copy of Zarr.NET. No Rust build was used by consumers.

- 362 solution tests passed, including 203 StackProcessing tests. All 203
  also passed after copying the output and running outside the checkout.
  Removing the packaged native library triggered the expected failure test.
  Invalid modes, mixed numerical overrides and stale restores were rejected.
- Verified the package hash and deployed assets in Studio, Probe, the
  tests, ChunkBackend, Traversal, ZarrPathBench, StackProcessing.Benchmarks
  and StorageInterop. The Probe help command and the independent Zarr and
  HDF5 interoperability checks ran successfully. Studio GUI not exercised.
- All 17 upstream numerical FSI checks passed against the RID publish.
  Portable, RID-specific and self-contained partial-trim convolution
  publishes were relocated. Loader traces pointed at the relocated library;
  all 64 output slices agreed pixel for pixel. The trim check used
  `-r osx-arm64 --self-contained true -p:PublishTrimmed=true -p:TrimMode=partial`.
  Zarr.NET reported trim warnings; this is not general trim certification.
- Ran the producer's `bindings/dotnet/stream.fsx` body as a temporary
  executable with only a Chunk.Core project reference (no source load;
  normal command-line arguments). UInt16, 257 x 63, three-plane filter,
  bounded queue. At 1,100,000 planes: 224 KiB peak rented capacity, seven
  live chunks at peak, 2,200,000 created and released, zero live at exit.
  Depths 17, 257 and 4,097 and cancellation at 4,097 had the same bound.
  This is pooled capacity, not process RSS or cumulative GC allocation.

The separate local `0.1.0-all` feed was marked `local-working-tree`, **not**
the original RC or a verified Actions build. Its base package SHA-256 was
`c5b3bdb08c049888e140cf8b10f471e69a1b9803530a6b4a1467cefc253cfd87`.
With a new cache, all four package assets verified in the tests and
relocated RID publish. All 203 StackProcessing tests, storage interop
and native TIFF convolution passed; all 64 slices matched the RC.

### Cost of the delivery mechanism

Used [ChunkBackend](../benchmarks/ChunkBackend/run.py) fixtures and
runner, alternating Release processes, tiering disabled, three warm-ups
then seven timed iterations. Full outputs matched the same oracle bitwise.
Source-mode prebuilt binaries versus the original NuGet RC, four processes
per resident case and two per I/O case per mode. Times and total managed
allocations are warm medians, in source / package order. Peak **active**
chunk bytes, balanced rentals and native calls were identical between
modes. Resident totals include the retained input.

| Case (Z x Y x X) | Workers | ms | Managed bytes | Peak bytes | Rents / calls |
|---|---:|---:|---:|---:|---:|
| UInt16 threshold 32 x 192 x 256 | 1 | 0.138 / 0.136 | 64000 / 64000 | 3194880 | 32 / 32 |
| Float32 convolution 5^3, 33 x 128 x 160 | 3 | 3.282 / 3.516 | 491636 / 491488 | 2949120 | 33 / 33 |
| UInt16 Gaussian 7 taps, 33 x 128 x 160 | 3 | 3.538 / 3.863 | 1486836 / 1483388 | 1843200 | 99 / 99 |
| Native TIFF convolution 3^3, 13 x 64 x 96 | 3 | 12.909 / 13.705 | 282464 / 282464 | 196608 | 26 / 13 |
| Zarr convolution 3^3, 13 x 64 x 96 | 3 | 16.490 / 15.415 | 3219796 / 3198804 | 245760 | 26 / 13 |

As the original source and package binary hashes differed, a second
control used the **same** wrapper and native bytes in the file-reference
output and the NuGet layout. Twelve processes per mode, 256 x 320 planes.
Threshold (64 planes) measured 0.383 / 0.375 ms; convolution and Gaussian
(40 planes) 8.548 / 7.738 and 4.680 / 5.038 ms. The latter's per-process
medians ranged from 3.89 to 5.33 and 3.84 to 10.14 ms. Peak bytes, calls
and rentals again matched. No extra image buffers or consistent allocation
increase were observed. Timing variation prevents a claim of exact parity
or a speedup. Repeat on an idle host before setting a performance gate.

## Actions acceptance, 2026-12-22

**Consumer verdict:** accepted for ordinary .NET 10 deployments on macOS
ARM64. No blocking numerical, storage, ownership or packaging issue found
in the tested configuration. Do not claim general trimming support.

- [Run 51168803403](https://github.com/sporring/ChunkProcessing/actions/runs/51168803403),
  [artifact 17599515592](https://github.com/sporring/ChunkProcessing/actions/runs/51168803403/artifacts/17599515592),
  revision `a2dbb1c6d888d6dc5ef4b95ac967d90e5d98e9f7`.
  The downloaded ZIP matched GitHub's SHA-256
  `de229229b88dd73164e3f374d9a00ead26f1aaef602942b34afe00bc77d85ac3`.
  Verified REVISION, all 22 manifest entries and the producer's completeness
  check before running any package code. All 16 native files matched their
  corresponding wheels. All eight macOS libraries passed strict codesign
  verification. This checks integrity, not publisher identity.
- StackProcessing `1e417aef`, Zarr.NET `4375831`, macOS 26.7.4 ARM64,
  SDK 10.0.203, runtime 10.0.7. Isolated source snapshots, new cache,
  Release, all four 0.1.0 packages, no local ChunkProcessing staging.
  The initial 361/362 run exposed an obsolete SimpleITK reference and copy
  in the Studio test project generator. Removing only those entries and
  rebuilding that test yielded **362/362** with no `lib/` directory.
  Generated F# and assertions were unchanged.
- The relocated Backend subset passed 78/78. Missing managed and native
  library controls each detected the failure. All 17 managed binding
  scripts plus `check.fsx` passed. The long test used the same harness
  as the local baseline: 1,100,000 planes, 224 KiB peak rented capacity,
  seven live chunks at peak, 2,200,000 rentals returned and zero live
  at exit. Cancellation returned all nine rentals.
- Verified package hashes and deployed bytes in Studio, its generated
  app, Probe, tests, ChunkBackend and StorageInterop. Loader traces showed
  libraries from the relocated application directories. Portable,
  RID-specific and self-contained partially trimmed convolution outputs
  matched all 64 local baseline slices exactly. Native TIFF and the
  untrimmed HDF5/NeXus and Zarr interoperability checks passed.
- **Partial trimming limitation:** the default self-contained partial-trim
  StorageInterop build passed HDF5 but failed the first Zarr read
  (`limited`). Zarr.NET's `ZarrJsonDocument.Parse` (line 66) uses
  reflection-based JSON deserialization before native pixel I/O. Prefer
  untrimmed storage apps. With a fresh link and
  `-p:PublishTrimmed=true -p:TrimMode=partial -p:JsonSerializerIsReflectionEnabledByDefault=true`
  the unchanged full storage suite passed. Use fresh intermediate and
  publish directories: an incremental retry updated the runtime settings
  but reused the previously linked System.Text.Json and still failed.
  The package bytes verified in both builds. See the [Zarr.NET issue
  report and standalone reproduction](ZARR_NET_TRIMMING_ISSUE.md).
  No global setting was changed here.
- All ten producer jobs passed, including installation on osx-arm64,
  osx-x64, linux-x64 and win-x64. Only osx-arm64 ran this consumer suite.
  The Studio GUI and public registry installation were not tested.

The five workloads above were repeated twice using only the Actions
packages. All output bytes matched the benchmark oracles. Peak live
bytes, rental/return counts and native calls matched the local table.
The comparator is the previously recorded NuGet column, not a simultaneous
local binary run. Timings are warm medians in milliseconds.

| Workload | Local NuGet | Actions 1 | Actions 2 |
|---|---:|---:|---:|
| Threshold | 0.136 | 0.219 | 0.185 |
| Convolution | 3.516 | 3.822 | 3.001 |
| Gaussian | 3.863 | 4.098 | 3.308 |
| TIFF | 13.705 | 19.907 | 13.297 |
| Zarr | 15.415 | 17.069 | 21.913 |

Concurrent builds and qim3d tests confound timing. Threshold and Zarr
were slower in both runs. The ARM64 `cp_v1_threshold` machine code
matched the earlier complete local feed byte for byte (692 bytes), and
threshold allocations were unchanged at 64,000 bytes. Other warm median
allocations differed by less than 1%. Repeat on an idle host before
making performance claims. Keep the matching source ZIP and notices
with the approved package set; do not rebuild under the same version.

## Before changing the default

Keep immutable, distinct candidate versions with matching notices and sources.
Test each supported platform with the actual application and storage
providers, including a trimmed storage workload. Keep Zarr.NET.
For a public release use the approved
NuGet source and exact released version instead of the temporary feed,
repeat the deployment checks and only then consider changing the default.
