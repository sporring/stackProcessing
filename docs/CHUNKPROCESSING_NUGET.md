# ChunkProcessing packages and source development

See the [0.2.0 candidate acceptance report](CHUNKPROCESSING_0_2_0_ACCEPTANCE.md)
for verified package hashes, loader paths, tests and memory measurements.

**Default: public NuGet packages.** A normal `dotnet build StackProcessing.sln`
restores `ChunkProcessing`, `ChunkProcessing.Tiff`, `ChunkProcessing.Zarr` and
`ChunkProcessing.Hdf5` at exactly **0.2.0**. No Rust toolchain, local feed
or ChunkProcessing source checkout is required. The [integration](CHUNKPROCESSING.md#borrowed-windows-and-histogram-queries)
requires numerical API revision 11 or later, including
[mixed-destination stretch and two-field cross products](../benchmarks/ChunkBackend/Fields.md).
The version selects the distribution; it is not the native ABI or API revision.
Keep [Zarr.NET](../README.md#install-and-run-studio) alongside StackProcessing
or set `ZarrNetProject` to its absolute project path.

The 0.1.0 acceptance results below are historical. `ChunkProcessingVersion`
overrides the common pin for testing another compatible package set.
To return from [source development](#source-development), open a fresh shell
without build overrides and rebuild with restore enabled.

If you tested candidates under the same version, use a fresh `NUGET_PACKAGES`
directory and remove temporary feed settings first. NuGet can reuse an existing
package without contacting the public registry. Restore again when switching
modes and use fresh publish directories. Keep settings consistent across
restore, build, test and publish. Environment variables also reach child
builds started by Studio.

| ChunkProcessingMode | ChunkProcessingStorageMode | Inputs |
|---|---|---|
| NuGet (default) | NuGet (automatic) | Released numerical and storage packages |
| Source | Files (automatic) | Prepared local wrapper and native libraries |
| NuGet | Files (explicit) | Numerical package and separately prepared storage |

## Source development

For changes to ChunkProcessing itself, install Rust with Cargo and use a
matching checkout at `../ChunkProcessing`. In a fresh shell:

```bash
export ChunkProcessingMode=Source
dotnet msbuild scripts/ChunkProcessing.proj -p:WithTiff=true -p:WithHdf5=true
dotnet build StackProcessing.sln -c Release
dotnet test StackProcessing.sln -c Release --no-build
```

On PowerShell use `$env:ChunkProcessingMode = 'Source'`. Alternatively pass
`-p:ChunkProcessingMode=Source` to each command. Preparation stages the
wrapper and libraries in `lib/`. Set `ChunkProcessingRoot` on the preparation
command for another checkout. Repeat after changing the kernels or bindings.

Source mode also accepts absolute paths in `ChunkProcessingAssembly` and
`ChunkProcessingNative`. Files mode stages available storage libraries from
the wrapper directory (or `lib/` with packaged numerics). Override with
`ChunkProcessingStorageDir` or individual `ChunkProcessingZarr`,
`ChunkProcessingTiff` and `ChunkProcessingHdf5` paths.

## Development feed

Only for testing unreleased builds: use four matching packages with
numerical API revision 11 or later. Set `ChunkProcessingVersion` to the
exact version in that feed. If the version also exists on nuget.org,
use package source mapping to restrict the four IDs to the local feed.
Set `feed` to a copied feed to work without a ChunkProcessing checkout.
Use a fresh shell and isolated outputs. Other .NET packages must be
available from a configured feed or cache.

```bash
feed="${CHUNKPROCESSING_FEED:?Set this to the rebuilt local feed}"
(cd "$feed" && shasum -a 256 -c SHA256SUMS && cat REVISION)
export ChunkProcessingMode=NuGet ChunkProcessingStorageMode=NuGet
export ChunkProcessingVersion="${ChunkProcessingVersion:?Set the local package version}" DOTNET_TieredCompilation=0
export WithTiff=true WithHdf5=true WithZarr=true
export NUGET_PACKAGES="$PWD/tmp/api11/packages"
build="$PWD/tmp/api11/package"
dotnet build StackProcessing.sln -c Release --artifacts-path "$build" \
  --source "$feed" --source https://api.nuget.org/v3/index.json
dotnet test StackProcessing.sln -c Release --artifacts-path "$build" --no-build
tests="$build/bin/StackProcessing.Tests/release/StackProcessing.Tests.dll"
dotnet vstest "$tests" --Tests:Backend
python3 scripts/check-chunkprocessing-nuget.py --all-storage --version "$ChunkProcessingVersion" \
  "$feed" osx-arm64 "$tests" "$build/bin/Studio/release/Studio.dll"
```

The numerical stage selector checks `Native.ApiRevision >= 11u` and
`Native.IsAvailable` lazily. ChunkProcessing owns ABI (3 at revision 11), native API
revision and export validation. On failure inspect `Native.UnavailableReason`
in the exception, replace both halves and restart. Optional storage has
independent loading rules. To exercise rejection, replace only the native
library in a **copy** of a flat source test deployment with an ABI 1 build.
Run `SP_TEST_MISSING=1 SP_TEST_UNAVAILABLE_REASON="Native ABI 1, expected 3" dotnet vstest StackProcessing.Tests.dll --Tests:"missing wrapper"`
in that copy. The expected substring is for this particular old library.

### Development verification, 2026-12-28

Apple M1, macOS ARM64, Release, tiered compilation disabled. StackProcessing
base `203cb1b3`; source build from clean ChunkProcessing
`2a69c82ce9ac45e8e955796265f269d496dfb0e8`. The separate local feed
passed SHA256SUMS but identified itself as `local-working-tree`, not a Git
commit. All four package assets matched the deployed test and Studio files.
The two builds are not byte-identical. The original source build below
predates the local LLVM toolchain repair.

| Mode | Loaded numerical library relative to repository | SHA-256 |
|---|---|---|
| Source | `tmp/verify-66b1e13/host/bin/convolve/release/libchunkprocessing_ffi.dylib` | `9ed1da14d26d02c7936673fd4fd0f0b1d8c6fdc88a622ee580f2e842edc97405` |
| NuGet | `tmp/api2/package/bin/convolve/release/runtimes/osx-arm64/native/libchunkprocessing_ffi.dylib` | `006c7189627afc27d788e10afd3a140e76e1416bfca44303449d9b0be6cb05a6` |
| Source after LLVM repair | `tmp/api2/llvm-check/test/libchunkprocessing_ffi.dylib` | `548d90836978d19eec1d5e3c1974c67690b1e6fe0014deb16a6971455e608b00` |

Loader traces confirmed the corresponding TIFF assets in the same native
directories. The source probe loaded `ChunkProcessing.dll` and the matching
numerical library from `tmp/verify-66b1e13/host/bin/StackProcessing.Tests/release/`.
Each build passed 400 solution tests including 89 backend tests (also
run separately). Missing wrapper, missing native and stale native controls
failed selection with diagnostic detail. Windows and Linux remain unverified.

The native TIFF convolve sample produced 64 byte-identical files across
modes. The source RGB, projection, magnitude, prepared equalization,
eigensystem, offset window and FFT probe reproduced the earlier 25,568
output bytes. Its warmed RGB/vector/equalization subset allocated zero
managed bytes over 700 calls. In both modes the
[stretch audit](../benchmarks/ChunkBackend/Fields.md) (`cpu stretchFloatToByte 1024 8 1 1`)
reproduced the previous hash, eight calls, eight rentals and returns,
zero outstanding extra chunks, nine peak chunks (33 MiB active including
resident inputs) and 17,768 warmed managed bytes per traversal.

**LLVM follow-up:** A relative symlink in the local Rust toolchain resolved
the missing `libLLVM.dylib` during debug stripping. A fresh Release build
of the numerical library and wrapper completed without warnings or a
loader-path workaround. The dylib shrank from 6,519,856 to 6,459,872 bytes.
The rebuilt pair passed all 89 backend tests, reproduced all 25,568 probe
bytes and retained zero managed allocations over 700 warmed binding calls.

## Resolution and storage

[Directory.Build.targets](../Directory.Build.targets) adds the numerical
reference to Chunk.Core, StackProcessing.Core and Traversal. StackProcessing.Core
adds storage. Tests and applications inherit these packages transitively.
Package mode ignores staged storage and rejects numerical file overrides.
Only the build inputs change, not the numerical backend or scheduler.

- To omit individual packages set `WithTiff=false`, `WithHdf5=false`
  or `WithZarr=false`. For the last option also set `STACKPROCESSING_ZARR=net`.
- TIFF still defaults to BitMiracle. Set `STACKPROCESSING_TIFF=chunkprocessing`
  for native TIFF. Supported scalar OME-Zarr uses native storage by default;
  NeXus pixel transfers require HDF5. See [storage](CHUNKPROCESSING_STORAGE.md).

Deploy the entire application directory. Portable builds retain
`runtimes/<rid>/native/`; RID-specific publishes put the selected libraries
beside the application. Do not copy native files from `lib/` into a package
deployment. For [FSI](../README.md#f-interactive), use a RID-specific publish.

## Verify a deployment

For the public release, start in a fresh shell and select your runtime
identifier (here `osx-arm64`):

```bash
trial=$(mktemp -d)
export NUGET_PACKAGES="$trial/cache"
rid=osx-arm64
dotnet publish samples/convolve -c Release --self-contained false \
  --source https://api.nuget.org/v3/index.json \
  --artifacts-path "$trial/build" -o "$trial/portable"
dotnet publish samples/convolve -c Release --self-contained false -r "$rid" \
  --source https://api.nuget.org/v3/index.json \
  --artifacts-path "$trial/build" -o "$trial/native"
python3 scripts/check-chunkprocessing-nuget.py --all-storage \
  "$NUGET_PACKAGES" "$rid" "$trial/portable/convolve.dll" "$trial/native/convolve.dll"
mv "$trial/portable" "$trial/relocated"
dotnet "$trial/relocated/convolve.dll" "$PWD/samples/data/volume" "$trial/output"
```

The checker compares archive hashes, dependency graph content hashes and
deployed bytes using the trusted NuGet cache. It rejects missing and duplicate
libraries. It does not authenticate the publisher or check bundled/rewritten
assemblies. For unsigned candidates a flat feed can replace the cache argument.

## Public release verification, 2026-12-23

On macOS ARM64, .NET SDK 10.0.203, Release, all four 0.1.0 packages
restored from nuget.org into a fresh cache. All 362 solution tests passed.
For isolated builds outside the checkout, make `samples/` visible above
the test output so Studio can locate its fixtures.

- Verified the deployed wrapper and native bytes against the public packages
  for Studio, StackProcessing.Tests, the RID-specific Probe and StorageInterop.
- The independent HDF5 and Zarr interoperability suite passed. FSI ran
  a UInt16 threshold and wrote two slices using native TIFF.
- With only `ChunkProcessingMode=Source` set, all 203 StackProcessing tests
  passed against the previously staged local bindings. Switching back to
  NuGet and rebuilding in the same output directory passed all four asset
  checks without duplicate libraries.

These were untrimmed deployments. The Zarr.NET trimming limitation below
is separate from package selection.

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

For this historical candidate use a fresh cache, the verified feed and
an offline source for unrelated dependencies only. Do not use nuget.org as
a competing source for these same IDs and versions. Run the deployment
checks above with `"$trial/feed"` as the checker's first positional argument.
The manifest checks integrity, not authenticity. With a trusted checkout of that exact SHA,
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
