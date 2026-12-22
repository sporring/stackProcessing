# Using the ChunkProcessing numerical package

Source builds remain the default. `ChunkProcessingMode=NuGet` changes the
**build input**, not the computational backend. Both modes use the same
synchronous .NET interface and Rust kernels. There is no runtime switch,
new resolver, buffer conversion or scheduler change.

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
  "$trial/feed/ChunkProcessing.0.1.0.nupkg" "$rid" \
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
storage. StackProcessing.Core still stages storage files into application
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

## Future Actions feed

This is a procedure for the proposed **Candidate packages** workflow,
not a claim that a run exists for the local RC. Use a reviewed full
commit containing that workflow, a trusted successful run, and the final
artifact only. Do not select the latest run or the intermediate
`candidate-feed`. The [GitHub CLI list](https://cli.github.com/manual/gh_run_list),
[view](https://cli.github.com/manual/gh_run_view) and
[download](https://cli.github.com/manual/gh_run_download) commands require
authenticated read access.

```bash
set -eu
repo=sporring/ChunkProcessing
sha=${CHUNKPROCESSING_SHA:?set the approved full lowercase revision}
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || exit 1
gh run list -R "$repo" --workflow packages.yml --commit "$sha" \
  --json databaseId,headSha,workflowName,conclusion
run=${RUN_ID:?select a trusted run ID from the list}
test "$(gh run view "$run" -R "$repo" --json headSha,status,conclusion,workflowName \
  --jq '[.headSha,.status,.conclusion,.workflowName] | join(" ")')" \
  = "$sha completed success Candidate packages"
trial=$(mktemp -d)
gh run download "$run" -R "$repo" -n "chunkprocessing-$sha" -D "$trial/artifact"
test "$(cat "$trial/artifact/REVISION")" = "$sha"
(cd "$trial/artifact" && shasum -a 256 -c SHA256SUMS)
mkdir "$trial/feed"
cp "$trial/artifact/ChunkProcessing.0.1.0.nupkg" "$trial/feed/"
```

Resume at `export ChunkProcessingMode=NuGet` above. The manifest checks
integrity, not authenticity. With a trusted checkout of that exact SHA,
the producer's `GITHUB_SHA="$sha" python3.12 -B distribution/packages.py "$trial/artifact"`
also checks feed completeness. Keep the matching notices and source archive
for redistribution.

## Before changing the default

Request a verified multi-RID feed, immutable package versions, and matching
storage packages from ChunkProcessing. Test each supported platform with
the actual application and storage providers. Once validated, reference
`ChunkProcessing.Zarr` by default and opt into `ChunkProcessing.Tiff` and
`ChunkProcessing.Hdf5` as needed, **disabling the corresponding manual copies**
in package mode. Keep Zarr.NET. For a public release use the approved
NuGet source and exact released version instead of the temporary feed,
repeat the deployment checks and only then consider changing the default.
