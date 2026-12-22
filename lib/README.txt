This directory holds platform-native helper libraries used by StackProcessing.

In NuGet mode only separately prepared storage libraries belong here.
With ChunkProcessingStorageMode=NuGet even those are unnecessary.
The .NET SDK deploys package assets. See docs/CHUNKPROCESSING_NUGET.md.

For the default source build, prepare ChunkProcessing.dll and its matching
chunkprocessing_ffi native library with Rust/Cargo and .NET 10:

dotnet msbuild scripts/ChunkProcessing.proj

Default TIFF I/O uses BitMiracle.LibTiff.NET from NuGet. To prepare the
optional chunkprocessing_tiff library, use -p:WithTiff=true on the command
above. See benchmarks/TiffPathBench/CHUNKPROCESSING.md for requirements.
The preparation command builds chunkprocessing_zarr by default. To omit
it, use -p:WithZarr=false and select STACKPROCESSING_ZARR=net at runtime.
Add -p:WithHdf5=true for chunkprocessing_hdf5. See docs/CHUNKPROCESSING_STORAGE.md.

Do not ship lowlevel with StackProcessing. For historical TIFF benchmarks only, the
optional native helper can be built from the repository root:

```bash
bash lowlevel/build.sh
```

On Windows, use:

```powershell
powershell -ExecutionPolicy Bypass -File .\lowlevel\build.ps1
```

Expected helper names are:

[LINUX]
liblowlevel.so

[MACOSX]
liblowlevel.dylib

[WINDOWS]
lowlevel.dll

The helper depends on LibTIFF. On Unix install libtiff and pkg-config;
on Windows install tiff with vcpkg or provide the TIFF include and library paths.
