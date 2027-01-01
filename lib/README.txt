The default NuGet build uses ChunkProcessing 0.2.0 and ignores libraries
staged here. Only source development requires local libraries (numerical
API revision 11 or later). See docs/CHUNKPROCESSING_NUGET.md.

For local development with Rust/Cargo and .NET 10, set ChunkProcessingMode=Source
in the environment for preparation, restore, build, test and publish. Prepare
the matching wrapper and native libraries from the repository root:

dotnet msbuild scripts/ChunkProcessing.proj -p:WithTiff=true -p:WithHdf5=true

Preparation builds Zarr by default. TIFF and HDF5 switches are optional
in source mode. See docs/CHUNKPROCESSING_STORAGE.md.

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
