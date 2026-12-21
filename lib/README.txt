This directory holds platform-native helper libraries used by StackProcessing.

From the repository root, prepare the required ChunkProcessing.dll and matching
chunkprocessing_ffi native library with Rust/Cargo and .NET 10:

dotnet msbuild scripts/ChunkProcessing.proj

Build the separate TIFF helper from the repository root:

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
