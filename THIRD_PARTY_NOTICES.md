# Third-Party Notices

This inventory records material incorporated in the StackProcessing tree and
dependencies used by its builds. A release must also carry the applicable
original license and notice files for the exact versions it redistributes,
including transitive packages, native runtimes, fonts, and codecs.

## Incorporated Material

**Gorpho and pygorpho.** The binary morphology coefficients formerly in
[`StackBinaryMorphology.fs`](src/StackProcessing.Core/StackBinaryMorphology.fs)
are now supplied by ChunkProcessing. They credit Gorpho and pygorpho
and the SCIA 2019 work of Jensen et al. on the
zonohedral approximation of spherical structuring elements. The MIT notice
below applies to the imported material and follows it when the table is copied,
including into ChunkProcessing. [Gorpho license](https://raw.githubusercontent.com/patmjen/gorpho/master/LICENSE.txt)
and [pygorpho license](https://raw.githubusercontent.com/patmjen/pygorpho/master/LICENSE.txt).

**Avalonia template.** Studio's icon matches the F# MVVM template in
Avalonia.Templates 11.3.9 byte for byte. `App.axaml`, `App.axaml.fs`,
`Program.fs`, `ViewLocator.fs`, `ViewModels/ViewModelBase.fs`,
`Views/MainWindow.axaml`, `Views/MainWindow.axaml.fs`, `app.manifest` and
`Studio.fsproj` also retain template material. The template's MIT notice is
included below. The icon is also subject to applicable trademark terms.
[Pinned template license](https://raw.githubusercontent.com/AvaloniaUI/avalonia-dotnet-templates/c0e1a19554d34abc3d72481aff92b5158c481fe9/LICENSE)
and [Avalonia trademark guidelines](https://avaloniaui.net/legal/trademark).

**SimpleITK.** The tracked [macOS C# 2.5.3 archive](lib/SimpleITK-2.5.3-CSharp-macosx-11.0-anycpu.zip)
contains upstream `LICENSE` (Apache-2.0), `NOTICE`, `Readme.md`, and managed and
native binaries. Its NOTICE credits the Insight Software Consortium (2010-2019)
and NumFOCUS (2020). Keep the original license and applicable notices with any
redistribution, including when distributing extracted libraries. Check the
exact build's bundled ITK and other libraries separately. The current core does
not reference SimpleITK. Studio compiler smoke tests still reference local
copies, and some benchmark projects reference the separate FSharpITK checkout.
[SimpleITK 2.5.3](https://github.com/SimpleITK/SimpleITK/releases/tag/v2.5.3)
and [Apache-2.0 section 4](https://www.apache.org/licenses/LICENSE-2.0).

## Algorithm References and Provenance

- The retired separable squared Euclidean distance transform in
  `lowlevel/lowlevel.cpp` at `1cec8cd0` followed the lower-envelope method of
  Felzenszwalb and Huttenlocher. The authors' downloadable C++ `dt.h` carries a
  GPL-2.0-or-later notice. The StackProcessing routine shares the structure of
  the published algorithm and reference routine, with differences in storage
  and infinity handling. The checked Git history does not establish whether the
  routine was derived from the paper or adapted from the GPL code. Review that history before reusing the old code. Current banded distance
  uses ChunkProcessing; the transform is no longer in lowlevel.
  [Paper](https://theoryofcomputing.org/articles/v008a019/) and
  [authors' code download](https://cs.brown.edu/people/pfelzens/dt/).
- The binary morphology notes describe van Herk / Gil-Werman-style line
  scans alongside the credited Gorpho coefficients. The connected-components
  code has a SAUF algorithm lineage, and the mesh code uses a tetrahedral
  decomposition. The audit found algorithm references or common constructions
  here, without identifying additional imported implementations. A reference
  identifies the method and does not establish the provenance of its code.
  [Morphology design notes](notes/StackProcessing.md).
- The tiny Studio Expecto entry point is similar to the standard Expecto
  template. Its origin could not be established from Git. It was left outside
  the MPL header pass as a precaution. The locally cached Expecto.Template
  16.0.0 declares Apache-2.0. [Upstream template](https://github.com/haf/Expecto/tree/main/Expecto.Template).

## Native and External Project Dependencies

| Component | Use and terms |
| --- | --- |
| ChunkProcessing Zarr (default scalar I/O) | `chunkprocessing_zarr` uses zarrs and native codecs. See the [Zarr dependency inventory](https://github.com/sporring/ChunkProcessing/blob/78da364/THIRD_PARTY_NOTICES.md#optional-zarr-workspace) and matching `zarr/Cargo.lock` and notices. |
| ChunkProcessing HDF5 | `chunkprocessing_hdf5` uses rust-hdf5, not a system libhdf5. Include the [matching HDF5 and codec notices](https://github.com/sporring/ChunkProcessing/blob/78da364/THIRD_PARTY_NOTICES.md#optional-hdf5-workspace), including `hdf5/licenses/`. |
| ChunkProcessing TIFF | The separate `chunkprocessing_tiff` library uses the geotiff-rust fork (tiff-core, tiff-reader and tiff-writer). See ChunkProcessing's `tiff/Cargo.lock`, `tiff/licenses/` and third-party notices when distributing this build. |
| [fast-tiff-lib 0.29.0](https://github.com/konung-yaropolk/FastTIFF) and [tiff-reader 0.11.1](https://github.com/roteiro-gis/geotiff-rust) | Benchmark-only Rust TIFF probe. Crate manifests declare MPL-2.0 and MIT OR Apache-2.0 respectively. See the [benchmark lockfile](benchmarks/TiffPathBench/rust/Cargo.lock) for transitive dependencies. |
| [ChunkProcessing](https://github.com/sporring/ChunkProcessing) | Required .NET binding and Rust native kernels, MPL-2.0. Include the matching source location, license and applicable notices from that revision, including its third-party inventory, when distributing these components. |
| ChunkProcessing FFT feature | The shared library includes RealFFT 3.5.1, RustFFT 6.4.1 and their dependencies. Include the [matching FFT dependency notices](https://github.com/sporring/ChunkProcessing/blob/14dcd12/THIRD_PARTY_NOTICES.md#optional-fft-dependencies) from the build's source revision. |
| FFTW (historical builds and optional external benchmarks) | Current `lowlevel` links only TIFF and system runtimes. Earlier builds linked `fftw3f`. The standalone C++ benchmark no longer calls FFTW directly, but an installed ITK build can still link FFTW. Check the actual libraries and applicable notices before distributing benchmark binaries. [FFTW license](https://www.fftw.org/doc/License-and-Copyright.html) and [FFTW FAQ](https://www.fftw.org/faq/section1.html). |
| LibTIFF | The optional `lowlevel` helper and benchmark shim link LibTIFF. Default TIFF I/O uses BitMiracle.LibTiff.NET (see below). Preserve the applicable Sam Leffler and Silicon Graphics notices and permission terms, the Berkeley LZW notice where applicable, and notices for codecs shipped with the chosen build. The license includes restrictions on names in publicity. [LibTIFF license](https://gitlab.com/libtiff/libtiff/-/raw/master/LICENSE.md). |
| Zarr.NET fork | A source project reference in StackProcessing.Core. The sibling checkout reviewed was `d7f500e2f192069c9bd958e0991c3088eb193466` and carries GPLv3. It references AWS SDK Core/S3 4.0.3.15/4.0.18.7 (Apache-2.0), K4os.Compression.LZ4 1.3.8, and ZstdSharp.Port 0.8.7 (MIT). Check licenses and bundled codec notices for the exact release graph. [Pinned fork](https://github.com/sporring/Zarr.NET/tree/d7f500e2f192069c9bd958e0991c3088eb193466). |
| ITK and FSharpITK | The C++ benchmark links ITK (Apache-2.0 for ITK itself) and the separate .NET comparison benchmarks reference FSharpITK and SimpleITK. The reviewed FSharpITK checkout had no tracked project license, so obtain permission or omit its artifacts from redistribution. Inspect ITK third-party modules for the actual build. [ITK license](https://github.com/InsightSoftwareConsortium/ITK/blob/main/LICENSE). |
| Toolchains and optional benchmark dependencies | Match distributed runtimes and codecs to the build. Python benchmark scripts use NumPy, SciPy, scikit-image, tifffile, Dask and Zarr-related tooling. MATLAB benchmarks require a separately licensed MATLAB installation and applicable toolboxes. These tools are dependencies of the benchmark harness, and their terms travel with any copies actually shipped. [Benchmark setup](benchmarks/README.md). |

The earlier audit's macOS build resolved FFTW 3.3.11 and LibTIFF 4.7.2. The local
LibTIFF binary links WebP, Zstandard, liblzma, libjpeg-turbo and the system
zlib. Other platforms and package builds can have a different codec set.

## Direct NuGet Dependencies

This table uses the repository's project references and available package
manifests. Restore and inventory the concrete dependency graph for each release
target, including `FSharp.Core`, the target .NET runtime if bundled, and
transitive dependencies such as SkiaSharp and its native assets. The table
records terms for the listed packages and does not substitute for their notices.

| Package | License or conditions |
| --- | --- |
| ChunkProcessing, ChunkProcessing.Tiff, ChunkProcessing.Zarr and ChunkProcessing.Hdf5 0.1.0 | All four NuGet manifests declare MPL-2.0. Default builds include all four packages. See the native component inventory above and the matching package notices. |
| FSharp.Control.AsyncSeq 4.15.0 | Apache-2.0. |
| DIKU.Graph 1.0.0 | The package points to upstream commit `c7e3306a96aa1b57487af237852653b81dfcbc28`, whose license is CC0-1.0. [Source](https://github.com/sporring/diku-graph/tree/c7e3306a96aa1b57487af237852653b81dfcbc28). |
| BitMiracle.LibTiff.NET 2.4.660 | BSD-style terms with separate upstream LibTIFF and Berkeley notices. Retain the full license supplied by Bit Miracle. [Package license](https://bitmiracle.github.io/libtiff.net/help/articles/license.html). |
| Plotly.NET 5.1.0, PureHDF 2.1.1 | MIT. Include applicable JavaScript or other artifact notices when those assets are redistributed. |
| Avalonia, Avalonia.Desktop, Avalonia.Themes.Fluent and Avalonia.Fonts.Inter 12.0.1 | MIT for the packages. Preserve the SIL Open Font License 1.1 notice for the Inter font. [Avalonia](https://github.com/AvaloniaUI/Avalonia) and [Inter license](https://github.com/rsms/inter/blob/master/LICENSE.txt). |
| NodeEditorAvalonia and NodeEditorAvalonia.Mvvm 12.0.0, PanAndZoom 12.0.0.1, Xaml.Behaviors.Avalonia and the directly referenced Xaml.Behaviors components 12.0.0 | MIT. The compatibility projects here contain type forwarders to the external packages. |
| CommunityToolkit.Mvvm 8.4.0, Microsoft.Msagl 1.1.6 | MIT. |
| TiffLibrary 0.6.65, SixLabors.ImageSharp 3.1.11 | Benchmark dependencies. TiffLibrary is MIT. ImageSharp uses the Six Labors Split License. The pinned package allows Apache-2.0 under its qualifying conditions, including use in open-source software. Verify the applicable grant for the intended use and distribution. [Six Labors terms](https://sixlabors.com/pricing/). |
| Expecto 10.x, YoloDev.Expecto.TestSdk 0.15.3, Microsoft.NET.Test.Sdk 17.14.1, coverlet.msbuild 6.0.4 | Test dependencies. Expecto is Apache-2.0. The remaining packages are MIT. Record the resolved Expecto version if distributing tests or test artifacts. |

## MIT Notices for Incorporated Material

The following standard MIT terms apply to the respective material credited here.

    Gorpho
    Copyright (c) 2019 Patrick Moeller Jensen

    pygorpho
    Copyright (c) 2020 Patrick Moeller Jensen

    Avalonia.Templates
    Copyright (c) 2023 .NET Foundation and Contributors All Rights Reserved

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
