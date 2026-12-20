# StackProcessing Licensing

## Project Policy

StackProcessing is licensed under the [Mozilla Public License, version 2.0
(MPL-2.0)](../LICENSE). The file-level SPDX header identifies covered source.
First-party sample graphs and configuration formats that cannot carry a
comment use this repository notice, subject to the exceptions and provenance
questions below. Existing copyright and attribution notices stay in place.
The [third-party inventory](../THIRD_PARTY_NOTICES.md) records terms for
incorporated material and external dependencies. License metadata for a
StackProcessing package describes its first-party code. Dependency and
combined-distribution terms must be checked separately. [Mozilla MPL FAQ,
Q4 and Q27](https://www.mozilla.org/en-US/MPL/2.0/FAQ/).

The header pass covers authored F#, C#, C/C++, Python, shell, PowerShell,
MATLAB, XAML and build definitions, including samples, tests and benchmarks.
It excludes the Avalonia template-derived files, the tiny Studio Expecto entry
point of uncertain origin, and `lowlevel/lowlevel.cpp` pending provenance
review. It also excludes generated code and build outputs, including the
tracked `benchmarks/cpp-itk/build/` directory, coverage reports, benchmark
results, archives, binary assets, and data. Determine terms for any datasets,
illustrations and archival materials separately before redistribution.

## Redistribution Requirements

- **Source.** Distribute covered source and modifications to covered files
  under MPL-2.0. Inform recipients that MPL applies and how to obtain the
  license. Preserve substantive license, copyright, patent, disclaimer and
  liability notices. Retain the applicable third-party notices.
- **Executables.** Make the covered Source Code Form for the shipped build,
  including modifications, available under MPL-2.0. Tell recipients where
  to obtain it by reasonable means in a timely manner, at no more than the
  cost of distribution. Keep instructions or the source archive with each
  package or installer. Any separate executable terms must preserve
  recipients' MPL rights to that source.
- **Larger works.** MPL permits combination with separate files under other
  terms, subject to MPL compliance for covered files and the terms of
  everything else in the combination.

See [MPL-2.0 sections 1.7, 1.10 and 3.1-3.4](https://www.mozilla.org/en-US/MPL/2.0/).

## Native Libraries and GPL Combinations

The default native helper links directly to single-precision FFTW and
LibTIFF. The use of a shared library, P/Invoke, or system package installation
does not by itself settle how GPL terms apply to a distributed linked
combination. FFTW is offered under GPL-2.0-or-later or a separately obtained
license. LibTIFF has distinct attribution and name-use terms. A separate
issue is that StackProcessing.Core has a managed project reference to the
Zarr.NET fork, whose reviewed revision carries GPLv3. Review both links
when deciding the terms of an artifact that contains or depends on them.
[FFTW license](https://www.fftw.org/doc/License-and-Copyright.html),
[GNU GPL FAQ on linking](https://www.gnu.org/licenses/gpl-faq.html#GPLStaticVsDynamic),
and [Zarr.NET fork](https://github.com/sporring/Zarr.NET).

For a qualifying Larger Work, MPL section 3.3
allows eligible covered source to be distributed additionally under an
applicable GPL Secondary License. StackProcessing applies the ordinary
MPL-2.0 notice without the Exhibit B incompatibility notice. A GPL route
still requires GPL compliance for the applicable combination, including
corresponding source and notices. If the combination includes both
GPL-2.0-or-later FFTW and the reviewed GPLv3 Zarr.NET, evaluate GPLv3 for
that combination. Check every included component, the exact linking
arrangement, and how source will be delivered. A separate FFTW license
addresses FFTW only. [Mozilla MPL FAQ, Q14](https://www.mozilla.org/en-US/MPL/2.0/FAQ/#q14).

## Contributors and Earlier History

Future contributors must have authority to submit their original work under
MPL-2.0, including any employer or institutional permission that applies.
For imported material, record its original path, revision, authorship, and
license in the contribution, retain required notices, and flag incompatible
or uncertain terms for review before merging. New first-party source files
should carry the SPDX header in their own comment syntax.

The checked history at `291d7e53` showed Jon Sporring as principal author.
The audit included non-merged commits on available refs and surviving lines
on the current branch. No earlier tracked project-wide LICENSE, CLA, or
sign-off trail was found. Git records authorship evidence and does not
establish the authority to relicense every contribution. [GitHub's terms for
contributions under an existing repository license](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#6-contributions-under-repository-license).

| Contributor | Evidence and follow-up |
| --- | --- |
| Luca Cavaterra | `31b17c15` and `7ac77f95` reached the current branch. Alternate history includes `4bc9b568` and `86ed1ba7`. The SimpleITK binding project and added F# signature files are absent from the current tree. The OS-conditional build groups survive in 17 sample project files and in `src/StackProcessing/StackProcessing.fsproj`, where the groups now copy the native helper. Earlier `lib/README.txt` wording was replaced and only blank lines retain the original blame. Written confirmation from Luca or the relevant rights holder is advisable for the surviving build configuration and for any release of earlier revisions with his contributions. |
| Jeppe Klitgaard | `a0e66742` removes coverage artifacts and adds the surviving ignore pattern `tests/**/coverage.info`. The vcpkg typo fix in `8c287e64` was superseded by later edits. No surviving computational source was identified. The minimal ignore rule is a low-priority clearance question. Check it with Jeppe if obtaining a complete record of pre-license contributions. |

No surviving lines by these authors were identified in the checked
implementation files. This is a current-tree finding. The history review
cannot establish rights in prior snapshots, code brought in by another author,
or contributions outside the checked Git refs.

## Transfer to ChunkProcessing

First-party kernels with established provenance can be copied or translated
under MPL-2.0. For a port based on StackProcessing source:

1. Record the repository, exact commit, original paths or symbols, and the
   origin of any incorporated code or tables.
2. Keep the port in clearly identified files with an MPL-2.0 SPDX identifier.
   Preserve relevant original notices and distribute the modified or translated
   covered files under MPL-2.0. Apply the source-availability rules when
   distributing Rust, Python or .NET binaries that contain them.
3. Keep the Gorpho/pygorpho MIT attribution with any reused coefficient table.
   Carry forward any other applicable third-party notices. Reassess the
   dependency graph for each binding and native build. A standalone kernel
   can avoid the FFTW, LibTIFF or Zarr.NET terms by avoiding those dependencies
   and any code derived from them.
4. Hold back the distance-transform routine pending evidence of its origin.
   For an independent implementation from a paper or a behavioral
   specification, record the reference and the independent implementation
   process. Verify permission separately for any code or fixture actually
   copied.

The current host consumes ChunkProcessing for thresholding, convolution and
other kernels. Record the revision and include its corresponding notices
and source information when shipping the binding and native library.
Historical ports from `lowlevel.cpp` still need a separate provenance
review. Its distance transform was removed, not relicensed.

## Release Checks

- Record the artifact's exact source revision and build instructions. Include
  `LICENSE`, `THIRD_PARTY_NOTICES.md`, the applicable third-party license
  and notice files, and a way to obtain the corresponding source.
- Inspect the resolved NuGet graph and actual native dependencies for each
  platform. Include the .NET runtime and font/codec notices when shipped.
  The NuGet `PackageLicenseExpression` is MPL-2.0 for first-party packages.
  The pack targets include the root license and notice documents. Include the
  source location and any additional artifact-specific notices at release.
  [NuGet pack metadata](https://learn.microsoft.com/en-us/nuget/reference/msbuild-targets#pack-target).
- Resolve the FFTW and Zarr.NET distribution terms for the actual source and
  binary combinations. Confirm `lowlevel.cpp` provenance before making an
  MPL claim for that file or redistributing it on that basis. For historical copies, if the EDT code
  came from the GPL reference, restore the required attribution and honor
  its license, obtain separate permission, or replace it with an independent
  implementation.
- Obtain advisable contributor confirmations, confirm the applicable rights
  for the Studio icon and any bundled data, and omit the historical SimpleITK
  archive and generated ITK benchmark tree from default release artifacts.
  If distributing SimpleITK, retain its upstream LICENSE and NOTICE and
  inventory components included in its exact binary.

These are release checks for the current inventory. The unresolved questions
include the retired EDT's origin, surviving pre-license contributions, full artifact-level
dependency terms, and permissions for any additional external assets. See the
[developer release process](../notes/DeveloperReleaseProcess.md).
