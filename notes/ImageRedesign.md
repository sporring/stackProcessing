# ChunkProcessing

*Scalable multidimensional image processing beyond RAM.*

**Design proposal · 19 December 2026 · StackProcessing and qim3d**

ChunkProcessing is a proposed independent Rust library for reading, processing and writing scientific images. The design covers images that fit in a single buffer and datasets that span petabytes. Both use the same operations on bounded regions. The plan includes Python and .NET bindings and prebuilt packages for Windows, Linux and macOS.

The project will extract reusable image operations from StackProcessing and supply a drop-in computational backend for qim3d. Start with portable Rust, retain proven C++ specializations and evaluate Futhark one operation at a time.

**The first release should prove two things.** An existing qim3d script produces the same observable result after a normal installation. A StackProcessing pipeline processes a dataset larger than RAM without allocating the entire image or copying pixels at each language boundary.

[Scope](#scope) · [Image model](#image-model) · [Compatibility](#compatibility) · [Architecture](#architecture) · [Memory](#memory) · [Execution](#execution) · [Storage](#storage) · [Porting](#porting) · [Release gates](#release-gates) · [References](#references)

## Scope

| Project | Owns | How it works with ChunkProcessing |
|---|---|---|
| ChunkProcessing | Image views, region I/O, processing, memory estimates and a bounded standalone executor | Executes on caller buffers or streams between a source and a sink. |
| StackProcessing | F# pipeline language, Studio, optimization, scheduling and pooled buffers | Supplies a window of data and a destination, then returns buffers to the pool after their last use. |
| qim3d | Python API, domain objects, visualization, machine learning and user workflows | Selects compatible native operations internally. Existing scripts keep their imports, arguments and results. |

StackProcessing and qim3d can adopt and release changes independently. Each can use the library without installing the other.

| Priority | Commitment | How to tell it works |
|---|---|---|
| 1 | Preserve existing qim3d behavior | Run unchanged user scripts and the upstream tests with the original and accelerated implementations. |
| 2 | Bound peak memory for streaming jobs | Publish an estimate before launch. Measure the complete path, including readers, queues, workspaces and writers. |
| 3 | Preserve the acquired representation | A native-endian UInt16 volume can move from decoder through a same-type operation to encoder without a full-volume cast, transpose or repack. |
| 4 | Make installation routine | Ship tested Python wheels and .NET native assets for Windows, Linux and macOS. Users need no compiler, manual linking or GPU. |
| 5 | Let kernels evolve independently | A backend can be added, compared, disabled or removed without changing user programs or file formats. |

Start with scalar UInt8, UInt16, Int32 and Float32, including explicit binary-mask conventions. Add signed camera formats, UInt32 labels, Float64, complex and multicomponent data as their consumers are ported. An unsupported native combination keeps its existing implementation.

## Image model

An **image** assigns a sample value to each point on a discrete grid. A **grid** defines where the samples lie. Two images can share a grid while storing different values, such as intensities and segmentation labels. A **volume** is a three-dimensional image. This use of *image* follows the multidimensional conventions of [ITK](https://docs.itk.org/projects/doxygen/en/latest/classitk_1_1Image.html) and [SciPy](https://docs.scipy.org/doc/scipy/tutorial/ndimage.html).

The model is N-dimensional. The initial implementation targets ranks 1 through 4. Each operation and storage adapter declares the ranks, axis choices and sample types it supports. Existing client APIs retain their own accepted inputs.

| Rank | Example | Conventional dense order | Example processing region |
|---|---|---|---|
| 1D | Line profile | `[x]` | An interval of samples |
| 2D | Microscopy image | `[y, x]` | A rectangular tile |
| 3D | Tomographic volume | `[z, y, x]` | A block or stack of planes |
| 4D | Time series of volumes | `[t, z, y, x]` | A spatial block over one or more time points |

A **region** is a rectangular selection specified by a start and extent on every axis. Use half-open index intervals `[start, start + extent)`. A **chunk** is a bounded portion of an image that can be accessed or processed as a unit. Three boundaries can differ in one job.

- A **storage chunk** is the unit a reader or writer retrieves, decompresses or updates.
- A **processing chunk** has a valid output region and may require extra input samples around it. These neighbors form the **halo**.
- A StackProcessing `Chunk<'T>` is a managed payload with its own lifetime. A window of several payloads can supply the input for one operation.

The executor maps between these boundaries within the memory budget. Changing the chunk shape must preserve the operation's specified result, including at the seams.

**Axes carry meaning.** A fourth axis may represent time, an acquisition parameter or another coordinate. A vector-valued sample may have several components at one grid point. Preserve these distinctions in the descriptor. Each adapter resolves which axes an operation processes according to the caller's API.

For example, a 3 × 3 × 3 spatial maximum on `[t, z, y, x]` has radius `[0, 1, 1, 1]`. It reads neighboring planes within one time point. A temporal maximum needs a radius along `t`. Only use the spatial interpretation when it matches the requested operation.

## Compatibility

### The qim3d user contract

Keep the existing `qim3d` package and its public Python functions. Integrate the native extension through a private adapter inside qim3d. A user who installs or upgrades qim3d should be able to keep this code verbatim.

```python
import qim3d

volume = qim3d.io.load("sample.tif")
smooth = qim3d.filters.gaussian(volume, sigma=1.5)
level = qim3d.operations.threshold(smooth, method="otsu")
objects = qim3d.segmentation.connected_components(smooth > level, connectivity=1)
qim3d.io.save("labels.tif", objects.labels)
```

This example defines compatibility for an existing, materialized workflow. Individual calls can move to Rust at different times. The existing workflow must require no new import, array class, keyword, backend switch or pipeline rewrite.

Use [qim3d 1.7.0](https://pypi.org/project/qim3d/1.7.0/) as the initial reference. Freeze the dependency versions and test supported upgrades separately. Track each public operation and supported parameter combination in a machine-readable compatibility matrix. For each row, record the reference callable, input kinds, defaults, output contract, error behavior, numerical tolerance, implementation, fallback and tests.

| Existing surface | Behavior the adapter must preserve | Porting consequence |
|---|---|---|
| `filters.gaussian(volume, sigma, dask=False, chunks="auto", **kwargs)` | Keywords forwarded to SciPy or Dask, dtype, output arguments, axes, mode and radius | Start with dense NumPy Float32 and a precisely defined subset. Keep other calls on the reference path. |
| `filters.Gaussian` and `filters.Pipeline` | Callable objects, order, user callables and saved intermediate outputs | Replace computation under the function. Fusion must preserve observable intermediates and rounding. |
| `filters.sobel(vol, dask=False)` | Magnitude over the applicable axes and existing dtype arithmetic | A single-axis Sobel benchmark does not establish parity. |
| `filters.median`, `minimum`, `maximum` | Size versus footprint, origin, border modes and validation errors | Test even and asymmetric footprints, including invalid calls. |
| `morphology.dilate` and related operations | Grayscale morphology with the requested kernel | Binary six-neighbor morphology is a separate operation. |
| `operations.threshold` | Returns a Python float. Respect the method, subsampling and constant-volume error. | Separate threshold estimation from applying a threshold to produce a mask. |
| `segmentation.connected_components` | A `ConnectedComponents` object with compatible labels, indexing, sizes and methods | Keep the Python object. Reconcile cross-block labels and reproduce observable numbering before enabling native dispatch. |
| `io.load` and `io.save` | Paths, metadata tuples, virtual stacks, dimension order, overwrite rules, progress and warnings | Keep existing readers and writers until the corresponding native path passes all relevant tests. |

**Dispatch rule.** Validate as the current function does. Select the accelerated path only when the entire request is supported. Preserve legacy behavior for unsupported parameter combinations, subclasses, nonstandard strides or specialized objects. Decide before allocating or modifying the destination. Propagate real I/O, allocation and execution errors with the established Python semantics. Retrying after a partial write risks corrupting results.

Keep an internal reference-only switch for CI and emergency rollback. Tests must also assert that intended native calls actually reach the native backend. A suite that always falls back can otherwise pass without exercising the port.

**Large-result limit.** A function that promises an eager NumPy array still owes the caller that array. Tiling can bound scratch memory but cannot eliminate the result. In 1.7.0 the Gaussian Dask path calls `.compute()`. Preserve that behavior. Use existing virtual or destination-based interfaces where supported. Add a separately named source-to-sink API for workflows whose output exceeds RAM, subject to qim3d maintainer approval. Never silently substitute a lazy proxy or temporary disk file.

### The StackProcessing contract

Keep the existing `Chunk<'T>` payload and stage signatures during migration. The public starting point is the current [Chunk implementation](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/Chunk/Chunk.fs). Extract computation from chunk-local functions first. Keep window ownership, cost models and stage composition in F#.

1. Retain the chunk for the whole call. Validate `Size`, scalar type, offset and `ByteLength`. A pooled array's capacity may exceed the active image length.
2. Pin only while native code needs the data. Pass the pointer and validated descriptor. Keep the existing typed `Span<'T>` view for managed paths.
3. Prefer writing directly into another rented chunk. Preserve its index, source depth and the valid region. Return buffers to the pool exactly once after every consumer has finished, including cancellation and failure.
4. For a list of independent planes, borrow a bounded table of plane addresses or use a rolling window. For a thick contiguous chunk, use a single view. A list of pointers cannot masquerade as one dense 3D allocation.
5. For an asynchronous device job, use owned memory or a retained lease with an explicit completion event. A scoped pin must never expire while native work can still access it.

A native-backed chunk can be added later for outputs owned by Futhark or another runtime. First audit code that indexes `Bytes` directly. A native pointer cannot implement the managed `byte[]` contract by itself.

### Keep defaults in the adapters

A shared kernel must be able to express different scientific conventions. For example, [StackProcessing's default Gaussian helper](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackConvolve.fs#L892) uses `max(1, ceil(3 × sigma))`. The usual qim3d NumPy path delegates to [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html), whose default truncation is four sigma. At sigma 2 these paths require 6 and 8 neighboring samples per side respectively. Preserve explicit radii and resolve each client's rounding, pass order, boundary and intermediate dtype rules before querying memory or launching a kernel.

Likewise, StackProcessing's `thresholdBinary` uses `>=` and byte-valued output, while qim3d's `filters.Threshold` applies `>`. Equality at the threshold is a required test case.

## Architecture

### Independent project and packages

Use `chunkProcessing` for the repository, `chunkprocessing` for the Rust crate and Python distribution, and `ChunkProcessing` for the .NET package and namespace. These are proposed identifiers. Existing qim3d users continue to `import qim3d`.

Keep the image model and processing contracts in this project. The published [`chunknd` source archive](https://static.crates.io/crates/chunknd/chunknd-0.0.1-placeholder.crate) at `0.0.1-placeholder` contains a test stub and exposes no storage traits to implement. ChunkProcessing can proceed independently. If a compatible Rust storage interface emerges, implement it through an adapter. If users need N5 support, evaluate [rust-n5](https://github.com/aschampion/rust-n5) as a format adapter behind the same region I/O interface. Neither project is a prerequisite for the first release.

### Call paths

```mermaid
flowchart TD
    Q["Existing qim3d functions and objects"] --> P["Private Python adapter · PyO3 and NumPy"]
    S["StackProcessing stages and windows"] --> N[".NET binding · P/Invoke"]
    P --> R["ChunkProcessing · Rust"]
    N --> C["Versioned C ABI"]
    C --> R
    R --> I["Region readers and writers"]
    R --> M["Buffer ownership and memory estimates"]
    R --> K["Kernel selection and execution"]
    K --> A["Portable Rust CPU"]
    K --> B["Selected C++ kernels"]
    K --> F["Optional Futhark CPU or GPU"]
```

Use one Rust implementation of validation, resource queries and execution. PyO3 calls it directly. The .NET binding uses a small C ABI. Both bindings run the same fixtures. Keep Rust generics, C++ classes, F# lists, Python objects and Futhark contexts private to their respective layers.

| Proposed repository area | Responsibility |
|---|---|
| `crates/chunkprocessing/` | Image descriptors, views, owned buffers, operation contracts, validation and CPU reference kernels |
| `crates/chunkprocessing-io/` | Region sources, sinks, storage capabilities, metadata and codecs |
| `crates/chunkprocessing-ffi/` | Versioned C header, opaque handles, status codes, diagnostics and release functions |
| `bindings/python/` | NumPy exchange, ownership, internal qim3d adapter tests and wheel builds |
| `bindings/dotnet/` | Typed .NET wrappers, scoped pinning, safe handles, F# integration tests and NuGet packaging |
| `backends/cpp/`, `backends/futhark/` | Optional implementations behind the same operation contract |
| `tests/`, `benchmarks/` | Shared fixtures, reference outputs, memory traces, packaging tests and performance history |

Start with these responsibilities as modules where practical. Split crates when dependencies, packaging or build isolation justify it.

## Memory

### One buffer contract

| Object | Purpose |
|---|---|
| `ImageDescription` | Rank, 64-bit extents, axis names and roles, scalar type, components, spacing, origin, direction, units and optional metadata |
| `ImageView` and `ImageViewMut` | Borrowed data, active byte range, logical offset, signed byte strides, alignment, memory location and access permissions |
| `ImageBuffer` | Owned storage with an allocator-specific release action, logical length, reserved capacity and lifetime |
| `ImageSource` and `ImageSink` | Read or write a region of a potentially much larger dataset |
| `ExecutionContext` | Host and device budgets, worker allowance, workspace, cancellation, backend policy and diagnostics |

Use native-endian scalar values in computational buffers. Describe each view with its actual rank, shape and byte strides. The dense examples above use X as the fastest spatial axis. Translate StackProcessing's `(width, height, depth)` metadata to `(depth, height, width)` without moving pixels. Preserve singleton axes, including the distinction between `[y, x]` and `[1, y, x]`. Describe planar and interleaved components explicitly. Keep spatial transforms independent of array indexing.

Pass the rank and bounded arrays of extents and strides across the C ABI. A region has the same rank as its image. Validate each axis and calculate the reachable byte range with checked arithmetic before borrowing storage. Keep global index coordinates separate from local buffer offsets so a small window can address a region far into a large dataset.

Use fixed-width C integers for pixel values, dimensions and offsets, signed 64-bit strides, and an ABI version and descriptor size. Distinguish F# `float32` from `float`, which is double precision. Specify mask values, complex layout and units. Avoid C `long`, implicit Boolean marshalling and language-specific structure layouts in the ABI.

Check products, offsets, address ranges, alignment, overlap, lifetime and write permissions before constructing native views. Handle zero extents deliberately. A full image may exceed the addressable size of a managed array. StackProcessing's current chunk byte length must fit an `Int32`. Reject an oversized individual request or tile it before allocation. Include pooled capacity when budgeting resident storage.

### Binding boundaries

Keep the first C ABI small. A .NET wrapper should make a single native call per region, with no per-sample callback or marshalled copy of a managed object graph.

| Proposed interface | Lifetime and error contract |
|---|---|
| `chunkprocessing_v1_query` | Read descriptors and parameters only. Return capabilities, region dependencies and the workspace bound before borrowing pixel data. |
| `chunkprocessing_v1_execute_into` | Borrow validated input and exclusive output for the call. Complete all accesses before returning. Mark a failed destination invalid. |
| `chunkprocessing_v1_execute_owned` | Return a handle whose value keeps storage and any required runtime alive. |
| `chunkprocessing_v1_view` and `chunkprocessing_v1_release` | A host view is valid only while its owner is retained. Release exactly once per acquired handle. Never expose a device handle as a CPU pointer. |

Use an explicit calling convention, integer status codes and a defined UTF-8 diagnostic buffer. Test descriptor sizes, offsets and signedness on every target. Keep the synchronous contract first. Add asynchronous operations only with a separate completion and cancellation contract.

### Three ways to return results

1. **Caller-owned destination.** Prefer `execute_into` for pooled F# output, a writable NumPy destination or a codec's destination buffer. Reject unsupported aliasing before writing.
2. **Backend-owned result.** Return an opaque owner and a view when a backend supplies the allocation. A Python base object or .NET safe handle keeps it alive. Release through the allocating runtime, including any context dependencies.
3. **Bounded staging.** When layout, byte order, device or codec constraints require another buffer, reserve and report the cost per block. Preserve the original caller's data. Do not silently duplicate the volume.

A NumPy view with native dtype, supported strides and sufficient alignment can be borrowed. Validate writability separately for output. Release the GIL for suitable long-running native work only after securing owners and ruling out unsafe concurrent mutation. Never retain a temporary borrowed pointer after return.

## Execution

### Query before allocation

Expose the same planning information to .NET, Python and the standalone region executor. The following signatures illustrate the proposed internal Rust interface. Public qim3d signatures stay unchanged.

```rust
pub trait Kernel {
    fn requirements(
        &self, input: &ImageDescription, region: &Region, limits: &Limits,
    ) -> Result<Requirements, ImageError>;

    fn execute_into(
        &self, input: ImageView<'_>, output: ImageViewMut<'_>,
        region: &Region, context: &mut ExecutionContext,
    ) -> Result<(), ImageError>;
}
```

A query describes the valid output region, selected axes, input region including per-axis asymmetric halos, supported layouts and types, output type, boundary rules, in-place restrictions, scratch bytes per worker, persistent host and device memory, staging bytes, concurrency and any required passes. Distinguish conservative bounds from empirical estimates. Under a strict memory limit, use a backend with a defensible bound or decline before allocating. Account for runtime-owned results even when a caller-supplied destination is requested.

**One scheduler owns each job.** StackProcessing owns its stage graph, window retention, worker count and cost model. In that case the library executes the supplied region within a worker allowance. When Dask schedules blocks, avoid nested thread pools and duplicated halo handling. For standalone file-to-file execution, Rust runs a bounded queue of reads, processing and writes. Slow writers apply backpressure. Stop issuing work on cancellation, drain or safely cancel outstanding jobs, then release leases.

| Operation class | Execution strategy | Required test |
|---|---|---|
| Pointwise | Independent blocks, optional alias-safe in-place execution | Exact values at thresholds and chunk edges |
| Neighborhood | Read overlapping input, execute, crop to the valid interior and write each output sample once | Match a full-image result across seams and partial end blocks |
| Global reduction | Merge block summaries under a defined accuracy and ordering policy | Histogram counts and derived thresholds match the reference |
| Multi-pass | Compute global parameters, then revisit the source or a bounded temporary store | Verify additional reads, temporary space and cleanup |
| Global topology | Label blocks, reconcile boundary equivalences across the chosen connectivity, then remap | Components spanning faces, edges and corners have correct public labels |
| Whole-domain transform | Use a validated out-of-core implementation or explicitly require sufficient memory | Reject infeasible work before reading the entire image |

Internal block edges use real neighboring data. Apply the requested border policy only at the physical image boundary. For a chain of local operations, propagate the requested output region backwards through each operation. Account for the combined halo, intermediate rounding and saved pipeline outputs before fusing stages.

### Worked memory budget

An 8192³ UInt16 dataset occupies **1 TiB**. A streaming job may process it on a much smaller machine. The following is an illustrative budget for a Float32 filter stage, independent of the dataset's storage type. A deliberate UInt16-to-Float32 conversion, if requested, belongs in the plan. A same-type workflow should preserve UInt16.

| Live allocation | Calculation | MiB |
|---|---|---:|
| One expanded Float32 input | 264 × 264 × 72 × 4 bytes, for a 256 × 256 × 64 core and radius 4 | 19.14 |
| Two expanded scratch buffers | 2 × expanded input | 38.29 |
| One valid Float32 output | 256 × 256 × 64 × 4 bytes | 16.00 |
| One active block | Sum of the three rows | 73.43 |
| Four concurrent blocks | Four independent sets of live buffers | 293.71 |
| Example shared allowance | Codec workspace, queues, caches and runtime | 128.00 |
| **Estimated peak** | Four blocks plus shared allowance | **421.71** |

A 512 MiB allowance leaves about 90 MiB of headroom under these assumptions. The scheduler must check actual buffer capacities, retained input and output, per-worker codec state and prefetch depth. Count each allocation once while it is live. Include overlapping branch lifetimes. Shrink the region or reduce concurrency when the estimate is too high. Track device memory separately and account for shared physical memory on unified-memory systems.

This estimate is a planning example. A time series of 1,024 such UInt16 volumes contains **1 PiB** of uncompressed samples. A spatial filter that handles one time point at a time can reuse the same block buffers throughout. A temporal filter must also budget for neighboring frames. Iterate over region coordinates on demand and bound metadata caches so the executor never needs a list of every chunk.

Prove bounded behavior by increasing depth and then frame count at fixed block size and worker count. Live bytes should plateau after warm-up for a local filter. Measure process RSS separately from active allocations, pool reservations and filesystem caching.

## Storage

Make region I/O part of the shared library. Keep codecs behind a storage interface so existing StackProcessing and qim3d readers can be used during migration.

| Proposed operation | Contract |
|---|---|
| `describe()` | Obtain shape, axes, scalar type, byte order, physical metadata, chunk geometry and access capabilities without reading all pixels. |
| `read_into(region, destination)` | Decode into the supplied compatible block. Report any required temporary storage. |
| `write_from(region, source)` | Encode the supplied valid region. Respect partial-block and overwrite semantics. |
| `finish()` and `abort()` | Commit metadata and publish completed outputs, or clean up incomplete results according to the store's capabilities. |

**First formats.** Start with raw binary for verification, TIFF and BigTIFF for stacks, and Zarr for chunked N-dimensional images. Evaluate [`zarrs`](https://docs.rs/zarrs/latest/zarrs/array/struct.Array.html) for the Rust Zarr adapter. Measure decoded bytes, temporary allocations and partial writes with representative chunk shapes. Add HDF5, OME metadata, PNG and JPEG according to the compatibility inventory. Reuse maintained codecs. Evaluate licensing, binary distribution, security updates, thread safety, and the ability to decode directly into caller memory. No format needs a new implementation in Futhark.

- **Raw.** Require shape, dtype, byte order, axis order and offset. Check offsets against the file length. Memory-map only when layout, lifetime and access semantics permit.
- **TIFF.** Read strips or tiles into their correct position where possible. Group successive pages into a thick chunk for Z operations. Preserve sample format, photometric interpretation, spacing, channel layout and page order. Use BigTIFF when file offsets require it.
- **Zarr and HDF5.** Align reads and writes to storage chunks where practical. Bound decompression caches and read amplification. Coordinate overlapping partial writes to a compressed chunk. Preserve fill values, dataset paths, axes and relevant attributes.
- **Byte order.** Normalize multibyte values once, preferably during decode. Respect the destination format on write. Avoid swapping twice when the codec already returns native values. Check externally supplied NumPy arrays and mapped data as well as files. Reinterpreting bytes through a span does not swap them.

A zero-copy language boundary means that compatible pixel buffers are borrowed. Decoding, a mathematically required output, compression, planar conversion or transfer to a discrete GPU may still need memory. Record bytes copied, converted, decoded and transferred separately.

## Porting

### Extracting StackProcessing image operations

Treat `StackProcessing/Image` as the set of reusable image operations currently implemented across the F# stages and native helpers. Inventory each stage and separate its numerical work from window selection, pooling, scheduling and user-facing defaults. Move the reusable operation into ChunkProcessing. Keep the existing F# entry point as a wrapper and compare it with the original implementation before switching callers.

For each port, record the operation's supported ranks, axes, layouts, output type, boundary rules and memory requirements. Match the corresponding qim3d operation where its semantics permit. A shared implementation can serve both clients even when their defaults differ.

### Implementation policy

**Rust first.** Maintain a portable CPU path on all supported platforms. Use explicit output and workspace contracts from the first operation. Preserve efficient managed stages when the call overhead outweighs the benefit of moving them. Use existing optimized C++ through a narrow C boundary where it wins on correctness, speed or memory. Catch C++ exceptions and Rust panics before they cross the ABI. Translate failures into stable status codes with diagnostic detail.

**Futhark ready.** Test an optional generated C library early. Keep compiler-specific types inside its adapter. Pin compiler versions, query capabilities per backend and isolate experimental raw-memory APIs. Synchronize before releasing pinned input. When Futhark owns the result, expose a leased view or include the copy to a caller buffer in the cost. Use CPU Rust when a backend cannot meet the contract. Do not depend on unreleased Windows or Metal features.

No target percentage of Futhark code is required. Retire a proven implementation only after its replacement passes both clients' tests and justifies its maintenance cost.

The provisional selection order is semantic compatibility, memory feasibility, then end-to-end time. Include initialization, layout handling, device transfer and synchronization in that time. Keep related operations resident on one device when safe. A GPU is optional. Every advertised platform must run the supported CPU operations without a GPU driver.

### Port in independently releasable steps

| Step | Work | Evidence needed to proceed |
|---|---|---|
| 0. Freeze behavior | Inventory public qim3d functions, classes and kwargs. Map StackProcessing stages, shape and ownership rules. Capture reference fixtures and current timings. | A clean baseline run, pinned versions and explicit owners for discrepancies. |
| 1. Connect the two clients | Build rank-aware views, resource queries, error handling, PyO3 and .NET bindings. Port one same-type operation such as UInt16 maximum. | Exercise ranks 1–4 in Rust. Both bindings process a non-cubic volume and write directly to caller storage. Verify addresses, unchanged input, logical length, errors and cleanup. |
| 2. Prove bounded I/O | Implement raw region I/O, then TIFF stacks and Zarr. Connect StackProcessing's existing chunk reader and writer before replacing codecs. | File-to-file job larger than the RAM limit, correct output and a measured plateau in memory use. |
| 3. Share neighborhood filters | Port separable Gaussian, box, extrema and Sobel primitives. Compare current C++ and Rust. Build one Futhark Gaussian alongside them. | Match each client's semantics at seams and boundaries. Publish cold and warm timings, memory, copies and fallback coverage. |
| 4. Expand by use | Add median, morphology, statistics, threshold estimation, threshold application and resampling. | Upstream tests pass on each enabled combination. Unported cases continue to use existing code. |
| 5. Tackle global operations | Add connected components, distance transforms, FFT and registration selectively. Retain proven implementations until alternatives meet the gates. | Test whole-volume correctness, deterministic public ordering, temporary space, cancellation and restart behavior. |
| 6. Qualify new backends | Evaluate Futhark CPU and available GPU targets per operation and platform. | A measured benefit justifies the maintenance cost. Platform packaging, correctness and memory gates remain green. |

Each step may ship while later work continues. Initially run comparisons in CI and opt-in developer builds. Enable a tested combination by default in qim3d only after its release gates pass. Keep the original route available for rollback until the supported matrix is covered. Avoid running two full implementations simultaneously on a user's large volume.

### First integration milestone

Use the **3 × 3 × 3 UInt16 maximum filter** on a 3D volume to test a complete path with predictable arithmetic. On the F# side add a distinctly named neighborhood stage. The existing `maximum` in [StackChunk.fs](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackChunk.fs#L1901) computes the pointwise maximum of two inputs and must keep that meaning.

- [ ] Capture `qim3d.filters.maximum(volume, size=3)` on the reference release. Include odd dimensions, single-slice input, extreme intensities, a seam-crossing impulse and a final partial block.
- [ ] Implement a Rust region kernel with caller-supplied output, one-voxel halo, explicit border handling and a resource query.
- [ ] Exercise the same kernel on a 1D profile, a 2D tile and a 4D time series in the Rust tests. Place an impulse in one frame and verify that spatial filtering cannot leak it into another frame. Compare different processing and storage chunk shapes.
- [ ] Invoke it from the unchanged qim3d callable and a StackProcessing window stage. Test the reference fallback on a custom footprint before claiming footprint support.
- [ ] Test raw and TIFF stack input, Zarr output and readback. Verify the logical voxel data, axes and supported metadata. Compare against a whole-image reference on a small volume.
- [ ] Scale the streamed case beyond available RAM. Show how peak use changes with block size and worker count. Verify cancellation returns pooled buffers and leaves no output presented as complete.
- [ ] Install clean CPU-only Python and .NET packages on the target systems and run the same fixtures.

## Release gates

| Area | Acceptance criteria |
|---|---|
| Python compatibility | Compare signatures, imports, defaults, accepted argument forms, dtype, shape, writeability, output identity where promised, mutation, exceptions, warnings, metadata, classes and eager or lazy behavior. Exercise unchanged notebooks and tests. |
| Image model | Verify rank, axis order, singleton axes, component layout, spatial metadata and region coordinates on 1D–4D fixtures. For each advertised combination compare whole-image and chunked execution. Verify fallback or early rejection for unsupported cases. |
| Numerical behavior | Require exact integer and mask results. Record per-operation floating tolerances and special-value rules before optimization. Test NaN, infinity, signed values, saturation, precision and border effects. For labels, check component partitions and every externally visible identifier. |
| Memory and ownership | Stress pooled buffers larger than the logical image, sliced and byte-swapped input, non-contiguous views, cancellation, concurrent calls, delayed output destruction and repeated garbage collection. Report actual staging. |
| Performance | Compare against the existing client and portable Rust on the same fixtures. Separate first-call and warm latency, memory bandwidth, throughput, full I/O, peak RSS, workspace and device transfers. Record hardware, versions, worker count and trial variation. |
| Distribution | Test installed artifacts in clean environments. Initial proposed targets are Windows x64, Linux x64 and macOS arm64. Confirm macOS x64, Linux arm64 and other required targets with both projects before enabling a required dependency. |
| Rollback | An unavailable accelerator selects a tested CPU path. A missing optional extension preserves existing qim3d behavior. A backend failure after execution starts is reported. A release can disable one faulty combination without changing the user API. |

Build platform wheels in CI with PyO3 and a wheel builder such as maturin. Include all redistributable native dependencies and notices. Keep qim3d installable on its current supported Python matrix. If using a separate binary package, add it only on covered targets with version constraints and a source-build-free installation strategy. Test `pip install qim3d` on clean machines, including a wheel-only installation check. Test imports of unrelated modules to protect lazy startup.

Publish a .NET package with runtime-specific native assets and a thin managed wrapper. Verify loading from a clean application, without a modified search path. Version the C ABI separately from Python and managed packages. Record the supported backend and codec versions with every release. Verify Windows builds by running them on Windows. Cross-linking a DLL is an intermediate check.

## References

The design is a proposal. These sources identify the initial compatibility baseline and the external behavior to verify again before a release.

- [qim3d release 1.7.0](https://pypi.org/project/qim3d/1.7.0/) and [public documentation](https://docs.qim.dk/qim3d/). The release wheel is the baseline for the Python examples and compatibility table. Record a dependency lock alongside the reference wheel before capturing expected outputs.
- [qim3d filters](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/qim3d/filters/_common_filter_methods.py), [operations](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/qim3d/operations/_common_operations_methods.py), [component objects](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/qim3d/segmentation/_connected_components.py) and [upstream tests](https://github.com/qim-center/qim3d/tree/6bebbc454d45f562ebd219231e6bccadf95a6c1c/tests) at the reviewed repository revision.
- [StackProcessing chunk ownership](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/notes/ChunkPayload.md), [streaming convolution](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/notes/ConvolutionStreamingNotes.md), [chunk stages](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackChunk.fs) and [I/O](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackIO.fs).
- [Futhark C API and memory ownership](https://futhark.readthedocs.io/en/latest/c-api.html), [multicore backend](https://futhark.readthedocs.io/en/latest/man/futhark-multicore.html), [NumPy byte order](https://numpy.org/doc/stable/user/byteswapping.html) and [.NET native interop guidance](https://learn.microsoft.com/en-us/dotnet/standard/native-interop/best-practices).
