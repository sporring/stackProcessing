# Agent assignment: TIFF and BigTIFF I/O for qim3d and StackProcessing

Work in **ChunkProcessing**. Implement a shared Rust TIFF reader and writer
with **Python and .NET bindings in the same assignment**. Both consumers
are acceptance targets. A Rust-only proof, a .NET-only wrapper or a Python
path delegating the work to tifffile is not completion. Proceed through
specification, failing tests, implementation, verification, benchmarks
and a handover to each consumer.

## Preparation and boundaries

Read AGENTS.md, README.md, DESIGN.md (especially bounded I/O), the
inventory, review, roadmap, binding and scalar specifications, benchmark
guide and existing adapters. Record revisions and working-tree status.
Preserve existing edits. Work only here. All neighbouring repositories
are read-only, including their build outputs, fixtures and caches. Use
their current working trees, not just HEAD. Do not commit, push, publish
or open a PR. Do not change either consumer's defaults.

Inspect these references before designing the API:

- `../geotiff-rust/docs/read-image-into.md`, `tiff-reader/src/`,
  `tiff-writer/src/{writer,builder}.rs`, tests and licenses. The tested
  checkout at handover was `b848415f6ebded13c277c4b4c5800f55c718eb14`.
  It exposes `read_image_bytes_into`; the stock registry release with
  the same 0.11.1 version does not. Verify the actual source selected.
- `../stackProcessing/benchmarks/TiffPathBench/`: READ_INTO.md,
  rust/src/lib.rs, Readers.fs, fixtures and measurements. Read
  `../stackProcessing/src/StackProcessing.Core/StackIO.fs`,
  `../stackProcessing/notes/NativeTiffLowLevelNotes.md` and relevant tests.
- `../qim3d/qim3d/io/{_loading,_saving}.py`, especially load_tiff,
  load_tiff_stack, save_tiff and save_tiff_stack, public wrappers,
  `tests/io/test_load.py` and `tests/io/test_save.py`. Check actual
  shape, dtype, metadata, compression and memmap behavior.
- `notes/tiff-reader-probe.zip` in ChunkProcessing. Its 240 cases are
  codec evidence, not proof of binding or writer compatibility.

Use the fork's reader and evaluate its existing tiff-writer, not a new
TIFF parser or a new custom C++ library. Keep format-specific dependencies
isolated from the numerical core. Use a reproducible dependency strategy:
the local fork may not yet be published or pushed. Do not assume a remote
revision exists, hardcode absolute paths, globally patch crates.io or break
ordinary builds without sibling checkouts. If necessary use a separate
opt-in integration workspace or documented staging step with local overrides
and an explicit route to upstream releases. Keep routine CI self-contained.
Document provenance, features, transitive codec dependencies and notices.
Preserve MPL-2.0 and upstream MIT OR Apache-2.0 terms.

## Division of responsibility

ChunkProcessing now owns **one-file TIFF format operations**: inspection,
validated page access, decoding, encoding, finalization and native errors.
It may expose thin bulk operations on explicit lists or ranges. It must
not decide which files belong to a dataset, their order, memory budgets,
worker counts, prefetching, or when to retain or release client storage.

- **qim3d** owns Python-level policy, series selection, axis interpretation,
  stack filtering/sorting, filenames, overwrite rules, return types,
  metadata conventions, warnings and compatibility fallback.
- **StackProcessing** owns the DSL, discovery, file naming, chunk pool,
  reference counts, indices, source depth, scheduling, windowing,
  cancellation, job cleanup, optimizer and cost models.

One implementation must work for a single plane, a contiguous resident
volume, a singleton list and a sequence of independently allocated planes
or thick chunks, including a partial final chunk. Compose the same page
operations in both bindings. Do not require a contiguous volume or a list
of every destination to stream. No hidden scheduler or per-pixel interop.

## Specify first

Write the operation spec before implementation. Define exact Rust, private
C ABI, Python and .NET signatures, examples, ownership, feature selection,
error categories, storage layout, metadata support, and scratch bounds.
Use existing naming conventions; the following is a starting shape:

```text
reader = open_read(path)
reader.page_count
reader.page_info(index) -> PageInfo
reader.read_page_into(index, expected_layout, mutable_active_bytes)
reader.close()

writer = create(path, file_options)
writer.write_page(page_info, immutable_active_bytes)
writer.finish() -> finalized file information
writer.abort() / close without finish -> release without reporting success
```

- Reuse open handles for multipage files. Provide cheap inspection without
  decoding pixels. Return checked dimensions, physical page count, sample
  format, bit depth, channel count, photometric and planar layout, byte
  order, compression, orientation, strip/tile geometry, TIFF variant and
  available resolution/spacing and description metadata. Distinguish
  absent or unsupported metadata from defaults. Do not silently flatten
  series, pyramids, time, channels or logical ImageJ planes into Z.
- Prioritize scalar UInt8/Int8/UInt16/Int16/UInt32/Int32/Float32/Float64,
  2D and homogeneous multipage 3D, classic TIFF and BigTIFF, single and
  multiple strips, both byte orders, uncompressed and lossless Deflate.
  Exercise the fork's native direct path first. Next cover LZW, PackBits,
  tiled reads, packed RGB8 and StackProcessing's two interleaved floating
  samples for complex data where semantics permit. Document unsupported
  combinations per operation; don't assume writer support from the reader.
  Check 64-bit integer and Boolean client needs separately; never cast to
  fit. Keep format expansion secondary to working read/write in both clients.
- Use native-endian stored samples, X fastest, explicit dtype and layout.
  Preserve exact bits, including signed zeros and NaN payloads, with no
  display scaling, channel swaps, implicit conversion or axis guessing.
  Check dimension products, offsets, actual byte lengths, aliasing,
  writability, index and decode limits before access. Document partial
  writes to destinations on late errors. Discard failed output.
- Synchronous borrow only. Never retain client pointers after return.
  Disable the decoded block cache for streaming (both limits zero), avoid
  mmap as a requirement and disable nested parallel decoding. Use
  `read_image_bytes_into`, not a returned Vec followed by a copy. Distinguish
  direct strips, decoded strip workspace and tiled full-page fallback.
  Reject or expose a path exceeding the caller's memory constraints.
- Stream lossless writes from borrowed input. Inspect `write_block_raw`:
  bypass the encoder only for fully validated bytes already in the exact
  on-disk representation (e.g. uncompressed native-order strips without
  prediction). Use the proper encoder for transformations and compression.
  Prefer bounded strip scratch. No whole-volume staging, backpatching
  through a memory-resident file, or mutation of the input. Verify automatic
  or explicit BigTIFF selection, Classic overflow and errors at finish.
  Report IFD/block metadata growth with page count separately from live
  pixel memory. Do not claim constant total memory without evidence.
- Define handle lifetime, concurrency, error propagation, Unicode path
  handling, exclusive creation and safe failure cleanup. Never truncate
  existing files implicitly. Surface flush/finalization failures. No
  panic across FFI, leaked handles, silent retries or fallback after an
  I/O error. Make unsupported cases identifiable before dispatch.

## Python acceptance: qim3d

Provide a context-managed reader and writer plus convenient 2D and 3D
NumPy calls, e.g. `read_tiff(path, out=None)`, `read_page_into(i, out)`,
`write_tiff(path, array, ...)` and `write_page(array)`. Expose a way to
fill an ordered stack of explicit paths into a final array and write
slices to explicit destinations using the same operations. A thin Python
loop is fine if measured. Keep file selection policy out of Rust.

- Eager reads should allocate only the final ndarray once. Preserve
  (Y,X) versus (Z,Y,X), including singleton cases. A supplied writable
  ndarray or np.memmap must be filled in place and returned unchanged
  by identity. No hidden ascontiguousarray, stack, transpose or dtype cast.
- Distinguish a direct file-backed virtual stack from a decoded stack
  written to a caller-owned memmap. Never silently turn virtual_stack=True
  into an eager read. Specify when qim3d must retain tifffile.memmap or
  tifffile's series-aware reader. Do not expose a dangling mapped view.
- Test qim3d's contains matching, lexical order, basename/zero padding,
  replace policy, compression=True and sliced_dim 0, 1 and 2 through
  consumer-shaped tests. For non-contiguous planes support a bounded
  stride-aware path or report unsupported before writing; never silently
  copy the volume. Include volumes whose final dimension is 3 or 4;
  do not infer RGB from shape alone. Keep client policy in qim3d.
  Use tifffile for independent verification, never to mask missing dispatch.

## .NET acceptance: StackProcessing

Provide idiomatic disposable reader/writer handles with safe native
ownership, page information and typed or explicitly described Span<byte>
and ReadOnlySpan<byte> calls. Show an F# example using a page-sized
subspan at a nonzero offset in a pooled thick chunk. Respect ByteLength,
not rented capacity. No intermediate managed arrays, permanent pins or
implicit packing. Support reuse of one handle for selected pages, out-of-
order reads and one-file-per-plane operation. Independent handles must
work concurrently. Verify deterministic release on early termination,
cancellation between calls and exceptions, including writer failure.

## Verification and delivery

1. Write failing tests first. Exercise all three APIs using shared
   deterministic fixtures, asymmetric dimensions, singletons, mixed page
   rejection or explicit handling, partial strips, guard regions, oversized
   buffers, invalid sizes/types, read-only destinations, truncated data,
   missing files, repeated close, early abort and incomplete output.
   Test large offsets beyond 4 GiB without allocating a dense 4 GiB volume.
2. Cross-read writes in both directions with independent tifffile and
   BitMiracle or LibTIFF references, and **Python write -> .NET read and
   .NET write -> Python read**. Compare every sample and relevant tags,
   page order and shape, not just self-round-trips. Verify actual native
   dispatch. Include real scientific fixtures where available. Keep
   optional skips explicit. Correct implementation errors before changing
   tests or specifications. Run normal workspace and binding checks.
3. Benchmark Release builds separately: read, write, copy and a simple
   read-compute-write chain for resident arrays and streaming chunks.
   Measure opening/indexing, first and warm passes, closing/finalization,
   throughput, allocations, adapter copies, per-call scratch, peak RSS
   and metadata growth. Compare against Python tifffile and the existing
   StackProcessing results only where conditions match. Include 512x512x64
   UInt16, 64/256-page volumes, Deflate, partial groups and the challenging
   1024^3 Float32 case where practical. Show memory behavior at increasing
   depth. Validate full output outside timings. No benchmarks in routine CI.
4. Update specifications, binding docs, coverage, benchmarks and notices.
   Deliver two concise adoption notes, one for qim3d and one for
   StackProcessing, with exact calls, build commands, tested support,
   fallbacks, remaining gaps, and separate readiness decisions for reading
   and writing. Report any needed geotiff-rust changes as requests only.
   Be explicit about platforms not tested. No consumer edits or publication.
