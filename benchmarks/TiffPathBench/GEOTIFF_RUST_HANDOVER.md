# Agent assignment: direct TIFF reads into caller-owned memory

Work in the **geotiff-rust** checkout. Implement and measure a small,
upstreamable extension to `tiff-reader` for streaming scientific images.
The first deliverable is a safe, file-backed, direct read of uncompressed
scalar TIFF strips into a borrowed destination. Proceed through tests,
implementation, benchmarks and documentation, not just a design proposal.

## Scope and preparation

- Inspect Git status, revision, remotes, repository instructions, README,
  Cargo workspace, CI and existing tests first. The checkout at handover
  was `main` at `c906b870`, version 0.11.1. Record any differences. Preserve
  all existing work. Do not commit, push, publish or open a PR.
- Only modify geotiff-rust. All neighbouring repositories are read-only,
  including build artifacts. Read the current working tree, not just Git HEAD.
  In `../stackProcessing/benchmarks/TiffPathBench/` read `README.md`,
  `rust/src/lib.rs`, `Readers.fs` and `test_probe.py`. Also consult
  `../stackProcessing/notes/NativeTiffLowLevelNotes.md` and, if available,
  `../ChunkProcessing/notes/tiff-reader-probe.zip`. Run external fixtures
  only from a temporary copy. Do not require sibling checkouts in tests or CI.
- Preserve upstream MIT OR Apache-2.0 licensing, MSRV, public APIs and
  default behavior. Avoid new dependencies, unsafe code, unrelated formatting
  and StackProcessing-specific abstractions. No FFI, .NET bindings, writer
  changes, new TIFF dialects or changes to StackProcessing in this task.

## Why

StackProcessing owns pooled byte buffers, traversal order, chunk grouping,
scheduling and lifetimes. The reader should synchronously fill one borrowed
plane, possibly a subspan of a larger allocation, and retain no pointer to it.
No whole-volume materialization, mandatory mmap or extra worker pool.

On Apple M1, stock file-backed tiff-reader beat BitMiracle by 2.05x on
512^3 UInt16 and 1.50x on 1024^3 UInt16, but was roughly tied on 1024^3
Float32. It still returned a full Vec that our adapter copied. A separate
mapped reader had much higher multipage peak RSS. The goal is to remove
avoidable allocations and copies, not to assume a speedup.

Trace `tiff-reader/src/{lib,source,strip,block_decode,cache}.rs`.
Today `read_image_bytes` builds an output Vec, the strip path assembles
decoded blocks, and `FileSource::read_exact_at` allocates its own Vec.
The underlying `read_file_exact_at` already accepts a mutable slice.
Changing only the outer return type is insufficient.

## Order of work

1. Write a short specification in this checkout before implementation.
   Define eligibility, output layout, errors, cache semantics, resource
   limits and what is allowed to allocate. Record a stock baseline.
2. Add failing tests for the contract and fast-path selection. Keep the
   old API as a reference. Do not weaken existing tests.
3. Implement the direct path, rerun tests and correct implementation
   errors first. Benchmark before extending scope.
4. Evaluate compressed strips separately. If practical, allow decoding
   directly into destination ranges with bounded reusable scratch. Otherwise
   document remaining copies, codec constraints and a proposed follow-up.
   Do not delay the uncompressed result for a general decoder rewrite.

## Proposed contract

```rust
// TiffFile: same native-endian, interleaved storage samples as read_image_bytes.
pub fn read_image_bytes_into(&self, ifd_index: usize, dst: &mut [u8]) -> Result<()>;

// TiffSource: provide a default so existing external implementations compile.
fn read_exact_at_into(&self, offset: u64, dst: &mut [u8]) -> Result<()>;
```

Use the crate's error conventions. The trait default may adapt the existing
allocating method with length checks; override it for FileSource using the
existing checked positional read. Avoid mutual recursion. Prefer reusing
existing layout, strip validation and decode helpers over a second parser.

- Require the exact active byte length, checked before pixel I/O. Reject
  invalid indices, overflow and incorrect lengths without modifying the
  destination. Document that a later I/O error may leave partial output.
  Preserve parsing and decode budgets even when no output Vec is allocated.
- Start with full-page, uncompressed, native-endian, byte-aligned, single
  channel, stripped images needing no transformations. Cover single and
  multiple strips, nonadjacent file offsets and a short final strip.
  Read directly into the correct destination ranges. No pixel-sized
  temporary, decoded block cache insertion or extra pixel copy on this path
  in streaming mode. Small metadata allocations are separate; measure them.
- Use existing options to disable the block cache for sequential trials.
  Keep defaults unchanged. Explain when the direct path bypasses caching.
  Use the serial build for the StackProcessing comparison.
- Preserve the semantics of every other supported layout via existing
  decoding where necessary. Check byte order, predictors, fill order,
  sparse blocks, packed samples, compression, tiles and planar layouts.
  Do not reinterpret storage samples as display pixels. Do not retry
  corruption or failed reads as unsupported-layout fallback. Identify
  allocating fallbacks explicitly in docs and benchmark results.

## Acceptance and evidence

- Compare exact bytes with the old API and independent known values.
  Cover classic TIFF/BigTIFF, both byte orders, signed/unsigned 8/16/32-bit
  and Float32/64, NaN payloads, signed zero, multiple pages, non-square
  images, singleton axes and offset subspans with guard bytes. Test invalid
  lengths, truncated strips, invalid offsets/counts and budget violations.
  Consider the upstream interoperability corpus and optional reference
  tests; distinguish skipped fixtures from passes.
- Prove direct dispatch using a test source that distinguishes metadata
  reads, allocating payload reads and destination reads. Check destination
  addresses or equivalent evidence. Measure heap allocations separately:
  output equality and RSS alone cannot prove absence of copies.
- Run existing reader tests with default and disabled default features,
  relevant workspace tests, formatting and Clippy. Report exact commands,
  failures, unavailable platforms and skipped checks.
- Compare stock allocating read, stock read plus copy into a reused buffer,
  and direct read into that same-sized reused buffer. Hold cache and
  threading settings constant, and separate open/index from steady-state
  reads. Include UInt8, UInt16 and Float32, small and large planes,
  one-file-per-plane and multipage, single and multiple strips. Include
  the 1024^3 Float32 case if practical. Verify complete output outside
  timing. Report first call, warm medians, throughput, allocations, extra
  copied bytes, peak RSS and live workspace versus depth. Do not claim
  end-to-end improvements from a Rust-only benchmark.
- Finish with a concise handover including changed files, reproducible
  results, exact API and feature flags, unsupported fast paths, and how
  the StackProcessing agent can benchmark this checkout as a fourth
  candidate without losing the stock baseline. Recommend whether to
  propose the change upstream. Leave integration to StackProcessing.
