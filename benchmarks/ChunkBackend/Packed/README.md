# Packed morphology consumer trial

The current driver exercises the [source-mode Packed DSL](../../../docs/PACKED_BINARY.md)
through ChunkProcessing's managed bindings. The original measurements below
used the test-only bits.rs bridge, since retired. Borrow each
independent plane synchronously. Logical width is separate from row pitch:
8 * ceil(width/64) bytes, low X in low bits, unused high bits zero.
Use the normal binary plan, clipped Z support, scheduler, batches and pool.
Pack once, decode once. Compare to the normal UInt8 stages with identical
inputs. Include both ends in the timings, including an optional UInt16
threshold >= 31001 using 1024 bytes of stack workspace. Also measure a
white top hat retaining its original byte branch until subtraction.

Acceptance: identical complete output bytes and order, 0/1 only; check
partial words, singleton dimensions, uneven batches and physical boundaries.
Require reference and rental balance including early exit. Measure cold,
warm, live active bytes, actual rented capacity, managed allocations and
process peak RSS. Compare one and three workers, radius-one dilation,
radius-three opening and radius-five closing. No extrapolation to other
radii, machines or storage workloads.

## Results (26 December 2026)

[Summary](../results/packed-bbe6819/summary.csv) |
[Launches](../results/packed-bbe6819/raw.jsonl) |
[Disposal tests](../results/packed-bbe6819/checks.jsonl) |
[Binding contract](../../../docs/CHUNKPROCESSING_REQUIREMENTS.md#packed-morphology-delivered-in-source)

**Prototype conclusion:** The savings survive scheduling and both conversions
for multi-pass chains. Do not force packing for short chains.

32 planes of 1024 squared pixels, byte in/out unless indicated. Times are
warm milliseconds per stack, memory is peak live ArrayPool capacity in MiB.
Speedup is the median of four paired ratios, not the ratio of the two medians.

| Operation | Workers | Byte ms | Packed ms | Speedup | Byte MiB | Packed MiB |
|---|---:|---:|---:|---:|---:|---:|
| Dilate r1 | 1 | 4.59 | 4.40 | 1.07x | 3 | 1.25 |
| Dilate r1 | 3 | 4.28 | 4.54 | 0.96x | 9 | 1.75 |
| Erode r2 | 1 | 10.72 | 5.16 | 2.08x | 5 | 1.5 |
| Open r3 | 1 | 27.80 | 9.36 | 2.97x | 14 | 2.625 |
| Open r3 | 3 | 19.56 | 8.62 | 2.23x | 30 | 4.375 |
| Close r5 | 1 | 44.74 | 13.75 | 3.23x | 22 | 3.625 |
| Close r5 | 3 | 32.62 | 13.40 | 2.49x | 45 | 6.25 |
| UInt16 threshold + open r3 | 1 | 30.02 | 11.22 | 2.67x | 15 | 3.625 |
| UInt16 threshold + open r3 | 3 | 22.85 | 11.15 | 2.06x | 30 | 5.375 |
| UInt16 threshold + close r5 | 1 | 48.61 | 16.00 | 3.07x | 23 | 4.625 |
| UInt16 threshold + close r5 | 3 | 35.04 | 15.57 | 2.28x | 45 | 7.25 |
| White top hat r3, mailbox | 1 | 30.26 | 11.15 | 2.69x | 22 | 11.5 |
| White top hat r3, mailbox | 3 | 21.68 | 10.66 | 2.18x | 51 | 28.125 |
| White top hat r3, retained | 1 | 29.05 | 11.07 | 2.59x | 21 | 10.5 |
| White top hat r3, retained | 3 | 22.52 | 10.84 | 2.03x | 51 | 26.25 |

Single-worker packed opening and closing improve less than the upstream
Rust-only 4.92x and 5.96x. These include the managed source copy, line
queues, pinning and rentals. Opening had 480 byte vs 544 packed rentals
(two conversions per slice); managed allocation 4.88 vs 4.96 MiB,
RSS 114.4 vs 103.9 MiB. Three-worker closing reduced RSS 143.1 to 116.3 MiB
but increased allocated managed bytes from 9.26 to 10.35 MiB. Pool savings
are not equal to RSS savings. Serial packed opening is already close to
parallel time with lower pressure. The short three-worker dilation ranged
from 0.88x to 1.32x. Pass count alone is insufficient to select a route.

At 1025 by 257, 32 planes, opening improved 2.01x serial and 1.40x with
three workers. Serial active peak fell from 3,687,950 to 717,801 bytes;
pool rounding gave 7 vs 1.3125 MiB. At 128 squared, depths 16, 128 and
1024, serial opening capacity stayed fixed at 224 KiB vs 42 KiB. Managed
allocations still grow with depth. For the fork retaining a byte branch,
its queue dominates packed memory. Consider keeping the original packed
until subtraction only if the binding supports exact packed difference.

### Ownership finding

The original synchronized mailbox fork passed full drain but failed early
disposal independently of packing. Taking one output left 42 chunks live
in both initial probes. The zipper started independent producers without
a downstream disposal path for queued outputs. The benchmark-only retained variant
instead holds one extra reference to each unpaired original in a FIFO,
releasing pending references on disposal. It is not a general fork fix.

After that campaign, SlimPipeline changed the shared-input fork to advance
branches independently between synchronized input and paired output.
The enumerator now owns both branches and their bounded output queues.
StackProcessing supplies cleanup callbacks for unconsumed chunk outputs.
On AsyncSeq 4.15.0, the 65 x 23 x 19 three-worker fork returned 199/199
byte-route rentals and 219/219 packed-route rentals on both early take and
cancellation. Full output hashes matched. The independent identity fork
returned its single rental immediately after one pair. Future campaigns
include both fork controls (46 launches); the timings above predate the fix.

All 44 validation launches for linear and retained routes passed both
early take and token cancellation after the first output. All 232 timed
launches balanced on full drain. Three upstream Rust tests (including
every line and guard words) and 365 solution tests passed. Each timing
process uses one separate untimed full replay for canonical 0/1 and SHA256
validation against the byte control across representations, workers and
fork strategies. Individual timed samples check counts, shape and ownership,
not per-sample hashes. Data follow the upstream textured generator including
threshold ties; fixtures repeat after 32 planes for the depth sweep.

## Managed binary integration

[Results](../results/packed-binary/summary.csv) |
[Raw measurements](../results/packed-binary/raw.jsonl) |
[Control runs](../results/packed-binary/checks.jsonl)

ChunkProcessing 9ed4677 plus working-tree binary changes, Apple M1 on AC,
Release. Fresh source build, no experimental bridge. SHA256 native
`b8a4b78700d90e6ac6a00c69323f9f52cb94bfaf2e29a1e353d321d6bb7c05f8`
matched the app-local copy. Managed DLL SHA256
`50faa93976fce40c92eab801d3cf350e80dead2f16b7ae69a5bd5af85dbe70f9`.
377 solution tests, managed spatial checks and 46 early/cancel controls
passed. All 232 timing launches matched their full replay hashes across
routes; all checked runs returned all rentals. Same size and units as above.

| Operation | Workers | Byte ms | Packed ms | Paired speedup | Byte MiB | Packed MiB |
|---|---:|---:|---:|---:|---:|---:|
| Dilate r1 | 1 | 4.96 | 17.29 | 0.29x | 3 | 1.25 |
| Erode r2 | 1 | 11.32 | 18.77 | 0.60x | 5 | 1.5 |
| Open r3 | 1 | 30.21 | 22.74 | 1.38x | 14 | 2.625 |
| Open r3 | 3 | 26.94 | 25.57 | 1.03x | 30 | 4.375 |
| Close r5 | 1 | 50.35 | 28.05 | 1.80x | 22 | 3.625 |
| Close r5 | 3 | 45.26 | 30.17 | 1.51x | 45 | 6.25 |
| UInt16 threshold + open r3 | 1 | 35.14 | 12.39 | 2.93x | 15 | 3.625 |
| UInt16 threshold + open r3 | 3 | 31.70 | 13.07 | 2.45x | 30 | 5.375 |
| White top hat r3 | 1 | 34.12 | 23.98 | 1.37x | 21 | 3.375 |
| White top hat r3 | 3 | 30.04 | 25.93 | 1.13x | 51 | 6.875 |

The new fork route retains packed originals and performs packed difference;
the retained control keeps byte originals. The fork implementation also
changed, so do not ascribe differences from the prototype to Rust alone.
Prefer threshold directly to packed when feeding long chains. Packing
canonical bytes costs noticeably more than in the prototype. The separate
strict validation scan is a candidate for profiling, not a proven cause.
Three-worker byte-to-packed opening ratios span 0.91–1.23x: no clear time
win despite lower storage. Keep the byte path for short filters.

### Reproduction

Use an isolated copy of the current ChunkProcessing working tree, including
untracked binary sources, as described in the [CPU setup](../CpuAudit/README.md).
Build its native and managed release libraries and export the source-mode
variables from that setup, substituting the snapshot location. Run from
the StackProcessing root with a fresh results directory:

```bash
b=benchmarks/ChunkBackend/Packed
d="$PWD/tmp/cpu26"
dotnet build benchmarks/ChunkBackend -c Release --artifacts-path "$d/bhost"
export CHUNK_BACKEND_HOST="$d/bhost/bin/ChunkBackend/release/ChunkBackend.dll"
python3 "$b/run.py" "$d/replay-binary"
python3 "$b/summary.py" "$d/replay-binary"
dotnet "$CHUNK_BACKEND_HOST" packed 65 23 19 3 fork 3 byte 0
dotnet "$CHUNK_BACKEND_HOST" packed 65 23 19 3 fork 3 packed 0
```

Serial campaign with tiering off and route order rotated. Each process
builds a fresh pipe per enumeration outside the timer. Includes one cold
trial, two warm-ups and five steady trials. Times and counters are medians
of per-process medians. RSS is macOS wait4 peak including runtime, fixture,
verification and pool retention. Managed is process-wide GC allocated bytes
per trial. Reserved counts only the actual capacities of live chunk arrays,
not unused cached pool buckets or native stack scratch. Raw JSON retains all trials.
