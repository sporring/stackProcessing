# Binary streams

In source mode, `Binary` is a distinct pooled mask, not a grayscale image.
Thresholds, range tests and comparisons produce it. Morphology, logic and
foreground volume consume it. No automatic interpretation of grayscale.
The logical dimensions, index and source depth survive conversion and each
pass. Each XY plane in an independently pooled chunk has height * ceil(width/64)
active native UInt64 words, low X first, zero high tail bits on every row.
Never expose excess pool capacity to a kernel.

StackProcessing owns stream order, workers, physical voxel scaling and
reference counts. ChunkProcessing owns the numerical plan, clipped support,
bit operations and counts. Use BinaryPlan and ApplyPackedInto per plane
with no halo assembly or intermediate byte images. Radius zero transfers
its input. Keep both sides packed through paired operations, including
white top hat. Unpack only at a byte boundary, or count directly. Results
must agree exactly with byte filters, including partial batches and physical
boundaries. Early termination, invalid input and cancellation must balance
all rentals and references.

## DSL

Build in [source mode](CHUNKPROCESSING_NUGET.md) with the matching managed
and native bindings. From `open StackProcessing`:

```fsharp
let volume =
    src
    |> read<uint16> input ".tiff"
    >=> threshold 31001.0
    >=> binaryOpening 3u
    >=> binaryClosing 5u
    >=> objectVolume 1.0 1.0 1.0
    |> drain
```

Use `toBinary` for canonical 0/1 bytes. For 0/255 images use `threshold 1.0`.
UInt16 thresholds and pair comparisons produce packed words directly.
Thresholds retain the existing ceiling and clamping rule. UInt16 ranges
covering the maximum use the direct threshold when the lower bound is
within range. Other types and ranges use the existing byte result and
pack it once. Short pipelines ending immediately in a byte sink can
therefore pay for two conversions. Byte benchmarks call StackChunk directly.

Logical AND, OR, XOR, NOT, difference, dilation,
erosion, opening, closing, gradient, contour and top hats operate directly
on packed masks. Use `fromBinary` before a byte consumer such as `write`,
`writeZarr`, connected components or marching cubes (isovalue 0.5).
This yields 0/1 bytes, not a packed file format. Studio inserts these
conversions at graph edges, including individual branches of a fork.
For a saved UInt8 Read wired directly to binary morphology or logic, Studio
emits `threshold 1.0` so both 0/1 and 0/255 files work.
Use `writeThick` for thick results rather than the slice writer. An owning mask obtained
directly from a drain must be disposed once; normal stages transfer or
release it, including fork, skip, trim and ignore.

Public NuGet 0.1.0 lacks these packed kernels. In that build `Binary` aliases
`Chunk<byte>` and the conversion stages are identities, not validators.
Supply canonical masks in either mode. The XY stages and `maskDifference`
require the new bindings. No runtime backend selection is involved.

The planner currently receives a pixel count rather than row dimensions.
It conservatively budgets one word per pixel for packed payloads, the
worst case for width one. Do not equate this estimate with actual rentals;
carry row dimensions into the cost model to tighten the bound.

## Plane contract (ChunkProcessing ceaf0e2)

In source mode scalar fixed and axis convolution, median, extrema and
byte/packed morphology accept consecutive XY owners of unequal positive
depths. Preserve one result of the same size per input, in stream order.
Keep existing location contracts (notably fixed convolution's unlocated
output). Global Z is cumulative depth, never a file index. Borrow only
active rows, including the final partial owner; a descriptor is valid
only while its parent is retained. Write to disjoint offsets of one
pooled result per owner and pass. No pixel copy to split or join planes.
Release owners only after workers join and the last halo use expires.

XY morphology explicitly projects the signed approximation through Z,
including projected diagonals and even anchors. It is not a disk. Every
plane is independent; a singleton XYZ volume still uses 3D zero exterior.
For example, `threshold 31001.0 --> binaryOpeningXY 3u`
filters each XY plane independently, while `binaryOpening 3u` uses
neighbors across Z. Both layouts also expose
XY erosion, dilation and closing. Radius zero forwards the original owner.

The scheduler groups complete input owners until it has at least one
plane per worker or reaches EOF. It waits for the last requested plane's
right halo, then workers write disjoint output offsets. A partly used
owner remains live until its final plane is outside the left halo.
The batch and halo estimates assume the declared maximum chunk size.
This does not make arbitrary downstream slice-only stages thick-aware.

## Storage and dimensions

StackProcessing already has one main pooled pixel owner, `Chunk<'T>`.
A slice is depth one; a thick chunk is depth greater than one. A processing
slab may instead be a window of independent chunks, e.g. connected-component
labels. Located, vector, spectral and packed wrappers describe layout,
components or logical shape. Encoded storage payloads are not pixels.
Keep the pool on the host: Rust borrows the active region synchronously.
A Rust-owned second pool would not remove the need for reference counts,
views, support calculation or memory budgeting.

The [offset plane descriptors](CHUNKPROCESSING_REQUIREMENTS.md#plane-views-and-xy-operators-delivered)
are scoped host views, not independent chunk handles. A view must retain its parent until the last use;
a small view can keep an entire thick rental live. Compare that lifetime
against copying before adopting views for long-lived windows. Look first at
the complex Zarr slab assembly and compact spectral reads in StackIO.

Treat operation dimensionality independently of storage. Median already
collapses singleton *logical* axes; a separable Gaussian can skip Z.
BinaryPlan specifies 3D zero exterior at each pass. Eroding one plane
along Z can remove every pixel, unlike a true XY erosion. Use explicit
XY plans, not implicit changes based on the number of planes in a rental.

## Focused regression check

Release, Apple M1, tiering disabled, prior packed driver (9ed4677 with
binary edits) versus offset driver (ceaf0e2). Two launches per build
in old/new/new/old order; median of the ten steady samples per build.
These compare the complete builds, not the scheduler in isolation.
All output replay hashes agreed. No change in peak rented capacity.

| Radius-3 opening, XY x depth | Workers | Warm ms old/new | Managed MB old/new | Peak rented bytes |
|---|---:|---:|---:|---:|
| Packed 1024² x 32 | 1 | 21.79 / 19.98 | 5.86 / 2.73 | 2752512 |
| Byte 1024² x 32 | 3 | 18.54 / 17.72 | 5.30 / 2.69 | 31457280 |
| Packed 128² x 128 | 1 | 10.16 / 6.58 | 20.84 / 10.67 | 43008 |

Use the [driver](../benchmarks/ChunkBackend/Packed/README.md) with
`packed WIDTH HEIGHT DEPTH WORKERS open 3 ROUTE 8` for each row.
These timing controls use slice inputs. Mixed-owner tests in StreamingTests
check exact results against independent planes, active lengths, bounded
ownership, and one result rental per input per pass.
