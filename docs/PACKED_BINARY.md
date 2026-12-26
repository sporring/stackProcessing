# Packed binary streams (source build)

Contract: explicit admission from canonical 0/1 bytes or inclusive UInt16
threshold / pair comparison. No automatic interpretation of grayscale.
The logical dimensions, index and source depth survive conversion and each
pass. Each independently pooled XY plane has height * ceil(width/64)
active native UInt64 words, low X first, zero high tail bits on every row.
Never expose excess pool capacity to a kernel. Use the existing byte route
for short chains or byte consumers unless measurement justifies conversion.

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
    >=> Packed.threshold 31001.0
    >=> Packed.openingParallel 3u 3
    >=> Packed.objectVolume 1.0 1.0 1.0
    |> drain
```

Use `Packed.pack` instead of threshold for canonical byte masks. The
threshold uses the existing ceiling and clamping rule. Pair comparisons
accept two UInt16 chunks. Logical AND, OR, XOR, NOT, difference, dilation,
erosion, opening, closing, gradient, contour and top hats operate directly
on packed masks. For a byte sink, finish with `Packed.unpack` then `write`.
Use one XY slice per stream item for morphology. An owning mask obtained
directly from a drain must be disposed once; normal stages transfer or
release it, including fork, skip, trim and ignore.

The planner currently receives a pixel count rather than row dimensions.
It conservatively budgets one word per pixel for packed payloads, the
worst case for width one. Do not equate this estimate with actual rentals;
carry row dimensions into the cost model before automating route selection.

## Storage and dimensions

StackProcessing already has one main pooled pixel owner, `Chunk<'T>`.
A slice is depth one; a thick chunk is depth greater than one. A processing
slab may instead be a window of independent chunks, e.g. connected-component
labels. Located, vector, spectral and packed wrappers describe layout,
components or logical shape. Encoded storage payloads are not pixels.
Keep the pool on the host: Rust borrows the active region synchronously.
A Rust-owned second pool would not remove the need for reference counts,
views, support calculation or memory budgeting.

First allow [offset plane descriptors](CHUNKPROCESSING_REQUIREMENTS.md#next-plane-views-and-genuine-xy-operators)
and scoped host views. A view must retain its parent until the last use;
a small view can keep an entire thick rental live. Compare that lifetime
against copying before adopting views for long-lived windows. Look first at
the complex Zarr slab assembly and compact spectral reads in StackIO.

Treat operation dimensionality independently of storage. Median already
collapses singleton *logical* axes; a separable Gaussian can skip Z.
BinaryPlan specifies 3D zero exterior at each pass. Eroding one plane
along Z can remove every pixel, unlike a true XY erosion. Request explicit
XY plans, not implicit changes based on the number of planes in a rental.
