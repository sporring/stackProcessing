// SPDX-License-Identifier: MPL-2.0
module Tests.BackendTests

open System
open Expecto
open FSharp.Control
open ChunkProcessing
open StackProcessing
module Chunk = StackCore.Chunk

let private apply (stage: Stage<'T,'U>) input =
    (stage.Build()).Apply false input

let private balanced f =
    let before = Chunk.stats()
    f ()
    let after = Chunk.stats()
    Expect.equal (after.Live,after.LiveBytes) (before.Live,before.LiveBytes) "Outstanding rentals"
    Expect.equal (after.Created-before.Created + after.IncRef-before.IncRef)
        (after.DecRef-before.DecRef) "Balanced references"

let private input w h d =
    AsyncSeq.init (int64 d) (fun z ->
        let c = Chunk.create<float32> (uint64 w, uint64 h, 1UL)
        (Chunk.span c).Fill(float32 (z+1L))
        c)

let private kernel = Array3D.create 1 1 3 1.0f

let private missing = Environment.GetEnvironmentVariable("SP_TEST_MISSING") = "1"

let private checkCalls before expected =
    Expect.equal ((KernelBackend.snapshot()).Calls - before) expected "Mandatory ChunkProcessing dispatch"

let private compareVolume (stage: Stage<Chunk<float32>,Chunk<float32>>) w h d indexed expected =
    let sources =
        Array.init d (fun z ->
            let c = Chunk.create<float32> (uint64 w,uint64 h,1UL)
                    |> Chunk.withIndex (0,0,z+10) |> Chunk.withSourceDepth 100u
            c.Bytes.AsSpan().Fill 77uy
            for i = 0 to w*h-1 do
                (Chunk.span c)[i] <- float32 ((i*13+z*11)%23-11) / 17.f
            c)
    let copies = sources |> Array.map (fun c -> Array.copy c.Bytes)
    try
        let mutable z = 0
        sources |> AsyncSeq.ofSeq |> AsyncSeq.map Chunk.incRef |> apply stage
        |> AsyncSeq.iter (fun c ->
            try
                Expect.equal (c.Size,c.ByteLength) (sources[z].Size,w*h*4) "Active plane"
                let metadata = if indexed then sources[z].Index,sources[z].SourceDepth else None,None
                Expect.equal (c.Index,c.SourceDepth) metadata "Original convolution metadata"
                for i = 0 to w*h-1 do
                    let reference = expected sources (i%w) (i/w) z
                    let actual = float ((Chunk.span c)[i])
                    if not (Double.IsFinite actual && Math.Abs(actual-reference) <= 1e-6 + 1e-6*Math.Abs reference) then
                        failtestf "z=%d i=%d got %g expected %g" z i actual reference
                z <- z+1
            finally Chunk.decRef c)
        |> Async.RunSynchronously
        Expect.equal z d "All planes, including the final batch"
        sources |> Array.iteri (fun i c ->
            Expect.equal c.RefCount.Value 1 "Only test owner left"
            Expect.sequenceEqual c.Bytes copies[i] "Source and inactive tail unchanged")
    finally Array.iter Chunk.decRef sources

let private reference (k:float32[,,]) (src:Chunk<float32>[]) x y z =
    let w,h,_ = src[0].Size
    let mutable sum = 0.
    for iz = 0 to k.GetLength(2)-1 do
        for iy = 0 to k.GetLength(1)-1 do
            for ix = 0 to k.GetLength(0)-1 do
                let i,j,l = x+k.GetLength(0)/2-ix, y+k.GetLength(1)/2-iy, z+k.GetLength(2)/2-iz
                if i>=0 && i<int w && j>=0 && j<int h && l>=0 && l<src.Length then
                    sum <- sum + float k[ix,iy,iz] * float ((Chunk.span src[l])[j*int w+i])
    sum

let private checkUInt16 (stage:Stage<Chunk<uint16>,Chunk<uint16>>) w h d passes _kz (values:uint16[]) expected =
    balanced (fun () ->
        let before = (KernelBackend.snapshot()).Calls
        let rentals = (Chunk.stats()).Created
        let n = w*h
        let sources = Array.init d (fun z ->
            let c = Chunk.create<uint16> (uint64 w,uint64 h,1UL)
                    |> Chunk.withIndex (0,0,z+4) |> Chunk.withSourceDepth 101u
            c.Bytes.AsSpan().Fill 77uy
            values.AsSpan(z*n,n).CopyTo(Chunk.span c)
            c)
        let saved = sources |> Array.map (fun c -> Array.copy c.Bytes)
        try
            let mutable z = 0
            sources |> AsyncSeq.ofSeq |> AsyncSeq.map Chunk.incRef |> apply stage
            |> AsyncSeq.iter (fun c ->
                try
                    let metadata = if passes=3 then sources[z].Index,sources[z].SourceDepth else None,None
                    Expect.equal (c.Index,c.SourceDepth) metadata "Slice coordinates"
                    Expect.equal (c.Size,c.ByteLength) (sources[z].Size,2*n) "UInt16 active plane"
                    Expect.sequenceEqual ((Chunk.span c).ToArray()) (Array.sub expected (z*n) n) $"Plane {z}"
                    z <- z+1
                finally Chunk.decRef c)
            |> Async.RunSynchronously
            Expect.equal z d "Depth including partial batch"
            for i = 0 to d-1 do
                Expect.equal sources[i].RefCount.Value 1 "Only test owner retained"
                Expect.sequenceEqual sources[i].Bytes saved[i] "Source and inactive bytes"
            Expect.equal ((Chunk.stats()).Created-rentals) (int64 ((1+passes)*d)) "No staging planes"
            checkCalls before (int64 (passes*d))
        finally Array.iter Chunk.decRef sources)

let private one stage input =
    input |> apply stage |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.exactlyOne

let private plane (values:'T[]) =
    let c = Chunk.create<'T> (uint64 values.Length,1UL,1UL)
    c.Bytes.AsSpan().Fill 193uy
    values.AsSpan().CopyTo(Chunk.span c)
    c

let suite =
    testList "Backend" [
        testCase "borrowed Z windows match whole volumes with offsets, seams and partial outputs" <| fun _ ->
            let shape = Shape3(7UL,3UL,5UL)
            let target = Shape3(9UL,3UL,5UL)
            let area = 15
            let src = Array.init (7*area) (fun i -> if i = 3*area+7 then 255uy else byte (i%13))
            let thresholded, maximum, gaussian = Array.zeroCreate src.Length, Array.zeroCreate src.Length, Array.zeroCreate src.Length
            let resized = Array.zeroCreate<byte> (9*area)
            let sigma,radius = [|1.;1.;1.|],[|1UL;1UL;1UL|]
            let scratch = Array.zeroCreate<byte> (2*area)
            let median = Array.zeroCreate<byte> src.Length
            let medianScratch = Array.create 29 211uy
            Native.MedianInto(shape,ReadOnlySpan<byte> src,1u,median.AsSpan(),medianScratch.AsSpan(1,27))
            Native.ThresholdInto(ReadOnlySpan<byte> src,5uy,thresholded.AsSpan())
            Native.MaximumInto(shape,ReadOnlySpan<byte> src,maximum.AsSpan())
            Native.GaussianZyxInto(shape,ReadOnlySpan<byte> src,sigma,gaussian.AsSpan(),scratch,radius)
            Native.ResizeInto(shape,ReadOnlySpan<byte> src,target,resized.AsSpan())
            let slab z depth =
                let bytes = Array.create (depth*area+9) 199uy
                Array.Copy(src,z*area,bytes,4,depth*area)
                Plane(uint64 z,bytes,4,depth*area)
            for owners in [[|slab 0 7|]; [|slab 0 3;slab 3 2;slab 5 2|]] do
                let copies = owners |> Array.map (fun p -> Array.copy p.Storage)
                let work = Array.zeroCreate<byte> (Native.WindowWorkspaceBytes owners.Length)
                let verify (expected:byte[]) write =
                    let output = Array.create (expected.Length+2) 177uy
                    for z in 0..4..expected.Length/area-1 do
                        let n = min (4*area) (expected.Length-z*area)
                        write (uint64 z) output (1+z*area) n
                    Expect.equal output (Array.concat [[|177uy|];expected;[|177uy|]]) "All output bytes and guards"
                verify thresholded (fun z dst start n -> Native.ThresholdWindowInto<byte>(shape,owners,z,5uy,dst.AsSpan(start,n),work))
                verify maximum (fun z dst start n -> Native.MaximumWindowInto<byte>(shape,owners,z,dst.AsSpan(start,n),work))
                // .NET takes destination before scratch, even though Rust now does the reverse.
                verify median (fun z dst start n ->
                    Native.MedianWindowInto<byte>(shape,owners,z,1u,dst.AsSpan(start,n),medianScratch.AsSpan(1,27),Boundary.Zero,work))
                Expect.equal (medianScratch[0],medianScratch[28]) (211uy,211uy) "Median scratch guards"
                verify resized (fun z dst start n -> Native.ResizeWindowInto<byte>(shape,owners,target,z,dst.AsSpan(start,n),true,work))
                verify gaussian (fun z dst start n -> Native.GaussianZyxWindowInto<byte>(shape,owners,z,sigma,dst.AsSpan(start,n),scratch,radius,work))
                Array.iter2 (fun (p:Plane) saved -> Expect.equal p.Storage saved "Borrowed source and guards") owners copies
            let partial = [|slab 2 3|]
            let dst = Array.create area 77uy
            let saved = Array.copy partial[0].Storage
            Expect.throwsT<ArgumentException> (fun () ->
                Native.MaximumWindowInto<byte>(shape,partial,2UL,dst)) "Missing left halo"
            Expect.equal dst (Array.create area 77uy) "No partial writes"
            Expect.throwsT<ArgumentException> (fun () ->
                Native.MaximumWindowInto<byte>(shape,partial,3UL,partial[0].Storage.AsSpan(4,area))) "Overlapping owners"
            Expect.equal partial[0].Storage saved "No alias writes"
            Native.MaximumWindowInto<byte>(shape,partial,3UL,dst)
            Expect.equal dst maximum[3*area..4*area-1] "Global origin of a singleton owner"

        testCase "borrowed histogram queries preserve occupied coordinates and exact median ranks" <| fun _ ->
            let before = (KernelBackend.snapshot()).Calls
            let hist = StackCore.Histogram.ofMap (Map.ofList [0uy,3UL; 2uy,0UL; 10uy,3UL])
            let estimate : HistogramEstimate<byte> =
                { Histogram=hist; Samples=6UL; SlicesRead=1u; CdfHalfWidth=0.; HoldoutMaxCdfDelta=0.
                  Method="DKW"; Confidence=0.95 }
            Expect.equal (otsuThresholdFromHistogram hist) 5. "Skip empty bins"
            Expect.equal (momentsThresholdFromHistogram hist) 5. "Occupied midpoint"
            Expect.equal (AsyncSeq.singleton estimate |> one (momentsThreshold ())) 5. "Sample estimate"
            Expect.equal (AsyncSeq.singleton estimate |> one (otsuThreshold ())) 5. "Sample estimate"
            let bins = Array.zeroCreate<uint64> 256
            bins[0] <- 1UL <<< 52
            bins[255] <- bins[0]+1UL
            let dense = ChunkCore.ChunkFunctions.Int8Counts bins
            Expect.equal (quantiles [0.;0.5;1.] dense) [-128.;127.;127.] "Signed origin and >2^53 mass"
            Expect.equal (quantiles [0.5] hist) [0.] "Lower median"
            let tie = StackCore.Histogram.ofMap (Map.ofList [-1.,1UL;0.,1UL;1.,1UL])
            Expect.equal (otsuThresholdFromHistogram tie) -0.5 "First winning split"
            bins[255] <- 0UL
            Expect.equal (otsuThresholdFromHistogram dense) -128. "Single occupied bin"
            checkCalls before 10L
            bins[0] <- 0UL
            Expect.throwsT<ArgumentException> (fun () -> quantiles [0.5] dense |> ignore) "Reject zero mass"
            let high = 1UL <<< 53
            let adjacent = Map.ofList [high,1UL; high+1UL,1UL]
            Expect.throwsT<ArgumentException> (fun () -> quantiles [0.5] adjacent |> ignore)
                "Do not silently merge distinct UInt64 coordinates in Float64"

        testCase "inclusive threshold respects empty spans and pooled guards" <| fun _ ->
            balanced (fun () ->
                ChunkProcessing.Native.ThresholdInto(ReadOnlySpan<uint16>.Empty,5us,Span<byte>.Empty)
                let src = plane [|4us;5us;6us|]
                let mask = Chunk.create<byte> src.Size
                try
                    mask.Bytes.AsSpan().Fill 77uy
                    ChunkCore.NativeKernels.thresholdInto 5. src mask
                    Expect.equal mask.Bytes (Array.init mask.Bytes.Length (function 0 -> 0uy | 1 | 2 -> 1uy | _ -> 77uy)) "Active bytes only"
                finally
                    Chunk.decRef mask
                    Chunk.decRef src)

        testCase "overlapping workers borrow original active planes through a clipped final batch" <| fun _ ->
            balanced (fun () ->
                let source = Array.init 8 (fun i ->
                    Chunk.create<byte> (5UL,1UL,1UL) |> Chunk.withIndex (0,0,100+i*2))
                let check (region:StackCore.PlaneRegion) (items:Chunk<byte>[]) =
                    let z = int region.Z
                    let first,last = max 0 (z-2),min 7 (z+2)
                    Expect.equal (int region.First,items.Length) (first,last-first+1) "Real halo only"
                    let table = ChunkCore.NativeKernels.describePlanes region items (Array.zeroCreate 16)
                    Expect.equal table.Count items.Length "No unused descriptor slots"
                    for i = 0 to table.Count-1 do
                        let c,p = source[first+i],table[i]
                        Expect.isTrue (obj.ReferenceEquals(p.Storage,c.Bytes)) "Original pooled storage"
                        Expect.equal (p.Z,p.ByteLength) (uint64 (first+i),5) "Logical Z and active prefix"
                        Expect.equal c.RefCount.Value 2 "Test and queue owners only"
                    z
                let stage = StackCore.parallelCollectPlanes "borrow" 2 3 Chunk.decRef ignore check id
                try
                    let result = source |> AsyncSeq.ofSeq |> AsyncSeq.map Chunk.incRef |> apply stage
                                 |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
                    Expect.sequenceEqual result [|0..7|] "Ordered outputs including the tail"
                    for c in source do Expect.equal c.RefCount.Value 1 "Queue released the whole halo"
                finally Array.iter Chunk.decRef source)

        testCase "layout: direct operations borrow an indexed thick chunk and rent only their results" <| fun _ ->
            balanced (fun () ->
                let src = Chunk.create<byte> (3UL,2UL,2UL) |> Chunk.withIndex (1,2,3) |> Chunk.withSourceDepth 8u
                try
                    src.Bytes.AsSpan().Fill 193uy
                    for i = 0 to src.ByteLength-1 do src.Bytes[i] <- byte i
                    let saved = Array.copy src.Bytes
                    let before = Chunk.stats()
                    let check (dst:Chunk<byte>) size pixels =
                        try
                            Expect.equal dst.Size size "Shape"
                            Expect.equal dst.ByteLength (Array.length pixels) "Active bytes"
                            Expect.sequenceEqual ((Chunk.span dst).ToArray()) pixels "X-fast output"
                            Expect.isFalse (obj.ReferenceEquals(src.Bytes,dst.Bytes)) "Independent owner"
                            Expect.equal (dst.Index,dst.SourceDepth) (None,None) "Raw layout results are unlocated"
                        finally Chunk.decRef dst
                    check (ChunkCore.ChunkFunctions.copyChunk src) src.Size [|0uy..11uy|]
                    check (ChunkCore.ChunkFunctions.cropChunk 1u 0u 0u 0u 0u 0u src)
                        (2UL,2UL,2UL) [|1uy;2uy;4uy;5uy;7uy;8uy;10uy;11uy|]
                    check (ChunkCore.ChunkFunctions.permuteAxesChunk [|2;0;1|] src)
                        (2UL,3UL,2UL) [|0uy;6uy;1uy;7uy;2uy;8uy;3uy;9uy;4uy;10uy;5uy;11uy|]
                    Expect.throwsT<ArgumentException> (fun () ->
                        ChunkCore.ChunkFunctions.cropChunk 1u 2u 0u 0u 0u 0u src |> Chunk.decRef) "Empty axis"
                    Expect.equal ((Chunk.stats()).Created-before.Created) 3L "No intermediate rentals"
                    Expect.sequenceEqual src.Bytes saved "Source and inactive bytes"
                    Expect.equal src.RefCount.Value 1 "Caller still owns source"
                finally Chunk.decRef src)

        testCase "replay: wide sparse uses native interpolation while binned occurrence ranks stay local" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let sparse = Map.ofList [-8L,2UL; 8L,2UL]
                let signed = ChunkCore.ChunkFunctions.histogramEqualizationSparseMapper sparse
                let check run pixels expected =
                    let src = plane pixels
                    try
                        let dst = run src
                        try Expect.sequenceEqual ((Chunk.span dst).ToArray()) expected "Integer replay"
                        finally Chunk.decRef dst
                    finally Chunk.decRef src
                check signed [|-8L;0L;8L|] [|-6L;0L;2L|]
                check signed [|-8L;8L;-8L|] [|-2L;6L;-6L|]
                let edges : ChunkCore.ChunkFunctions.LeftEdgeHistogram =
                    { LeftEdges = [|0.;16.|]; Counts = [|2UL;2UL|] }
                let unsigned = ChunkCore.ChunkFunctions.histogramEqualizationLeftEdgesMapper<uint64> edges
                check unsigned [|0UL;15UL;16UL;UInt64.MaxValue|] [|2UL;6UL;10UL;14UL|]
                checkCalls before 3L)

        testCase "wide replay keeps adjacent keys, full signed range and partition-independent ranks" <| fun _ ->
            balanced (fun () ->
                let b = 1UL <<< 53
                let pixels = [|b+1UL;b;b+1UL;b|]
                let model = plane pixels |> AsyncSeq.singleton |> one (imageHistogram ())
                Expect.equal model.Counts (Map.ofList [b,2UL;b+1UL,2UL]) "Distinct histogram keys"
                let before = (KernelBackend.snapshot()).Calls
                let run stage parts =
                    parts |> AsyncSeq.ofSeq |> AsyncSeq.map plane |> apply stage
                    |> AsyncSeq.map (fun dst ->
                        try (Chunk.span dst).ToArray()
                        finally Chunk.decRef dst)
                    |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.concat
                let stage = histogramEqualization model
                Expect.sequenceEqual (run stage [pixels]) pixels "Adjacent keys above 2^53"
                let signed = histogramEqualization (Map.ofList [Int64.MinValue,1UL;Int64.MaxValue,1UL])
                Expect.sequenceEqual (run signed [[|Int64.MinValue;0L;Int64.MaxValue|]])
                    [|-(1L <<< 62);0L;(1L <<< 62)-1L|] "Exact interpolation across the signed domain"
                let replay = histogramEqualization (Map.ofList [b,2UL;b+16UL,2UL])
                for parts in [ [[|b;b+8UL;b|]]; [[|b|];[|b+8UL;b|]] ] do
                    Expect.sequenceEqual (run replay parts) [|b+2UL;b+8UL;b+6UL|] "Ranks reset; gaps do not advance"
                checkCalls before 9L)

        testCase "replay: nonfinite pixels and native failure cleanup" <| fun _ ->
            balanced (fun () ->
                let payload = BitConverter.UInt64BitsToDouble 0x7ff8000000000032UL
                let h = StackCore.Histogram.withFixedEdges 0. 10. 2u (Map.ofList [0.,2UL;10.,2UL])
                let dst = AsyncSeq.singleton (plane [|0.;payload;infinity;0.|]) |> one (histogramEqualization h)
                try
                    let actual = (Chunk.span dst).ToArray() |> Array.map BitConverter.DoubleToUInt64Bits
                    Expect.sequenceEqual actual (Array.map BitConverter.DoubleToUInt64Bits [|1.25;payload;infinity;3.75|]) "Ranks skip nonfinite values"
                finally Chunk.decRef dst
                let src = plane [|1us;2us|]
                try
                    let errors = (KernelBackend.snapshot()).Errors
                    Expect.throwsT<OverflowException> (fun () ->
                        ChunkCore.NativeKernels.noise (ChunkCore.NativeKernels.Poisson 1.) 1UL UInt64.MaxValue src
                        |> Chunk.decRef) "Last index overflow"
                    Expect.equal (KernelBackend.snapshot()).Errors (errors + 1L) "No retry"
                    Expect.sequenceEqual ((Chunk.span src).ToArray()) [|1us;2us|] "Input unchanged"
                finally Chunk.decRef src)

        testCase "replay: independent noise workers use logical offsets above 32 bits" <| fun _ ->
            balanced (fun () ->
                let first = 0xffffffffUL - 7UL
                let draw start length =
                    let c = plane (Array.create length 0.)
                    try
                        let output = ChunkCore.NativeKernels.noise (ChunkCore.NativeKernels.Poisson 10000.) 87UL start c
                        try (Chunk.span output).ToArray()
                        finally Chunk.decRef output
                    finally Chunk.decRef c
                let expected = draw first 105
                for workers in [1;3;6] do
                    let actual = Array.zeroCreate<double> 105
                    let options = System.Threading.Tasks.ParallelOptions(MaxDegreeOfParallelism=workers)
                    System.Threading.Tasks.Parallel.For(0,7,options,fun worker ->
                        let i = (6-worker)*15
                        (draw (first + uint64 i) 15).CopyTo(actual,i)) |> ignore
                    Expect.sequenceEqual actual expected "Reverse scheduling")

        testCase "batched eigen: signed, tiny, repeated roots and nonfinite samples" <| fun _ ->
            balanced (fun () ->
                let columns =
                    [| [|2.f;1.f;0.f;2.f;0.f;-4.f|]
                       [|2.e-22f;1.e-22f;0.f;2.e-22f;0.f;-4.e-22f|]
                       [|1.f;2.f;0.f;4.f;0.f;0.f|]
                       [|1.f;0.f;0.f;nanf;0.f;0.f|]
                       [|1.f;0.f;infinityf;2.f;0.f;0.f|] |] |> Array.transpose
                let source : StackCore.VectorChunk<float32> =
                    { SpatialSize = (5UL,1UL,1UL); Components = Array.map plane columns }
                let saved = source.Components |> Array.map (fun c -> Array.copy c.Bytes)
                let run stage n =
                    let before = (KernelBackend.snapshot()).Calls
                    let rents = (Chunk.stats()).Created
                    let results =
                        AsyncSeq.init 5L (fun _ -> Chunk.incRefVector source) |> apply stage
                        |> AsyncSeq.map (fun (v:StackCore.VectorChunk<float32>) ->
                            try
                                Expect.equal v.SpatialSize source.SpatialSize "Spatial size"
                                v.Components |> Array.map (fun c -> (Chunk.span c).ToArray())
                            finally Chunk.decRefVector v)
                        |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
                    checkCalls before 5L
                    Expect.equal ((Chunk.stats()).Created-rents) (5L*n) "Only requested outputs"
                    Expect.equal results.Length 5 "Partial batch"
                    for row in results |> Array.concat do
                        Expect.isTrue (Single.IsNaN row[3] && Single.IsNaN row[4]) "Local NaNs"
                    results[0] |> Array.map (Array.take 3)
                try
                    let close expected actual =
                        Expect.isTrue (Math.Abs(float actual-expected)<2.e-5) $"Expected {expected}, got {actual}"
                    let all = run (StackChunk.symmetricMatrixEigensystemFloat32 3) 12L
                    let values = run (StackChunk.symmetricMatrixEigenvaluesFloat32 1) 3L
                    Expect.equal values all[..2] "Same eigenvalues"
                    for i = 0 to 2 do
                        let v = run (StackChunk.symmetricMatrixEigenvectorFloat32 2 (uint i)) 3L
                        Expect.equal v all[3+i*3..5+i*3] "Selected eigenvector"
                        for k,scale in [0,1.f;1,1.e-22f] do
                            let e = values[i][k]/scale
                            close ([|3.;1.;-4.|].[i]) e
                            let x,y,z = v[0][k],v[1][k],v[2][k]
                            close 1. (x*x+y*y+z*z)
                            close 0. ((2.f-e)*x+y)
                            close 0. (x+(2.f-e)*y)
                            close 0. ((-4.f-e)*z)
                    close 5. values[0].[2]
                    let axis = [|1.f;2.f;0.f|]
                    for i = 0 to 2 do
                        for j = 0 to 2 do
                            let projection = all[6+i][2]*all[6+j][2]+all[9+i][2]*all[9+j][2]
                            close (float (if i=j then 1 else 0) - float (axis[i]*axis[j])/5.) projection
                    Expect.throwsT<ArgumentException> (fun () -> symmetricMatrixEigenvector 3u |> ignore) "Check index"
                    Array.iter2 (fun (c:Chunk<float32>) bytes -> Expect.equal c.Bytes bytes "Borrow inputs") source.Components saved
                finally Chunk.decRefVector source)

        testCase "replay: dense prefix snapshot, empty spans and restart after cancellation" <| fun _ ->
            balanced (fun () ->
                let counts = Array.zeroCreate<uint64> 256
                counts[0] <- 2UL
                counts[255] <- 2UL
                let before = (KernelBackend.snapshot()).Calls
                let stage : Stage<Chunk<byte>,Chunk<byte>> = histogramEqualization (ChunkCore.ChunkFunctions.UInt8Counts counts)
                Array.Clear counts
                let stream = asyncSeq {
                    yield plane [|0uy|]
                    yield plane Array.empty<byte>
                    yield plane [|0uy;255uy;255uy;0uy|]
                }
                let replay = stream |> apply stage |> AsyncSeq.map (fun c ->
                    try (Chunk.span c).ToArray()
                    finally Chunk.decRef c)
                use cts = new Threading.CancellationTokenSource()
                let stop = replay |> AsyncSeq.iterAsync (fun _ -> async { cts.Cancel(); do! Async.Sleep 1 })
                Expect.throwsT<OperationCanceledException> (fun () ->
                    Async.RunSynchronously(stop,cancellationToken=cts.Token)) "Cancel after first rank"
                for _ in 1..2 do
                    let output = replay |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
                    Expect.equal output [|[|32uy|];[||];[|96uy;159uy;223uy;32uy|]|] "Private rank per enumeration"
                checkCalls before 8L)

        testCase "replay: overlapping dense enumerations have independent ranks" <| fun _ ->
            balanced (fun () ->
                let counts = Array.zeroCreate<uint64> 65536
                counts[0] <- 2UL
                counts[65535] <- 2UL
                let stage : Stage<Chunk<int16>,Chunk<int16>> = histogramEqualization (ChunkCore.ChunkFunctions.Int16Counts counts)
                let replay =
                    AsyncSeq.init 3L (fun _ -> plane [|Int16.MinValue;Int16.MaxValue|] |> Chunk.withIndex (1,2,3))
                    |> apply stage
                    |> AsyncSeq.map (fun c ->
                        try
                            Expect.equal c.Index (Some(1,2,3)) "Preserve index"
                            (Chunk.span c).ToArray()
                        finally Chunk.decRef c)
                let pairs = AsyncSeq.zip replay replay |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
                let expected = [| [|-24576s;8191s|]; [|-8192s;24575s|]; [|-24576s;8191s|] |]
                Expect.equal pairs (expected |> Array.map (fun x -> x,x)) "Independent signed rank cycle")

        testCase "replay: dense 16-bit short spans share the Rust rank cursor and rounding" <| fun _ ->
            balanced (fun () ->
                let check (convert:int -> 'T) dense =
                    let values = Array.init 33003 (fun i -> convert ((i * 219) % 65536))
                    let stage : Stage<Chunk<'T>,Chunk<'T>> = histogramEqualization dense
                    let run parts =
                        let before = (KernelBackend.snapshot()).Calls
                        let output =
                            parts |> AsyncSeq.ofSeq |> AsyncSeq.map plane |> apply stage
                            |> AsyncSeq.map (fun c ->
                                try (Chunk.span c).ToArray()
                                finally Chunk.decRef c)
                            |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.concat
                        output, (KernelBackend.snapshot()).Calls - before
                    let whole,calls = run [values]
                    Expect.equal calls 1L "Prepared at construction, one call per span"
                    let split,calls = run [values[..256];values[257..32768];values[32769..]]
                    Expect.sequenceEqual split whole "Prepared tails and body agree"
                    Expect.equal calls 3L "One prepared call per span including both short tails"
                let counts = Array.init 65536 (fun i -> uint64 (i % 7))
                check uint16 (ChunkCore.ChunkFunctions.UInt16Counts counts)
                check (fun i -> int16 (i-32768)) (ChunkCore.ChunkFunctions.Int16Counts counts)
                let ties = Array.zeroCreate<uint64> 65536
                ties[0] <- 100000000UL
                ties[1] <- 99999999UL
                let stage = histogramEqualization (ChunkCore.ChunkFunctions.UInt16Counts ties)
                let dst = AsyncSeq.singleton (plane [|1us|]) |> one stage
                try Expect.equal (Chunk.span dst).[0] 32768us "Float64 final rounding"
                finally Chunk.decRef dst
                // 32766.500263575 rounds up, but narrowing to Float32 first gives 32766.5.
                ties[0] <- 49998474UL
                ties[1] <- 50001526UL
                let rounded = histogramEqualization (ChunkCore.ChunkFunctions.UInt16Counts ties)
                let dst = AsyncSeq.singleton (plane [|1us|]) |> one rounded
                try Expect.equal (Chunk.span dst).[0] 32767us "No intermediate Float32"
                finally Chunk.decRef dst)

        testCase "replay: seeded thick chunks, no-op bits, default seed and cancellation" <| fun _ ->
            balanced (fun () ->
                let stage = addNormalNoiseWithSeed<float32> UInt64.MaxValue 1. 2.
                let create depth =
                    let c = Chunk.create<float32> (7UL,5UL,depth)
                    (Chunk.span c).Clear()
                    c
                let run stage depths =
                    depths |> AsyncSeq.ofSeq |> AsyncSeq.map create |> apply stage
                    |> AsyncSeq.map (fun c ->
                        try (Chunk.span c).ToArray()
                        finally Chunk.decRef c)
                    |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.concat
                let expected = run stage [7UL]
                let stopped = asyncSeq { yield create 1UL
                                         raise (OperationCanceledException()) }
                Expect.throws (fun () -> stopped |> apply stage |> AsyncSeq.iter Chunk.decRef |> Async.RunSynchronously) "Cancel"
                Expect.sequenceEqual (run stage [2UL;4UL;1UL]) expected "Restart at zero"
                let random = addNormalNoise 0. 1.
                Expect.notEqual (run random [1UL]) (run random [1UL]) "Fresh default seed"
                let bits = [|0x80000000u;0x7fc00123u|]
                let input = plane (Array.map BitConverter.UInt32BitsToSingle bits)
                let dst = AsyncSeq.singleton (Chunk.incRef input) |> one (addNormalNoiseWithSeed 1UL 100. 0.)
                try
                    Expect.isFalse (obj.ReferenceEquals(input.Bytes,dst.Bytes)) "Independent no-op result"
                    Expect.equal (Array.map BitConverter.SingleToUInt32Bits ((Chunk.span dst).ToArray())) bits "NaN payload and negative zero"
                finally
                    Chunk.decRef dst
                    Chunk.decRef input)

        testCase "replay: seeded noise witnesses on all eight types and uneven spans" <| fun _ ->
            balanced (fun () ->
                let check (convert:int -> 'T) =
                    let checkStage (stage:Stage<Chunk<'T>,Chunk<'T>>) expected =
                        let run lengths =
                            let src = lengths |> List.map (fun n ->
                                plane (Array.create n (convert 10)) |> Chunk.withIndex (0,0,9) |> Chunk.withSourceDepth 32u)
                            let before = (KernelBackend.snapshot()).Calls
                            let rentals = (Chunk.stats()).Created
                            let results = src |> AsyncSeq.ofSeq |> apply stage |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
                            try
                                checkCalls before (int64 lengths.Length)
                                Expect.equal ((Chunk.stats()).Created-rentals) (int64 lengths.Length) "No draw buffer"
                                for c in results do Expect.equal (c.Index,c.SourceDepth) (Some(0,0,9),Some 32u) "Keep metadata"
                                results |> Array.collect (fun c -> (Chunk.span c).ToArray())
                            finally Array.iter Chunk.decRef results
                        let whole = run [10]
                        Expect.sequenceEqual (run [3;1;6]) whole "Offset and seed independent of split"
                        Expect.sequenceEqual (Array.map (fun v -> Convert.ToInt32(box v)) whole) expected "Seed zero"
                    checkStage (addNormalNoiseWithSeed<'T> 0UL 0. 3.) [|16;9;13;11;4;7;12;13;7;9|]
                    checkStage (addPoissonNoiseWithSeed<'T> 0UL 2.) [|16;14;11;10;11;11;14;11;12;14|]
                    checkStage (addSaltAndPepperNoiseWithSeed<'T> 0UL 0.5 (Some 2.) (Some 24.)) [|24;10;2;10;10;24;10;10;24;10|]
                check byte
                check sbyte
                check uint16
                check int16
                check uint32
                check int32
                check float32
                check double)

        testCase "replay: Poisson at the previous Gaussian cutoff and default replacement levels" <| fun _ ->
            balanced (fun () ->
                let result = AsyncSeq.singleton (plane (Array.zeroCreate<double> 120000)) |> one (addPoissonNoiseWithSeed 19UL 30.)
                try
                    let values = (Chunk.span result).ToArray()
                    let mean = Array.average values
                    let moment k = values |> Array.averageBy (fun x -> pown (x - mean) k)
                    Expect.isTrue (Math.Abs(mean-30.) < 0.1 && Math.Abs(moment 2-30.) < 1.2) "Poisson moments"
                    Expect.isTrue (Math.Abs(moment 3-30.) < 9.) "Poisson skew, not rounded Gaussian"
                finally Chunk.decRef result
                let untouched = [|0UL; UInt64.MaxValue|]
                let copied = AsyncSeq.singleton (plane untouched) |> one (addSaltAndPepperNoise 0. None None)
                try Expect.sequenceEqual ((Chunk.span copied).ToArray()) untouched "Disabled noise needs no replacement levels"
                finally Chunk.decRef copied
                let result = AsyncSeq.singleton (plane (Array.create 128 10u)) |> one (addSaltAndPepperNoise 1. None None)
                try Expect.equal (Set.ofArray ((Chunk.span result).ToArray())) (set [0u;UInt32.MaxValue]) "UInt32 defaults"
                finally Chunk.decRef result)

        testCase "replay: exact and binned ranks reset for each enumeration, even after stopping" <| fun _ ->
            balanced (fun () ->
                let counts = Map.ofList [0.,2UL;10.,2UL]
                let check model expected =
                    let stage : Stage<Chunk<double>,Chunk<double>> = histogramEqualization model
                    let stream =
                        asyncSeq {
                            yield plane [|0.|]
                            yield plane [|5.;0.|]
                        } |> apply stage
                    let read sequence =
                        sequence |> AsyncSeq.map (fun c ->
                            try (Chunk.span c).ToArray()
                            finally Chunk.decRef c)
                        |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.concat
                    Expect.sequenceEqual (read (stream |> AsyncSeq.take 1)) [|1.25|] "Partial period"
                    for _ in 1..2 do Expect.sequenceEqual (read stream) expected "Independent replay"
                check (StackCore.Histogram.ofMap counts) [|1.25;5.;3.75|]
                check (StackCore.Histogram.withFixedEdges 0. 10. 2u counts) [|1.25;3.75;1.25|])

        testCase "replay: sparse and binned dispatch on all eight types with one indexed destination" <| fun _ ->
            balanced (fun () ->
                let check (convert:int -> 'T) =
                    let c = plane [|convert 0;convert 5;convert 0|] |> Chunk.withIndex (1,2,3) |> Chunk.withSourceDepth 7u
                    let saved = Array.copy c.Bytes
                    let checkModel model expected =
                        let before = (KernelBackend.snapshot()).Calls
                        let created = (Chunk.stats()).Created
                        let dst = AsyncSeq.singleton (Chunk.incRef c) |> one (histogramEqualization model)
                        try
                            checkCalls before 2L
                            Expect.equal (dst.Size,dst.Index,dst.SourceDepth) (c.Size,c.Index,c.SourceDepth) "Metadata"
                            Expect.equal ((Chunk.stats()).Created-created) 1L "No temporary image"
                            let actual = (Chunk.span dst).ToArray() |> Array.map (fun v -> Convert.ToDouble(box v))
                            Expect.sequenceEqual actual expected "Rank mapping"
                            Expect.sequenceEqual c.Bytes saved "Source and rental tail"
                        finally Chunk.decRef dst
                    try
                        let floats = typeof<'T> = typeof<float32> || typeof<'T> = typeof<double>
                        checkModel (Map.ofList [convert 0,2UL;convert 10,2UL])
                            (if floats then [|1.25;5.;3.75|] else [|1.;5.;4.|])
                        checkModel (StackCore.Histogram.withFixedEdges 0. 10. 2u (Map.ofList [0.,2UL;10.,2UL]))
                            (if floats then [|1.25;3.75;1.25|] else [|1.;4.;1.|])
                    finally Chunk.decRef c
                check byte
                check sbyte
                check uint16
                check int16
                check uint32
                check int32
                check float32
                check double)

        testCase "replay: signed dense offsets, rank cycling and checked prefix" <| fun _ ->
            balanced (fun () ->
                let counts = Array.zeroCreate<uint64> 256
                counts[0] <- 2UL
                counts[255] <- 2UL
                let before = (KernelBackend.snapshot()).Calls
                let stage = histogramEqualization (ChunkCore.ChunkFunctions.Int8Counts counts)
                let dst = AsyncSeq.singleton (plane [|-128y;-128y;0y;127y;127y;-128y|]) |> one stage
                try
                    Expect.sequenceEqual ((Chunk.span dst).ToArray()) [|-96y;-32y;0y;31y;95y;-96y|] "Signed domain"
                    checkCalls before 2L
                finally Chunk.decRef dst
                Expect.throwsT<OverflowException> (fun () ->
                    ChunkCore.ChunkFunctions.histogramEqualizationSparseMapper<byte> (Map.ofList [0uy,UInt64.MaxValue;1uy,1UL])
                    |> ignore) "Checked prefix")

        testCase "replay: noise parameters validated before streaming" <| fun _ ->
            Expect.throwsT<ArgumentException> (fun () -> addNormalNoise<byte> nan 0. |> ignore) "Nonfinite no-op"
            Expect.throwsT<ArgumentException> (fun () -> addSaltAndPepperNoise<double> 0. (Some infinity) None |> ignore) "Levels"
            Expect.throwsT<ArgumentException> (fun () -> addPoissonNoise<float32> 1099511627777. |> ignore) "Lambda bound"

        testCase "typed spans: direct dense counts share the accumulating kernel" <| fun _ ->
            balanced (fun () ->
                let src = plane [|Int16.MinValue; -1s; -1s; Int16.MaxValue|]
                try
                    let before = (KernelBackend.snapshot()).Calls
                    let bins = StackChunk.histogramDenseCounts src
                    StackChunk.addDenseChunkInto bins src
                    match bins with
                    | ChunkCore.ChunkFunctions.Int16Counts counts ->
                        Expect.equal (counts[0],counts[32767],counts[65535],Array.sum counts) (2UL,4UL,2UL,8UL) "Signed domain, active samples only"
                    | _ -> failtest "Wrong histogram domain"
                    let empty = StackChunk.histogramDenseBytes<byte> [||] 0
                    Expect.isTrue (Map.isEmpty empty) "Empty input"
                    checkCalls before 3L
                finally Chunk.decRef src)

        testCase "typed spans: host Int64 widening does not round through double" <| fun _ ->
            balanced (fun () ->
                let x = (1L <<< 60) + (1L <<< 36) + 1L
                let src = plane [|x; -x|]
                let dst = AsyncSeq.singleton src |> one StackChunk.castToFloat32<int64>
                try Expect.sequenceEqual ((Chunk.span dst).ToArray()) [|float32 x; float32 -x|] "Single rounding"
                finally Chunk.decRef dst)

        testCase "mixed stretch maps all 64 pairs with one destination and native call" <| fun _ ->
            balanced (fun () ->
                let checkSource (convert:int -> 'S) =
                    let c = plane (Array.map convert [|0;1;2;3;4;5|])
                            |> Chunk.withIndex (1,2,3) |> Chunk.withSourceDepth 7u
                    let saved = Array.copy c.Bytes
                    let checkTarget (target:int -> 'T) =
                        let before = (KernelBackend.snapshot()).Calls
                        let created = (Chunk.stats()).Created
                        let dst = Chunk.incRef c |> AsyncSeq.singleton |> one (intensityStretchTo<'S,'T> 1. 4. 6. 0.)
                        try
                            Expect.equal ((Chunk.span dst).ToArray()) (Array.map target [|6;6;4;2;0;0|]) "Inverted and clipped"
                            Expect.equal (dst.Size,dst.Index,dst.SourceDepth) (c.Size,c.Index,c.SourceDepth) "Metadata"
                            Expect.equal ((Chunk.stats()).Created-created) 1L "No intermediate stretch"
                            checkCalls before 1L
                        finally Chunk.decRef dst
                    try
                        checkTarget byte
                        checkTarget sbyte
                        checkTarget uint16
                        checkTarget int16
                        checkTarget uint32
                        checkTarget int32
                        checkTarget float32
                        checkTarget float
                        Expect.equal c.Bytes saved "Source and rental tail"
                    finally Chunk.decRef c
                checkSource byte
                checkSource sbyte
                checkSource uint16
                checkSource int16
                checkSource uint32
                checkSource int32
                checkSource float32
                checkSource float)

        testCase "direct display stretches preserve the staged saturating conversions" <| fun _ ->
            balanced (fun () ->
                let check (values:'S[]) (castStage:Stage<Chunk<'S>,Chunk<'D>>) =
                    let run stage =
                        let dst = AsyncSeq.singleton (plane values) |> one stage
                        try (Chunk.span dst).ToArray() finally Chunk.decRef dst
                    for lo,hi in [0.,255.;65535.,-1.] do
                        let staged = run (intensityStretch 0. 510. lo hi --> castStage)
                        let direct = run (intensityStretchTo<'S,'D> 0. 510. lo hi)
                        Expect.equal direct staged "Clipping, ties and inverted output"
                let floats = [| Single.NaN; -infinityf; -1.f; 0.f; 1.f; 3.f; 5.f; 510.f; infinityf |]
                check floats cast<single,byte>
                check floats cast<single,uint16>
                check [|0us;1us;3us;5us;510us;65535us|] cast<uint16,byte>)

        testCase "one-rounding stretch is explicit and does not change staged saturation" <| fun _ ->
            balanced (fun () ->
                let run stage =
                    let dst = AsyncSeq.singleton (plane [|1uy|]) |> one stage
                    try (Chunk.span dst)[0] finally Chunk.decRef dst
                Expect.equal (run (intensityStretchTo<_,single> 0. 2. 0. 1.)) 0.5f "No integer intermediate"
                Expect.equal (run (intensityStretchTo<_,uint16> 0. 1. 0. 500.)) 500us "Wide output"
                Expect.equal (run (intensityStretch 0. 1. 0. 500. --> cast<byte,uint16>)) 255us "Explicit intermediate"
                let dst = AsyncSeq.singleton (plane [|1.f|]) |> one (intensityStretchTo<_,int> 0. 1. 0. 0.50000001)
                try Expect.equal ((Chunk.span dst)[0]) 1 "Wide destination selects Float64"
                finally Chunk.decRef dst)

        testCase "cross fields borrow six active components and vector stretch writes only final components" <| fun _ ->
            balanced (fun () ->
                let check (convert:float -> 'T) epsilon =
                    let field x y z : VectorChunk<'T> =
                        { SpatialSize=2UL,1UL,1UL
                          Components=[|for values in [x;y;z] -> plane (Array.map convert values) |> Chunk.withIndex (0,0,3)|] }
                    let a = field [|1.;0.|] [|0.;1.+epsilon|] [|0.;1.|]
                    let b = field [|0.;0.|] [|1.;1.|] [|0.;1.-epsilon|]
                    let before = (KernelBackend.snapshot()).Calls
                    let created = (Chunk.stats()).Created
                    let cross = AsyncSeq.singleton (a,b) |> one vectorCross3D
                    try
                        Expect.equal ((Chunk.span cross.Components[0]).ToArray()) [|convert 0.; convert 0.|] "Separate rounding"
                        Expect.equal ((Chunk.span cross.Components[2]).ToArray()) [|convert 1.; convert 0.|] "X cross Y"
                        let colors = AsyncSeq.singleton (Chunk.incRefVector cross) |> one (vectorIntensityStretchTo<_,byte> -1. 1. 0. 255.)
                        try
                            Expect.equal ((Chunk.span colors.Components[2]).ToArray()) [|255uy;128uy|] "Nearest even"
                            Expect.equal colors.Components[2].Index (Some (0,0,3)) "Component metadata"
                            Expect.equal ((Chunk.stats()).Created-created) 6L "Three outputs per stage"
                            checkCalls before 4L
                        finally Chunk.decRefVector colors
                    finally Chunk.decRefVector cross
                check float32 (2. ** -13.)
                check id (2. ** -27.))

        testCase "UInt32 fixed and axis convolution use wide sums across thick owners" <| fun _ ->
            balanced (fun () ->
                let values = [|16777217u;0u;UInt32.MaxValue;2u;4u;3u;0u;0u;0u|]
                for taps,expected in [ [|0.f;1.f;0.f|],values
                                       [|1.f;1.f;1.f|],[|16777219u;4u;UInt32.MaxValue;16777219u;4u;UInt32.MaxValue;2u;4u;3u|] ] do
                    let k = Array3D.init 1 1 3 (fun _ _ z -> taps[z])
                    for stage in [convolve<uint32> k; convolveZ<uint32> taps] do
                        let before = (KernelBackend.snapshot()).Calls
                        let output =
                            [(0,1);(1,2)] |> AsyncSeq.ofSeq |> AsyncSeq.map (fun (z,d) ->
                                let c = Chunk.create<uint32> (3UL,1UL,uint64 d)
                                values.AsSpan(z*3,d*3).CopyTo(Chunk.span c)
                                c)
                            |> apply stage |> AsyncSeq.map (fun c ->
                                try (Chunk.span c).ToArray() finally Chunk.decRef c)
                            |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.concat
                        Expect.equal output expected "Identity, seam and saturation"
                        checkCalls before 3L)

        testCase "typed spans: every distinct cast pair uses one destination" <| fun _ ->
            balanced (fun () ->
                let checkSource (convert:int -> 'T) =
                    let c = plane (Array.map convert [|0;1;13;42;127|])
                            |> Chunk.withIndex (1,2,3) |> Chunk.withSourceDepth 7u
                    let saved = Array.copy c.Bytes
                    let checkTarget (target:int -> 'U) =
                        let before = (KernelBackend.snapshot()).Calls
                        let created = (Chunk.stats()).Created
                        let dst = Chunk.incRef c |> AsyncSeq.singleton |> one (cast<'T,'U>)
                        try
                            Expect.sequenceEqual ((Chunk.span dst).ToArray()) (Array.map target [|0;1;13;42;127|]) "Conversion"
                            Expect.equal (dst.Size,dst.Index,dst.SourceDepth) (c.Size,c.Index,c.SourceDepth) "Cast metadata"
                            Expect.equal ((Chunk.stats()).Created-created) 1L "One owned result"
                            checkCalls before (if typeof<'T> = typeof<'U> then 0L else 1L)
                        finally Chunk.decRef dst
                    try
                        checkTarget byte
                        checkTarget sbyte
                        checkTarget uint16
                        checkTarget int16
                        checkTarget uint32
                        checkTarget int32
                        checkTarget float32
                        checkTarget float
                        Expect.sequenceEqual c.Bytes saved "Source and tail"
                    finally Chunk.decRef c
                checkSource byte
                checkSource sbyte
                checkSource uint16
                checkSource int16
                checkSource uint32
                checkSource int32
                checkSource float32
                checkSource float)

        testCase "typed spans: narrowing, vector components and reader subranges" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let scalar = plane [|16777217u;UInt32.MaxValue|] |> AsyncSeq.singleton |> one (cast<uint32,int>)
                try Expect.sequenceEqual ((Chunk.span scalar).ToArray()) [|16777217;Int32.MaxValue|] "No Float32 rounding"
                finally Chunk.decRef scalar
                let v : VectorChunk<double> =
                    let a = plane [|Double.NaN;-2.5;2.5;3.5;Double.PositiveInfinity|]
                    { SpatialSize=a.Size; Components=[|a;Chunk.incRef a|] }
                let dst = AsyncSeq.singleton v |> one (vectorCast<double,int16>)
                try
                    for c in dst.Components do
                        Expect.sequenceEqual ((Chunk.span c).ToArray()) [|0s;-2s;2s;4s;32767s|] "Nearest even and saturation"
                finally Chunk.decRefVector dst
                let result = Array.create 7 -1.f
                ChunkCore.ChunkFunctions.castUInt8SpanToFloat32 (ReadOnlySpan [|0uy;255uy;128uy|]) (result.AsSpan(2,4))
                Expect.sequenceEqual result [|-1.f;-1.f;0.f;255.f;128.f;-1.f;-1.f|] "Untouched prefix and tail"
                checkCalls before 4L
                let a = plane [|2us;7us|]
                let bad : VectorChunk<uint16> = { SpatialSize=a.Size; Components=[|a;plane [|1us|]|] }
                Expect.throws (fun () -> AsyncSeq.singleton bad |> one (vectorCast<uint16,float32>) |> Chunk.decRefVector)
                    "Partial component cleanup")

        testCase "typed spans: eight scalar reducers reset and stretch fuses" <| fun _ ->
            balanced (fun () ->
                let check (convert:int -> 'T) =
                    let chunks () = AsyncSeq.init 2L (fun _ -> plane (Array.map convert [|0;1;2;3;4|]))
                    let stats = computeStats<'T> ()
                    let histogram = imageHistogramLeftEdges<'T> [1.;2.;4.]
                    let project : Stage<Chunk<'T>,Chunk<float32>> = sumProjection "square"
                    let stretch : Stage<Chunk<'T>,Chunk<'T>> = intensityStretch 0. 4. 4. 0.
                    let before = (KernelBackend.snapshot()).Calls
                    for _ in 1..2 do
                        let s = chunks () |> one stats
                        Expect.equal (s.NumPixels,s.Min,s.Max,s.Sum,s.Mean) (10UL,0.,4.,20.,2.) "Ordered merge"
                        Expect.floatClose Accuracy.high s.Var (20./9.) "Sample variance"
                        let h = chunks () |> one histogram
                        Expect.equal h.Counts (Map.ofList [1.,4UL;2.,4UL;4.,2UL]) "Accumulate, reset, clamp"
                        let p = chunks () |> one project
                        try Expect.sequenceEqual ((Chunk.span p).ToArray()) [|0.f;2.f;8.f;18.f;32.f|] "Square projection"
                        finally Chunk.decRef p
                        let src = plane (Array.map convert [|0;1;2;3;4|]) |> Chunk.withIndex (0,0,9)
                        let created = (Chunk.stats()).Created
                        let output = AsyncSeq.singleton src |> one stretch
                        try
                            Expect.equal ((Chunk.stats()).Created-created) 1L "No intermediate Float32 rentals"
                            Expect.sequenceEqual ((Chunk.span output).ToArray()) (Array.map convert [|4;3;2;1;0|]) "Inverted range"
                        finally Chunk.decRef output
                    checkCalls before 16L
                check byte
                check sbyte
                check uint16
                check int16
                check uint32
                check int32
                check float32
                check float)

        testCase "typed spans: special values, cancellation-sensitive moments and invalid bounds" <| fun _ ->
            balanced (fun () ->
                let h = plane [|nan;infinity;-infinity;-2.;0.;19.|] |> AsyncSeq.singleton |> one (imageHistogramLeftEdges [0.])
                Expect.equal h.Counts (Map.ofList [0.,3UL]) "One bin, finite only"
                let values = [|for i in -2..2 -> 1e12 + float i|]
                let s = plane values |> AsyncSeq.singleton |> one (computeStats ())
                Expect.equal (s.Mean,s.Var) (1e12,2.5) "Centered variance"
                let squares = AsyncSeq.init 8L (fun _ -> plane [|1833us|]) |> one (sumProjection "square")
                try Expect.equal (Chunk.span squares).[0] 26879108.f "Ordered Float32 additions, not one rounded product"
                finally Chunk.decRef squares
                let dst = plane [|0us;1us;2us;3us;4us;5us;6us;255us|] |> AsyncSeq.singleton |> one (intensityStretch 0. 6. 3. 0.)
                try Expect.sequenceEqual ((Chunk.span dst).ToArray()) [|3us;2us;2us;2us;1us;0us;0us;0us|] "Fused inverted ties"
                finally Chunk.decRef dst
                for lo,hi in [1.,0.;0.,0.;1.,1.+1e-12;0.,infinity] do
                    Expect.throwsT<ArgumentException> (fun () ->
                        let stage : Stage<Chunk<uint16>,Chunk<uint16>> = intensityStretch lo hi 0. 255.
                        ignore stage) "Invalid input bounds before consuming input"
                let bad = asyncSeq { yield plane [|1us;2us|]
                                     yield plane [|3us|] }
                Expect.throws (fun () -> bad |> one (sumProjection "identity") |> Chunk.decRef) "Release projection on failure"
                let cancelled = asyncSeq { yield plane [|1us;2us|]
                                           raise (OperationCanceledException()) }
                Expect.throws (fun () -> cancelled |> one (sumProjection "identity") |> Chunk.decRef) "Release on cancellation")

        testCase "geometry uses active spans and preserves Euler directions and sampling rules" <| fun _ ->
            balanced (fun () ->
                let check (convert:int -> 'T) =
                    let before = (KernelBackend.snapshot()).Calls
                    let c = Chunk.create<'T> (3UL,2UL,1UL) |> Chunk.withIndex (0,0,9)
                    try
                        c.Bytes.AsSpan().Fill 77uy
                        let pixels = [|2;4;6;8;10;12|] |> Array.map convert
                        pixels.AsSpan().CopyTo(Chunk.span c)
                        let saved = Array.copy c.Bytes
                        let start = (Chunk.stats()).Created
                        let verify w expected (result:Chunk<'T>) =
                            try
                                Expect.equal result.Size (w,2UL,1UL) "Result shape"
                                Expect.equal (result.Index,result.SourceDepth) (None,None) "Unindexed output"
                                Expect.sequenceEqual ((Chunk.span result).ToArray()) (Array.map convert expected) "Pixels"
                            finally Chunk.decRef result
                        let run stage =
                            AsyncSeq.singleton (Chunk.incRef c) |> apply stage
                            |> AsyncSeq.toListAsync |> Async.RunSynchronously |> List.exactlyOne
                        run (StackChunk.resample2DNative<'T> "nearest neighbour" 6u 2u 0.5 1.)
                        |> verify 6UL [|2;4;4;6;6;0;8;10;10;12;12;0|]
                        run (StackChunk.resample2DNative<'T> "Linear" 6u 2u 0.5 1.)
                        |> verify 6UL [|2;3;4;5;6;0;8;9;10;11;12;0|]
                        euler2DTransform<'T> (0.,0.,0.) (1.,0.) c |> verify 3UL [|0;2;4;0;8;10|]
                        run (StackChunk.euler2DTransformNative<'T> (0.,0.,0.) (1.,0.))
                        |> verify 3UL [|0;2;4;0;8;10|]
                        run (StackChunk.euler2DRotateNative<'T> (0.,0.) (Math.PI/2.))
                        |> verify 3UL [|2;8;0;0;0;0|]
                        Expect.sequenceEqual c.Bytes saved "Source and guard unchanged"
                        Expect.equal ((Chunk.stats()).Created-start) 5L "Only final outputs"
                        checkCalls before 5L
                    finally Chunk.decRef c
                check byte
                check sbyte
                check uint16
                check int16
                check int32
                check uint32
                check float32
                check float)

        testCase "wide geometry preserves low bits through all three plane operations" <| fun _ ->
            balanced (fun () ->
                let check (values:'T[]) =
                    let c = Chunk.create<'T> (3UL,1UL,1UL) |> Chunk.withIndex (11,22,33)
                    try
                        values.AsSpan().CopyTo(Chunk.span c)
                        let before = (KernelBackend.snapshot()).Calls
                        let runs =
                            [ (fun () -> ChunkCore.NativeKernels.resample2D false 3u 1u 1. 1. c)
                              (fun () -> ChunkCore.NativeKernels.resizePair false 3u 1u 1. 1. 0.5 c c)
                              (fun () -> euler2DTransform (0.,0.,0.) (0.,0.) c) ]
                        for run in runs do
                            let result = run ()
                            try Expect.sequenceEqual ((Chunk.span result).ToArray()) values "No Float32 conversion"
                            finally Chunk.decRef result
                        checkCalls before 3L
                    finally Chunk.decRef c
                check [|16777217u; UInt32.MaxValue; 1u|]
                check [|1.00000000001; -2.00000000001; 0.125|]
                Expect.throwsT<NotSupportedException> (fun () ->
                    StackChunk.resample2DNative<int64> "linear" 1u 1u 1. 1. |> ignore) "No narrowing fallback")

        testCase "geometry resize and resample keep Z ties and repeated end planes" <| fun _ ->
            balanced (fun () ->
                let check transform expected =
                    let before = (KernelBackend.snapshot()).Calls
                    let results =
                        source (1UL <<< 26) |> coordinateZ<int16> 1u 1u 3u
                        |> transform |> SlimPipeline.Plan.drainList "resize"
                    try
                        Expect.equal (results |> List.map (fun c -> (Chunk.span<int16> c)[0])) expected "Z samples"
                        checkCalls before (int64 expected.Length)
                    finally List.iter Chunk.decRef results
                check (resize 1u 1u 5u "nearest") [0s;1s;1s;2s;2s]
                check (resize 1u 1u 5u "linear") [0s;0s;1s;2s;2s]
                check (resample 1. 1. 2. "linear") [0s;0s;1s;2s;2s;2s]
                let ties expected (plan:SlimPipeline.Plan<unit,Chunk<'T>>) =
                    let before = (KernelBackend.snapshot()).Calls
                    let results = plan |> SlimPipeline.Plan.drainList "wide resize"
                    try
                        Expect.equal (results |> List.map (fun c -> (Chunk.span c)[0])) expected "Z samples"
                        checkCalls before (int64 expected.Length)
                    finally List.iter Chunk.decRef results
                source (1UL <<< 26) |> coordinateZ<uint32> 1u 1u 3u
                |> resize 1u 1u 5u "linear" |> ties [0u;0u;1u;2u;2u]
                source (1UL <<< 26) |> coordinateZ<double> 1u 1u 3u
                |> resample 1. 1. 2. "linear" |> ties [0.;0.5;1.;1.5;2.;2.]
                source (1UL <<< 26) |> coordinateZ<int16> 1u 1u 3u
                |> resize 1u 1u 9u "linear" >=> take 2u |> sink)

        testCase "distance slabs respect physical Z backgrounds, strict bands and partial workers" <| fun _ ->
            balanced (fun () ->
                let check w h d workers r stride mask =
                    let before = (KernelBackend.snapshot()).Calls
                    let mutable z = 0
                    let expected x y z =
                        let inside = mask x y z
                        let mutable best = if inside then min (z+1) (d-z) |> float else infinity
                        for k = 0 to d-1 do
                            for j = 0 to h-1 do
                                for i = 0 to w-1 do
                                    if mask i j k <> inside then
                                        let sq a = a*a
                                        best <- min best (Math.Sqrt(float (sq (i-x)+sq (j-y)+sq (k-z))))
                        if best >= float r then Single.NaN
                        elif inside then -float32 best else float32 best
                    AsyncSeq.init (int64 d) (fun k ->
                        let c = Chunk.create<byte> (uint64 w,uint64 h,1UL) |> Chunk.withIndex (0,0,100+int k*2)
                        c.Bytes.AsSpan().Fill 77uy
                        for i = 0 to w*h-1 do c.Bytes[i] <- if mask (i%w) (i/w) (int k) then 255uy else 0uy
                        c)
                    |> apply (StackChunk.signedDistanceBandNativeParallelCollect workers r stride)
                    |> AsyncSeq.iter (fun c ->
                        try
                            Expect.equal (c.Size,c.Index,c.SourceDepth) ((uint64 w,uint64 h,1UL),None,None) "Output"
                            for i = 0 to w*h-1 do
                                let e,a = expected (i%w) (i/w) z, (Chunk.span c)[i]
                                if Single.IsNaN e then Expect.isTrue (Single.IsNaN a) "Strict band"
                                else Expect.isTrue (MathF.Abs(e-a) <= 1e-6f*(1.f+MathF.Abs e)) "Signed distance"
                            z <- z+1
                        finally Chunk.decRef c)
                    |> Async.RunSynchronously
                    Expect.equal z d "Emit every real plane once"
                    checkCalls before ((int64 d + int64 stride - 1L)/int64 stride)
                for workers,stride in [1,1u; 3,2u; 2,4u] do
                    check 5 3 9 workers 3u stride (fun x y z -> x=2 && y=1 && z=4)
                    check 2 3 9 workers 3u stride (fun _ _ _ -> true)
                check 1 1 1 3 2u 4u (fun _ _ _ -> true)
                check 1 1 4 2 2u 2u (fun _ _ _ -> false)
                check 1 1 67 1 2u 67u (fun _ _ z -> z%4=0))

        testCase "byte logic uses active spans and bitwise operands" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let a = Chunk.create<byte> (257UL,1UL,1UL)
                let b = Chunk.create<byte> a.Size
                try
                    for i = 0 to 256 do
                        a.Bytes[i] <- byte i
                        b.Bytes[i] <- byte (i * 13 + 19)
                    let x,y = Array.copy a.Bytes, Array.copy b.Bytes
                    let check expected (c:Chunk<byte>) =
                        try
                            Expect.equal (c.Size,c.ByteLength) (a.Size,257) "Active size"
                            Expect.sequenceEqual ((Chunk.span c).ToArray()) (Array.init 257 expected) "Result"
                        finally Chunk.decRef c
                    let start = (Chunk.stats()).Created
                    for stage,op in [StackChunk.maskAnd,(&&&); StackChunk.maskOr,(|||); StackChunk.maskXor,(^^^)] do
                        AsyncSeq.singleton (Chunk.incRef a,Chunk.incRef b)
                        |> apply stage |> AsyncSeq.iter (check (fun i -> op x[i] y[i])) |> Async.RunSynchronously
                    AsyncSeq.singleton (Chunk.incRef a) |> apply StackChunk.maskNot
                    |> AsyncSeq.iter (check (fun i -> if x[i]=0uy then 1uy else 0uy)) |> Async.RunSynchronously
                    Expect.equal ((Chunk.stats()).Created-start) 4L "Only result chunks"
                    Expect.sequenceEqual a.Bytes x "Left input and guard"
                    Expect.sequenceEqual b.Bytes y "Right input and guard"
                    checkCalls before 4L
                finally
                    Chunk.decRef a
                    Chunk.decRef b)

        testCase "inversion uses scalar minus image" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let c = Chunk.create<float32> (3UL,1UL,1UL)
                [|-1.f;0.25f;2.f|].CopyTo(Chunk.span c)
                AsyncSeq.singleton c |> apply (StackChunk.invertIntensityFloat32 1.)
                |> AsyncSeq.iter (fun dst ->
                    try Expect.equal ((Chunk.span dst).ToArray()) [|2.f;0.75f;-1.f|] "Operand order"
                    finally Chunk.decRef dst)
                |> Async.RunSynchronously
                checkCalls before 1L)

        testCase "direct count merges are checked before mutation" <| fun _ ->
            let target = [|1UL; UInt64.MaxValue|]
            let original = Array.copy target
            let add = StackChunk.addCountsInto
            add [||] [||]
            Expect.throws (fun () -> add target [|1UL;1UL|]) "Overflow"
            Expect.equal target original "No partial write"
            let same = [|2UL|]
            Expect.throws (fun () -> add same same) "Reject overlapping destination"
            Expect.equal same [|2UL|] "No self-addition"
            let before = (KernelBackend.snapshot()).Calls
            let partial = [|2UL;0UL|]
            add target partial
            Expect.equal target [|3UL;UInt64.MaxValue|] "Exact counts"
            Expect.equal partial [|2UL;0UL|] "The worker histogram is read-only"
            checkCalls before 1L

        testCase "binary passes use real planes, signed anchors and clipped halos" <| fun _ ->
            let run erosion radius workers w h d =
                let stage =
                    if erosion then StackChunk.binaryErodeZonohedralParallel radius workers
                    else StackChunk.binaryDilateZonohedralParallel radius workers
                let passes = match radius with 0u -> 0 | 1u -> 3 | 3u -> 7 | _ -> 13
                let input = Array.init d (fun z ->
                    let c = Chunk.create<byte> (uint64 w,uint64 h,1UL) |> Chunk.withIndex (0,0,20+2*z)
                    c.Bytes.AsSpan().Fill 77uy
                    (Chunk.span c).Fill(if erosion then 1uy else 0uy)
                    if z = d/2 then c.Bytes[h/2*w+w/2] <- if erosion then 0uy else 1uy
                    c)
                let copies = input |> Array.map (fun c -> Array.copy c.Bytes)
                try
                    let before = (KernelBackend.snapshot()).Calls
                    let created = (Chunk.stats()).Created
                    let outputs =
                        input |> AsyncSeq.ofSeq |> AsyncSeq.map Chunk.incRef |> apply stage
                        |> AsyncSeq.map (fun c ->
                            try (Chunk.span c).ToArray()
                            finally Chunk.decRef c)
                        |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
                    checkCalls before (int64 (passes*d))
                    Expect.equal ((Chunk.stats()).Created-created) (int64 (passes*d)) "No padding rentals"
                    Expect.equal outputs.Length d "Single output per input"
                    Array.iter2 (fun (c:Chunk<byte>) bytes -> Expect.equal c.Bytes bytes "Source and guard") input copies
                    outputs
                finally Array.iter Chunk.decRef input
            balanced (fun () ->
                for erosion in [false;true] do
                    for r in [0u;1u;3u;5u;32u] do
                        for w,h,d in [1,1,1; 19,13,8] do
                            let expected = run erosion r 1 w h d
                            Expect.equal (run erosion r 3 w h d) expected "Partial batch"
                            if r = 1u then
                                for z in 0..d-1 do
                                    for y in 0..h-1 do
                                        for x in 0..w-1 do
                                            let sign = if erosion then 1 else -1
                                            let covered i n delta = i = n/2 || i = n/2 + delta
                                            let interior = x>0 && y<h-1 && z>0
                                            let touches = covered x w sign && covered y h (-sign) && covered z d sign
                                            let on = if erosion then interior && not touches else touches
                                            Expect.equal (expected[z][y*w+x]) (if on then 1uy else 0uy) "Signed XYZ anchor"
                Expect.throws (fun () -> binaryDilate 33u |> ignore) "Reject unsupported radius")

        testCase "compound morphology delegates the lines and final byte difference" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let c = Chunk.create<byte> (5UL,3UL,1UL)
                (Chunk.span c).Fill 1uy
                AsyncSeq.singleton c |> apply (StackChunk.binaryContourZonohedral false)
                |> AsyncSeq.iter (fun dst ->
                    try Expect.isTrue ((Chunk.span dst).ToArray() |> Array.forall ((=) 1uy)) "Zero exterior"
                    finally Chunk.decRef dst)
                |> Async.RunSynchronously
                checkCalls before 4L)

        testCase "three-component norms and projection use pooled planes" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let shape = 7UL,1UL,2UL
                let make x =
                    let c = Chunk.create<float32> shape
                    (Chunk.span c).Fill x
                    c
                let x = make 3.f
                let v: VectorChunk<float32> =
                    { SpatialSize=shape; Components=[|x; make 4.f; Chunk.incRef x|] }
                let basis: StackCore.VectorizedMatrix =
                    { Rows=3u; Columns=3u; Values=[1.;2.;0.; 0.;0.;-1.; 3.;1.;2.] }
                let check value (c:Chunk<float32>) =
                    Expect.equal (c.Size,c.ByteLength) (shape,56) "Active size"
                    Expect.sequenceEqual ((Chunk.span c).ToArray()) (Array.create 14 value) "Component values"
                try
                    let start = (Chunk.stats()).Created
                    for stage,expected in [vectorMagnitudeFloat32,MathF.Sqrt 34.f; vectorMagnitudeSquaredFloat32,34.f] do
                        AsyncSeq.singleton (Chunk.incRefVector v) |> apply stage
                        |> AsyncSeq.iter (fun dst ->
                            try check expected dst
                            finally Chunk.decRef dst)
                        |> Async.RunSynchronously
                    AsyncSeq.singleton (Chunk.incRefVector v) |> apply (projectVectorBasis basis)
                    |> AsyncSeq.iter (fun dst ->
                        try Array.iter2 check [|11.f;-3.f;19.f|] dst.Components
                        finally Chunk.decRefVector dst)
                    |> Async.RunSynchronously
                    Array.iter2 check [|3.f;4.f;3.f|] v.Components
                    Expect.equal ((Chunk.stats()).Created-start) 5L "No intermediate image"
                    checkCalls before 3L
                finally Chunk.decRefVector v)

        testCase "two components retain host semantics" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let run () =
                    let x = Chunk.create<float32> (1UL,1UL,1UL)
                    (Chunk.span x)[0] <- 2.f
                    let v: VectorChunk<float32> =
                        { SpatialSize=x.Size; Components=[|x; Chunk.incRef x|] }
                    AsyncSeq.singleton v |> apply vectorMagnitudeSquaredFloat32
                    |> AsyncSeq.iter (fun dst ->
                        try Expect.equal ((Chunk.span dst)[0]) 8.f "Two components"
                        finally Chunk.decRef dst)
                    |> Async.RunSynchronously
                run ()
                checkCalls before 0L)

        testCase "threshold exact inclusive mask, active bytes and metadata" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let rentals = (Chunk.stats()).Created
                for level in [-5.;0.;1.;1.1;65535.;65536.] do
                    let src = Chunk.create<uint16> (3UL,1UL,2UL)
                              |> Chunk.withIndex (1,2,3) |> Chunk.withSourceDepth 99u
                    try
                        let xs = [|0us;1us;2us;32767us;65534us;65535us|]
                        src.Bytes.AsSpan().Fill 177uy
                        xs.AsSpan().CopyTo(Chunk.span src)
                        let saved = Array.copy src.Bytes
                        let stage = StackChunk.threshold<uint16> level
                        Chunk.incRef src |> AsyncSeq.singleton |> apply stage
                        |> AsyncSeq.iter (fun dst ->
                            try
                                let t = Math.Clamp(Math.Ceiling level,0.,65535.)
                                Expect.equal (dst.Size,dst.ByteLength,dst.Index,dst.SourceDepth)
                                    (src.Size,6,src.Index,src.SourceDepth) "Metadata"
                                Expect.sequenceEqual ((Chunk.span dst).ToArray())
                                    (xs |> Array.map (fun x -> if float x >= t then 1uy else 0uy)) "Mask"
                            finally Chunk.decRef dst)
                        |> Async.RunSynchronously
                        Expect.sequenceEqual src.Bytes saved "Inactive bytes"
                    finally Chunk.decRef src
                Expect.equal ((Chunk.stats()).Created-rentals) 12L "Only source and destination"
                checkCalls before 6L)

        testCase "scalar threshold dispatch preserves typed comparisons on thick chunks" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let check level (values:'T[]) expected =
                    let stage = StackChunk.threshold<'T> level
                    let src = Chunk.create<'T> (3UL,1UL,2UL)
                              |> Chunk.withIndex (0,1,2) |> Chunk.withSourceDepth 8u
                    try
                        src.Bytes.AsSpan().Fill 77uy
                        values.AsSpan().CopyTo(Chunk.span src)
                        let saved = Array.copy src.Bytes
                        let start = (Chunk.stats()).Created
                        AsyncSeq.singleton (Chunk.incRef src) |> apply stage
                        |> AsyncSeq.iter (fun dst ->
                            try
                                Expect.equal (dst.Size,dst.ByteLength,dst.Index,dst.SourceDepth)
                                    (src.Size,6,src.Index,src.SourceDepth) "Metadata"
                                Expect.sequenceEqual ((Chunk.span dst).ToArray()) expected typeof<'T>.Name
                            finally Chunk.decRef dst)
                        |> Async.RunSynchronously
                        Expect.equal ((Chunk.stats()).Created-start) 1L "One mask, no conversion chunk"
                        Expect.sequenceEqual src.Bytes saved "Source and rental tail unchanged"
                    finally Chunk.decRef src
                let mask = [|0uy;0uy;1uy;1uy;1uy;1uy|]
                check 1.1 [|0uy;1uy;2uy;3uy;4uy;255uy|] mask
                check -2.5 [|-128y;-3y;-2y;-1y;0y;127y|] mask
                check 65534.2 [|0us;65534us;65535us;65535us;65535us;65535us|] mask
                check -12. [|Int16.MinValue;-13s;-12s;0s;5s;Int16.MaxValue|] mask
                check -1e20 [|Int16.MinValue;-13s;-12s;0s;5s;Int16.MaxValue|] (Array.create 6 1uy)
                check 16777216.5 [|Int32.MinValue;16777216;16777217;16777218;16777219;Int32.MaxValue|] mask
                check 4294967293.1 [|0u;4294967293u;4294967294u;UInt32.MaxValue;4294967294u;UInt32.MaxValue|] mask
                check 1e20 [|0u;4294967294u;UInt32.MaxValue;UInt32.MaxValue;UInt32.MaxValue;UInt32.MaxValue|] mask
                check 1.00000001 [|nanf;0.f;1.f;2.f;3.f;infinityf|] mask
                check 1.00000001 [|nan;1.;1.00000001;2.;3.;infinity|] mask
                check nan [|nan;-infinity;-1.;0.;1.;infinity|] (Array.zeroCreate 6)
                let b = 1UL <<< 53
                check (b+1UL) [|0UL;b;b+1UL;b+2UL;UInt64.MaxValue-1UL;UInt64.MaxValue|] mask
                check (-int64 b-1L) [|Int64.MinValue;-int64 b-2L;-int64 b-1L;-int64 b;0L;Int64.MaxValue|] mask
                check infinity [|0UL;UInt64.MaxValue-1UL;UInt64.MaxValue;UInt64.MaxValue;UInt64.MaxValue;UInt64.MaxValue|] mask
                check 1.1 [|Int64.MinValue;1L;2L;3L;4L;Int64.MaxValue|] mask
                checkCalls before 15L)

        testCase "wide stage contracts reject unsupported calls and budget both buffers" <| fun _ ->
            let stage = StackChunk.threshold<uint64> UInt64.MaxValue
            Expect.equal (stage.MemoryNeed (SlimPipeline.Single 7UL)) (SlimPipeline.Single 63UL) "Seven inputs and masks"
            Expect.throwsT<ArgumentException> (fun () -> threshold<uint64> "123" |> ignore) "No string coercion"
            Expect.throwsT<ArgumentException> (fun () -> threshold<int64> true |> ignore) "No boolean coercion"
            Expect.throwsT<NotSupportedException> (fun () -> median<decimal> 1 |> ignore) "Unsupported median type"
            Expect.throwsT<NotSupportedException> (fun () -> maximumFilter3D<decimal> () |> ignore) "Unsupported extrema type"

        testCase "wide pair comparisons dispatch all six relations without floating conversion" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let check (a:'T) b c =
                    for stage,expected in
                        [StackChunk.equal<'T>, [|0uy;0uy;1uy|]; StackChunk.notEqual<'T>, [|1uy;1uy;0uy|]
                         StackChunk.less<'T>, [|1uy;0uy;0uy|]; StackChunk.lessEqual<'T>, [|1uy;0uy;1uy|]
                         StackChunk.greater<'T>, [|0uy;1uy;0uy|]; StackChunk.greaterEqual<'T>, [|0uy;1uy;1uy|]] do
                        let dst = AsyncSeq.singleton (plane [|a;b;c|],plane [|b;a;c|]) |> one stage
                        try Expect.sequenceEqual ((Chunk.span dst).ToArray()) expected stage.Name
                        finally Chunk.decRef dst
                check (UInt64.MaxValue-1UL) UInt64.MaxValue 0UL
                check Int64.MinValue (Int64.MinValue+1L) Int64.MaxValue
                checkCalls before 12L)

        testCase "located Zarr byte threshold keeps layout and index" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let c = Chunk.create<byte> (3UL,1UL,2UL)
                [|0uy;1uy;2uy;3uy;4uy;255uy|].AsSpan().CopyTo(Chunk.span c)
                let located : LocatedChunk<byte> =
                    { Index = (1,0,1); Chunk = c
                      Layout = { VolumeSize = (6UL,1UL,4UL); ChunkSize = c.Size
                                 ChunkCounts = (2,1,2); PixelType = "uint8"; Components = 1u } }
                AsyncSeq.singleton located |> apply (thresholdZarrChunksUInt8 1.1)
                |> AsyncSeq.iter (fun dst ->
                    try
                        Expect.equal (dst.Index,dst.Layout) (located.Index,located.Layout) "Location"
                        Expect.sequenceEqual ((Chunk.span dst.Chunk).ToArray()) [|0uy;0uy;1uy;1uy;1uy;1uy|] "Mask"
                    finally Chunk.decRef dst.Chunk)
                |> Async.RunSynchronously
                checkCalls before 1L)

        testCase "asymmetric kernels, singletons, seams and physical boundaries" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let mutable calls = 0L
                for workers in [1;2;3;4;6;8] do
                    for w,h,d,kx,ky,kz in [1,1,1,1,1,1; 7,1,5,3,1,3; 1,4,3,1,3,5; 7,3,11,5,3,7; 3,2,5,11,11,11] do
                        let k = Array3D.init kx ky kz (fun i j l -> float32 ((i+2*j+5*l)%9-4) / float32 (4*kx*ky*kz))
                        let rentals = (Chunk.stats()).Created
                        compareVolume (StackConvolve.convolveFixedKernelNativeFloat32Parallel k workers) w h d false (reference k)
                        Expect.equal ((Chunk.stats()).Created-rentals) (int64 (2*d)) "No staging chunks"
                        calls <- calls + int64 d
                checkCalls before calls)

        testCase "Gaussian uses original normalized taps and zero exterior" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let a = StackConvolve.gaussianKernel 1.0 1
                let b = StackConvolve.gaussianKernel 1.3 2
                let k = Array3D.init 3 5 3 (fun x y z -> a[x]*b[y]*a[z])
                compareVolume (gaussianFilterXYZ 1. None 1.3 (Some 5u) 1. (Some 3u)) 7 3 5 true (reference k)
                checkCalls before 15L)

        testCase "zero Gaussian forwards the original owner without rentals or arithmetic" <| fun _ ->
            balanced (fun () ->
                let c = Chunk.create<float32> (3UL,1UL,1UL)
                        |> Chunk.withIndex (0,0,9) |> Chunk.withSourceDepth 23u
                try
                    c.Bytes.AsSpan().Fill 77uy
                    (Chunk.span c)[0] <- -0.f
                    (Chunk.span c)[1] <- BitConverter.Int32BitsToSingle 0x7fc00123
                    let saved = Array.copy c.Bytes
                    let before = (KernelBackend.snapshot()).Calls
                    let rentals = (Chunk.stats()).Created
                    for stage in [gaussianFilter 0. None; gaussianFilterXYZ -0. (Some 7u) 0. None 0. (Some 1u)] do
                        let output = AsyncSeq.singleton (Chunk.incRef c) |> apply stage
                                     |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
                        try
                            Expect.equal output.Length 1 "No dropped or padded planes"
                            Expect.isTrue (obj.ReferenceEquals(output[0],c)) "Same chunk including metadata"
                            Expect.sequenceEqual c.Bytes saved "Signed zero, NaN payload and tail"
                        finally Array.iter Chunk.decRef output
                    Expect.equal (Chunk.stats()).Created rentals "No temporary planes"
                    Expect.equal (KernelBackend.snapshot()).Calls before "No kernels"
                finally Chunk.decRef c)

        testCase "Gaussian validates skipped axes and runs only active passes" <| fun _ ->
            for sigma,width in [0.,Some 0u; -0.,Some 2u; 0.,Some UInt32.MaxValue; -1.,None; nan,None; infinity,None] do
                Expect.throwsT<ArgumentException>
                    (fun () -> gaussianFilterXYZ<float32> 0. None sigma width 0. None |> ignore) "Invalid plan"
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let taps = StackConvolve.gaussianKernel 1. 1
                let k = Array3D.init 1 3 1 (fun _ y _ -> taps[y])
                compareVolume (gaussianFilterXYZ 0. None 1. None 0. (Some 9u)) 7 3 5 true (reference k)
                compareVolume (gaussianFilterXYZ 0. None 1. (Some 1u) 0. None) 1 1 1 true
                    (fun src _ _ _ -> float ((Chunk.span src[0])[0]))
                checkCalls before 6L)

        testCase "UInt16 Gaussian uses the dedicated three-tap rounding profile" <| fun _ ->
            checkUInt16 (gaussianFilterXYZ 1. None 1. (Some 1u) 1. (Some 1u)) 3 1 1 3 1
                [|46155us;32012us;29087us|] [|29629us;35087us;21917us|]

        testCase "wide reflected extrema use independent planes, singleton axes and a partial tail" <| fun _ ->
            balanced (fun () ->
                let check (stage:Stage<Chunk<'T>,Chunk<'T>>) rows expected =
                    let sources = Array.map plane rows
                    let saved = sources |> Array.map (fun src -> Array.copy src.Bytes)
                    let before = (KernelBackend.snapshot()).Calls
                    try
                        let output =
                            sources |> AsyncSeq.ofSeq |> AsyncSeq.map Chunk.incRef |> apply stage
                            |> AsyncSeq.map (fun dst ->
                                try (Chunk.span dst).ToArray()
                                finally Chunk.decRef dst)
                            |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
                        Expect.equal output expected "Clipped Z and XY neighborhoods"
                        sources |> Array.iteri (fun i src -> Expect.sequenceEqual src.Bytes saved[i] "Source and inactive bytes")
                        checkCalls before (int64 rows.Length)
                    finally Array.iter Chunk.decRef sources
                let u = UInt64.MaxValue
                let rows = [|[|u;u-1UL;u-2UL|];[|u;u;u|];[|u;u;u|];[|0UL;u;u|]|]
                check (minimumFilter3D ()) rows
                    [|[|u-1UL;u-2UL;u-2UL|];[|u-1UL;u-2UL;u-2UL|];[|0UL;0UL;u|];[|0UL;0UL;u|]|]
                check (maximumFilter3D ()) rows (Array.create 4 (Array.create 3 u))
                let maximum = maximumFilter3D<uint16> ()
                check maximum
                    [|[|1us;0us;8us|];[|2us;3us;4us|];[|65535us;0us;1us|];[|0us;0us;6us|]|]
                    [|[|3us;8us;8us|];[|65535us;65535us;8us|];[|65535us;65535us;6us|];[|65535us;65535us;6us|]|]
                Expect.equal (maximum.MemoryNeed (SlimPipeline.Single 4096UL))
                    (SlimPipeline.Single (8UL * 4096UL * 2UL)) "UInt16 window and three workers"
                check (minimumFilter3D ()) [|[|4us;3us;1us|]|] [|[|3us;1us;1us|]|]
                check (maximumFilter3D ()) [|[|-2.f;1.f;-5.f|];[|2.f;-1.f;0.f|]|]
                    (Array.create 2 [|2.f;2.f;1.f|])
                let s = Int64.MinValue
                check (maximumFilter3D ()) [|[|s;s+1L;s|]|] [|[|s+1L;s+1L;s+1L|]|]
                check (minimumFilter3D ()) [|[|s|]|] [|[|s|]|])

        testCase "median estimates include typed pool buckets for every worker" <| fun _ ->
            let check (stage:Stage<Chunk<'T>,Chunk<'T>>) radius bytes scratchBytes =
                let planes = (2UL * radius + 6UL) * 4096UL * bytes
                Expect.equal (stage.MemoryNeed (SlimPipeline.Single 4096UL))
                    (SlimPipeline.Single (planes + 3UL * scratchBytes)) "Three concurrent scratch rentals"
            check (StackMedian.median<byte> 1 3) 1UL 1UL 32UL
            check (StackMedian.median<byte> 2 3) 2UL 1UL 16384UL
            check (StackMedian.median<byte> 3 3) 3UL 1UL 16384UL
            check (StackMedian.median<uint16> 2 3) 2UL 2UL 65536UL
            check (StackMedian.median<uint16> 3 3) 3UL 2UL 131072UL
            check (StackMedian.median<float32> 3 3) 3UL 4UL 2048UL
            let loan = uint64 (Native.WindowWorkspaceBytes 65)
            let capacity = System.Numerics.BitOperations.RoundUpToPowerOf2 loan
            check (StackMedian.median<sbyte> 32 3) 32UL 1UL (524288UL + capacity)

        testCase "typed medians match full sorted cubes with zero exterior" <| fun _ ->
            let check (stage:Stage<Chunk<'T>,Chunk<'T>>) (convert:int -> 'T) radius w h d =
                balanced (fun () ->
                    let before = (KernelBackend.snapshot()).Calls
                    let value x y z =
                        if x<0 || y<0 || z<0 || x>=w || y>=h || z>=d then Unchecked.defaultof<'T>
                        else convert ((x*13+y*23+z*37)%201)
                    let sources = Array.init d (fun z ->
                        let c = Chunk.create<'T> (uint64 w,uint64 h,1UL)
                        c.Bytes.AsSpan().Fill 91uy
                        for i = 0 to w*h-1 do (Chunk.span c)[i] <- value (i%w) (i/w) z
                        c)
                    let saved = sources |> Array.map (fun c -> Array.copy c.Bytes)
                    try
                        let mutable z = 0
                        sources |> AsyncSeq.ofSeq |> AsyncSeq.map Chunk.incRef |> apply stage
                        |> AsyncSeq.iter (fun c ->
                            try
                                Expect.equal (c.Size,c.ByteLength) (sources[z].Size,sources[z].ByteLength) "Active plane"
                                for i = 0 to w*h-1 do
                                    let range n =
                                        let r = if n=1 then 0 else radius
                                        [-r..r]
                                    let cube = [| for dz in range d do
                                                      for dy in range h do
                                                          for dx in range w do
                                                              yield value (i%w+dx) (i/w+dy) (z+dz) |]
                                    Array.sortInPlace cube
                                    Expect.equal ((Chunk.span c)[i]) cube[cube.Length/2] $"z={z} i={i}"
                                z <- z+1
                            finally Chunk.decRef c)
                        |> Async.RunSynchronously
                        Expect.equal z d "Final partial batch"
                        sources |> Array.iteri (fun i c -> Expect.sequenceEqual c.Bytes saved[i] "Source and tails")
                        checkCalls before (int64 d)
                    finally Array.iter Chunk.decRef sources)
            check (median 1) (fun n -> UInt64.MaxValue-uint64 n) 1 5 3 5
            check (median 1) (fun n -> Int64.MinValue+int64 n) 1 1 3 7
            check (median 1) byte 1 5 3 5
            check (median 1) (fun n -> uint16 (n*311)) 1 5 3 5
            check (median 1) (fun n -> n-115) 1 5 3 5
            check (median 1) (fun n -> float32 n/4.f-31.f) 1 5 3 5
            check (median 1) (fun n -> sbyte (n-100)) 1 5 3 5
            check (median 1) (fun n -> int16 (n-100)) 1 5 3 5
            check (median 1) uint32 1 5 3 5
            check (median 1) (fun n -> float n/4.-31.) 1 5 3 5
            check (StackMedian.median<uint16> 2 1) uint16 2 1 1 1
            check (StackMedian.median<byte> 0 1) byte 0 3 1 2
            for radius in [1;2;3] do
                // Cross a histogram block, then flush a partial worker batch.
                check (StackMedian.median<byte> radius 3) byte radius 67 7 8
                check (StackMedian.median<uint16> radius 3)
                    (fun n -> if n % 7 = 0 then UInt16.MaxValue else uint16 (n*327)) radius 67 7 8
            check (StackMedian.median<uint16> 3 3) (fun _ -> UInt16.MaxValue) 3 8 8 8
            check (StackMedian.median<byte> 2 3) byte 2 67 5 1

            check (median 1) byte 1 5 3 1
            check (median 32) byte 32 1 1 67

        if not missing then
            testCase "integer convolution fused witnesses and signed saturation" <| fun _ ->
                let check (values:'T[]) (taps:float32[]) expected =
                    balanced (fun () ->
                        let before = (KernelBackend.snapshot()).Calls
                        let k = Array3D.init taps.Length 1 1 (fun i _ _ -> taps[i])
                        for stage in [convolve k; convolveX taps] do
                            let src = Chunk.create<'T> (uint64 values.Length,1UL,1UL)
                            values.AsSpan().CopyTo(Chunk.span src)
                            AsyncSeq.singleton src |> apply stage |> AsyncSeq.iter (fun c ->
                                try Expect.sequenceEqual ((Chunk.span c).ToArray()) expected "Fused output"
                                finally Chunk.decRef c) |> Async.RunSynchronously
                        checkCalls before 2L)
                // In convolution order, the low-to-high input scan still fuses 7*(1/7) into -0.5.
                let taps = [|0.f;0.f;0.f;1.f/7.f;-0.5f|]
                check [|1uy;7uy;0uy;0uy;0uy|] taps [|0uy;0uy;1uy;0uy;0uy|]
                check [|1y;7y;0y;0y;0y|] taps [|0y;0y;1y;-4y;0y|]
                check [|5uy|] [|0.1f|] [|0uy|]
                check [|16777217;-16777217;Int32.MaxValue|] [|1.f|] [|16777217;-16777217;Int32.MaxValue|]
                check [|16777217;1;-16777216|] [|1.f;1.f;1.f|] [|16777218;2;-16777215|]
                check [|Int16.MinValue;Int16.MaxValue;3s|] [|-2.f|] [|Int16.MaxValue;Int16.MinValue;-6s|]

            testCase "wide stretch accepts adjacent Float64 endpoints and preserves exact integer bounds" <| fun _ ->
                balanced (fun () ->
                    let check (values:'T[]) lo hi expected =
                        let before = (KernelBackend.snapshot()).Calls
                        let dst = plane values |> AsyncSeq.singleton |> one (intensityStretch lo hi 0. 255.)
                        try Expect.sequenceEqual ((Chunk.span dst).ToArray()) expected "Wide stretch"
                        finally Chunk.decRef dst
                        checkCalls before 1L
                    check [|16777216;16777217|] 16777216. 16777217. [|0;255|]
                    check [|4294967294u;4294967295u|] 4294967294. 4294967295. [|0u;255u|]
                    check [|1.;Math.BitIncrement 1.|] 1. (Math.BitIncrement 1.) [|0.;255.|])

            testCase "formerly gated Z, Gaussian and integer kernels dispatch without padding" <| fun _ ->
                let check (stage:Stage<Chunk<'T>,Chunk<'T>>) (data:'T[]) expected passes =
                    balanced (fun () ->
                        let before = (KernelBackend.snapshot()).Calls
                        let rentals = (Chunk.stats()).Created
                        let mutable z = 0
                        data |> AsyncSeq.ofSeq |> AsyncSeq.map (fun v ->
                            let c = Chunk.create<'T> (1UL,1UL,1UL)
                            (Chunk.span c)[0] <- v
                            c)
                        |> apply stage |> AsyncSeq.iter (fun c ->
                            try
                                Expect.equal ((Chunk.span c)[0]) (Array.get expected z) "Typed Z output"
                                z <- z+1
                            finally Chunk.decRef c)
                        |> Async.RunSynchronously
                        Expect.equal z data.Length "Depth"
                        Expect.equal ((Chunk.stats()).Created-rentals) (int64 ((1+passes)*z)) "Clipped rentals"
                        checkCalls before (int64 (passes*z)))
                check (convolve<byte> kernel) [|4uy;3uy;1uy|] [|7uy;8uy;4uy|] 1
                check (convolve<int16> kernel) [|-4s;3s;1s|] [|-1s;0s;4s|] 1
                check (convolveZ<sbyte> [|1.f;0.f;-1.f|]) [|5y;7y;3y|] [|7y;-2y;-7y|] 1
                check (convolveX<byte> [|1.f;0.1f;-1.f|]) [|5uy|] [|0uy|] 1
                check (convolve<uint16> (Array3D.create 1 1 13 1.f)) [|1us;2us|] [|3us;3us|] 1
                check (convolve<float32> (Array3D.create 1 1 13 1.f)) [|1.f;2.f|] [|3.f;3.f|] 1
                let gaussianPoint sigma radius v =
                    let center = (StackConvolve.gaussianKernel sigma radius)[radius]
                    let pass x = MathF.Round(MathF.FusedMultiplyAdd(x,center,0.f))
                    v |> pass |> pass |> pass
                check (gaussianFilter<uint16> 1. (Some 65u)) [|65001us|] [|uint16 (gaussianPoint 1. 32 65001.f)|] 3
                check (gaussianFilter<byte> 1. None) [|255uy|] [|byte (gaussianPoint 1. 1 255.f)|] 3

            testCase "long clipped support shares borrowed planes across workers" <| fun _ ->
                balanced (fun () ->
                    let taps = Array.init 65 (fun i -> float32 (i-27)/7.f)
                    let k = Array3D.init 1 1 65 (fun _ _ i -> taps[i])
                    for workers in [1;3] do
                        for stage in [StackConvolve.convolveFixedKernelNativeParallel<float32> k workers
                                      StackConvolve.convolveNativeZParallelCollect<float32> taps workers] do
                            let before = (KernelBackend.snapshot()).Calls
                            let rentals = (Chunk.stats()).Created
                            let mutable z = 0
                            input 1 1 68 |> apply stage |> AsyncSeq.iter (fun c ->
                                try
                                    let mutable expected = 0.f
                                    for j = max 0 (z-32) to min 67 (z+32) do
                                        expected <- MathF.FusedMultiplyAdd(float32 (j+1),taps[z-j+32],expected)
                                    Expect.equal (BitConverter.SingleToInt32Bits ((Chunk.span c)[0]))
                                        (BitConverter.SingleToInt32Bits expected) "FMA order"
                                    z <- z+1
                                finally Chunk.decRef c) |> Async.RunSynchronously
                            Expect.equal z 68 "Partial final batch"
                            Expect.equal ((Chunk.stats()).Created-rentals) 136L "No padded planes"
                            checkCalls before 68L)

        testCase "integer convolution on XY planes preserves exact taps, clipping and saturation" <| fun _ ->
            let check (values:'T[]) lo hi =
                balanced (fun () ->
                    let before = (KernelBackend.snapshot()).Calls
                    let k = Array3D.zeroCreate<float32> 3 3 1
                    k[1,0,0] <- -0.5f
                    k[1,1,0] <- 2.f
                    k[2,2,0] <- 0.25f
                    let sample x y =
                        if x<0 || x>=5 || y<0 || y>=3 then 0.
                        else Convert.ToDouble(box values[y*5+x])
                    let expected = Array.init 15 (fun i ->
                        let x,y = i%5,i/5
                        let sum = 2.*sample x y - 0.5*sample x (y+1) + 0.25*sample (x-1) (y-1)
                        Math.Clamp(Math.Round sum,lo,hi))
                    let src = Chunk.create<'T> (5UL,3UL,1UL) |> Chunk.withIndex (0,0,8)
                    try
                        src.Bytes.AsSpan().Fill 77uy
                        values.AsSpan().CopyTo(Chunk.span src)
                        let saved = Array.copy src.Bytes
                        let start = (Chunk.stats()).Created
                        for workers in [1;3] do
                            let stage = StackConvolve.convolveFixedKernelNativeParallel<'T> k workers
                            AsyncSeq.init 5L (fun _ -> Chunk.incRef src) |> apply stage
                            |> AsyncSeq.iter (fun c ->
                                try
                                    Expect.equal (c.Size,c.ByteLength,c.Index) (src.Size,src.ByteLength,None) "Fixed output"
                                    for i = 0 to 14 do
                                        Expect.equal (Convert.ToDouble(box ((Chunk.span c)[i]))) expected[i] "Exact XY result"
                                finally Chunk.decRef c)
                            |> Async.RunSynchronously
                        Expect.sequenceEqual src.Bytes saved "Input and inactive tail"
                        Expect.equal ((Chunk.stats()).Created-start) 10L "Only output rentals"
                        checkCalls before 10L
                    finally Chunk.decRef src)
            let data = [|0;1;2;3;4;5;7;9;11;13;255;0;1;2;255|]
            check (Array.map byte data) 0. 255.
            check (Array.map (fun x -> sbyte (x-128)) data) -128. 127.
            check (Array.map (fun x -> int16 (x*257-32768)) data) -32768. 32767.

        testCase "integer convolution axes round each pass and preserve metadata" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let run (values:'T[]) (stage:Stage<Chunk<'T>,Chunk<'T>>) expected =
                    let c = Chunk.create<'T> (3UL,2UL,1UL) |> Chunk.withIndex (0,0,7) |> Chunk.withSourceDepth 10u
                    values.AsSpan().CopyTo(Chunk.span c)
                    AsyncSeq.singleton c |> apply stage |> AsyncSeq.iter (fun dst ->
                        try
                            Expect.equal (dst.Index,dst.SourceDepth) (Some (0,0,7),Some 10u) "Center metadata"
                            Expect.sequenceEqual ((Chunk.span dst).ToArray()) expected "Axis output"
                        finally Chunk.decRef dst)
                    |> Async.RunSynchronously
                let taps = [|0.5f;0.f;-0.5f|]
                let xy = convolveX<byte> taps
                taps[1] <- 0.1f
                run [|1uy;3uy;8uy;7uy;5uy;9uy|] xy [|2uy;4uy;0uy;2uy;1uy;0uy|]
                run [|1y;3y;5y;-1y;-3y;-5y|] (convolveY [|0.5f;0.f;-0.5f|]) [|0y;-2y;-2y;0y;-2y;-2y|]
                run [|1uy;3uy;5uy;7uy;9uy;11uy|] (convolveZ [|0.5f|]) [|0uy;2uy;2uy;4uy;4uy;6uy|]
                checkCalls before 3L)

        testCase "UInt16 ties, saturation and signed fractional convolution" <| fun _ ->
            let point weight = convolve<uint16> (Array3D.create 1 1 1 weight)
            let row = [|1us;3us;5us;32768us;65535us|]
            checkUInt16 (point 0.5f) 5 1 1 1 1 row [|0us;2us;2us;16384us;32768us|]
            checkUInt16 (point 2.f) 5 1 1 1 1 row [|2us;6us;10us;65535us;65535us|]
            checkUInt16 (point -1.f) 5 1 1 1 1 row (Array.zeroCreate 5)
            let k = Array3D.init 3 1 1 (fun i _ _ -> [|0.f;1.f/7.f;-0.5f|].[i])
            checkUInt16 (convolve k) 3 1 1 1 1 [|1us;7us;10us|] [|0us;1us;0us|]
            for workers in [1;3;8] do
                let w,h,d = 131,3,7
                let data = Array.init (w*h*d) (fun i -> uint16 ((i*179+17)%65536))
                let k = Array3D.init 3 1 5 (fun x _ z -> float32 (x+2*z-4) / 16.f)
                let expected = Array.init data.Length (fun i ->
                    let mutable sum = 0.f
                    for dz = -2 to 2 do
                        for dx = -1 to 1 do
                            let j = i + dz*w*h + dx
                            if j>=0 && j<data.Length && i%w+dx>=0 && i%w+dx<w then
                                sum <- sum + float32 data[j] * k[1-dx,0,2-dz]
                    uint16 (Math.Clamp(MathF.Round sum,0.f,65535.f)))
                checkUInt16 (StackConvolve.convolveFixedKernelNativeParallel k workers) w h d 1 5 data expected

        testCase "UInt16 Gaussian rounds into a pooled plane after each axis" <| fun _ ->
            // ChunkProcessing tests/fixtures/gaussian-3d.json, defaults, StackProcessing checkpoints.
            let u = Array.map uint16
            let data = u [|0;1;7;9;13;19;27;3;31;11;45;2;43;17;5;21;6;0;20;9;8;2;13;40|]
            let check stage kz values = checkUInt16 stage 4 2 3 3 kz data (u values)
            // A length-one pass is identity, exposing X and XY without changing the DSL.
            check (gaussianFilterXYZ 1. None 1. (Some 1u) 1. (Some 1u)) 1
                [|0;2;6;6;11;20;18;9;17;26;24;13;24;21;13;11;3;7;12;10;4;7;17;22|]
            check (gaussianFilterXYZ 1. None 1. None 1. (Some 1u)) 1
                [|3;6;8;5;5;10;10;6;14;18;14;9;16;17;12;9;2;5;10;11;3;5;11;13|]
            check (gaussianFilter 1. None) 3
                [|5;8;7;5;7;9;8;5;8;11;11;8;9;12;11;9;5;7;8;7;6;7;8;8|]

        testCase "UInt16 wide Gaussian distinguishes fused and historical C++ axis rounding" <| fun _ ->
            let make w h =
                gaussianFilterXYZ<uint16> 1. (Some (uint w)) 1. (Some (uint h)) 1. (Some 1u)
            balanced (fun () ->
                // These X and singleton-width Y neighborhoods distinguish the
                // optimized C++ reduction from a fused multiply-add at every tap.
                let taps = StackConvolve.gaussianKernel 1. 3
                for w,h,values in [7,1,[|12070;64950;5757;24685;29366;62365;49555|]
                                   1,7,[|41578;18487;40871;38259;12279;44097;27252|]] do
                    let data = Array.map uint16 values
                    let axis =
                        if w=7 then ChunkCore.ChunkFunctions.convolveNativeX<uint16> taps
                        else ChunkCore.ChunkFunctions.convolveNativeY<uint16> taps
                    let direct () =
                        let c = Chunk.create<uint16> (uint64 w,uint64 h,1UL)
                        data.AsSpan().CopyTo(Chunk.span c)
                        try
                            let output = axis c
                            try (Chunk.span output).ToArray()
                            finally Chunk.decRef output
                        finally Chunk.decRef c
                    let fused = Array.init data.Length (fun x ->
                        let mutable sum = 0.f
                        for j = max 0 (x-3) to min 6 (x+3) do
                            sum <- MathF.FusedMultiplyAdd(float32 data[j],taps[x-j+3],sum)
                        uint16 (MathF.Round sum))
                    Expect.equal fused[3] (if w=7 then 25501us else 31816us) "Reviewed center"
                    Expect.sequenceEqual (direct ()) fused "Direct chunk API"
                    checkUInt16 (make w h) w h 1 3 1 data fused)

        testCase "convolution samples p minus offset and rising ramps have positive derivatives" <| fun _ ->
            balanced (fun () ->
                let check stage expected =
                    let dst = plane [|1.f;2.f;3.f|] |> AsyncSeq.singleton |> one stage
                    try Expect.sequenceEqual ((Chunk.span dst).ToArray()) expected "Zero exterior"
                    finally Chunk.decRef dst
                let taps = [|1.f;0.f;0.f|]
                check (convolveX taps) [|2.f;3.f;0.f|]
                check (convolve (Array3D.init 3 1 1 (fun x _ _ -> taps[x]))) [|2.f;3.f;0.f|]
                check (finiteDiffX 1u) [|1.f;1.f;-1.f|])

        testCase "axis kernels include long Z support and sixth derivatives" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let taps = Array.init 63 (fun i -> float32 (i-31) / 64.f)
                compareVolume (convolveZ taps) 7 3 5 true (reference (Array3D.init 1 1 63 (fun _ _ z -> taps[z])))
                let diff = finiteDiffKernel1D 6u
                compareVolume (finiteDiffX 6u) 13 1 5 true (reference (Array3D.init diff.Length 1 1 (fun x _ _ -> diff[x])))
                checkCalls before 10L)

        testCase "open integer ranges dispatch once without rounding a bound down to the maximum" <| fun _ ->
            balanced (fun () ->
                let check (values:'T[]) lo hi calls expected =
                    let before = (KernelBackend.snapshot()).Calls
                    let dst = plane values |> AsyncSeq.singleton |> one (StackChunk.thresholdRange lo hi)
                    try Expect.sequenceEqual ((Chunk.span dst).ToArray()) expected "Inclusive range"
                    finally Chunk.decRef dst
                    checkCalls before calls
                check [|0uy;127uy;128uy;255uy|] 127.1 infinity 1L [|0uy;0uy;1uy;1uy|]
                check [|-128y;-1y;127y|] -infinity 127. 1L [|1uy;1uy;1uy|]
                check [|-2s;-1s;32767s|] -1.5 infinity 1L [|0uy;1uy;1uy|]
                check [|65534us;65535us|] 65535. 65535. 1L [|0uy;1uy|]
                check [|255uy|] 256. infinity 2L [|0uy|]
                check [|254uy;255uy|] 254. 254. 2L [|1uy;0uy|])

        testCase "byte threshold, Float32 pointwise operations and casts" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let run stage (values:'T[]) (expected:'U[]) =
                    let c = Chunk.create<'T> (3UL,1UL,2UL)
                    values.AsSpan().CopyTo(Chunk.span c)
                    AsyncSeq.singleton c |> apply stage |> AsyncSeq.iter (fun dst ->
                        try Expect.sequenceEqual ((Chunk.span dst).ToArray()) expected "Active samples"
                        finally Chunk.decRef dst) |> Async.RunSynchronously
                let bytes = [|0uy;1uy;2uy;3uy;4uy;255uy|]
                let x = Array.map float32 bytes
                run (StackChunk.threshold 1.1) bytes [|0uy;0uy;1uy;1uy;1uy;1uy|]
                run (cast<byte,float32>) bytes x
                run (cast<float32,uint16>) [|-1.f;0.5f;1.5f;2.5f;70000.f;Single.NaN|] [|0us;0us;2us;2us;65535us;0us|]
                run (scalarSub 2.) x (Array.map (fun v -> 2.f-v) x)
                run (divScalar 2.) x (Array.map (fun v -> v/2.f) x)
                run squareFloat32 x (Array.map (fun v -> v*v) x)
                run (shiftScale -1. 2.) x (Array.map (fun v -> (v-1.f)*2.f) x)
                run (StackChunk.thresholdRange 1. 3.) x [|0uy;1uy;1uy;1uy;0uy;0uy|]
                checkCalls before 8L)

        testCase "extended clamp: native dispatch and stable bits across uneven splits" <| fun _ ->
            balanced (fun () ->
                let values = [| -infinityf; -2.f; -0.f; 0.f; 2.f; infinityf; nanf |]
                let samples = Array.append values values
                let check lo hi (expected:float32[]) =
                    let stage = clamp<float32> lo hi
                    for lengths in [[14]; [1; 8; 5]] do
                        let mutable start = 0
                        for n in lengths do
                            let src = plane samples[start..start+n-1]
                                      |> Chunk.withIndex (1,2,3) |> Chunk.withSourceDepth 7u
                            try
                                let saved = Array.copy src.Bytes
                                let calls = (KernelBackend.snapshot()).Calls
                                let created = (Chunk.stats()).Created
                                let dst = AsyncSeq.singleton (Chunk.incRef src) |> one stage
                                try
                                    checkCalls calls 1L
                                    Expect.equal ((Chunk.stats()).Created-created) 1L "Only the result"
                                    Expect.equal (dst.Size,dst.ByteLength) (src.Size,4*n) "Active span"
                                    Expect.equal (dst.Index,dst.SourceDepth) (None,None) "Unary output"
                                    for i = 0 to n-1 do
                                        let x = (Chunk.span dst)[i]
                                        let y = expected[(start+i) % expected.Length]
                                        if Single.IsNaN y then Expect.isTrue (Single.IsNaN x) "NaN propagation"
                                        else Expect.equal (BitConverter.SingleToInt32Bits x) (BitConverter.SingleToInt32Bits y) "Clamp bits"
                                finally Chunk.decRef dst
                                Expect.sequenceEqual src.Bytes saved "Source including pool tail"
                                Expect.equal src.RefCount.Value 1 "Only test owner retained"
                            finally Chunk.decRef src
                            start <- start + n
                check -1. 1. [|-1.f;-1.f;-0.f;0.f;1.f;1.f;nanf|]
                check -infinity infinity values
                check 0. infinity [|0.f;0.f;0.f;0.f;2.f;infinityf;nanf|]
                check -0. 0. [|-0.f;-0.f;-0.f;0.f;0.f;0.f;nanf|]
                check 0. -0. [|-0.f;-0.f;-0.f;-0.f;-0.f;-0.f;nanf|]
                check 2. -0. [|-0.f;-0.f;-0.f;-0.f;-0.f;-0.f;nanf|]
                check nan 1. [|nanf|]
                check 1. nan [|nanf|])

        testCase "extended clamp: a rejected short span releases both rentals" <| fun _ ->
            balanced (fun () ->
                let before = KernelBackend.snapshot()
                let src = plane [|1.f;2.f;3.f|]
                Expect.throws (fun () ->
                    AsyncSeq.singleton { src with ByteLength = 8 }
                    |> one (clamp 2. -1.) |> Chunk.decRef) "Short input"
                Expect.equal (KernelBackend.snapshot()).Errors (before.Errors+1L) "Native rejection"
                checkCalls before.Calls 0L)

        testCase "pair operations and comparison keep operand order" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let run stage (a:'T[]) (b:'T[]) expected =
                    let make (xs:'T[]) =
                        let c = Chunk.create<'T> (uint64 xs.Length,1UL,1UL)
                        xs.AsSpan().CopyTo(Chunk.span c)
                        c
                    AsyncSeq.singleton (make a,make b) |> apply stage |> AsyncSeq.iter (fun dst ->
                        try Expect.sequenceEqual ((Chunk.span dst).ToArray()) expected "Pair values"
                        finally Chunk.decRef dst) |> Async.RunSynchronously
                run subPair [|3.f;-2.f|] [|1.f;3.f|] [|2.f;-5.f|]
                run minOfPair [|Single.NaN;4.f|] [|1.f;2.f|] [|1.f;2.f|]
                run StackChunk.greaterEqual [|1us;3us|] [|1us;4us|] [|1uy;0uy|]
                run StackChunk.less [|1uy;3uy|] [|1uy;4uy|] [|0uy;1uy|]
                run StackChunk.notEqual [|Single.NaN;3.f|] [|Single.NaN;3.f|] [|1uy;0uy|]
                checkCalls before 5L)

        testCase "fused derivatives preserve mixed terms, boundaries and component metadata" <| fun _ ->
            balanced (fun () ->
                for w,h,d in [5,3,5; 1,3,2; 3,1,1; 1,1,1] do
                    let value x y z =
                        if x<0 || y<0 || z<0 || x>=w || y>=h || z>=d then 0.f
                        else float32 (x*x + 2*y*y + 3*z*z + 4*x*y - 5*x*z + 6*y*z + 1)
                    let dx f x y z = (f (x+1) y z - f (x-1) y z)*0.5f
                    let dy f x y z = (f x (y+1) z - f x (y-1) z)*0.5f
                    let dz f x y z = (f x y (z+1) - f x y (z-1))*0.5f
                    let xx x y z = value (x-1) y z - 2.f*value x y z + value (x+1) y z
                    let yy x y z = value x (y-1) z - 2.f*value x y z + value x (y+1) z
                    let zz x y z = value x y (z-1) - 2.f*value x y z + value x y (z+1)
                    let check stage (expected:(int -> int -> int -> float32)[]) =
                        let before = (KernelBackend.snapshot()).Calls
                        let rentals = (Chunk.stats()).Created
                        let mutable z = 0
                        AsyncSeq.init (int64 d) (fun k ->
                            let c = Chunk.create<float32> (uint64 w,uint64 h,1UL)
                            for i = 0 to w*h-1 do (Chunk.span c)[i] <- value (i%w) (i/w) (int k)
                            c |> Chunk.withIndex (0,0,int k+10) |> Chunk.withSourceDepth 100u)
                        |> apply stage |> AsyncSeq.iter (fun (v:VectorChunk<float32>) ->
                            try
                                Expect.equal v.Components.Length expected.Length "Component count"
                                v.Components |> Array.iteri (fun j c ->
                                    Expect.equal (c.Index,c.SourceDepth) (Some (0,0,z+10),Some 100u) "Center"
                                    for i = 0 to w*h-1 do
                                        Expect.equal ((Chunk.span c)[i]) (expected[j] (i%w) (i/w) z) "Component")
                                z <- z+1
                            finally Chunk.decRefVector v)
                        |> Async.RunSynchronously
                        Expect.equal z d "Final partial batch"
                        checkCalls before (int64 d)
                        Expect.equal ((Chunk.stats()).Created-rentals) (int64 (d*(1+expected.Length))) "Only inputs and results"
                    check (gradientVector 0. 1u) [|dx value; dy value; dz value|]
                    check (hessianUpper 0. 1) [|xx; dy (dx value); dz (dx value); yy; dz (dy value); zz|])

        testCase "fused Sobel and Laplacian match zero exterior stencils" <| fun _ ->
            balanced (fun () ->
                let sobel axis =
                    Array3D.init 3 3 3 (fun x y z ->
                        let smooth i = if i=1 then 0.5f else 0.25f
                        match axis with
                        | 0 -> float32 (x-1)*smooth y*smooth z
                        | 1 -> smooth x*float32 (y-1)*smooth z
                        | _ -> smooth x*smooth y*float32 (z-1))
                let kernels = Array.init 3 sobel
                let trace = Array3D.init 3 3 3 (fun x y z ->
                    match Math.Abs(x-1) + Math.Abs(y-1) + Math.Abs(z-1) with
                    | 0 -> -6.f | 1 -> 1.f | _ -> 0.f)
                for w,h,d in [5,3,5; 1,3,2; 3,1,1; 1,1,1] do
                    let before = (KernelBackend.snapshot()).Calls
                    compareVolume (laplacian 0. None) w h d false (reference trace)
                    compareVolume (sobelMagnitude ()) w h d false (fun src x y z ->
                        kernels |> Array.sumBy (fun k -> let a = reference k src x y z in a*a) |> Math.Sqrt)
                    checkCalls before (2L*int64 d))

        testCase "dense histograms accumulate active signed and unsigned samples across batches" <| fun _ ->
            balanced (fun () ->
                let check (values:'T[]) =
                    for stage,merges in [imageHistogramDense<'T> (),0L; StackChunk.histogramDenseReducerParallel<'T> 2,1L] do
                        let before = (KernelBackend.snapshot()).Calls
                        let results =
                            AsyncSeq.init 5L (fun _ ->
                                let c = Chunk.create<'T> (3UL,1UL,1UL)
                                c.Bytes.AsSpan().Fill 77uy
                                values.AsSpan().CopyTo(Chunk.span c)
                                c)
                            |> apply stage |> AsyncSeq.toListAsync |> Async.RunSynchronously
                        let expected = Map.ofList [values[0],10UL; values[1],5UL]
                        Expect.equal (List.exactlyOne results).Counts expected "Accumulate, do not overwrite"
                        checkCalls before (5L+merges)
                check [|0uy;255uy;0uy|]
                check [|SByte.MinValue;SByte.MaxValue;SByte.MinValue|]
                check [|0us;65535us;0us|]
                check [|Int16.MinValue;Int16.MaxValue;Int16.MinValue|])

        testCase "structure tensor uses one fused product per plane in symmetric order" <| fun _ ->
            balanced (fun () ->
                let run stage =
                    AsyncSeq.init 5L (fun z ->
                        let c = Chunk.create<float32> (17UL,3UL,1UL)
                        for i = 0 to 50 do
                            (Chunk.span c)[i] <- float32 (2*(i%17) - 3*(i/17) + 5*int z)
                        c)
                    |> apply stage
                    |> AsyncSeq.map (fun (v:VectorChunk<float32>) ->
                        try v.Components |> Array.map (fun c -> (Chunk.span c).ToArray())
                        finally Chunk.decRefVector v)
                    |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
                for workers in [1;3] do
                    let gradients = run (StackChunk.gradientVectorNativeParallelCollect workers 0. 1)
                    let before = (KernelBackend.snapshot()).Calls
                    let tensors = run (StackChunk.structureTensorNativeParallelCollect workers 0. 1 0. 1)
                    checkCalls before 10L
                    Expect.equal tensors.Length 5 "Partial final batch"
                    for z = 0 to 4 do
                        let g = gradients[z]
                        let expected =
                            [| for a,b in [0,0;0,1;0,2;1,1;1,2;2,2] ->
                                   Array.map2 (*) g[a] g[b] |]
                        Expect.equal tensors[z] expected "Exact XX XY XZ YY YZ ZZ")

        testCase "compound derivatives use fused planes without extra smoothing" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let vector stage count =
                    input 5 3 5 |> apply stage |> AsyncSeq.iter (fun v ->
                        try Expect.equal (Chunk.vectorComponentCount v) count "Component count"
                        finally Chunk.decRefVector v) |> Async.RunSynchronously
                vector (gradientVector 1. 3u) 3u
                vector (hessianUpper 0. 1) 6u
                vector (structureTensor 0. 1 1. 1) 6u
                for stage in [laplacian 0. (Some 3u); laplacian 0. None; sobelMagnitude ()] do
                    input 5 3 5 |> apply stage |> AsyncSeq.iter Chunk.decRef |> Async.RunSynchronously
                // Tensor: gradient, outer product, then XYZ smoothing on six components.
                checkCalls before (5L * (4L+1L+20L+1L+1L+1L)))

        testCase "ordered Float32 reductions reset between runs" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let one stage source =
                    source |> apply stage |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.exactlyOne
                let stats = computeStats<float32> ()
                for _ in 1..2 do
                    let result = one stats (input 1 1 3)
                    Expect.equal (result.NumPixels,result.Mean,result.Var,result.Min,result.Max,result.Sum)
                        (3UL,2.,1.,1.,3.,6.) "Sample variance"
                    let vectors = input 1 1 2 |> AsyncSeq.map (fun c ->
                        { SpatialSize=c.Size; Components=[|c; Chunk.incRef c; Chunk.incRef c|] } : VectorChunk<float32>)
                    Expect.equal (one covarianceMatrix vectors).Values (List.replicate 9 0.25) "Population covariance"
                    for op,expected in ["identity",3.f; "abs",3.f; "square",5.f; "sqrt",1.f+MathF.Sqrt 2.f; "log",float32 (Math.Log 6.)] do
                        let dst = one (sumProjection op) (input 3 1 2)
                        try
                            for actual in (Chunk.span dst).ToArray() do
                                Expect.isTrue (MathF.Abs(actual-expected) < 1e-6f) op
                        finally Chunk.decRef dst
                checkCalls before 36L)

        testCase "invalid convolutions fail before enumeration; zero radius needs no runtime" <| fun _ ->
            let before = KernelBackend.snapshot()
            let unsupported f = Expect.throwsT<NotSupportedException> f "No retired fallback"
            unsupported (fun () -> convolve<uint64> kernel |> ignore)
            unsupported (fun () -> convolveZ<double> [|1.f|] |> ignore)

            unsupported (fun () -> convolve<float32> (Array3D.create 1 1 1 Single.NaN) |> ignore)
            binaryDilate 0u |> ignore
            binaryErode 0u |> ignore
            Expect.equal ((KernelBackend.snapshot()).Unsupported-before.Unsupported) 3L "Only invalid kernels"

        if not missing then
            testCase "binding supports numerical API revision 11 and a compatible runtime" <| fun _ ->
                Expect.isTrue (Native.ApiRevision >= 11u) "StackProcessing requires numerical API revision 11 or later"
                Expect.isTrue Native.IsAvailable $"Native initialization failed: {Native.UnavailableReason}"
                Expect.isNull Native.UnavailableReason "Compatible numerical runtime"

        if missing then
            testCase "missing wrapper or native library is observable" <| fun _ ->
                let before = KernelBackend.snapshot()
                let mandatory =
                    [ (fun () -> convolve<float32> kernel |> ignore)
                      (fun () -> convolve<byte> (Array3D.create 1 1 1 1.f) |> ignore)
                      (fun () -> convolveX<sbyte> [|0.5f|] |> ignore)
                      (fun () -> gaussianFilter<float32> 0. None |> ignore)
                      (fun () -> binaryDilate 3u |> ignore)
                      (fun () -> binaryErode 3u |> ignore)
                      (fun () -> median<int32> 1 |> ignore)
                      (fun () -> sobelMagnitude () |> ignore)
                      (fun () -> StackChunk.resample2DNative<byte> "linear" 3u 2u 1. 1. |> ignore)
                      (fun () -> signedDistanceBand 2u 3u |> ignore) ]
                let selections =
                    [ (fun () -> threshold<int16> -1.5 |> ignore)
                      (fun () -> threshold<uint16> 1.5 |> ignore)
                      (fun () -> threshold<uint64> UInt64.MaxValue |> ignore)
                      (fun () -> median<int64> 1 |> ignore)
                      (fun () -> minimumFilter3D<uint64> () |> ignore)
                      (fun () -> histogramEqualization<int64,_> (Map.ofList [0L,1UL]) |> ignore)
                      (fun () -> histogramEqualization<uint16,_> (Map.ofList [0us,1UL]) |> ignore)
                      (fun () -> histogramEqualization<byte,_> (ChunkCore.ChunkFunctions.UInt8Counts (Array.create 256 1UL)) |> ignore)
                      (fun () -> symmetricMatrixEigensystem () |> ignore)
                      (fun () -> fft.Build() |> ignore)
                      (fun () -> (fft3DRealXY 2).Build() |> ignore)
                      (fun () -> addNormalNoise<float32> 0. 1. |> ignore)
                      (fun () -> addPoissonNoiseWithSeed<byte> 42UL 3. |> ignore)
                      (fun () -> addSaltAndPepperNoise<double> 0.5 None None |> ignore)
                      (fun () -> imageHistogramDense<byte> () |> ignore)
                      (fun () -> imageHistogramLeftEdges<int32> [0.;1.] |> ignore)
                      (fun () -> computeStats<double> () |> ignore)
                      (fun () -> sumProjection<uint16> "square" |> ignore)
                      (fun () -> (cast<double,byte>).Build() |> ignore)
                      (fun () -> (vectorCast<double,byte>).Build() |> ignore)
                      (fun () -> (intensityStretch 0. 1. 1. 0. : Stage<Chunk<uint16>,Chunk<uint16>>).Build() |> ignore)
                      (fun () -> maskOr.Build() |> ignore)
                      (fun () -> vectorMagnitudeSquaredFloat32.Build() |> ignore) ]
                for select in mandatory @ selections do
                    try
                        select ()
                        failtest $"Expected selection to fail: {select.GetType().Name}"
                    with :? PlatformNotSupportedException as ex ->
                        let expected = Environment.GetEnvironmentVariable("SP_TEST_UNAVAILABLE_REASON")
                        if not (String.IsNullOrEmpty expected) then
                            Expect.stringContains ex.Message expected "Preserve the binding's compatibility diagnostic"
                Expect.equal ((KernelBackend.snapshot()).Unavailable-before.Unavailable)
                    (int64 (mandatory.Length + selections.Length)) "ABI unavailable"

        if not missing then
            testCase "Rust fractional geometry matches independent interpolation on non-square planes" <| fun _ ->
                balanced (fun () ->
                    let check (convert:int -> 'T) =
                        let make offset =
                            let c = Chunk.create<'T> (7UL,3UL,1UL)
                            for i = 0 to 20 do (Chunk.span c)[i] <- convert ((offset+i*17)%121)
                            c
                        let lower,upper = make 0,make 57
                        let compare (expected:Chunk<'T>) run =
                            try
                                let actual:Chunk<'T> = run ()
                                try
                                    Expect.equal actual.Size expected.Size "Shape"
                                    let a = Chunk.span actual
                                    let b = Chunk.span expected
                                    for i = 0 to a.Length-1 do
                                        if typeof<'T> = typeof<float32> then
                                            let x,y = Convert.ToDouble(box a[i]),Convert.ToDouble(box b[i])
                                            Expect.isTrue (Math.Abs(x-y) <= 1e-6*(1.+Math.Abs y)) "Float32 interpolation"
                                        elif typeof<'T> = typeof<double> then
                                            let x,y = Convert.ToDouble(box a[i]),Convert.ToDouble(box b[i])
                                            Expect.isTrue (Math.Abs(x-y) <= 1e-12*(1.+Math.Abs y)) "Float64 interpolation"
                                        else Expect.equal a[i] b[i] "Round only after Z"
                                finally Chunk.decRef actual
                            finally Chunk.decRef expected
                        let lerp (a:float) b t = Math.FusedMultiplyAdd(b-a,t,a)
                        let sample (src:Chunk<'T>) nearest x y =
                            let get i j = Convert.ToDouble(box ((Chunk.span src)[j*7+i]))
                            if nearest then
                                let i,j = int (floor (x+0.5)),int (floor (y+0.5))
                                if i<0 || j<0 || i>=7 || j>=3 then 0. else get i j
                            elif x<0. || y<0. || x>6. || y>2. then 0.
                            else
                                let i,j = int x,int y
                                let row k = lerp (get i k) (get (min 6 (i+1)) k) (x-float i)
                                lerp (row j) (row (min 2 (j+1))) (y-float j)
                        let reference w h f =
                            let dst = Chunk.create<'T> (uint64 w,uint64 h,1UL)
                            for i = 0 to w*h-1 do
                                let value:float = f (float (i%w)) (float (i/w))
                                (Chunk.span dst)[i] <- unbox (Convert.ChangeType(value,typeof<'T>))
                            dst
                        let rotated angle dx dy x y =
                            let c,s = cos angle,sin angle
                            let u,v = x-1.3-dx,y-1.1-dy
                            sample lower false (Math.FusedMultiplyAdd(c,u,-s*v)+1.3) (Math.FusedMultiplyAdd(s,u,c*v)+1.1)
                        try
                            let rotation,shift = (1.3,1.1,-0.31),(0.7,-0.23)
                            compare (reference 7 3 (rotated 0.31 0.7 -0.23))
                                (fun () -> euler2DTransform rotation shift lower)
                            compare (reference 7 3 (rotated 0.31 0. 0.))
                                (fun () -> ChunkCore.NativeKernels.euler2D false (1.3,1.1,0.31) (0.,0.) lower)
                            for nearest in [true;false] do
                                let scaled c x y = sample c nearest (x*0.8) (y*0.9)
                                compare (reference 9 4 (scaled lower))
                                    (fun () -> ChunkCore.NativeKernels.resample2D nearest 9u 4u 0.8 0.9 lower)
                                compare (reference 9 4 (fun x y ->
                                    let a = scaled lower x y
                                    if nearest then a else lerp a (scaled upper x y) 0.4))
                                    (fun () -> ChunkCore.NativeKernels.resizePair nearest 9u 4u 0.8 0.9 0.4 lower upper)
                        finally
                            Chunk.decRef lower
                            Chunk.decRef upper
                    check byte
                    check (fun i -> sbyte (i-60))
                    check (fun i -> uint16 (i*521))
                    check (fun i -> int16 ((i-60)*521))
                    check (fun i -> (i-60)*30000001)
                    check (fun i -> uint32 i * 30000001u)
                    check (fun i -> float (i-60)/17.)
                    check (fun i -> float32 (i-60)/17.f))

            testCase "distance slabs and geometry return rentals on rejected native inputs" <| fun _ ->
                balanced (fun () ->
                    let before = KernelBackend.snapshot()
                    let make () = Chunk.create<byte> (5UL,1UL,1UL)
                    let short () = { make () with ByteLength = 4 }
                    let run stage inputs =
                        AsyncSeq.ofSeq inputs |> apply stage |> AsyncSeq.iter Chunk.decRef |> Async.RunSynchronously
                    Expect.throws (fun () -> run (StackChunk.resample2DNative<byte> "linear" 3u 1u 1. 1.)
                                                   [short ()]) "Short XY plane"
                    Expect.throws (fun () -> run (StackChunk.signedDistanceBandNativeParallelCollect 1 2u 3u)
                                                   [make (); make (); short (); make (); make ()]) "Short mask"
                    let after = KernelBackend.snapshot()
                    Expect.equal (after.Errors-before.Errors,after.Calls-before.Calls) (2L,0L) "No silent retry")

            testCase "fused failures discard output rentals and report histogram overflow" <| fun _ ->
                balanced (fun () ->
                    let before = KernelBackend.snapshot()
                    let src = Chunk.create<float32> (3UL,1UL,1UL)
                    let data = Chunk.create<byte> (1UL,1UL,1UL)
                    try
                        let planes = [|src; src; {src with ByteLength = 8}|]
                        Expect.throws (fun () -> ChunkCore.NativeKernels.vectorStencilAt ChunkCore.NativeKernels.Hessian {Depth=3UL;Z=1UL;First=0UL} planes |> ignore) "Short last plane"
                        Expect.throws (fun () -> ChunkCore.NativeKernels.scalarStencilAt ChunkCore.NativeKernels.Laplacian {Depth=3UL;Z=1UL;First=0UL} planes |> ignore) "Short last plane"
                        data.Bytes[0] <- 5uy
                        let counts = Array.zeroCreate<uint64> 256
                        counts[5] <- UInt64.MaxValue
                        Expect.throwsT<OverflowException> (fun () -> KernelBackend.accumulateHistogram counts data) "Seeded bin"
                        let partial = Array.zeroCreate<uint64> 256
                        partial[0] <- 1UL
                        partial[255] <- 1UL
                        let total = Array.zeroCreate<uint64> 256
                        total[255] <- UInt64.MaxValue
                        let original = Array.copy total
                        // cp_v1_merge_counts currently maps ImageError::Overflow to INVALID.
                        try
                            KernelBackend.mergeHistogram total partial
                            failtest "Expected last-bin overflow"
                        with
                        | :? ArgumentException | :? OverflowException -> ()
                        Expect.sequenceEqual total original "Merge checks the entire table before adding"
                        let after = KernelBackend.snapshot()
                        Expect.equal (after.Errors-before.Errors,after.Calls-before.Calls) (4L,0L) "No retry"
                    finally
                        Chunk.decRef src
                        Chunk.decRef data)

            testCase "borrowed buffers reach native alias checks and leave guard bytes intact" <| fun _ ->
                balanced (fun () ->
                    let src = Chunk.create<uint16> (3UL,1UL,1UL)
                    let mask = Chunk.create<byte> src.Size
                    let plane = Chunk.create<float32> src.Size
                    let dst = Chunk.create<float32> src.Size
                    try
                        let guard (bytes:byte[]) = bytes.AsSpan().Fill 97uy
                        let checkTail (c:Chunk<'T>) =
                            Expect.isGreaterThan c.Bytes.Length c.ByteLength "Oversized buffer"
                            Expect.isTrue (c.Bytes[c.ByteLength..] |> Array.forall ((=) 97uy)) "Tail intact"
                        guard mask.Bytes
                        guard dst.Bytes
                        (Chunk.span src).Fill 3us
                        (Chunk.span plane).Fill 1.f
                        ChunkCore.NativeKernels.thresholdInto 2. src mask
                        ChunkCore.NativeKernels.convolveInto 1 1 1 [|2.f|] [|plane|] dst
                        checkTail mask
                        checkTail dst
                        // A staged copy on either side would conceal the overlap from Rust.
                        Expect.throwsT<ArgumentException>
                            (fun () -> ChunkCore.NativeKernels.thresholdInto 2. src {mask with Bytes=src.Bytes}) "Mask alias"
                        Expect.throwsT<ArgumentException>
                            (fun () -> ChunkCore.NativeKernels.convolveInto 1 1 1 [|2.f|] [|plane|] plane) "Plane alias"
                        Expect.throwsT<ArgumentException>
                            (fun () -> ChunkCore.NativeKernels.convolveInto 1 1 1 [|2.f|] [|src|] src) "UInt16 plane alias"
                    finally
                        Chunk.decRef src
                        Chunk.decRef mask
                        Chunk.decRef plane
                        Chunk.decRef dst)

            testCase "invalid active length propagates, discards outputs and releases peers" <| fun _ ->
                balanced (fun () ->
                    let before = KernelBackend.snapshot()
                    let run () =
                        input 7 3 8
                        |> AsyncSeq.mapi (fun i c -> if i=2L then { c with ByteLength = 80 } else c)
                        |> apply (StackConvolve.convolveFixedKernelNativeFloat32Parallel kernel 4)
                        |> AsyncSeq.iter Chunk.decRef |> Async.RunSynchronously
                    Expect.throws run "Native rejected truncated plane"
                    Expect.isGreaterThan (KernelBackend.snapshot()).Errors before.Errors "Errors must not trigger fallback")

        if not missing then
            testCase "slow consumer bounds long halo and disposal returns worker rentals" <| fun _ ->
                for stage in [StackConvolve.convolveNativeZParallelCollect<float32> (Array.create 65 1.f) 3
                              StackMedian.median<float32> 32 3] do
                    balanced (fun () ->
                        let mutable read = 0
                        let mutable written = 0
                        let start = (Chunk.stats()).Live
                        input 1 1 4097 |> AsyncSeq.map (fun c -> read <- read+1; c)
                        |> apply stage |> AsyncSeq.take 37
                        |> AsyncSeq.iter (fun c ->
                            try
                                let arrived = read
                                if written % 3 = 0 then System.Threading.Thread.Sleep 1
                                Expect.equal read arrived "No prefetch while writer holds output"
                                Expect.isLessThanOrEqual read (written+35) "Only radius and one batch ahead"
                                Expect.isLessThanOrEqual ((Chunk.stats()).Live-start) 70L "Inputs plus output batch"
                                written <- written+1
                            finally Chunk.decRef c)
                        |> Async.RunSynchronously
                        Expect.equal written 37 "Disposed during a batch")

            testCase "last consumer holds no spent halo even with support wider than depth" <| fun _ ->
                balanced (fun () ->
                    let start = (Chunk.stats()).Live
                    let mutable seen = 0
                    input 3 2 5
                    |> apply (StackConvolve.convolveNativeZParallelCollect<float32> (Array.create 65 1.f) 3)
                    |> AsyncSeq.iter (fun c ->
                        try
                            seen <- seen+1
                            if seen=5 then Expect.equal ((Chunk.stats()).Live-start) 1L "Only the published result"
                        finally Chunk.decRef c)
                    |> Async.RunSynchronously
                    Expect.equal seen 5 "Complete stream")

            testCase "long window pin failure releases workspace and partial results" <| fun _ ->
                balanced (fun () ->
                    let stage = StackConvolve.convolveNativeZParallelCollect<float32> (Array.create 65 1.f) 3
                    let before = KernelBackend.snapshot()
                    Expect.throws (fun () ->
                        input 1 1 70
                        |> AsyncSeq.mapi (fun i c -> if i=64L then {c with ByteLength=3} else c)
                        |> apply stage |> AsyncSeq.iter Chunk.decRef |> Async.RunSynchronously) "Bad plane"
                    Expect.isGreaterThan (KernelBackend.snapshot()).Errors before.Errors "Error recorded"
                    input 1 1 70 |> apply stage |> AsyncSeq.iter Chunk.decRef |> Async.RunSynchronously)

        testCase "dispose after first output releases overlap and unpublished results" <| fun _ ->
            balanced (fun () ->
                input 7 3 17
                |> apply (StackConvolve.convolveFixedKernelNativeFloat32Parallel kernel 4)
                |> AsyncSeq.take 1
                |> AsyncSeq.iter Chunk.decRef
                |> Async.RunSynchronously)

        testCase "source cancellation during lookahead releases partial batch" <| fun _ ->
            balanced (fun () ->
                let interrupted = asyncSeq {
                    yield! input 7 3 3
                    raise (OperationCanceledException("source cancelled"))
                }
                try
                    interrupted
                    |> apply (StackConvolve.convolveFixedKernelNativeFloat32Parallel kernel 4)
                    |> AsyncSeq.iter Chunk.decRef
                    |> Async.RunSynchronously
                    failtest "Cancellation was swallowed"
                with :? OperationCanceledException -> ())

        testCase "out-of-order overlapping workers leave no stale references" <| fun _ ->
            balanced (fun () ->
                for _ in 1..16 do
                    let results =
                        input 13 3 19
                        |> apply (StackConvolve.convolveFixedKernelNativeFloat32Parallel kernel 8)
                        |> AsyncSeq.map (fun c ->
                            try (Chunk.span c)[0]
                            finally Chunk.decRef c)
                        |> AsyncSeq.toArrayAsync
                        |> Async.RunSynchronously
                    Expect.equal results [| for z in 1..19 -> if z=19 then 37.f else float32 (3*z) |] "Z sum")
    ]
