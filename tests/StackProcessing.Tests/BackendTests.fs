// SPDX-License-Identifier: MPL-2.0
module Tests.BackendTests

open System
open Expecto
open FSharp.Control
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

let private required = Environment.GetEnvironmentVariable("STACKPROCESSING_BACKEND") = "require"
let private missing = Environment.GetEnvironmentVariable("SP_TEST_MISSING") = "1"

let private checkCalls before expected =
    let delta = (KernelBackend.snapshot()).Calls - before
    if required then Expect.equal delta expected "Native calls required, not fallback"
    elif Environment.GetEnvironmentVariable("STACKPROCESSING_BACKEND") <> "chunk" then
        Expect.equal delta 0L "Original backend made a Rust call"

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
                let i,j,l = x+ix-k.GetLength(0)/2, y+iy-k.GetLength(1)/2, z+iz-k.GetLength(2)/2
                if i>=0 && i<int w && j>=0 && j<int h && l>=0 && l<src.Length then
                    sum <- sum + float k[ix,iy,iz] * float ((Chunk.span src[l])[j*int w+i])
    sum

let private checkUInt16 (stage:Stage<Chunk<uint16>,Chunk<uint16>>) w h d passes kz (values:uint16[]) expected =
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
            Expect.equal ((Chunk.stats()).Created-rentals) (int64 ((1+passes)*d+kz-1)) "No staging planes"
            checkCalls before (int64 (passes*d))
        finally Array.iter Chunk.decRef sources)

let suite =
    testList "Backend" [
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
                        let stage = threshold<uint16> level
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

        testCase "asymmetric kernels, singletons, seams and physical boundaries" <| fun _ ->
            balanced (fun () ->
                let before = (KernelBackend.snapshot()).Calls
                let mutable calls = 0L
                for workers in [1;2;3;4;6;8] do
                    for w,h,d,kx,ky,kz in [1,1,1,1,1,1; 7,1,5,3,1,3; 1,4,3,1,3,5; 7,3,11,5,3,7; 3,2,5,11,11,11] do
                        let k = Array3D.init kx ky kz (fun i j l -> float32 ((i+2*j+5*l)%9-4) / float32 (4*kx*ky*kz))
                        let rentals = (Chunk.stats()).Created
                        compareVolume (StackConvolve.convolveFixedKernelNativeFloat32Parallel k workers) w h d false (reference k)
                        Expect.equal ((Chunk.stats()).Created-rentals) (int64 (2*d+kz-1)) "No staging chunks"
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

        testCase "UInt16 ties, saturation and signed fractional convolution" <| fun _ ->
            let point weight = convolve<uint16> (Array3D.create 1 1 1 weight)
            let row = [|1us;3us;5us;32768us;65535us|]
            checkUInt16 (point 0.5f) 5 1 1 1 1 row [|0us;2us;2us;16384us;32768us|]
            checkUInt16 (point 2.f) 5 1 1 1 1 row [|2us;6us;10us;65535us;65535us|]
            checkUInt16 (point -1.f) 5 1 1 1 1 row (Array.zeroCreate 5)
            if required then
                let k = Array3D.init 3 1 1 (fun i _ _ -> [|-0.5f;1.f/7.f;0.f|].[i])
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
                                sum <- sum + float32 data[j] * k[dx+1,0,dz+2]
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

        testCase "UInt16 wide Gaussian preserves the C++ axis rounding profile" <| fun _ ->
            let make w h =
                gaussianFilterXYZ<uint16> 1. (Some (uint w)) 1. (Some (uint h)) 1. (Some 1u)
            if required then
                for w,h in [7,1;1,7;7,7] do
                    Expect.throwsT<NotSupportedException> (fun () -> make w h |> ignore) "No silent partial dispatch"
            else
                // These X and singleton-width Y neighborhoods distinguish the
                // optimized C++ reduction from a fused multiply-add at every tap.
                let taps = StackConvolve.gaussianKernel 1. 3
                for w,h,values in [7,1,[|12070;64950;5757;24685;29366;62365;49555|]
                                   1,7,[|41578;18487;40871;38259;12279;44097;27252|]] do
                    let data = Array.map uint16 values
                    let baseline =
                        if w=7 then StackConvolve.convolveNativeXParallelCollect<uint16> taps 1
                        else StackConvolve.convolveNativeYParallelCollect<uint16> taps 1
                    let expected =
                        let c = Chunk.create<uint16> (uint64 w,uint64 h,1UL)
                        data.AsSpan().CopyTo(Chunk.span c)
                        AsyncSeq.singleton c |> apply baseline
                        |> AsyncSeq.map (fun output ->
                            try (Chunk.span output).ToArray()
                            finally Chunk.decRef output)
                        |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.exactlyOne
                    let before = KernelBackend.snapshot()
                    checkUInt16 (make w h) w h 1 3 1 data expected
                    if Environment.GetEnvironmentVariable("STACKPROCESSING_BACKEND") = "chunk" &&
                       (KernelBackend.snapshot()).Unavailable = before.Unavailable then
                        let after = KernelBackend.snapshot()
                        Expect.equal (after.Unsupported-before.Unsupported) 1L "Reported mixed route"
                        if after.Calls > before.Calls then
                            Expect.equal (after.Calls-before.Calls) 2L "Only the wide axis uses C++"

        testCase "unsupported stages fallback or refuse before enumeration" <| fun _ ->
            let before = KernelBackend.snapshot()
            let reject f =
                if required then Expect.throwsT<NotSupportedException> f "Strict rejection"
                else f ()
            reject (fun () ->
                let stage = threshold<byte> 5.
                let c = Chunk.create<byte> (1UL,1UL,1UL)
                c.Bytes[0] <- 5uy
                AsyncSeq.singleton c |> apply stage |> AsyncSeq.iter (fun o ->
                    try Expect.equal o.Bytes[0] 1uy "Fallback"
                    finally Chunk.decRef o) |> Async.RunSynchronously)
            reject (fun () -> convolve<uint16> (Array3D.create 1 1 13 1.f) |> ignore)
            reject (fun () -> convolve<float32> (Array3D.create 1 1 13 1.f) |> ignore)
            reject (fun () -> convolve<float32> (Array3D.create 1 1 1 Single.NaN) |> ignore)
            reject (fun () -> gaussianFilter<uint16> 1. (Some 13u) |> ignore)
            reject (fun () -> convolve<int16> kernel |> ignore)
            reject (fun () -> gaussianFilter<byte> 1. None |> ignore)
            reject (fun () -> binaryDilate 3u |> ignore)
            reject (fun () -> binaryErode 3u |> ignore)
            if Environment.GetEnvironmentVariable("STACKPROCESSING_BACKEND") = "chunk" then
                Expect.equal ((KernelBackend.snapshot()).Unsupported-before.Unsupported) 9L "Explicit fallback"

        if missing then
            testCase "missing wrapper or native library is observable" <| fun _ ->
                let before = KernelBackend.snapshot()
                let select () = convolve<float32> kernel |> ignore
                if required then Expect.throwsT<PlatformNotSupportedException> select "Fail closed"
                else select ()
                Expect.equal ((KernelBackend.snapshot()).Unavailable-before.Unavailable) 1L "ABI unavailable"

        if required && not missing then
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
                        KernelBackend.thresholdInto 2us src mask
                        KernelBackend.convolveInto 1 1 1 [|2.f|] [|plane|] dst
                        checkTail mask
                        checkTail dst
                        // A staged copy on either side would conceal the overlap from Rust.
                        Expect.throwsT<ArgumentException>
                            (fun () -> KernelBackend.thresholdInto 2us src {mask with Bytes=src.Bytes}) "Mask alias"
                        Expect.throwsT<ArgumentException>
                            (fun () -> KernelBackend.convolveInto 1 1 1 [|2.f|] [|plane|] plane) "Plane alias"
                        Expect.throwsT<ArgumentException>
                            (fun () -> KernelBackend.convolveInto 1 1 1 [|2.f|] [|src|] src) "UInt16 plane alias"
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
