// SPDX-License-Identifier: MPL-2.0
module Tests.PlanarTests

open System
open FSharp.Control
open Expecto
open ChunkProcessing
module C = StackCore.Chunk

let private compareMesh () =
    let data = [|for z in 0..1 -> Array.init 12 (fun i -> if (i+z)%3=0 then 255uy else 0uy)|]
    let stage = StackMesh.marchingCubesChunk<byte> 127.5
    let host =
        data |> AsyncSeq.ofSeq |> AsyncSeq.map (fun src ->
            let c = C.create<byte> (4UL,3UL,1UL)
            src.AsSpan().CopyTo(C.span c)
            c)
        |> (stage.Build()).Apply false |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
    let point (p:StackMesh.Point3D) = Point3(p.X,p.Y,p.Z)
    let expected =
        [|for group in host do
              for t in group.Triangles -> Triangle(point t.A,point t.B,point t.C)|]
    let batch = Array.zeroCreate<Triangle> 12
    let actual = ResizeArray<Triangle>()
    for z = -1 to 1 do
        let plane i = if i<0 || i>=data.Length then Array.empty<byte> else data[i]
        let mutable cursor = Nullable 0UL
        while cursor.HasValue do
            let result = Native.MarchingTetrahedraPaddedPlaneInto<byte>(
                            Shape2(3UL,4UL),plane z,plane (z+1),Point3(0.,0.,float z),Point3(0.,0.,float (z+1)),
                            127.5,cursor.Value,batch)
            if result.NextCell.HasValue && result.NextCell.Value<=cursor.Value then failtest "No mesh progress"
            for i = 0 to result.Written-1 do actual.Add batch[i]
            cursor <- result.NextCell
    Expect.isGreaterThan actual.Count batch.Length "Resumed after a full batch"
    Expect.sequenceEqual actual expected "Padded XYZ coordinates, order and winding"

let suite =
    testList "Backend planar" [
        for op in PlanarTrial.operations do
            testCase (string op + " dense equals offset row owners with cropped halos") <| fun _ ->
                let before = C.stats()
                PlanarTrial.compare 0 op 13 [|3;5;1;7;2;3|] 5
                PlanarTrial.compare 0 op 9 [|1|] 1
                let after = C.stats()
                Expect.equal (after.Live,after.LiveBytes) (before.Live,before.LiveBytes) "All rentals returned"
        testCase "XY components and spline-free YX coordinates" <| fun _ ->
            let shape = Shape2(5UL,7UL)
            let src = Array.init 35 (fun i -> let x,y = i%7,i/7 in single (x*x + x*y + 2*y*y))
            let a,b,c = Array.zeroCreate<single> 35,Array.zeroCreate<single> 35,Array.zeroCreate<single> 35
            Native.GradientInto(shape,src,a,b)
            Expect.equal (a[17],b[17]) (8.f,11.f) "dx,dy"
            Native.HessianInto(shape,src,a,b,c)
            Expect.equal (a[17],b[17],c[17]) (2.f,1.f,4.f) "xx,xy,yy"
            Native.StructureTensorInto(shape,src,0.,0u,0.,0u,
                (Array.zeroCreate<single> (Native.StructureTensorWorkspaceLength(shape,0UL,5UL,0.,0u,0.,0u))).AsSpan(),a,b,c)
            Expect.equal (a[17],b[17],c[17]) (64.f,88.f,121.f) "Tensor products"
            Native.SampleInto<single>(shape,src,ReadOnlySpan [|2.;2.|],ReadOnlySpan [|3.;3.5|],1,Span<double>.Empty,a.AsSpan(0,2))
            Expect.equal a[..1] [|23.f;27.5f|] "Paired Y then X positions"
        testCase "missing support rejects a write and releases the input" <| fun _ ->
            let before = C.stats()
            let dst = Array.create 5 -33.f
            Expect.throwsT<ArgumentException> (fun () ->
                PlanarTrial.withRows 20 [|1;1;1|] (Array.zeroCreate 60) (fun rows ->
                    Native.LaplacianWindowInto(Shape2(3UL,5UL),rows[1..],1UL,dst))) "Missing preceding row"
            Expect.equal dst (Array.create 5 -33.f) "Untouched output"
            Expect.equal (C.stats()).LiveBytes before.LiveBytes "Rental cleanup on error"
        testCase "four and eight neighbors and half-open row-column boxes" <| fun _ ->
            let shape = Shape2(3UL,4UL)
            let src = [|0uy;1uy;0uy;0uy; 0uy;0uy;1uy;1uy; 0uy;0uy;0uy;1uy|]
            let parents = Array.zeroCreate<uint32> (Native.LabelParentLength shape)
            let labels = Array.zeroCreate<uint32> src.Length
            Expect.equal (Native.LabelInto(shape,src,1,parents,labels)) 2 "Four"
            let lo,hi,seen = Array.zeroCreate<nativeint> 4,Array.zeroCreate<nativeint> 4,Array.zeroCreate<byte> 2
            Native.BoundingBoxesInto(shape,labels,lo,hi,seen)
            Expect.equal (lo,hi,seen) ([|0n;1n;1n;2n|],[|1n;2n;3n;4n|],[|1uy;1uy|]) "Exclusive high"
            let dense = Array.copy labels
            PlanarTrial.withRows 4 [|1;2|] src (fun rows ->
                let work = Array.zeroCreate<byte> (Native.WindowWorkspaceBytes rows.Length)
                Expect.equal (Native.ConnectedComponentsWindowInto(shape,rows,parents,labels,work)) 2 "Full domain"
                Expect.equal labels dense "Label order"
                Expect.throwsT<ArgumentException> (fun () ->
                    Native.ConnectedComponentsWindowInto(shape,rows[..0],parents,labels,work) |> ignore) "Partial domain")
            Expect.equal (Native.LabelInto(shape,src,2,parents,labels)) 1 "Eight"
        testCase "corner hole at the inclusive limit closes only on YX" <| fun _ ->
            let shape,volume = Shape2(3UL,4UL),Shape3(1UL,3UL,4UL)
            let src = [|0uy;7uy;7uy;7uy; 0uy;7uy;7uy;7uy; 7uy;7uy;7uy;7uy|]
            let dst = Array.zeroCreate<byte> src.Length
            let n = max (Native.LabelParentLength shape) (Native.LabelParentLength volume)
            let labels,parents,sizes = Array.zeroCreate<uint32> src.Length,Array.zeroCreate<uint32> n,Array.zeroCreate<uint64> n
            Native.EditInto(shape,src,1u,labels,parents,sizes,dst,7uy)
            Expect.equal dst src "Above limit"
            Native.EditInto(shape,src,2u,labels,parents,sizes,dst,7uy)
            Expect.equal dst (Array.create 12 7uy) "Closed corner"
            Array.Clear dst
            PlanarTrial.withRows 4 [|1;2|] src (fun rows ->
                let work = Array.zeroCreate<byte> (Native.WindowWorkspaceBytes rows.Length)
                Native.EditWindowInto(shape,rows,2u,labels,parents,sizes,dst,7uy,work)
                Expect.equal dst (Array.create 12 7uy) "Across strip boundary"
                Expect.throwsT<ArgumentException> (fun () ->
                    Native.EditWindowInto(shape,rows[..0],2u,labels,parents,sizes,dst,7uy,work)) "Incomplete domain")
            Native.EditInto(volume,src,2u,labels,parents,sizes,dst,7uy)
            Expect.equal dst src "Open Z face even with depth one"
        testCase "disk versus directional packed erosion at word boundaries" <| fun _ ->
            for w in [63;64;65] do
                let shape = Shape2(5UL,uint64 w)
                let mask = Array.create (w*5) 1uy
                let dst = Array.zeroCreate<byte> mask.Length
                let apply approximate =
                    let n = Native.DiskWorkspaceLength<byte>(shape,NeighborhoodOp.Minimum,1u,approximate)
                    Native.DiskInto<byte>(shape,mask,NeighborhoodOp.Minimum,1u,(Array.zeroCreate<byte> n).AsSpan(),dst,approximate)
                apply false
                for i = 0 to dst.Length-1 do
                    let x,y = i%w,i/w
                    Expect.equal dst[i] (if x=0 || x=w-1 || y=0 || y=4 then 0uy else 1uy) "Zero exterior"
                apply true
                let words = (w+63)/64
                let packed = Array.init (words*5) (fun i ->
                    if i%words=words-1 && w%64<>0 then (1UL <<< (w%64))-1UL else UInt64.MaxValue)
                let result = Array.zeroCreate<uint64> packed.Length
                Native.PackedZonohedralInto(shape,BinaryFilter.Erode,1u,packed,result,(Array.zeroCreate<uint64> packed.Length).AsSpan())
                for i = 0 to dst.Length-1 do
                    let x,y = i%w,i/w
                    Expect.equal (byte ((result[y*words+x/64] >>> (x%64)) &&& 1UL)) dst[i] "Directional pass"
        testCase "packed RealXY preserves odd-width output layout and normalization" <| fun _ ->
            use plan = FftPlan.RealXY(3,7)
            let input = Array.init 21 (fun i -> single (i%5-2))
            let packed = Array.zeroCreate<single> 24
            let output = Array.zeroCreate<single> input.Length
            let scratch = Array.zeroCreate<single> (max plan.ForwardScratchLength plan.InverseScratchLength)
            plan.ForwardInto(input,packed,scratch)
            Expect.equal (packed[0],packed[1]) (Array.sum input,0.f) "DC real, imaginary"
            plan.InverseConsume(packed,output,scratch)
            Array.iter2 (fun x y -> Expect.isTrue (abs (x-y)<2e-5f) "Normalized round trip") input output
        testCase "padded triangle batches agree with marchingCubes" <| fun _ -> compareMesh ()
    ]
