// SPDX-License-Identifier: MPL-2.0
module PlanarTrial

open System
open System.Diagnostics
open System.Runtime.InteropServices
open ChunkProcessing
module C = StackCore.Chunk

type Operation = Gradient | Hessian | Sobel | Laplacian | Tensor | Distance

let operations = [Gradient; Hessian; Sobel; Laplacian; Tensor; Distance]

// Each full-width strip is an independent rental. Poison both the offset
// and the unused tail. A Plane's Z field is a global row for Shape2.
let withRows width (lengths:int[]) (data:byte[]) run =
    let owners = ResizeArray<StackCore.Chunk<byte>>()
    let mutable y = 0
    try
        let rows = lengths |> Array.map (fun count ->
            let bytes = width*count
            let c = C.create<byte> (uint64 (bytes+16),1UL,1UL)
            owners.Add c
            c.Bytes.AsSpan().Fill 0xCDuy
            data.AsSpan(y*width,bytes).CopyTo(c.Bytes.AsSpan(8,bytes))
            let p = Plane(uint64 y,c.Bytes,8,bytes)
            y <- y+count
            p)
        if y*width <> data.Length then invalidArg "lengths" "Incomplete fixture"
        let result = run rows
        for p in rows do
            let b = p.Storage
            if not (b.AsSpan(8,p.ByteLength).SequenceEqual(data.AsSpan(int p.Z*width,p.ByteLength)))
               || b.AsSpan(0,8).ContainsAnyExcept(0xCDuy) || b.AsSpan(8+p.ByteLength).ContainsAnyExcept(0xCDuy) then
                failwith "Source or guard changed"
        result
    finally
        for c in owners do C.decRef c

let private withOutputs n count run =
    let outputs = ResizeArray<StackCore.Chunk<single>>()
    try
        for _ = 1 to count do
            let c = C.create<single> (uint64 (n+2),1UL,1UL)
            outputs.Add c
            (C.span c).Fill Single.NaN
        run (outputs.ToArray())
    finally
        for c in outputs do C.decRef c

let private output (c:StackCore.Chunk<single>) n = (C.span c).Slice(1,n)

let private measure trials name count calls live capacity loan run =
    if trials > 0 then
        run ()
        let times = Array.zeroCreate<float> trials
        let before = GC.GetAllocatedBytesForCurrentThread()
        for i = 0 to trials-1 do
            let t = Stopwatch.GetTimestamp()
            run ()
            times[i] <- Stopwatch.GetElapsedTime(t).TotalMilliseconds
        let allocated = GC.GetAllocatedBytesForCurrentThread()-before
        Array.sortInPlace times
        let ms = times[trials/2]
        printfn "%s,%d,%.6f,%.3f,%d,%d,%d,%d,%d" name count ms (float count/ms/1000.) calls live capacity loan allocated

// Each layout owns its rentals separately. Keep the comparison copy
// outside the measured calls and reuse scratch across output intervals.
let compare trials op w (lengths:int[]) step =
    let h = Array.sum lengths
    let n = w*h
    let shape = Shape2(uint64 h,uint64 w)
    let source = Array.init n (fun i -> if i=w*lengths[0] then 500.f else float32 ((i*17+i/w*9)%47-23))
    let mask = Array.init n (fun i -> if source[i]>0.f then 1uy else 0uy)
    let data = if op=Distance then mask else MemoryMarshal.AsBytes(source.AsSpan()).ToArray()
    let components = match op with Gradient -> 2 | Hessian | Tensor -> 3 | _ -> 1
    let radius = match op with Tensor -> 2+1+1 | Distance -> 3 | _ -> 1
    let scratch y rows =
        if op=Tensor then Native.StructureTensorWorkspaceLength(shape,uint64 y,uint64 rows,0.8,2u,0.6,1u)
        else 0
    let field rows =
        if op=Distance then
            let s = Native.DistanceScratchFor(shape,uint32 rows,3u)
            s.FieldLength,(s.LineBytes+7)/8
        else 0,0
    let baseline = (C.stats()).LiveBytes
    let time name calls loan (planes:Plane[]) (dst:StackCore.Chunk<single>[]) run =
        let capacity = Array.sumBy (fun (p:Plane) -> p.Storage.Length) planes + Array.sumBy (fun (c:StackCore.Chunk<single>) -> c.Bytes.Length) dst
        measure trials name n calls ((C.stats()).LiveBytes-baseline) capacity loan run
    let expected =
        withRows (data.Length/h) [|h|] data (fun planes ->
            let tmp = Array.zeroCreate<single> (scratch 0 h)
            let f,l = field h
            let distances,line = Array.zeroCreate<double> f,Array.zeroCreate<double> l
            withOutputs n components (fun dst ->
                let run () =
                    let input = planes[0].Storage.AsSpan(8,data.Length)
                    let a = output dst[0] n
                    if op=Distance then Native.SignedDistanceInto(shape,input,3u,distances,line,a)
                    else
                        let src = MemoryMarshal.Cast<byte,single>(input)
                        match op with
                        | Gradient -> Native.GradientInto(shape,src,a,output dst[1] n)
                        | Hessian -> Native.HessianInto(shape,src,a,output dst[1] n,output dst[2] n)
                        | Sobel -> Native.SobelMagnitudeInto(shape,src,a)
                        | Laplacian -> Native.LaplacianInto(shape,src,a)
                        | Tensor -> Native.StructureTensorInto(shape,src,0.8,2u,0.6,1u,tmp.AsSpan(),a,output dst[1] n,output dst[2] n)
                        | Distance -> invalidOp "Expected byte input"
                run ()
                time $"{op}Dense" 1 (4*tmp.Length + 8*(f+l)) planes dst run
                dst |> Array.map (fun c ->
                    let values = C.span c
                    if not (Single.IsNaN values[0] && Single.IsNaN values[n+1]) then failwith "Dense guard changed"
                    (output c n).ToArray())))
    withRows (data.Length/h) lengths data (fun planes ->
        let groups =
            [|for y in 0..step..h-1 do
                let rows = min step (h-y)
                let first = max 0 (y-radius)
                let last = min h (y+rows+radius)
                let support = planes |> Array.filter (fun p ->
                    let start = int p.Z
                    start < last && first < start+p.ByteLength/(data.Length/h))
                yield struct (y,rows,support,scratch y rows)|]
        let taps = Array.zeroCreate<single> (groups |> Array.map (fun struct (_,_,_,s) -> s) |> Array.max)
        let loan = Array.zeroCreate<byte> (groups |> Array.map (fun struct (_,_,p,_) -> Native.WindowWorkspaceBytes p.Length) |> Array.max)
        let f,l = field (min h step)
        let distances,line = Array.zeroCreate<double> f,Array.zeroCreate<double> l
        let bytes = loan.Length + 4*taps.Length + 8*(f+l)
        withOutputs (w*min h step) components (fun dst ->
            let run verify =
                for struct (y,rows,inputs,s) in groups do
                    let length = w*rows
                    let src = ReadOnlySpan<Plane>(inputs)
                    let start = uint64 y
                    let a = output dst[0] length
                    if verify then
                        for c in dst do (C.span c).Fill Single.NaN
                    match op with
                    | Gradient -> Native.GradientWindowInto(shape,src,start,a,output dst[1] length,PlaneBoundary.Zero,0.f,loan)
                    | Hessian -> Native.HessianWindowInto(shape,src,start,a,output dst[1] length,output dst[2] length,PlaneBoundary.Zero,0.f,loan)
                    | Sobel -> Native.SobelMagnitudeWindowInto(shape,src,start,a,loan)
                    | Laplacian -> Native.LaplacianWindowInto(shape,src,start,a,PlaneBoundary.Zero,0.f,loan)
                    | Tensor -> Native.StructureTensorWindowInto(shape,src,start,0.8,2u,0.6,1u,taps.AsSpan(0,s),a,output dst[1] length,output dst[2] length,loan)
                    | Distance -> Native.SignedDistanceWindowInto(shape,src,start,3u,distances,line,a,loan)
                    if verify then
                        for j = 0 to components-1 do
                            let values = C.span dst[j]
                            let actual = MemoryMarshal.AsBytes(values.Slice(1,length))
                            if not (actual.SequenceEqual(MemoryMarshal.AsBytes(expected[j].AsSpan(w*y,length)))) then
                                failwithf "%A: mismatch at strip %d, component %d" op y j
                            if not (Single.IsNaN values[0]) || values.Slice(length+1).ContainsAnyExcept(Single.NaN) then
                                failwithf "%A wrote outside strip" op
            run true
            time $"{op}Rows" groups.Length bytes planes dst (fun () -> run false)))

let benchmark () =
    let before = C.stats()
    printfn "operation,pixels,median_ms,MPix_s,calls,live_chunk_bytes,rented_capacity,caller_scratch_bytes,managed_bytes_all_trials"
    for op in operations do compare 15 op 512 [|53;64;113;17;9|] 31
    let shape = Shape2(16UL,16UL)
    for value in [0uy;1uy] do
        let input = C.create<byte> (16UL,16UL,1UL)
        let dst = C.create<uint32> input.Size
        try
            (C.span input).Fill value
            let parents = Array.zeroCreate<uint32> (Native.LabelParentLength shape)
            let run () = Native.ConnectedComponentsInto(shape,Span<byte>.op_Implicit(C.span input),parents,C.span dst)
            if run () <> int value || (C.span dst).ContainsAnyExcept(uint32 value) then failwith "Uniform labels"
            measure 15 $"Uniform{value}" (256*1000) 1000 ((C.stats()).LiveBytes-before.LiveBytes) (input.Bytes.Length+dst.Bytes.Length) (4*parents.Length)
                (fun () -> for _ = 1 to 1000 do run () |> ignore)
        finally
            C.decRef dst
            C.decRef input
    let after = C.stats()
    if before.Live<>after.Live || before.LiveBytes<>after.LiveBytes then failwith "Pool imbalance"
    eprintfn "rented=%d returned=%d" (after.Created-before.Created) (after.Released-before.Released)
