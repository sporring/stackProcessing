// SPDX-License-Identifier: MPL-2.0
module internal StackKeypoints

open System
open ChunkProcessing
open StackCore

type Detector =
    | Laplacian of sigma:float
    | Phase
    | Hessian of HessianResponse * sigma:float
    | Tensor of TensorResponse * k:float32 * integration:GaussianPass
    | Differences

type Plan =
    { Detector: Detector
      Scales: float[]
      Blurs: GaussianPass[]
      Radius: int
      Halo: int }

let spatial detector sigma =
    let pass = Native.PlanKeypointGaussian sigma
    { Detector=detector; Scales=[|sigma|]; Blurs=[|pass|]
      Radius=pass.Radius; Halo=pass.Radius+2 }

let tensor kind sigma rho (k:float) =
    let plan = Native.PlanTensorKeypoints(sigma,rho)
    { Detector=Tensor(kind,float32 k,plan.Integration)
      Scales=[|max sigma rho|]; Blurs=[|plan.Initial|]
      Radius=plan.Initial.Radius; Halo=plan.SourceRadius }

let differences sigma factor levels =
    let scales = Array.init levels (fun i -> sigma * Math.Pow(factor,float i))
    let passes = Array.map Native.PlanKeypointGaussian scales
    let radius = passes[levels-1].Radius
    { Detector=Differences; Scales=scales[..levels-2]; Blurs=passes
      Radius=radius; Halo=radius+1 }

let private taps (pass:GaussianPass) = pass.Taps.Length
let private tableSize plan =
    match plan.Detector with
    | Tensor(_,_,pass) -> max (taps pass) (taps plan.Blurs[0])
    | _ -> taps (Array.last plan.Blurs)

let memory plan inputSize =
    let xy = plan.Blurs |> Array.sumBy (fun p -> int64 plan.Radius + int64 p.Radius + 1L)
    let extra =
        match plan.Detector with
        | Differences -> 2L + 3L * int64 plan.Scales.Length
        | Laplacian _ -> 6L
        | Phase -> 6L + 3L
        | Hessian _ -> 6L + 6L
        | Tensor(_,_,pass) -> 6L + 9L + 6L * int64 (taps pass)
    // XY scratch, zero source, index capacity, optional conversion and live input.
    let bytes = 4UL * (uint64 (xy+extra) + 3UL) + inputSize
    let workspace = uint64 (Native.PlaneWorkspaceBytes(tableSize plan))
    fun pixels -> Checked.(+) workspace (Checked.(*) pixels bytes)

let private read (c:Chunk<float32>) = Span<float32>.op_Implicit (Chunk.span c)

// Each enumeration owns its own rings. The caller registers each rental
// immediately so a partially constructed workspace is also disposable.
let processor plan (shape:Shape2) (rent:unit -> Chunk<float32>) (workspace:byte[])
              (indices:int[]) threshold (emit:int -> int -> float32 -> unit) =
    let ring n = Array.init n (fun _ -> rent())
    let scratch = rent()
    let xy (pass:GaussianPass) src dst =
        Native.ConvolveAxisPlaneInto(shape,read src,Axis.X,pass.Taps,PlaneBoundary.Replicate,Chunk.span scratch)
        Native.ConvolveAxisPlaneInto(shape,read scratch,Axis.Y,pass.Taps,PlaneBoundary.Replicate,Chunk.span dst)

    // Rebase each complete support interval, not the physical image indices.
    let describe (planes:Chunk<float32>[]) start count (table:Plane[]) =
        for i = 0 to count-1 do
            let c = planes[(start+i) % planes.Length]
            table[i] <- ChunkCore.NativeKernels.borrowPlane (uint64 i) c
    let table = Array.zeroCreate<Plane> (tableSize plan)
    let blurZ (pass:GaussianPass) planes start (dst:Chunk<float32>) =
        let n = taps pass
        describe planes start n table
        Native.ConvolveAxisPlaneInto(uint64 n,shape.Height,shape.Width,uint64 pass.Radius,
            ReadOnlySpan<Plane>(table,0,n),Axis.Z,pass.Taps,Chunk.span dst,workspace.AsSpan())

    let emitIndices scale score count =
        let pixels = Chunk.span score
        for i = 0 to count-1 do
            let offset = indices[i]
            emit scale offset pixels[offset]

    let spatialScore () =
        let smooth = ring 3
        let stencilShape = Shape3(3UL,shape.Height,shape.Width)
        let scores = ring 3
        let score t fill =
            let dst = scores[t%3]
            fill dst
            if t >= 2 then
                let center = scores[(t-1)%3]
                Native.StrictMaximaPlaneInto(shape,read scores[(t-2)%3],read center,read dst,threshold,indices.AsSpan())
                |> emitIndices 0 center
        let gradient (g:Chunk<float32>[]) =
            Native.GradientPlaneInto(stencilShape,1UL,ReadOnlySpan<Plane>(table,0,3),
                PlaneBoundary.Replicate,Chunk.span g[0],Chunk.span g[1],Chunk.span g[2])
        let laplacian dst =
            Native.LaplacianPlaneInto(stencilShape,1UL,ReadOnlySpan<Plane>(table,0,3),
                PlaneBoundary.Replicate,Chunk.span dst)
        let stencil =
            match plan.Detector with
            | Laplacian sigma ->
                let scale = float32 (sigma*sigma)
                fun p -> score p (fun dst ->
                    laplacian dst
                    Native.UnaryInto(Unary.Abs,read dst,Chunk.span scratch)
                    Native.ArithmeticInto(Arithmetic.Multiply,read scratch,scale,Chunk.span dst))
            | Phase ->
                let g = ring 3
                fun p -> score p (fun dst ->
                    gradient g
                    Native.MagnitudeInto(read g[0],read g[1],read g[2],Chunk.span scratch)
                    // Reuse dead gradient planes for the stabilized denominator and numerator.
                    Native.ArithmeticInto(Arithmetic.Add,read scratch,1e-6f,Chunk.span g[0])
                    laplacian scratch
                    Native.UnaryInto(Unary.Abs,read scratch,Chunk.span g[1])
                    Native.ArithmeticInto(Arithmetic.DivideIeee,read g[1],read g[0],Chunk.span dst))
            | Hessian(kind,sigma) ->
                let h = ring 6
                fun p -> score p (fun dst ->
                    Native.HessianPlaneInto(stencilShape,1UL,ReadOnlySpan<Plane>(table,0,3),PlaneBoundary.Replicate,
                        Chunk.span h[0],Chunk.span h[1],Chunk.span h[2],Chunk.span h[3],Chunk.span h[4],Chunk.span h[5])
                    Native.HessianResponse3Into(read h[0],read h[1],read h[2],read h[3],read h[4],read h[5],
                        kind,sigma,Chunk.span dst))
            | Tensor(kind,k,pass) ->
                let g = ring 3
                let m = ring 6
                let integration = Array.init 6 (fun _ -> ring (taps pass))
                fun p ->
                    gradient g
                    Native.OuterProduct3Into(read g[0],read g[1],read g[2],
                        Chunk.span m[0],Chunk.span m[1],Chunk.span m[2],Chunk.span m[3],Chunk.span m[4],Chunk.span m[5])
                    for i = 0 to 5 do xy pass m[i] integration[i].[p % taps pass]
                    let t = p - 2*pass.Radius
                    if t >= 0 then
                        for i = 0 to 5 do blurZ pass integration[i] t m[i]
                        score t (fun dst ->
                            Native.TensorResponse3Into(read m[0],read m[1],read m[2],read m[3],read m[4],read m[5],
                                kind,k,Chunk.span dst))
            | Differences -> invalidOp "Expected a spatial response."
        let pass = plan.Blurs[0]
        let initial = ring (taps pass)
        fun j src ->
            xy pass src initial[j % initial.Length]
            let s = j - 2*pass.Radius
            if s >= 0 then
                blurZ pass initial s smooth[s%3]
                if s >= 2 then
                    describe smooth (s-2) 3 table
                    stencil (s-2)

    let scaleScore () =
        // A radius-r blur trails the widest (R) by R-r inputs. Its ring
        // holds 2r+1 taps plus this delay so all scales score the same Z.
        let initial = plan.Blurs |> Array.map (fun p -> ring (plan.Radius+p.Radius+1))
        let blur = ring 2
        let dogs = Array.init plan.Scales.Length (fun _ -> ring 3)
        let triples = Array.init dogs.Length (fun _ -> Array.zeroCreate<Plane> 3)
        let neighbors i = if i < 0 || i >= dogs.Length then [||] else triples[i]
        fun j src ->
            let s = j - 2*plan.Radius
            for i = 0 to plan.Blurs.Length-1 do
                let pass,planes = plan.Blurs[i],initial[i]
                xy pass src planes[j % planes.Length]
                if s >= 0 then
                    let high = blur[i%2]
                    blurZ pass planes (j-planes.Length+1) high
                    if i > 0 then
                        let d = dogs[i-1]
                        Native.ArithmeticInto(Arithmetic.Subtract,read high,read blur[(i-1)%2],Chunk.span d[s%3])
                        if s >= 2 then describe d (s-2) 3 triples[i-1]
            if s >= 2 then
                for i = 0 to dogs.Length-1 do
                    Native.StrictScaleExtremaPlaneInto(shape,neighbors (i-1),triples[i],neighbors (i+1),threshold,indices.AsSpan())
                    |> emitIndices i dogs[i].[(s-1)%3]

    match plan.Detector with
    | Differences -> scaleScore()
    | _ -> spatialScore()

let workspaceBytes plan = Native.PlaneWorkspaceBytes(tableSize plan)
