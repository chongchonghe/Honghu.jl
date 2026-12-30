@testset "mass scalars: storage and boundaries" begin
    mk(; kw...) = Simulation(; n=(8, 1, 1), nscalars=2, kw...)
    sim = mk()
    @test size(sim.U, 1) == Honghu.NHYDRO + 2
    @test Honghu.nhydrovars(sim) == 7
    @test Honghu.scalar_index(1) == 6
    @test size(Simulation(n=(8, 1, 1)).U, 1) == Honghu.NHYDRO
    @test_throws ArgumentError Simulation(n=(8, 1, 1), nscalars=-1)

    set_initial_conditions!((x, y, z) -> (rho=2.0, p=1.0, X=(0.25, 0.75)), sim)
    i = sim.grid.lo[1]
    @test sim.U[6, i, 1, 1] == 0.5
    @test sim.U[7, i, 1, 1] == 1.5
    @test conserved_totals(sim).scalars ≈ [0.5, 1.5]
    @test_throws ArgumentError set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0, X=(1.0,)), mk())

    # Reflecting flips the normal momentum only, never a scalar row. Eight rows
    # on purpose: 8 ÷ NRAD == 2 is what the old stride rule would have flipped.
    g = sim.grid
    A = Honghu.allocate(g, 8)
    for ii in g.lo[1]:g.hi[1], n in 1:8
        A[n, ii, 1, 1] = 10n + ii
    end
    Honghu.fill_ghosts!(A, Boundaries(Reflecting()), g; momentum_blocks=1)
    @test A[2, g.lo[1]-1, 1, 1] == -A[2, g.lo[1], 1, 1]
    @test A[6, g.lo[1]-1, 1, 1] == A[6, g.lo[1], 1, 1]

    # a Fixed hydro boundary has to cover the scalars too
    bad = Simulation(n=(8, 1, 1), nscalars=1,
                     boundaries=Boundaries(Fixed((1.0, 0.0, 0.0, 0.0, 1.0))))
    @test_throws DimensionMismatch set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0, X=(1.0,)), bad)

    # the IMEX stages never touch the scalar rows
    rad = RadiationPhysics(c=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0))
    rs = Simulation(n=(8, 1, 1), nscalars=1, hydro=false, radiation=rad)
    set_initial_conditions!((x, y, z) -> (rho=1.0, T=1.0, Trad=0.5, X=(0.3,)), rs)
    S0 = rs.U[6, :, :, :]
    step!(rs)
    @test rs.U[6, :, :, :] == S0
end

@testset "mass scalars: advection" begin
    for riemann in (HLLC(), LLF()), recon in (PLM(), PPM())
        sim = Simulation(n=(64, 1, 1), nscalars=2, riemann=riemann, reconstruction=recon,
                         boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.5sinpi(2x), vx=1.0, p=1.0,
                                              X=(0.25, 0.75)), sim)
        m0 = conserved_totals(sim).scalars
        run!(sim, tmax=0.5, verbose=false)
        ir = sim.grid.lo[1]:sim.grid.hi[1]
        X1 = sim.U[6, ir, 1, 1] ./ sim.U[1, ir, 1, 1]
        X2 = sim.U[7, ir, 1, 1] ./ sim.U[1, ir, 1, 1]
        @test maximum(abs.(X1 .- 0.25)) < 1e-12          # uniform stays uniform
        @test maximum(abs.(X1 .+ X2 .- 1)) < 1e-12
        @test conserved_totals(sim).scalars ≈ m0 rtol = 1e-13

        sim = Simulation(n=(64, 1, 1), nscalars=1, riemann=riemann, reconstruction=recon,
                         boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=1.0, vx=1.0, p=1.0,
                                              X=(0.25 < x < 0.5 ? 1.0 : 0.0,)), sim)
        run!(sim, tmax=0.3, verbose=false)
        X = sim.U[6, ir, 1, 1] ./ sim.U[1, ir, 1, 1]
        @test minimum(X) >= -1e-14                         # monotone contact
        @test maximum(X) <= 1 + 1e-14
        @test sim.diag.floors_scalar == 0
    end

    # scalars are passive: the hydro rows are identical with and without them,
    # with reflecting walls and three scalars (eight rows) on purpose
    a = Simulation(n=(32, 32, 1), boundaries=Boundaries(Reflecting()))
    b = Simulation(n=(32, 32, 1), nscalars=3, boundaries=Boundaries(Reflecting()))
    w(x, y) = (rho=1 + 0.2sinpi(2x) * cospi(2y), vx=0.3, vy=-0.2, p=1.0)
    set_initial_conditions!((x, y, z) -> w(x, y), a)
    set_initial_conditions!((x, y, z) -> (; w(x, y)..., X=(0.2, 0.3, 0.5)), b)
    run!(a, tmax=1.0, maxsteps=10, verbose=false)
    run!(b, tmax=1.0, maxsteps=10, verbose=false)
    @test a.U == b.U[1:Honghu.NHYDRO, :, :, :]

    # the density floor keeps the mass fraction; a negative scalar is clipped and counted
    s = Simulation(n=(4, 1, 1), nscalars=1)
    set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0, X=(0.4,)), s)
    i = s.grid.lo[1]
    s.U[1, i, 1, 1] = 1e-6
    s.U[6, i, 1, 1] = 0.4e-6
    Honghu.enforce_floors!(s.U, s.eos, s.grid, Floors(rho=1e-3), 1)
    @test s.U[1, i, 1, 1] == 1e-3
    @test s.U[6, i, 1, 1] / s.U[1, i, 1, 1] ≈ 0.4
    s.U[6, i+1, 1, 1] = -1e-3
    @test Honghu.enforce_scalar_floors!(s.U, s.grid, 1) == 1
    @test s.U[6, i+1, 1, 1] == 0.0
end

@testset "mass scalars: floors without hydro" begin
    # with the Euler update off, the scalars are still projected after the initial
    # conditions, and the clip is counted apart from the gas floors
    rad = RadiationPhysics(c=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0))
    sim = Simulation(n=(8, 1, 1), nscalars=2, hydro=false, radiation=rad)
    set_initial_conditions!((x, y, z) -> (rho=1.0, T=1.0, Trad=0.5,
                                          X=(x < 0.5 ? -0.1 : 0.2, 0.3)), sim)
    ir = sim.grid.lo[1]:sim.grid.hi[1]
    @test minimum(sim.U[6, ir, 1, 1]) == 0.0
    @test sim.U[7, ir, 1, 1] == fill(0.3, 8)
    # the sweep covers the ghost cells, which copy the negative edge
    @test sim.diag.floors_scalar == 4 + sim.grid.ng[1]
    @test sim.diag.floors_hydro == 0
    # a scalar clip is a positivity repair like any other, so `nrepaired` sees it
    @test nrepaired(sim) == sim.diag.floors_scalar
end

@testset "mass scalars: output, fields, checkpoints" begin
    sim = Simulation(n=(8, 4, 1), nscalars=2)
    set_initial_conditions!((x, y, z) -> (rho=1 + x, p=1.0, X=(x, 1 - x)), sim)
    U0 = copy(sim.U)
    @test (:X_1, :X_2) ⊆ available_fields(sim)
    X1, lbl = field(sim, :X_1)
    @test lbl == "mass fraction 1"
    @test X1[3, 2, 1] ≈ coordinates(sim.grid, 1)[3]
    @test_throws ArgumentError field(sim, :X_3)
    @test_throws ArgumentError field(sim, :X_0)
    @test_throws ArgumentError field(Simulation(n=(8, 4, 1)), :X_1)
    @test size(primitives(sim), 1) == Honghu.NHYDRO + 2
    gas_temperature(sim); conserved_totals(sim); field(sim, :density)
    @test sim.U == U0                                   # reading does not perturb

    # the file holds the mass fraction, not rho X_s
    mf = only(f for f in Honghu.output_fields(sim) if f[1] == "mass_fraction_1")
    @test dropdims(mf[3]; dims=1) ≈ X1

    mktempdir() do dir
        fn = write_vtk(sim, joinpath(dir, "s"))
        @test occursin("Name=\"mass_fraction_2\"", read(fn, String))

        cp = save_checkpoint(sim, joinpath(dir, "c"))
        sim.U .= 0
        load_checkpoint!(sim, cp)
        @test sim.U == U0
        other = Simulation(n=(8, 4, 1), nscalars=1)
        @test_throws ErrorException load_checkpoint!(other, cp)

        # a refused file leaves the simulation as it was: the clock was read from the file
        # and assigned before the variable counts were checked, so a refusal moved it. Each
        # of the checks is covered, a size mismatch and a variable count mismatch (`other`
        # has one scalar, `sim` two) alike.
        sim.t, sim.dt, sim.step = 1.5, 0.25, 7
        cp2 = save_checkpoint(sim, joinpath(dir, "c2"))
        for victim in (Simulation(n=(8, 4, 1), nscalars=1), Simulation(n=(8, 2, 1), nscalars=2))
            set_initial_conditions!((x, y, z) -> (rho=2.0, p=1.0, X=ntuple(_ -> 0.1, victim.nscalars)), victim)
            victim.t, victim.dt, victim.step = 99.0, 9.0, 3
            Uv = copy(victim.U)
            @test_throws ErrorException load_checkpoint!(victim, cp2)
            @test (victim.t, victim.dt, victim.step) == (99.0, 9.0, 3)
            @test victim.U == Uv
        end
        # radiation setting mismatch, the last of the checks
        rv = Simulation(n=(8, 4, 1), nscalars=2,
                        radiation=RadiationPhysics(c=1.0, a_rad=1.0, opacity=ConstantOpacity(0.0)))
        rv.t, rv.dt, rv.step = 99.0, 9.0, 3
        @test_throws ErrorException load_checkpoint!(rv, cp2)
        @test (rv.t, rv.dt, rv.step) == (99.0, 9.0, 3)
    end
end

@testset "mass scalars: renormalisation is for chemistry only" begin
    s = Simulation(n=(4, 1, 1), nscalars=2)
    set_initial_conditions!((x, y, z) -> (rho=2.0, p=1.0, X=(0.3, 0.5)), s)     # sum X = 0.8
    i = s.grid.lo[1]
    U = s.U
    # the default leaves passive scalars alone
    @test Honghu.enforce_scalar_floors!(U, s.grid, 2) == 0
    @test U[6, i, 1, 1] + U[7, i, 1, 1] ≈ 1.6
    # renormalising makes them add up to rho, keeps their ratio, and is not a repair
    @test Honghu.enforce_scalar_floors!(U, s.grid, 2, true) == 0
    @test U[6, i, 1, 1] + U[7, i, 1, 1] ≈ 2.0 rtol = 1e-15
    @test U[6, i, 1, 1] / U[7, i, 1, 1] ≈ 0.3 / 0.5 rtol = 1e-15
    # a negative one is clipped and counted first, then the rest add up to rho
    U[6, i+1, 1, 1] = -0.1
    @test Honghu.enforce_scalar_floors!(U, s.grid, 2, true) == 1
    @test U[6, i+1, 1, 1] == 0
    @test U[7, i+1, 1, 1] ≈ 2.0 rtol = 1e-15
    # a cell with nothing to scale, or no mass, is left as it is
    U[6, i+2, 1, 1] = U[7, i+2, 1, 1] = 0
    @test Honghu.enforce_scalar_floors!(U, s.grid, 2, true) == 0
    @test U[6, i+2, 1, 1] == 0 && U[7, i+2, 1, 1] == 0
end

@testset "the scalar fluxes of MHD equal those from stored interface states" begin
    # MHD computes the upwind side's interface state as it reads it, on every backend; the
    # hydrodynamics on the CPU reads stored states, both sides. The same fluxes, to the bit,
    # for either sign of the mass flux and where a side fell back to its cell.
    g = CartesianGrid(n=(9, 8, 7), nghost=4)
    q, flux = allocate(g, 7), allocate(g, 7)
    q .= [0.5 + abs(sin(1.7n + 3.1i + 2.3j * k + 0.7k)) for n in 1:7, i in axes(q, 2), j in axes(q, 3), k in axes(q, 4)]
    # edges with a density or a pressure that is not positive, on both sides of faces
    q[IRHO, 3:5:end, :, :] .*= -1
    q[IPRE, :, 4:3:end, :] .*= -1
    flux[1, :, :, :] .= [sin(1.3i + 0.7j + 2.9k) for i in axes(q, 2), j in axes(q, 3), k in axes(q, 4)]
    for recon in (PCM(), PLM(), PPM()), D in (Val(1), Val(2), Val(3))
        qL, qR = allocate(g, 7), allocate(g, 7)
        reconstruct!(qL, qR, q, recon, D, g, 7)
        faces = Honghu.face_ranges(g, D)
        fallback(A) = [A[IRHO, I] <= 0 || A[IPRE, I] <= 0 for I in CartesianIndices(faces)]
        up = view(flux, 1, faces...) .>= 0
        for (side, A) in ((up, qL), (.!up, qR))        # every branch is taken
            @test any(side .& fallback(A)) && any(side .& .!fallback(A))
        end
        a, b = copy(flux), copy(flux)
        Honghu.launch!(Honghu.CPUThreads(), faces, Honghu._scalar_flux_cell!, a, qL, qR, q, D, 2)
        Honghu.launch!(Honghu.CPUThreads(), faces, Honghu._upwind_scalar_flux_cell!, b,
                       Honghu.FaceStates{:L}(q, recon, D), Honghu.FaceStates{:R}(q, recon, D), q, D, Val(2))
        @test a == b
        @test any(!iszero, b[6:7, :, :, :])
    end

    # ... and as the sweeps of a simulation launch it, with shock flattening
    s = Simulation(; n=(10, 9, 8), mhd=true, nscalars=2, flattening=true, boundaries=Boundaries(Periodic()))
    set_initial_conditions!(s) do x, y, z
        (rho=1 + 0.5sinpi(2x), vx=0.2, p=(x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2 < 0.05 ? 10.0 : 0.1,
         bx=0.5, X=(0.5 + 0.4sinpi(2(x - y + z)), 0.5 + 0.3cospi(2y)))
    end
    for _ in 1:3; step!(s); end
    Honghu.hydro_rhs!(s.hw.dU, s.U, s)                  # the primitives and the coefficients
    g, prim, chi = s.grid, s.hw.prim, s.hw.chi
    @test minimum(chi) < 1
    for D in (Val(1), Val(2), Val(3))
        fl, qL, qR = allocate(g, 7), allocate(g, 7), allocate(g, 7)
        Honghu._fused_mhd_fluxes!(fl, s, D)
        reconstruct!(qL, qR, prim, s.reconstruction, D, g, 7)
        unflattened = copy(fl)
        faces = Honghu.face_ranges(g, D)
        Honghu.launch!(Honghu.CPUThreads(), faces, Honghu._scalar_flux_cell!, unflattened, qL, qR, prim, D, 2)
        Honghu._flatten!(Honghu.CPUThreads(), Honghu.cell_ranges(g, D), qL, qR, prim, chi, D, 7)
        ref = copy(fl)
        Honghu.launch!(Honghu.CPUThreads(), faces, Honghu._scalar_flux_cell!, ref, qL, qR, prim, D, 2)
        @test view(fl, 6:7, faces...) == view(ref, 6:7, faces...)
        @test view(fl, 6:7, faces...) != view(unflattened, 6:7, faces...)      # it can fail
    end
end
