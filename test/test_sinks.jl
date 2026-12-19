# Sink particles: the type and what it needs of a simulation, then Quokka's three
# sink tests (ParticleSink, ParticleAccretionBH, ParticleSinkFormation, as the
# problems `sink_overlap`, `sink_bondi_hoyle`, `sink_formation`), then the invariants
# Honghu adds: no sink forms in a zone, mass and momentum of gas plus sinks, the same
# flags on any thread count, and a checkpoint that keeps them.

# The gas summed exactly (in BigFloat): a floating-point sum of a box that holds a cell
# 1e9 times denser than the rest rounds at 1e-14 relative or worse, by an amount that
# changes with the order of the additions (bounds checking changes it), and would hide
# what these tests check.
function _sink_total_mass(sim)
    g = sim.grid
    gas = sum(big, @view sim.U[1, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]])
    return Float64(gas * prod(g.dx) + sum(big, sim.particles.sink.mass; init=big(0.0)))
end
_sink_total_momentum(sim) = conserved_totals(sim).momentum .+ particle_totals(sim).momentum

# A small periodic box of the gas of `sink_overlap`, with no sinks yet.
_sink_test_box(; n=16, sink=Sink()) =
    P._sink_box(; n, L=2.393565931e17, rho0=P._Q_MP, mu=P._Q_MP, B0=3.715708546e-8,
                floor=1e-34, sink)

@testset "the Sink type and what it needs" begin
    s = Sink()
    @test s.name === :sink && s.r_acc == 3 && s.kernel === :gaussian
    @test particle_components(Sink) == (:mass, :vx, :vy, :vz, :mdot, :Lx, :Ly, :Lz)
    @test map(typeof, Honghu.particle_physics(s)) ==
          (Honghu.CICGravity, Honghu.SinkAccretion, Honghu.SinkFormation)
    @test_throws ArgumentError Sink(r_acc=0)
    @test_throws ArgumentError Sink(kernel=:cubic)
    @test_throws ArgumentError Sink(max_alfven_speed=0.0)
    g = SelfGravity(G=1.0)
    # 3D, with gravity and the gas, and one type of sinks
    @test_throws ArgumentError Simulation(n=(16, 16, 1), gravity=g, particles=(Sink(),))
    @test_throws ArgumentError Simulation(n=8, particles=(Sink(),))
    @test_throws ArgumentError Simulation(n=8, hydro=false, gravity=g, particles=(Sink(),))
    @test_throws ArgumentError Simulation(n=8, gravity=g, particles=(Sink(), Sink(name=:other)))
    sim = Simulation(n=8, gravity=g, boundaries=Boundaries(Periodic()), particles=(Sink(),))
    @test Honghu.has_sinks(sim) && size(sim.sw.rate) == (8, 8, 8)
    @test !Honghu.has_sinks(Simulation(n=8, gravity=g, particles=(Gravitating(),)))
end

# Quokka's ParticleSink: the density along x after one step against the four-sink
# profile, at rest and boosted along x, with Quokka's bounds: mass to 1e-14, the line
# to 1e-5 in L1, the accreted angular momentum the same in both frames to 3%.
@testset "ParticleSink: overlapping zones of four sinks (Quokka)" begin
    Lacc = Dict{Float64,Vector{NTuple{3,Float64}}}()
    for boost in (0.0, 1e7)
        sim, dt = P.sink_overlap(; boost)
        m0, p0 = _sink_total_mass(sim), _sink_total_momentum(sim)
        step!(sim, dt)
        @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
        # momentum of gas plus sinks, to round-off of the largest of its terms
        pscale = m0 * max(boost, 1.0)
        @test maximum(abs.(_sink_total_momentum(sim) .- p0)) / pscale < 1e-13
        @test nrepaired(sim) == 0
        ps = sim.particles.sink
        @test sim.diag.mass_accreted ≈ sum(ps.mdot) * dt rtol = 1e-14
        @test all(ps.mdot .> 0)

        g = sim.grid
        dx = g.dx[1]
        mu, B0 = P._Q_MP, 3.715708546e-8
        cs = sqrt(P._Q_KB * 10.0 / mu)
        Mdot = P.bondi_hoyle_rate(; M=1.988409871e34, rho=P._Q_MP, cs,
                                  beta=P._Q_MP / mu * P._Q_KB * 10.0 / (B0^2 / 2))
        drho = Mdot * dt / (7dx)^3
        j, k = g.lo[2] + 16, g.lo[3] + 16
        err = sol = 0.0
        for ii in 1:g.n[1]
            x = g.xlo[1] + (ii - 0.5) * dx
            ex = abs(x) <= 1.5001dx ? P._Q_MP - 4drho : abs(x) <= 5.0001dx ? P._Q_MP - 2drho : P._Q_MP
            err += abs(sim.U[1, ii+g.ng[1], j, k] - ex)
            sol += ex
        end
        @test err / sol < 1e-5
        Lacc[boost] = [(ps.Lx[p], ps.Ly[p], ps.Lz[p]) for p in 1:4]
    end
    # the sinks drift by v dt before they accrete, so L is invariant only approximately
    for p in 1:4
        a, b = Lacc[0.0][p], Lacc[1e7][p]
        @test sqrt(sum(abs2, b .- a)) / sqrt(sum(abs2, a)) < 0.03
    end
end

# Quokka's ParticleAccretionBH: the rate of a moving sink over the last four of eight
# steps against Bondi-Hoyle-Lyttleton, to 1e-3 where Quokka asks 1%, on 32^3 where it
# runs 128^3 (r_BH is below the cell size in both). The rate is read from `mdot`:
# differencing the sink's mass would cancel, since a step adds 1e-16 of it.
@testset "ParticleAccretionBH: the Bondi-Hoyle rate of a moving sink (Quokka)" begin
    sim, exact = P.sink_bondi_hoyle()
    ps = sim.particles.sink
    macc = tlast = 0.0
    for s in 1:8
        step!(sim)
        s > 4 && (macc += ps.mdot[1] * sim.dt; tlast += sim.dt)
    end
    @test abs(macc / tlast - exact) / exact < 1e-3
    @test nrepaired(sim) == 0
end

# Quokka's ParticleSinkFormation: one sink, at the centre of the denser cell; gas plus
# sinks keep their mass to Quokka's 1e-14 after the step that forms it and 1e-13 after
# twenty more, in which it accretes.
@testset "ParticleSinkFormation: one sink at the density peak (Quokka)" begin
    sim, dt = P.sink_formation()
    dx = sim.grid.dx[1]
    m0 = _sink_total_mass(sim)
    step!(sim, dt)
    ps = sim.particles.sink
    @test length(ps) == 1 && sim.diag.sinks_formed == 1
    @test all(isapprox.((ps.x[1], ps.y[1], ps.z[1]), dx / 2; atol=1e-9dx))
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
    for _ in 1:20
        step!(sim)
    end
    @test length(ps) == 1
    @test ps.mass[1] > 0 && ps.mdot[1] > 0
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-13
    @test nrepaired(sim) == 0
end

# A Jeans-unstable cell inside the zone of a sink forms no sink (the zone merges sinks
# at birth), nor before `creation_start_time`; the same cell outside every zone does.
@testset "no sink forms in an accretion zone, nor before its time" begin
    function peak(; at, start=0.0)
        sim = _sink_test_box(; sink=Sink(creation_start_time=start))
        g = sim.grid
        i, j, k = g.lo .+ at
        sim.U[:, i, j, k] .*= 1e9           # far above the Jeans density, same temperature
        return sim
    end
    yr = P._Q_YEAR
    dx = 2 * 2.393565931e17 / 16
    c = -2.393565931e17 + 8.5dx              # the centre of cell 9 (from 1)
    for (offset, forms) in ((2, false), (6, true))
        sim = peak(at=(8 + offset, 8, 8))
        add_particles!(sim, :sink; x=c, y=c, z=c, mass=1.9884e33)
        m0 = _sink_total_mass(sim)
        step!(sim, yr)
        @test length(sim.particles.sink) == 1 + forms
        @test sim.diag.sinks_formed == forms
        @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
    end
    sim = peak(at=(8, 8, 8), start=1e3 * yr)
    step!(sim, yr)
    @test length(sim.particles.sink) == 0
    step!(sim, 1e3 * yr)                     # starts before creation_start_time: still none
    @test length(sim.particles.sink) == 0
    step!(sim, yr)
    @test length(sim.particles.sink) == 1
    # the buffers are clear between steps
    @test all(iszero, sim.sw.rate) && all(iszero, sim.sw.count) && all(isone, sim.sw.scale)
    @test !any(sim.sw.flag)
end

@testset "formation flags: the same on any thread count" begin
    sim = _sink_test_box()
    g = sim.grid
    for (a, b, c) in ((3, 4, 5), (12, 12, 2), (8, 8, 9), (8, 8, 8))
        sim.U[:, g.lo[1]+a, g.lo[2]+b, g.lo[3]+c] .*= 1e9
    end
    flags = map((Honghu.CPUThreads(), Honghu.CPUSerial())) do be
        n = Honghu.launch_reduce(+, 0, be, Honghu.interior_box(g), Honghu._sink_candidate_cell,
                                 sim.sw.flag, sim.sw.count, sim.U, sim.B, sim.eos, g, P._Q_G,
                                 g.dx[1], 3, sim.sw.periodic)
        (n, copy(sim.sw.flag))
    end
    @test flags[1] == flags[2]
    @test flags[1][1] == 4                  # (8, 8, 8) and (8, 8, 9) tie: both are maxima
end

@testset "no two sinks form in one zone in the same step" begin
    function twopeaks(b; sink=Sink())
        sim = _sink_test_box(; sink)
        g = sim.grid
        for c in ((8, 8, 8), b)
            sim.U[:, (g.lo .+ c)...] .*= 1e9
        end
        m0 = _sink_total_mass(sim)
        step!(sim, P._Q_YEAR)
        @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
        return sim
    end
    dx = 2 * 2.393565931e17 / 16
    c = -2.393565931e17 + 8.5dx              # the centre of cell (8, 8, 8) from 0
    # a tie (which the step may break by round-off): one sink, in one of the two cells
    sim = twopeaks((8, 8, 9))
    ps = sim.particles.sink
    @test length(ps) == 1 && sim.diag.sinks_formed == 1
    @test isapprox(ps.x[1], c; atol=1e-9dx) && isapprox(ps.y[1], c; atol=1e-9dx)
    @test min(abs(ps.z[1] - c), abs(ps.z[1] - c - dx)) < 1e-9dx
    # two maxima 4.24 cells apart: both outside each other's sphere, but inside the cube
    # that is the zone of the uniform kernel
    @test length(twopeaks((11, 11, 8)).particles.sink) == 2
    @test length(twopeaks((11, 11, 8); sink=Sink(kernel=:uniform)).particles.sink) == 1
    # the buffers are clear again
    @test all(iszero, sim.sw.count) && !any(sim.sw.flag)
end

@testset "formation reads StaticRows, as the CPU launches hand it on x86" begin
    sim = _sink_test_box()
    g = sim.grid
    sim.U[:, (g.lo .+ (8, 8, 8))...] .*= 1e9
    U = sim.U
    S = Honghu.StaticRows{size(U, 1),eltype(U),typeof(U)}(U, size(U), (0, 0, 0))
    flags = map((U, S)) do A
        n = Honghu.launch_reduce(+, 0, Honghu.CPUSerial(), Honghu.interior_box(g),
                                 Honghu._sink_candidate_cell, sim.sw.flag, sim.sw.count, A,
                                 sim.B, sim.eos, g, P._Q_G, g.dx[1], 3, sim.sw.periodic)
        (n, copy(sim.sw.flag))
    end
    @test flags[1] == flags[2] && flags[1][1] == 1
end

@testset "a checkpoint keeps the sinks" begin
    mktempdir() do dir
        a = _sink_test_box(; n=8, sink=Sink(creation_start_time=Inf))
        add_particles!(a, :sink; x=1e16, y=0.0, z=-1e16, mass=1.9884e33, vx=1e4)
        step!(a, P._Q_YEAR)
        f = save_checkpoint(a, joinpath(dir, "a"))
        b = _sink_test_box(; n=8, sink=Sink(creation_start_time=Inf))
        load_checkpoint!(b, f)
        for c in particle_components(Sink)
            @test getproperty(b.particles.sink, c) == getproperty(a.particles.sink, c)
        end
        @test a.particles.sink.mdot[1] > 0
    end
end

# Cold gas (P = 0) at rest about a sink, with no field: the Bondi radius is infinite, so
# is the rate, and the sink takes the quarter of each zone cell's mass that the limiter
# allows, with no NaN and the mass of gas plus sink conserved. With a field (beta = 0,
# where c_s^2 (1 + 2/beta) is 0 * Inf) the fast speed is the Alfven speed and the rate
# finite. A step of zero length takes nothing and gives every sink mdot = 0, not 0/0.
@testset "cold gas and a zero step: no NaN" begin
    function cold(mhd)
        sim = mhd ? _sink_test_box(; n=8, sink=Sink(creation_start_time=Inf)) :
              Simulation(n=8, xlo=-1.0, xhi=1.0, gravity=SelfGravity(G=1.0),
                         boundaries=Boundaries(Periodic()), floors=Floors(pressure=0.0),
                         particles=(Sink(creation_start_time=Inf),))
        mhd || set_initial_conditions!((x, y, z) -> (rho=1.0, vx=0.0, vy=0.0, vz=0.0, p=1.0), sim)
        g = sim.grid
        for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
            sim.U[Honghu.IEGAS, i, j, k] = Honghu.magnetic_energy(sim.B, i, j, k)   # P = 0, at rest
        end
        return sim
    end
    for mhd in (true, false)
        sim = cold(mhd)
        geo = Honghu._sink_geometry(sim, 3, false)
        T = eltype(sim.U)
        mdot, r_K = Honghu._bondi_rate(sim.U, sim.B, sim.eos, T(1.0), geo, 4, 4, 4,
                                       T(0.0), T(0.0), T(0.0), T(1.0), T(0.0), T(0.0), T(0.0))
        @test !isnan(mdot) && mdot > 0 && isfinite(r_K)
        @test isfinite(mdot) == mhd
    end
    sim = cold(false)
    g = sim.grid
    xc = g.xlo[1] + 4.5 * g.dx[1]                # the centre of cell 5 (from 1)
    add_particles!(sim, :sink; x=xc, y=xc, z=xc, mass=1.0)
    m0 = _sink_total_mass(sim)
    Honghu.sink_step!(sim, 1e-3)
    @test !any(isnan, sim.U) && all(isfinite, sim.particles.sink.mass)
    @test sim.U[1, g.lo[1] + 4, g.lo[2] + 4, g.lo[3] + 4] ≈ 0.75
    @test minimum(sim.U[1, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]]) ≈ 0.75
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
    @test sim.particles.sink.mdot[1] > 0
    # a step of zero length, cold gas or not
    for s in (cold(false), _sink_test_box(; n=8, sink=Sink(creation_start_time=Inf)))
        sg = s.grid
        x = sg.xlo[1] + 4.5 * sg.dx[1]
        add_particles!(s, :sink; x=x, y=x, z=x, mass=1.0)
        U0 = copy(s.U)
        Honghu.sink_step!(s, 0.0)
        @test s.particles.sink.mdot == [0.0] && s.U == U0
        @test s.diag.mass_accreted == 0
    end
end
