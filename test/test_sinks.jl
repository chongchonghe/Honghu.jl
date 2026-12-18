# Sink particles: the type and what it needs of a simulation, then Quokka's three
# sink tests transliterated (ParticleSink, ParticleAccretionBH, ParticleSinkFormation),
# then the invariants Honghu adds: no sink forms in a zone, mass and momentum of gas
# plus sinks, the same flags on any thread count, and a checkpoint that keeps them.

# Quokka's constants (`fundamental_constants.hpp`), so that the numbers are its own.
const _MP = 1.67262192369e-24
const _MSUN = 1.988409871e33
const _GQ = 6.6743e-8
const _KB = 1.380649e-16
const _YR = 3.15576e7

# A periodic MHD box of uniform gas at rest, or moving at `boost` along x, with a field
# B0 along x: Quokka's `SinkProblem`.
function _sink_box(; n=32, L=2.393565931e17, rho0=_MP, mu=_MP, T0=10.0, B0=3.715708546e-8,
                   boost=0.0, bc=Periodic(), sink=Sink(kernel=:uniform, creation_start_time=Inf),
                   floor=1e-34)
    sim = Simulation(; n, xlo=-L, xhi=L, boundaries=Boundaries(bc), mhd=true, riemann=HLLD(),
                     reconstruction=PPM(), eos=IdealGas(gamma=5 / 3),
                     gravity=SelfGravity(G=_GQ), floors=Floors(rho=floor), particles=(sink,))
    set_initial_conditions!(sim) do x, y, z
        (rho=rho0, vx=boost, vy=0.0, vz=0.0, p=rho0 / mu * _KB * T0, bx=B0, by=0.0, bz=0.0)
    end
    return sim
end

# The gas by Julia's pairwise sum: the serial sum of `conserved_totals` rounds at
# 1e-13 relative on 32^3 nearly equal cells, which would hide what these tests check.
function _total_mass(sim)
    g = sim.grid
    gas = sum(sim.U[1, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]]) * prod(g.dx)
    return gas + sum(sim.particles.sink.mass)
end
_total_momentum(sim) = conserved_totals(sim).momentum .+ particle_totals(sim).momentum

# Quokka's exact Bondi-Hoyle rate in a uniform medium with a field, for the isothermal
# sound speed sqrt(k T / mu) (`testParticleSink.cpp`, `testParticleAccretion.cpp`).
function _bondi_exact(M, rho, v, mu, T0, B0)
    beta = (rho / mu) * _KB * T0 / (0.5 * B0^2)
    cf2 = _KB * T0 / mu * (1 + 2 / beta)
    r_BH = _GQ * M / (v^2 + cf2)
    lambda = exp(1.5) / 4
    return 4pi * rho * r_BH^2 * sqrt(v^2 + lambda^2 * cf2)
end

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

# Quokka's ParticleSink: four 10 Msun sinks, two at each of two places three cells apart
# along x, take gas by the uniform kernel for one step of two years. Each cube of 7^3
# cells loses (dt Mdot / (7 dx)^3) per sink, so the line along x drops by four times
# that where the cubes overlap and twice elsewhere. Boosted along x, the same.
@testset "ParticleSink: overlapping zones of four sinks (Quokka)" begin
    xs = 2.243968060e16
    L1 = Dict{Float64,Vector{NTuple{3,Float64}}}()
    for boost in (0.0, 1e7)
        sim = _sink_box(; boost)
        add_particles!(sim, :sink; x=[xs, xs, -xs, -xs], y=1.0, z=1.0, mass=10 * _MSUN, vx=boost)
        m0, p0 = _total_mass(sim), _total_momentum(sim)
        step!(sim, 2 * _YR)
        @test abs(_total_mass(sim) - m0) / m0 < 1e-14
        # momentum of gas plus sinks, to round-off of the largest of its terms
        pscale = m0 * max(boost, 1.0) + sum(abs, sim.U[2, :, :, :]) * prod(sim.grid.dx)
        @test maximum(abs.(_total_momentum(sim) .- p0)) / pscale < 1e-13
        @test nrepaired(sim) == 0
        ps = sim.particles.sink
        @test sim.diag.mass_accreted ≈ sum(ps.mdot) * sim.dt rtol = 1e-14
        @test all(ps.mdot .> 0)

        g = sim.grid
        dx = g.dx[1]
        drho = _bondi_exact(10 * _MSUN, _MP, 0.0, _MP, 10.0, 3.715708546e-8) / (7dx)^3 * sim.t
        j, k = g.lo[2] + 16, g.lo[3] + 16
        err = sol = 0.0
        for ii in 1:g.n[1]
            x = g.xlo[1] + (ii - 0.5) * dx
            ex = abs(x) <= 1.5001dx ? _MP - 4drho : abs(x) <= 5.0001dx ? _MP - 2drho : _MP
            err += abs(sim.U[1, ii+g.ng[1], j, k] - ex)
            sol += ex
        end
        @test err / sol < 1e-5
        L1[boost] = [(ps.Lx[p], ps.Ly[p], ps.Lz[p]) for p in 1:4]
    end
    # the accreted angular momentum is Galilean invariant to Quokka's 3%: the sinks have
    # drifted before they accrete, by v dt in the boosted frame
    for p in 1:4
        a, b = L1[0.0][p], L1[1e7][p]
        @test sqrt(sum(abs2, b .- a)) / sqrt(sum(abs2, a)) < 0.03
    end
end

# Quokka's ParticleAccretionBH: a 0.005 Msun sink moving through uniform gas at rest,
# with a field, accretes at the Bondi-Hoyle rate of its speed: to 1e-3 here, where
# Quokka asks 1%. On 32^3 where Quokka runs 128^3: r_BH is below the cell size in both.
# The rate is read from `mdot`: differencing the sink's mass would cancel, since a step
# adds 1e-16 of it.
@testset "ParticleAccretionBH: the Bondi-Hoyle rate of a moving sink (Quokka)" begin
    mu = 2.33 * _MP
    rho0, B0, M = 1e-25, 1e-7, 0.005 * _MSUN
    vx, vy = 48900.88002, 28232.93624
    sim = _sink_box(; L=4.795037710e16, rho0, mu, B0, bc=Periodic(), floor=1e-31,
                    sink=Sink(creation_start_time=Inf))
    add_particles!(sim, :sink; x=0.0, y=0.0, z=0.0, mass=M, vx, vy)
    ps = sim.particles.sink
    macc = tlast = 0.0
    for s in 1:8
        step!(sim)
        s > 4 && (macc += ps.mdot[1] * sim.dt; tlast += sim.dt)
    end
    exact = _bondi_exact(M, rho0, hypot(vx, vy), mu, 10.0, B0)
    @test abs(macc / tlast - exact) / exact < 1e-3
    @test nrepaired(sim) == 0
end

# Quokka's ParticleSinkFormation: one cell at 1.2 rho_J and one two cells from it at
# 1.1 rho_J (rho_J of the adiabatic sound speed, as Quokka sets them) form exactly one
# sink, at the centre of the denser, which then accretes; gas plus sinks keep their
# mass to Quokka's 1e-14 after the step that forms it and 1e-13 after twenty more.
@testset "ParticleSinkFormation: one sink at the density peak (Quokka)" begin
    L, n, T0, B0 = 3.949667304e19, 32, 10.0, 1e-7
    dx = 2L / n
    cs = sqrt(5 / 3 * _KB * T0 / _MP)
    rhoJ = 0.25^2 * pi * cs^2 / (_GQ * dx^2)
    loc = 0.1dx
    sim = Simulation(; n, xlo=-L, xhi=L, boundaries=Boundaries(Periodic()), mhd=true,
                     riemann=HLLD(), reconstruction=PPM(), eos=IdealGas(gamma=5 / 3),
                     gravity=SelfGravity(G=_GQ), floors=Floors(rho=1e-34), particles=(Sink(),))
    set_initial_conditions!(sim) do x, y, z
        # Quokka's test reads the low corner of a cell
        xl, yl, zl = x - dx / 2, y - dx / 2, z - dx / 2
        inyz = yl <= loc < yl + dx && zl <= loc < zl + dx
        rho = inyz && xl <= loc < xl + dx ? 1.2rhoJ :
              inyz && xl - 2dx <= loc < xl - dx ? 1.1rhoJ : _MP
        (rho=rho, p=rho / _MP * _KB * T0, bx=B0, by=0.0, bz=0.0)
    end
    m0 = _total_mass(sim)
    step!(sim, 0.1 * 1e6 * _YR)
    ps = sim.particles.sink
    @test length(ps) == 1 && sim.diag.sinks_formed == 1
    @test all(isapprox.((ps.x[1], ps.y[1], ps.z[1]), dx / 2; atol=1e-9dx))
    @test abs(_total_mass(sim) - m0) / m0 < 1e-14
    for _ in 1:20
        step!(sim)
    end
    @test length(ps) == 1
    @test ps.mass[1] > 0 && ps.mdot[1] > 0
    @test abs(_total_mass(sim) - m0) / m0 < 1e-13
    @test nrepaired(sim) == 0
end

# A Jeans-unstable cell inside the zone of a sink forms no sink (the zone merges sinks
# at birth), nor before `creation_start_time`; the same cell outside every zone does.
@testset "no sink forms in an accretion zone, nor before its time" begin
    function peak(; at, start=0.0)
        sim = _sink_box(; n=16, sink=Sink(creation_start_time=start))
        g = sim.grid
        i, j, k = g.lo .+ at
        sim.U[:, i, j, k] .*= 1e9           # far above the Jeans density, same temperature
        return sim
    end
    dx = 2 * 2.393565931e17 / 16
    c = -2.393565931e17 + 8.5dx              # the centre of cell 9 (from 1)
    for (offset, forms) in ((2, false), (6, true))
        sim = peak(at=(8 + offset, 8, 8))
        add_particles!(sim, :sink; x=c, y=c, z=c, mass=_MSUN)
        step!(sim, _YR)
        @test length(sim.particles.sink) == 1 + forms
        @test sim.diag.sinks_formed == forms
    end
    sim = peak(at=(8, 8, 8), start=1e3 * _YR)
    step!(sim, _YR)
    @test length(sim.particles.sink) == 0
    step!(sim, 1e3 * _YR)                    # starts before creation_start_time: still none
    @test length(sim.particles.sink) == 0
    step!(sim, _YR)
    @test length(sim.particles.sink) == 1
    # the buffers are clear between steps
    @test all(iszero, sim.sw.rate) && all(iszero, sim.sw.count) && all(isone, sim.sw.scale)
    @test !any(sim.sw.flag)
end

@testset "formation flags: the same on any thread count" begin
    sim = _sink_box(; n=16, sink=Sink())
    g = sim.grid
    for (a, b, c) in ((3, 4, 5), (12, 12, 2), (8, 8, 9), (8, 8, 8))
        sim.U[:, g.lo[1]+a, g.lo[2]+b, g.lo[3]+c] .*= 1e9
    end
    flags = map((Honghu.CPUThreads(), Honghu.CPUSerial())) do be
        n = Honghu.launch_reduce(+, 0, be, Honghu.interior_box(g), Honghu._sink_candidate_cell,
                                 sim.sw.flag, sim.sw.count, sim.U, sim.B, sim.eos, g, _GQ,
                                 g.dx[1], 3, sim.sw.periodic)
        (n, copy(sim.sw.flag))
    end
    @test flags[1] == flags[2]
    @test flags[1][1] == 4                  # (8, 8, 8) and (8, 8, 9) tie: both are maxima
end

@testset "a checkpoint keeps the sinks" begin
    mktempdir() do dir
        a = _sink_box(; n=8, sink=Sink(creation_start_time=Inf))
        add_particles!(a, :sink; x=1e16, y=0.0, z=-1e16, mass=_MSUN, vx=1e4)
        step!(a, _YR)
        f = save_checkpoint(a, joinpath(dir, "a"))
        b = _sink_box(; n=8, sink=Sink(creation_start_time=Inf))
        load_checkpoint!(b, f)
        for c in particle_components(Sink)
            @test getproperty(b.particles.sink, c) == getproperty(a.particles.sink, c)
        end
        @test a.particles.sink.mdot[1] > 0
    end
end
