# Sink particles: the type and what it needs of a simulation; the three sink problems
# (`sink_overlap`, `sink_bondi_hoyle`, `sink_formation`) against their exact answers;
# then the invariants: no sink forms in a zone, mass and momentum of gas plus sinks, the
# same flags on any thread count, and a checkpoint that keeps them.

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
    # periodic on one face only: the zone could not wrap there, as the gravity solver
    @test_throws ArgumentError Simulation(n=8, gravity=g, particles=(Sink(),),
                                          boundaries=Boundaries((Periodic(), Outflow()),
                                                                (Periodic(), Periodic()),
                                                                (Periodic(), Periodic())))
    sim = Simulation(n=8, gravity=g, boundaries=Boundaries(Periodic()), particles=(Sink(),))
    @test Honghu.has_sinks(sim) && size(sim.sw.rate) == (8, 8, 8)
    @test !Honghu.has_sinks(Simulation(n=8, gravity=g, particles=(Gravitating(),)))
end

# The exact answers of the three sink problems. Over one step the sink operator alone
# (`sink_step!` on the initial, uniform state) must give them to round-off; a full step
# then moves the gas first, by the hydrodynamics and the kicks, and the bounds of those
# checks are the measured errors with a margin. The masses of gas plus sinks are exact
# by construction up to round-off of the largest cell's mass: at most 2.6e-15 measured,
# where a sink takes a cell 1e9 times denser than the rest down to rho_J (bound 1e-14).

# The four-sink profile of `sink_overlap` along x through the sinks' cells, and the
# rate of each sink: uniform gas at 10 K with mean molecular weight m_p, isothermal
# c_s^2 = k T / mu, beta = P / (B0^2 / 2); the uniform kernel lowers each cell of a
# sink's 7^3 cube by Mdot dt / (7 dx)^3.
function _overlap_exact(sim, dt)
    mu, B0, T0 = P._Q_MP, 3.715708546e-8, 10.0
    Mdot = P.bondi_hoyle_rate(; M=1.988409871e34, rho=P._Q_MP, cs=sqrt(P._Q_KB * T0 / mu),
                              beta=P._Q_MP / mu * P._Q_KB * T0 / (B0^2 / 2))
    g = sim.grid
    dx = g.dx[1]
    drho = Mdot * dt / (7dx)^3
    profile = map(1:g.n[1]) do ii
        x = g.xlo[1] + (ii - 0.5) * dx
        abs(x) <= 1.5001dx ? P._Q_MP - 4drho : abs(x) <= 5.0001dx ? P._Q_MP - 2drho : P._Q_MP
    end
    return Mdot, profile
end
_overlap_line(sim) = (g = sim.grid; sim.U[1, g.lo[1]:g.hi[1], g.lo[2]+16, g.lo[3]+16])

@testset "sink_overlap: four overlapping zones against the exact profile" begin
    # the operator alone, at rest and boosted: exact to round-off, which the boost
    # amplifies by u^2 / c_s^2 = 1.2e5 (the pressure is E - rho u^2 / 2)
    for (boost, tol) in ((0.0, 1e-13), (1e7, 1e-10))
        sim, dt = P.sink_overlap(; boost)
        Mdot, profile = _overlap_exact(sim, dt)
        m0 = _sink_total_mass(sim)
        Honghu.sink_step!(sim, dt)
        @test maximum(abs.(_overlap_line(sim) .- profile)) / P._Q_MP < tol
        @test all(abs.(sim.particles.sink.mdot ./ Mdot .- 1) .< tol)
        @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
    end
    # a full step: the hydrodynamics and the kicks move the gas by 2.8e-7 in L1 before
    # the sinks accrete (bound 1e-6); the accreted angular momentum differs between the
    # frames by 3.7e-3 (bound 1e-2), since the boosted sinks drift 0.04 dx before they
    # accrete; mass and momentum of gas plus sinks are exact
    Lacc = Dict{Float64,Vector{NTuple{3,Float64}}}()
    for boost in (0.0, 1e7)
        sim, dt = P.sink_overlap(; boost)
        Mdot, profile = _overlap_exact(sim, dt)
        m0, p0 = _sink_total_mass(sim), _sink_total_momentum(sim)
        step!(sim, dt)
        @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
        # momentum of gas plus sinks, to round-off of the largest of its terms
        pscale = m0 * max(boost, 1.0)
        @test maximum(abs.(_sink_total_momentum(sim) .- p0)) / pscale < 1e-13
        @test nrepaired(sim) == 0
        ps = sim.particles.sink
        @test sim.diag.mass_accreted ≈ sum(ps.mdot) * dt rtol = 1e-14
        @test sum(abs.(_overlap_line(sim) .- profile)) / sum(profile) < 1e-6
        Lacc[boost] = [(ps.Lx[p], ps.Ly[p], ps.Lz[p]) for p in 1:4]
    end
    for p in 1:4
        a, b = Lacc[0.0][p], Lacc[1e7][p]
        @test sqrt(sum(abs2, b .- a)) / sqrt(sum(abs2, a)) < 1e-2
    end
    # the sinks sit at x = +-1.5 dx at any resolution, not only at the default n = 32
    sim, _ = P.sink_overlap(; n=16)
    @test sim.particles.sink.x ≈ 1.5 * sim.grid.dx[1] .* [1, 1, -1, -1] rtol = 1e-14
end

# `sink_bondi_hoyle`: a sink moving through uniform gas. The operator alone gives the
# Bondi-Hoyle-Lyttleton rate to round-off. Over eight steps the sink's gravity starts
# to gather the gas, and the rate departs from it by less than 7e-5 (bound 3e-4); the
# rate is read from `mdot`, since differencing the sink's mass would cancel (a step
# adds 1e-16 of it).
@testset "sink_bondi_hoyle: the rate of a moving sink against Bondi-Hoyle-Lyttleton" begin
    sim, exact = P.sink_bondi_hoyle()
    Honghu.sink_step!(sim, timestep(sim))
    @test abs(sim.particles.sink.mdot[1] / exact - 1) < 1e-13
    sim, exact = P.sink_bondi_hoyle()
    ps = sim.particles.sink
    macc = tlast = 0.0
    for s in 1:8
        step!(sim)
        s > 4 && (macc += ps.mdot[1] * sim.dt; tlast += sim.dt)
    end
    @test abs(macc / tlast - exact) / exact < 3e-4
    @test nrepaired(sim) == 0
    # in Quokka's order too the sink drifts: by v dt exactly, since the kick follows
    sim, _ = P.sink_bondi_hoyle(; n=16)
    ps = sim.particles.sink
    x0, y0, vx0, vy0 = ps.x[1], ps.y[1], ps.vx[1], ps.vy[1]
    dt = timestep(sim)
    Honghu._step_quokka_order!(sim, dt)
    @test ps.x[1] ≈ x0 + vx0 * dt rtol = 1e-14
    @test ps.y[1] ≈ y0 + vy0 * dt rtol = 1e-14
end

# `sink_formation`: the cell at 1.2 rho_c forms one sink at its centre with the mass
# above the Jeans density, rho_J = pi c_s^2 (1 + 0.74 / beta) / (16 G dx^2) with the
# isothermal c_s^2 = k T / m_p and beta = P / (B0^2 / 2) of that cell, and is left at
# rho_J; the cell at 1.1 rho_c, two cells away, forms none.
@testset "sink_formation: one sink with the mass above the Jeans density" begin
    sim, dt = P.sink_formation()
    g = sim.grid
    dx = g.dx[1]
    ic = (g.lo[1] + 16, g.lo[2] + 16, g.lo[3] + 16)     # the cell [0, dx)^3
    rho = sim.U[1, ic...]
    cs2 = P._Q_KB * 10.0 / P._Q_MP
    beta = rho * cs2 / (1e-7^2 / 2)
    rhoJ = pi * cs2 * (1 + 0.74 / beta) / (16 * P._Q_G * dx^2)
    m0 = _sink_total_mass(sim)
    Honghu.sink_step!(sim, dt)
    ps = sim.particles.sink
    @test length(ps) == 1 && sim.diag.sinks_formed == 1
    @test all(isapprox.((ps.x[1], ps.y[1], ps.z[1]), dx / 2; atol=1e-9dx))
    @test ps.mass[1] ≈ (rho - rhoJ) * dx^3 rtol = 1e-13
    @test sim.U[1, ic...] ≈ rhoJ rtol = 1e-13
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
    # a full step, then on to t = 7.5e13 s, in which the sink accretes (nine steps); the
    # gas it evacuates reaches the floor later, at any Courant number
    sim, dt = P.sink_formation()
    m0 = _sink_total_mass(sim)
    step!(sim, dt)
    ps = sim.particles.sink
    @test length(ps) == 1 && sim.diag.sinks_formed == 1
    @test all(isapprox.((ps.x[1], ps.y[1], ps.z[1]), dx / 2; atol=1e-9dx))
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
    while sim.t < 7.5e13
        step!(sim, min(timestep(sim), 7.5e13 - sim.t))
    end
    @test length(ps) == 1
    @test ps.mass[1] > 0 && ps.mdot[1] > 0
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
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
    @test all(iszero, sim.sw.rate) && all(iszero, sim.sw.count)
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
                                 g.dx[1], 3, sim.sw.periodic, sim.floors.rho)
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
                                 sim.B, sim.eos, g, P._Q_G, g.dx[1], 3, sim.sw.periodic,
                                 sim.floors.rho)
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
        mdot, r_K = Honghu._bondi_rate(sim.U, sim.B, sim.eos, T(1.0), geo, T(0.0), T(0.0),
                                       T(0.0), T(1.0), T(0.0), T(0.0), T(0.0))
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
    # cold magnetized gas has the magnetic Jeans density, rho_J = pi 0.74 E_B / (16 G
    # dx^2 rho) (the limit of c_s^2 (1 + 0.74/beta), which at beta = 0 is 0 * Inf): a
    # cell at twice the density where rho = rho_J forms one sink, with three quarters
    # of its mass, and is left at rho_J = rho / 4
    sim = _sink_test_box(; n=8, sink=Sink())
    g = sim.grid
    for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
        sim.U[Honghu.IEGAS, i, j, k] = Honghu.magnetic_energy(sim.B, i, j, k)   # P = 0, at rest
    end
    ic = g.lo .+ 4
    emag = Honghu.magnetic_energy(sim.B, ic...)
    rho = 2 * sqrt(pi * 0.74 * emag / (16 * P._Q_G * g.dx[1]^2))
    sim.U[1, ic...] = rho
    m0 = _sink_total_mass(sim)
    Honghu.sink_step!(sim, 0.0)
    @test length(sim.particles.sink) == 1
    @test sim.particles.sink.mass[1] ≈ 0.75 * rho * prod(g.dx) rtol = 1e-13
    @test sim.U[1, ic...] ≈ rho / 4 rtol = 1e-13
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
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

# Moving gas at the pressure floor, here zero: the sinks read the pressure that the
# floor guarantees, the primitive pressure of `cons2prim!` to the bit, so never P < 0.
# Computed with other arithmetic (v = p / rho rather than p * (1/rho)), 29 of these 512
# cells read P < 0 by an ulp of E, and sqrt(P / rho) threw in the formation scan.
@testset "a floored moving cell: the sinks read the floor's pressure" begin
    sim = Simulation(n=8, xlo=-1.0, xhi=1.0, gravity=SelfGravity(G=1.0),
                     boundaries=Boundaries(Periodic()), floors=Floors(pressure=0.0),
                     particles=(Sink(),))
    set_initial_conditions!(sim) do x, y, z
        (rho=1.0 + 0.5sin(3x + y), vx=1 + x, vy=0.3y + z, vz=0.2, p=0.0)
    end
    g = sim.grid
    prim = similar(sim.U)
    Honghu.cons2prim!(prim, sim.U, sim.eos, g)
    cells = [(i, j, k) for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]]
    @test all(Honghu._cell_thermo(sim.U, sim.B, sim.eos, c...)[2] == prim[Honghu.IPRE, c...]
              for c in cells)
    Honghu.sink_step!(sim, 1e-3)                # the formation scan reads every cell
    @test !any(isnan, sim.U)
end

# A unit box for the limits of the sink operator: n^3 cells of width 1/n (or `dx`),
# G = 1, periodic.
function _sink_unit_box(; n=8, dx=1.0 / n, floors=Floors(), sink=Sink(creation_start_time=Inf))
    Simulation(; n, xlo=0.0, xhi=n * dx, gravity=SelfGravity(G=1.0), floors,
               boundaries=Boundaries(Periodic()), particles=(sink,))
end
_unit_centre(sim, c) = sim.grid.xlo[1] + (c - 0.5) * sim.grid.dx[1]
_interior(sim) = (g = sim.grid; view(sim.U, :, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]))

@testset "the sink operator at the limits of floating point" begin
    # The thermodynamics in the state's precision, whatever the equation of state's:
    # a Float64 IdealGas with a Float32 state gives Float32, so the Jeans density can
    # be formed from it (a Float64 pressure beside a Float32 E_B had no method).
    U = zeros(Float32, 5, 1, 1, 1)
    U[1] = 1; U[5] = 1.5f0
    cs, Pc, emag = Honghu._cell_thermo(U, nothing, IdealGas(), 1, 1, 1)
    @test (cs, Pc, emag) isa NTuple{3,Float32}
    @test Honghu._jeans_density(cs, emag, 1.0f0, 1.0f0, 1.0f0) isa Float32
    # A massless sink in cold gas at rest, with no field, accretes nothing: its rate is
    # the limit m -> 0 of G m / (v^2 + c_f^2), not the infinite rate of a massive one.
    sim = _sink_unit_box(floors=Floors(pressure=0.0))
    set_initial_conditions!((x, y, z) -> (rho=1.0, vx=0.0, vy=0.0, vz=0.0, p=0.0), sim)
    c = _unit_centre(sim, 5)
    add_particles!(sim, :sink; x=c, y=c, z=c, mass=0.0)
    U0 = copy(sim.U)
    Honghu.sink_step!(sim, 1e-3)
    @test sim.U == U0 && sim.particles.sink.mass == [0.0]
    @test P.bondi_hoyle_rate(M=1.0, rho=1.0, cs=0.0) == Inf
    @test P.bondi_hoyle_rate(M=0.0, rho=1.0, cs=0.0) == 0
    # The Jeans clamp at rho_J / rho = 1.3e-19: each zone cell keeps rho_J, formed
    # directly; formed as 1 + (rho_J / rho - 1) it rounded to zero density.
    sim = _sink_unit_box(floors=Floors(rho=1e-30))
    set_initial_conditions!((x, y, z) -> (rho=1.0, vx=0.0, vy=0.0, vz=0.0, p=1e-20), sim)
    add_particles!(sim, :sink; x=c, y=c, z=c, mass=1e-18)
    rhoJ = pi * 1e-20 / (16 * sim.grid.dx[1]^2)
    m0 = _sink_total_mass(sim)
    Honghu.sink_step!(sim, 1e-3)
    rho = _interior(sim)[1, :, :, :]
    @test minimum(rho) ≈ rhoJ rtol = 1e-14
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
    # The Jeans clamp where the Gaussian tail asks a subnormal change (Float64, no flush
    # to zero): the sink gets the finite mass that the cells give up; a ratio of the
    # limited to the requested change, formed first, was Inf there.
    sim = _sink_unit_box(n=24, dx=1.0, sink=Sink(r_acc=8, creation_start_time=Inf))
    set_initial_conditions!((x, y, z) -> (rho=1.0, vx=0.0, vy=0.0, vz=0.0, p=1.0), sim)
    c = _unit_centre(sim, 13)
    add_particles!(sim, :sink; x=c, y=c, z=c, mass=0.01)
    m0 = _sink_total_mass(sim)
    Honghu._request_accretion!(Honghu.CPUThreads(), sim.sw, sim.particles.sink, sim.U, sim.B,
                               sim.eos, 1.0, Honghu._sink_geometry(sim, 8, false), 0.01)
    # the case: requests so small that the clamp's removal of 0.8 over them overflows
    @test any(r -> -1e-309 < r < 0, sim.sw.rate)
    Honghu._clear_zones!(sim)
    Honghu.sink_step!(sim, 0.01)
    @test isfinite(sim.particles.sink.mass[1])
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
end

# Formation where rho_J is below the density floor keeps the least density above the
# floor, so that the floor does not make again mass given to the sink; and the cell's
# E - E_B is scaled with its mass, so its temperature stays even where it keeps 1e-19
# of its mass (subtracting the part that leaves cancelled to zero).
@testset "formation at the floor and far above rho_J" begin
    # a peak at rho = 1, P = 1e-3 (rho_J = 0.0126) in gas at 0.15 that is Jeans stable,
    # with a floor of 0.1
    sim = _sink_unit_box(floors=Floors(rho=0.1), sink=Sink())
    set_initial_conditions!((x, y, z) -> (rho=0.15, vx=0.0, vy=0.0, vz=0.0, p=1e-2), sim)
    g = sim.grid
    ic = g.lo .+ 4
    sim.U[1, ic...] = 1.0
    sim.U[Honghu.IEGAS, ic...] = 1e-3 / (5 / 3 - 1)
    m0 = _sink_total_mass(sim)
    Honghu.sink_step!(sim, 0.0)
    @test length(sim.particles.sink) == 1
    @test sim.U[1, ic...] > 0.1
    @test sim.U[1, ic...] ≈ 0.1 rtol = 1e-15
    Honghu.enforce_state!(sim)
    @test nrepaired(sim) == 0
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
    # a peak at rho = 1, P = 1e-20 (rho_J = 1.3e-19) in gas at 1e-3, P = 1
    sim = _sink_unit_box(floors=Floors(rho=1e-30), sink=Sink())
    set_initial_conditions!((x, y, z) -> (rho=1e-3, vx=0.0, vy=0.0, vz=0.0, p=1.0), sim)
    sim.U[1, ic...] = 1.0
    sim.U[Honghu.IEGAS, ic...] = 1e-20 / (5 / 3 - 1)
    Honghu.sink_step!(sim, 0.0)
    @test length(sim.particles.sink) == 1
    rhoJ = pi * 1e-20 / (16 * g.dx[1]^2)
    @test sim.U[1, ic...] ≈ rhoJ rtol = 1e-14
    @test sim.U[Honghu.IEGAS, ic...] / sim.U[1, ic...] ≈ 1e-20 / (5 / 3 - 1) rtol = 1e-14
end

@testset "uniform unstable gas: every cell flagged, no two sinks in one zone" begin
    # Uniform gas far above rho_J ties everywhere, so every cell is a candidate. The
    # chosen sinks must lie outside each other's spheres and leave no cell outside all of
    # them, and choosing them must not cost candidates x sinks x zone cells.
    n = 48
    sim = _sink_unit_box(; n, floors=Floors(rho=1e-10), sink=Sink())
    set_initial_conditions!((x, y, z) -> (rho=1.0, vx=0.0, vy=0.0, vz=0.0, p=1e-8), sim)
    m0 = _sink_total_mass(sim)
    form!() = Honghu._form_sinks!(Honghu.CPUThreads(), sim.particles.sink,
                                  Honghu.particle_physics(Sink())[3], sim)
    U0 = copy(sim.U)
    form!()                                      # compile, then again from the same gas
    empty!.(values(sim.particles.sink.data))
    copyto!(sim.U, U0)
    t = @elapsed formed = form!()
    ps = sim.particles.sink
    @test formed == length(ps) > 100
    @test abs(_sink_total_mass(sim) - m0) / m0 < 1e-14
    cells = [round.(Int, (ps.x[p], ps.y[p], ps.z[p]) ./ sim.grid.dx .+ 0.5) for p in 1:formed]
    near(a, b) = sum(abs2, min.(mod.(a .- b, n), mod.(b .- a, n))) <= 9
    @test !any(near(cells[p], cells[q]) for p in 1:formed for q in 1:p-1)
    @test all(any(near((i, j, k), c) for c in cells) for i in 1:n, j in 1:n, k in 1:n)
    # 0.02 s measured; testing each candidate against each chosen sink takes about 70 s
    # (1.1 s at n = 24, growing as n^6)
    @test t < 5
end
