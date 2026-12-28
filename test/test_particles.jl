# Particles: the type, component and physics system, the CIC deposit and kick, and
# gravitating particles in a simulation. The invariants first (they need no
# tolerance), then the analytic orbits. Larger runs are in docs/make_figures.jl.

using Random

const _CICT = Gravitating(name=:p)

# Types defined as a user outside the package would define them: one that works,
# and three that break a rule (a name outside the vocabulary, a component twice, a
# module whose components are missing).
struct _Tracer <: Honghu.AbstractParticleType
    name::Symbol
end
_Tracer(; name=:tracer) = _Tracer(name)
Honghu.particle_components(::Type{_Tracer}) = (:mass,)
for (T, comps) in ((:_Unknown, (:mass, :charge)), (:_Twice, (:mass, :mass)),
                   (:_Short, (:mass, :vx, :vy)))
    @eval struct $T <: Honghu.AbstractParticleType
        name::Symbol
    end
    @eval Honghu.particle_components(::Type{$T}) = $comps
end
Honghu.particle_physics(::_Short) = (Honghu.CICGravity(),)

# A simulation of particles alone: frozen gas of zero density, unit G.
function _nbody(n; bc=Outflow(), xlo=(0.0, 0.0, 0.0), xhi=(1.0, 1.0, 1.0), gas=(x, y, z) -> 0.0,
                hydro=false, kw...)
    sim = Simulation(; n, xlo, xhi, hydro, gravity=SelfGravity(; G=1.0, kw...),
                     boundaries=Boundaries(bc), particles=(_CICT,))
    set_initial_conditions!((x, y, z) -> (rho=gas(x, y, z), p=1.0), sim)
    return sim
end

@testset "particle types" begin
    g = Gravitating()
    @test g.name === :gravitating && Gravitating(name=:dark).name === :dark
    @test particle_components(Gravitating) == (:mass, :vx, :vy, :vz)
    # every built-in type stores what its physics needs
    for T in (Gravitating,), m in Honghu.particle_physics(T()), c in Honghu.required_components(m)
        @test c in particle_components(T)
    end
    ps = ParticleSet(g, Float64, 0)
    @test Honghu.components(ps) == (:x, :y, :z, :mass, :vx, :vy, :vz) && ps.type === g
    # a user-defined type works like a built-in one, without physics it only sits
    t = Simulation(n=(8, 8, 1), particles=(_Tracer(),))
    add_particles!(t, :tracer; x=0.5, y=0.5, mass=3.0)
    @test t.particles.tracer.mass == [3.0] && isempty(Honghu.particle_physics(_Tracer()))
    for T in (_Unknown, _Twice, _Short)
        @test_throws ArgumentError ParticleSet(T(:s), Float64, 0)
    end
    # the simulation: gravity required, unique names, supported boundaries
    @test_throws ArgumentError Simulation(n=8, particles=(g,))
    @test_throws ArgumentError Simulation(n=8, gravity=SelfGravity(G=1.0), particles=(g, g))
    @test Simulation(n=8, gravity=SelfGravity(G=1.0),
                     particles=(g, Gravitating(name=:dark))).particles.dark isa ParticleSet
    @test_throws ArgumentError Simulation(n=8, gravity=SelfGravity(G=1.0), particles=(g,),
                                          boundaries=Boundaries(Fixed((1.0, 0.0, 0.0, 0.0, 1.0))))
    @test_throws ArgumentError Simulation(n=8, gravity=SelfGravity(G=1.0), particles=(:gravitating,))
    @test_throws ArgumentError Simulation(n=8, gravity=SelfGravity(G=1.0), hydro=false)
    # storage: names resolve to typed vectors, unset components are zero
    sim = _nbody((8, 8, 1))
    ps = sim.particles.p
    @test ps isa ParticleSet && length(ps) == 0
    add_particles!(sim, :p; x=[0.25, 0.5], y=0.5, mass=2.0)
    @test length(ps) == 2 && ps.mass == [2.0, 2.0] && ps.vz == [0.0, 0.0] && ps.z == [0.5, 0.5]
    @test (@inferred (p -> p.mass)(ps)) === ps.data.mass
    @test_throws ArgumentError add_particles!(sim, :p; x=0.5, y=0.5, charge=1.0)
    @test_throws ArgumentError add_particles!(sim, :p; x=1.5, y=0.5)
    @test_throws ArgumentError add_particles!(sim, :p; x=0.5)            # y is active
    @test_throws ArgumentError add_particles!(sim, :q; x=0.5, y=0.5)
    remove_particles!(ps, [false, true])
    @test ps.x == [0.5]
end

@testset "checkpoints know the particle type" begin
    mktempdir() do dir
        a = _nbody((8, 8, 8))
        add_particles!(a, :p; x=0.5, y=0.5, z=0.5, mass=1.0)
        f = save_checkpoint(a, joinpath(dir, "a"))
        # a set of the same name and another type is refused
        b = Simulation(n=(8, 8, 8), hydro=false, gravity=SelfGravity(G=1.0),
                       boundaries=Boundaries(Outflow()), particles=(_Tracer(name=:p),))
        set_initial_conditions!((x, y, z) -> (rho=0.0, p=1.0), b)
        @test_throws ErrorException load_checkpoint!(b, f)
        @test length(b.particles.p) == 0
    end
end

@testset "warm_start = :auto: cold with particles, warm without" begin
    # A warm-started solve drifts a particle orbit (docs/particles.md, section 2.2).
    @test SelfGravity(G=1.0).warm_start === :auto
    @test _nbody((8, 8, 8)).gw.params.warm_start === false
    gas = Simulation(n=(8, 8, 8), gravity=SelfGravity(G=1.0), boundaries=Boundaries(Periodic()))
    @test gas.gw.params.warm_start === true
    # a gas run with a particle type that does not gravitate is a gas run
    @test Simulation(n=(8, 8, 8), gravity=SelfGravity(G=1.0), particles=(_Tracer(),)).gw.params.warm_start === true
    # explicit choices are honoured
    @test _nbody((8, 8, 8); warm_start=true).gw.params.warm_start === true
    @test Simulation(n=(8, 8, 8), gravity=SelfGravity(G=1.0, warm_start=false)).gw.params.warm_start === false
    @test_throws ArgumentError SelfGravity(G=1.0, warm_start=:hot)
    # and so `solver = :auto` keeps no potential of an earlier position either
    sim = _nbody((8, 8, 8); solver=:auto)
    @test sim.gw.params.warm_start === false && sim.gw.solver isa Honghu.FFTPoisson
end

@testset "CIC deposit: mass and transpose" begin
    Random.seed!(11)
    for (n, bc) in (((16, 16, 16), Periodic()), ((16, 16, 16), Outflow()),
                    ((16, 8, 1), Periodic()), ((16, 8, 1), Reflecting()), ((32, 1, 1), Outflow()))
        sim = _nbody(n; bc)
        N = 60
        # random particles, and particles on faces and corners, and within dx/2 of them
        add_particles!(sim, :p; x=[rand(N); 0.0; 1.0; 0.01; 0.995], y=[rand(N); 0.0; 1.0; 0.99; 0.003],
                       z=[rand(N); 1.0; 0.0; 0.5; 0.001], mass=rand(N + 4))
        pm = sim.gw.pm
        Honghu.deposit_particles!(pm, sim)
        dV = Honghu.cellvolume(sim.grid)
        M = sum(sim.particles.p.mass)
        @test isapprox(sum(pm.rhop) * dV, M; rtol=1e-14)
        # interpolation is the transpose of the deposit: m g(x_p) summed over the
        # particles is rho_p g summed over the cells, for any field g
        acc = pm.acc
        rand!(acc)
        g = Honghu._ghosts(sim.grid.n)
        for d in 1:3
            g[d] == 0 && continue
            Honghu._copy_plane!(Honghu.CPUThreads(), acc, d, pm.periodic[d] ? n[d] + 1 : 2, 1)
            Honghu._copy_plane!(Honghu.CPUThreads(), acc, d, pm.periodic[d] ? 2 : n[d] + 1, n[d] + 2)
        end
        ps = sim.particles.p
        v0 = (copy(ps.vx), copy(ps.vy), copy(ps.vz))
        Honghu.kick_particles!(ps, Honghu.CICGravity(), acc, Honghu._cic_geometry(sim.grid), 1.0)
        for (c, v) in enumerate((ps.vx, ps.vy, ps.vz))
            @test isapprox(sum(ps.mass .* (v .- v0[c])), sum(pm.rhop .* acc[c, :, :, :]) * dV;
                           rtol=1e-13)
        end
    end
end

@testset "pure N-body: no gas gravitates" begin
    # zero gas density with hydro = false is kept zero (no floor acts), so the
    # source is the particles' alone
    sim = _nbody((16, 16, 16); bc=Outflow())
    add_particles!(sim, :p; x=0.4, y=0.5, z=0.5, mass=1.0, vy=0.3)
    for _ in 1:3
        step!(sim)
    end
    U = sim.U
    @test all(iszero, U[Honghu.IRHO, :, :, :])
    @test nrepaired(sim) == 0
    rhs = Honghu.poisson_rhs(sim.gw.solver)[Honghu.interior_ranges(sim.gw.solver)...]
    @test isapprox(sum(rhs) * Honghu.cellvolume(sim.grid), 4pi; rtol=1e-13)
end

@testset "no self-force, momentum of gas plus particles" begin
    # A periodic box: deposit, solve, central differences and interpolation are
    # together antisymmetric, so a lone particle feels nothing from itself ...
    sim = _nbody((16, 16, 16); bc=Periodic(), reltol=1e-12, abstol=0.0)
    add_particles!(sim, :p; x=0.3123, y=0.5711, z=0.2077, mass=1.0)
    for _ in 1:20
        step!(sim, 0.01)
    end
    ps = sim.particles.p
    @test hypot(ps.vx[1], ps.vy[1], ps.vz[1]) < 1e-12
    # ... and the gas and the particles exchange momentum exactly, to the solver
    Random.seed!(3)
    sim = Simulation(n=(16, 16, 16), gravity=SelfGravity(G=1.0, reltol=1e-12, abstol=0.0),
                     boundaries=Boundaries(Periodic()), particles=(_CICT,))
    set_initial_conditions!(sim) do x, y, z
        (rho=1 + 5exp(-((x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2) / 0.02), vx=0.1, p=1.0)
    end
    add_particles!(sim, :p; x=rand(5), y=rand(5), z=rand(5), mass=0.1rand(5), vx=0.3randn(5),
                   vy=0.3randn(5))
    total(s) = conserved_totals(s).momentum .+ particle_totals(s).momentum
    p0 = total(sim)
    for _ in 1:20
        step!(sim)
    end
    @test maximum(abs.(total(sim) .- p0)) < 1e-11 * conserved_totals(sim).mass
    @test sim.diag.gravity_solves == 21          # one per step, and the first
end

@testset "frozen gas is not kicked; empty particle types change nothing" begin
    sim, Pd = P.oscillation_in_sphere(n=16)
    m0 = copy(sim.U)
    for _ in 1:5
        step!(sim, Pd / 50)
    end
    @test sim.U == m0
    @test sim.diag.gravity_solves == 1           # a massless particle leaves the cache valid
    # a gas run with an empty particle type is the gas run, to the bit (with the
    # same warm start: `:auto` would choose cold for the run with particles)
    function jeans(parts)
        sim = Simulation(n=(32, 1, 1), boundaries=Boundaries(Periodic()), particles=parts,
                         gravity=SelfGravity(G=1.0, warm_start=true))
        set_initial_conditions!((x, y, z) -> (rho=1 + 1e-4 * cospi(2x), p=1.0), sim)
        return sim
    end
    a, b = jeans(()), jeans((_CICT,))
    for _ in 1:5
        step!(a, 1e-3)
        step!(b, 1e-3)
    end
    @test a.U == b.U
end

@testset "particle boundaries" begin
    # the drift alone: straight lines, then the boundaries
    function crossing(bc; v=(0.3, 0.0, 0.0), x=0.95)
        sim = _nbody((8, 8, 1); bc)
        add_particles!(sim, :p; x=[x, 0.5], y=[0.5, 0.5], mass=[2.0, 0.0], vx=[v[1], 0.0],
                       vy=[v[2], 0.0], vz=[v[3], 0.0])
        Honghu.drift_particles!(sim, 0.5)
        return sim, sim.particles.p
    end
    sim, ps = crossing(Periodic())
    @test ps.x[1] ≈ 0.95 + 0.15 - 1 && ps.vx[1] == 0.3 && length(ps) == 2
    sim, ps = crossing(Reflecting())
    @test ps.x[1] ≈ 2 - 1.1 && ps.vx[1] == -0.3
    sim, ps = crossing(Outflow())
    @test length(ps) == 1 && ps.x == [0.5]
    @test sim.diag.particles_lost == 1 && sim.diag.particle_mass_lost == 2.0
    @test sim.diag.particle_momentum_lost == (0.6, 0.0, 0.0)
    # every component of the lost momentum lands in its own slot: distinct, nonzero
    # transverse velocities (z is inactive here, but the particle still carries vz)
    sim, ps = crossing(Outflow(); v=(0.3, 0.2, 0.1))
    @test length(ps) == 1 && sim.diag.particle_momentum_lost == (0.6, 0.4, 0.2)
    sim, ps = crossing(Outflow(); x=0.1, v=(-0.1, 0.0, 0.0))   # stays in
    @test length(ps) == 2 && sim.diag.particles_lost == 0
end

@testset "particle time step" begin
    sim = _nbody((16, 16, 1))
    add_particles!(sim, :p; x=0.5, y=0.5, mass=0.0)
    @test_throws ErrorException timestep(sim)    # at rest, and nothing else limits the step
    sim.particles.p.vx[1] = 0.25
    sim.particles.p.vz[1] = 1e3                  # an inactive direction moves nothing
    @test timestep(sim) ≈ 0.5 * (1 / 16) / 0.25
end

# Upward zero crossings of a sampled x(t), linearly interpolated.
function _crossings(ts, xs)
    c = Float64[]
    for i in 2:length(xs)
        xs[i-1] < 0 <= xs[i] && push!(c, ts[i-1] + (ts[i] - ts[i-1]) * (-xs[i-1]) / (xs[i] - xs[i-1]))
    end
    return c
end

@testset "harmonic oscillation through a uniform body" begin
    tight = SelfGravity(G=1.0, reltol=1e-12, abstol=0.0)
    # 1D: inside a uniform slab g is exactly linear, so the particle follows the
    # leapfrog's own solution x_n = x_1 sin(n theta) / sin(theta), cos(theta) = 1 - (omega dt)^2 / 2
    sim, Pd = P.oscillation_in_sphere(n=64, dims=1, gravity=tight)
    nstep = 200
    dt = Pd / nstep
    w = 2pi / Pd
    θ = acos(1 - (w * dt)^2 / 2)
    x1 = w * 0.25 * dt
    err = 0.0
    for k in 1:3nstep
        step!(sim, dt)
        err = max(err, abs(sim.particles.gravitating.x[1] - x1 * sin(k * θ) / sin(θ)))
    end
    @test err < 1e-9         # the solver's residual (reltol 1e-12) gives 2e-10
    @test abs(θ / (w * dt) - 1) < 5e-5           # the leapfrog's period error, (omega dt)^2 / 24
    # 2D and 3D: the body is a staircase of cells, measured 1e-4 (2D, 64^2) and 6e-4 (3D, 32^3)
    for (dims, n, tol) in ((2, 64, 2e-4), (3, 32, 1.2e-3))
        sim, Pd = P.oscillation_in_sphere(; n, dims, gravity=tight)
        dt = Pd / nstep
        ts, xs = [0.0], [0.0]
        for _ in 1:3nstep
            step!(sim, dt)
            push!(ts, sim.t)
            push!(xs, sim.particles.gravitating.x[1])
        end
        c = _crossings(ts, xs)
        @test abs((c[end] - c[1]) / (length(c) - 1) / Pd - 1) < tol
        @test abs(maximum(abs, xs) / 0.25 - 1) < 1e-3
        @test sim.diag.gravity_solves == 1
    end
end

@testset "binary orbit" begin
    # Measured with a cold-started multigrid, and the default solver's are the same to 6%
    # (phase 1.05% in 3D): in 3D at 8 cells the orbit runs 1.0%
    # ahead in one period, because the mesh force is 2.7% too strong there (CIC with
    # the 7-point Laplacian; it falls as (dx/d)^2), max |dE/E| 1.4e-3, |dL/L| 6.7e-4,
    # |dr/r| 6.3e-3; in 2D over 2 orbits the phase is 8e-4, |dE/E| 2.0e-3, |dL/L|
    # 3.9e-4, |dr/r| 5.1e-3. The bounds are about twice these. A warm-started
    # multigrid fails them (docs/particles.md, section 2.2).
    for solver in (:auto, :multigrid),
        (dims, orbits, tphase, tE, tL, tr) in ((2, 2, 1.6e-3, 4e-3, 8e-4, 1e-2),
                                               (3, 1, 2e-2, 3e-3, 1.4e-3, 1.3e-2))
        sim, tmax = P.binary_orbit(; n=32, dims, separation=8, orbits, gravity=SelfGravity(; G=1.0, solver))
        s0 = P.binary_state(sim)
        prev, turns, dE, dL, dr = s0.angle, 0.0, 0.0, 0.0, 0.0
        while sim.t < tmax
            step!(sim, min(timestep(sim), tmax - sim.t))
            s = P.binary_state(sim)
            turns += rem2pi(s.angle - prev, RoundNearest)
            prev = s.angle
            dE = max(dE, abs(s.energy / s0.energy - 1))
            dL = max(dL, abs(s.angular_momentum / s0.angular_momentum - 1))
            dr = max(dr, abs(s.separation / s0.separation - 1))
        end
        @test abs(turns / (2pi * orbits) - 1) < tphase
        @test dE < tE
        @test dL < tL
        @test dr < tr
        @test length(sim.particles.gravitating) == 2
    end
end
