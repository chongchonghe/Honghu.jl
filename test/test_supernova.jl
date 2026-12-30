# Supernova feedback from massive star particles (`src/supernova.jl`), Quokka's
# prescription.

using Honghu: _SN_WEIGHTS, SN_STENCIL_VOLUME, particle_feedback!, magnetic_energy
# Loaded whatever the order of the files: with it `launch_reduce` gains methods, and a
# call on the abstractly typed backend would dispatch at run time and allocate, which
# "no allocation on a step without a supernova" must see.
using KernelAbstractions: KernelAbstractions

const SN_PC = Honghu.CGS.parsec
const SN_MSUN = Honghu.CGS.M_sun

# A periodic box of 16^3 cells of 4 pc, uniform gas of `n_H` at 100 K moving at `u`, and
# one star at the centre of a cell near the middle, moving at `vstar`. No cooling: the
# deposit alone is tested.
function sn_box(; n_H=1.0, u=(0.0, 0.0, 0.0), vstar=u, scheme=SNThermalOrThermalMomentum(),
                boundaries=Boundaries(Periodic()), n=16, xstar=nothing, rho=nothing, bx=nothing,
                kwargs...)
    L = n * 4 * SN_PC
    sim = Simulation(; n=(n, n, n), xhi=(L, L, L), eos=IdealGas(gamma=5 / 3, cv=cv_from_mu(1.0, 5 / 3)),
                     boundaries, particles=(MassiveStar(; scheme),), kwargs...)
    rho0 = n_H * Honghu.CGS.m_u / Honghu._SN_X_H
    p0 = rho0 * Honghu.CGS.k_B * 100 / Honghu.CGS.m_u
    rhof = rho === nothing ? ((x, y, z) -> rho0) : rho
    if bx === nothing
        set_initial_conditions!((x, y, z) -> (rho=rhof(x, y, z), vx=u[1], vy=u[2], vz=u[3], p=p0), sim)
    else
        set_initial_conditions!((x, y, z) -> (rho=rhof(x, y, z), vx=u[1], vy=u[2], vz=u[3], p=p0, bx=bx), sim)
    end
    xs = xstar === nothing ? ntuple(d -> (n ÷ 2 + 0.5) * 4 * SN_PC, 3) : xstar
    add_particles!(sim, :star; x=xs[1], y=xs[2], z=xs[3], mass=20 * SN_MSUN, vx=vstar[1],
                   vy=vstar[2], vz=vstar[3], death_time=0.0)
    return sim
end

interior_sum(sim, v) = sum(@view sim.U[v, sim.grid.lo[1]:sim.grid.hi[1], sim.grid.lo[2]:sim.grid.hi[2],
                                       sim.grid.lo[3]:sim.grid.hi[3]]) * Honghu.cellvolume(sim.grid)
interior(sim) = @view sim.U[:, sim.grid.lo[1]:sim.grid.hi[1], sim.grid.lo[2]:sim.grid.hi[2],
                            sim.grid.lo[3]:sim.grid.hi[3]]
explode!(sim) = particle_feedback!(sim, sim.t, 1.0)

@testset "supernova feedback" begin
    @testset "the kernel" begin
        w = collect(_SN_WEIGHTS)
        # the weights over the 7^3 block sum to 1 (to the digits Quokka prints); each is a
        # cell's covered fraction over the summed fractions, which are the sphere's volume
        # to 5e-6, so a fully covered cell has about 1/V_sphere
        tot = sum(Honghu._sn_weight(a, b, c) for a in -3:3, b in -3:3, c in -3:3)
        @test tot ≈ 1 rtol = 1e-11
        @test maximum(w) ≈ 1 / SN_STENCIL_VOLUME rtol = 1e-5
        @test all(Honghu._sn_weight(a, b, c) == Honghu._sn_weight(b, c, a) == Honghu._sn_weight(b, a, c)
                  for a in 0:3, b in 0:3, c in 0:3)
    end

    @testset "momentum fraction" begin
        s = SNThermalOrThermalMomentum()
        Msf(n) = 1679 * SN_MSUN * n^-0.26
        @test sn_momentum_fraction(s, 2Msf(1.0), 1.0) == (1.0, 2.0)
        f, RM = sn_momentum_fraction(s, 0.25Msf(10.0), 10.0)
        @test RM ≈ 0.25 && f ≈ 0.529 * 0.5
        @test sn_momentum_fraction(s, 0.02Msf(1.0), 1.0)[1] == 0.0
        # a larger terminal momentum raises the shell-formation mass as its square
        s2 = SNThermalOrThermalMomentum(p_term=2 * 2.8e5 * SN_MSUN * 1e5)
        @test sn_momentum_fraction(s2, 4Msf(1.0), 1.0)[2] ≈ 1.0
    end

    @testset "the star's life" begin
        sim = sn_box()
        st = sim.particles.star
        @test st.stage[1] == SN_PROGENITOR            # `particle_defaults`
        st.death_time[1] = 3.5
        for _ in 1:3
            step!(sim, 1.0)                           # cold gas at rest: nothing moves
        end
        @test sim.diag.supernovae == 0 && st.stage[1] == SN_PROGENITOR
        step!(sim, 1.0)                               # the step that ends after 3.5
        @test sim.diag.supernovae == 1 && st.stage[1] == SN_REMNANT
        @test st.mass[1] == 10 * SN_MSUN
        step!(sim, 1.0)
        @test sim.diag.supernovae == 1                # only once
        # Quokka's order explodes it in the same step
        simq = sn_box()
        simq.particles.star.death_time[1] = 0.5
        Honghu._step_quokka_order!(simq, 1.0)
        @test simq.diag.supernovae == 1 && simq.particles.star.stage[1] == SN_REMNANT
        # a star lighter than M_ej + M_remnant_min gives up what it holds above
        # M_remnant_min, so gas plus star keep their mass; a massless one gives no mass
        for (m, sch) in ((5.0, SNThermalOrThermalMomentum()), (5.0, SNThermalOnly()),
                         (0.0, SNThermalOrThermalMomentum()), (0.0, SNThermalOnly()))
            sim2 = sn_box(; scheme=sch)
            sim2.particles.star.mass[1] = m * SN_MSUN
            m0, E0 = interior_sum(sim2, 1), interior_sum(sim2, 5)
            explode!(sim2)
            @test sim2.particles.star.mass[1] ≈ min(m, 1.4) * SN_MSUN rtol = 1e-15
            @test interior_sum(sim2, 1) - m0 ≈ max(m - 1.4, 0.0) * SN_MSUN rtol = 1e-10 atol = 1e-12 * SN_MSUN
            @test interior_sum(sim2, 5) - E0 ≈ 1e51 rtol = 1e-10
            @test nrepaired(sim2) == 0
        end
    end

    @testset "thermal only: mass, momentum and energy" begin
        u = (3e6, -1e6, 2e6)
        sim = sn_box(; scheme=SNThermalOnly(), vstar=u)
        m0, E0 = interior_sum(sim, 1), interior_sum(sim, 5)
        p0 = ntuple(d -> interior_sum(sim, 1 + d), 3)
        explode!(sim)
        Mej = 10 * SN_MSUN
        @test interior_sum(sim, 1) - m0 ≈ Mej rtol = 1e-10
        @test interior_sum(sim, 5) - E0 ≈ 1e51 + Mej * sum(abs2, u) / 2 rtol = 1e-10
        for d in 1:3
            @test interior_sum(sim, 1 + d) - p0[d] ≈ Mej * u[d] rtol = 1e-10
        end
        @test nrepaired(sim) == 0
    end

    @testset "composite: conservation in a uniform medium, for each regime" begin
        Mej = 10 * SN_MSUN
        for n_H in (0.01, 1.0, 100.0)             # EJ, ST and MC with this kernel of 12 pc
            sim = sn_box(; n_H)
            U0 = copy(interior(sim))
            explode!(sim)
            dU = interior(sim) .- U0
            dV = Honghu.cellvolume(sim.grid)
            @test sum(dU[1, :, :, :]) * dV ≈ Mej rtol = 1e-12
            # the radial momenta cancel, and E_sn goes into the gas as heat or motion
            @test all(abs(sum(dU[1+d, :, :, :]) * dV) < 1e-12 * 2.8e5 * SN_MSUN * 1e5 for d in 1:3)
            @test sum(dU[5, :, :, :]) * dV ≈ 1e51 rtol = 1e-12
            c = Honghu.Problems.sn_center(sim)
            rho = 1.0 * Honghu.CGS.m_u / Honghu._SN_X_H * n_H
            Msnr = rho * SN_STENCIL_VOLUME * Honghu.cellvolume(sim.grid) + Mej
            f, _ = sn_momentum_fraction(SNThermalOrThermalMomentum(), Msnr, n_H)
            # every cell of the kernel but the star's own, which has no direction
            w0 = Honghu._sn_weight(0, 0, 0)
            @test radial_momentum(sim, c) ≈ (1 - w0) * f * 2.8e5 * SN_MSUN * 1e5 * n_H^-0.17 rtol = 1e-12 atol = 1e30
            @test nrepaired(sim) == 0
        end
    end

    @testset "a star anywhere in its cell, and a moving star: momentum conserved" begin
        # The radial momenta point from the kernel's centre, so they cancel wherever the
        # star sits in its cell; and the velocity reset adds exactly the ejecta's momentum.
        # Round-off: sums of 251 terms, measured below 1e-14 of the scale; 1e-12 is the bound.
        Mej = 10 * SN_MSUN
        Pscale(n_H) = 2.8e5 * SN_MSUN * 1e5 * n_H^-0.17
        corner = ntuple(d -> (8 + 0.99) * 4SN_PC, 3)    # near the high corner of the cell
        for n_H in (1.0, 10.0), smooth in (true, false)
            sim = sn_box(; n_H, xstar=corner, scheme=SNThermalOrThermalMomentum(smooth_velocity=smooth))
            p0 = ntuple(d -> interior_sum(sim, 1 + d), 3)
            E0 = interior_sum(sim, 5)
            explode!(sim)
            @test all(abs(interior_sum(sim, 1 + d) - p0[d]) < 1e-12 * Pscale(n_H) for d in 1:3)
            @test interior_sum(sim, 5) - E0 ≈ 1e51 rtol = 1e-12
            @test nrepaired(sim) == 0
        end
        # a runaway star, through gas at rest and through lumpy moving gas
        vs = (1e7, -3e6, 2e6)
        lumpy(x, y, z) = 1e-24 * (1 + 0.5 * sin(5e-19 * x) * cos(7e-19 * y + 1))
        for sch in (SNThermalOrThermalMomentum(), SNThermalOrThermalMomentum(smooth_velocity=false),
                    SNThermalOnly()), (rho, u) in ((nothing, (0.0, 0.0, 0.0)), (lumpy, (2e6, 0.0, -1e6)))
            sim = sn_box(; scheme=sch, rho, u, vstar=vs, xstar=corner)
            p0 = ntuple(d -> interior_sum(sim, 1 + d), 3)
            explode!(sim)
            for d in 1:3
                @test interior_sum(sim, 1 + d) - p0[d] ≈ Mej * vs[d] atol = 1e-12 * Pscale(1.0)
            end
        end
    end

    @testset "Galilean invariance of the deposit" begin
        u = (1e8, -3e7, 5e7)                      # 1000 km/s, Quokka's boost
        for smooth in (true, false)
            sch = SNThermalOrThermalMomentum(smooth_velocity=smooth)
            a = sn_box(; scheme=sch)
            b = sn_box(; scheme=sch, u)
            explode!(a)
            explode!(b)
            Ua, Ub = interior(a), interior(b)
            @test Ub[1, :, :, :] ≈ Ua[1, :, :, :] rtol = 1e-14
            for d in 1:3
                @test Ub[1+d, :, :, :] .- Ub[1, :, :, :] .* u[d] ≈ Ua[1+d, :, :, :] atol = 1e-10 * maximum(abs, Ub[1+d, :, :, :])
            end
            eint(U) = U[5, :, :, :] .- (U[2, :, :, :] .^ 2 .+ U[3, :, :, :] .^ 2 .+ U[4, :, :, :] .^ 2) ./ (2 .* U[1, :, :, :])
            @test eint(Ub) ≈ eint(Ua) rtol = 1e-6
        end
    end

    @testset "the limiter: no cell's specific internal energy falls" begin
        # a lumpy medium with near-empty cells, moving, and a star moving across it
        rng_rho(x, y, z) = 1e-24 * (1 + 0.99 * sin(5e-19 * x) * cos(7e-19 * y + 1) * sin(3e-19 * z + 2))^4 + 1e-30
        sim = sn_box(; rho=rng_rho, u=(2e6, 0.0, -1e6), vstar=(-3e6, 1e6, 0.0))
        U0 = copy(interior(sim))
        explode!(sim)
        U1 = interior(sim)
        e(U) = (U[5, :, :, :] .- (U[2, :, :, :] .^ 2 .+ U[3, :, :, :] .^ 2 .+ U[4, :, :, :] .^ 2) ./ (2 .* U[1, :, :, :])) ./ U[1, :, :, :]
        @test all(e(U1) .>= e(U0) .* (1 - 1e-10))
        @test nrepaired(sim) == 0
        @test interior_sum(sim, 1) ≈ sum(@view U0[1, :, :, :]) * Honghu.cellvolume(sim.grid) + 10SN_MSUN rtol = 1e-10
    end

    @testset "the order of the stars does not matter" begin
        function two(order)
            sim = sn_box()
            add_particles!(sim, :star; x=9.5 * 4SN_PC, y=7.5 * 4SN_PC, z=8.5 * 4SN_PC, mass=30SN_MSUN,
                           vx=1e6, death_time=0.0)
            st = sim.particles.star
            order == 2 && for c in (st.x, st.y, st.z, st.mass, st.vx, st.vy, st.vz, st.death_time, st.stage)
                reverse!(c)
            end
            explode!(sim)
            return copy(interior(sim))
        end
        @test two(1) ≈ two(2) rtol = 1e-14
    end

    @testset "boundaries" begin
        # across a periodic face the deposit wraps; across an outflow face it is lost and counted
        near = (0.5 * 4SN_PC, 8.5 * 4SN_PC, 8.5 * 4SN_PC)
        for scheme in (SNThermalOrThermalMomentum(), SNThermalOnly()), (bc, kept) in ((Periodic(), true), (Outflow(), false))
            sim = sn_box(; xstar=near, boundaries=Boundaries(bc), scheme)
            m0 = interior_sum(sim, 1)
            E0 = interior_sum(sim, 5)
            explode!(sim)
            dm = interior_sum(sim, 1) - m0
            dE = interior_sum(sim, 5) - E0
            if kept
                @test dm ≈ 10SN_MSUN rtol = 1e-10
                @test sim.diag.sn_mass_lost == 0
                @test dE ≈ 1e51 rtol = 1e-8
                @test sim.diag.sn_energy_lost == 0
            else
                @test dm < 10SN_MSUN
                @test dm + sim.diag.sn_mass_lost ≈ 10SN_MSUN rtol = 1e-10
                # a star half a cell from the face loses a large part of the energy, all counted
                @test sim.diag.sn_energy_lost > 0.1e51
                @test dE + sim.diag.sn_energy_lost ≈ 1e51 rtol = 1e-8
            end
        end
    end

    @testset "MHD: the field's energy is kept out of the internal energy" begin
        # a field whose energy is ten times the gas's thermal energy
        a = sn_box(; mhd=true, riemann=HLLD(), bx=1e-5)
        b = sn_box()
        E0 = interior_sum(a, 5)
        explode!(a)
        explode!(b)
        @test interior_sum(a, 5) - E0 ≈ 1e51 rtol = 1e-8
        @test interior(a)[2:4, :, :, :] ≈ interior(b)[2:4, :, :, :] rtol = 1e-12
    end

    @testset "refusals" begin
        @test_throws ArgumentError Simulation(n=(16, 16, 1), particles=(MassiveStar(),))
        @test_throws ArgumentError Simulation(n=16, hydro=false, particles=(MassiveStar(),))
        @test_throws ArgumentError Simulation(n=16, mhd=true, riemann=HLLD(), boris=GlobalBoris(2.0),
                                              particles=(MassiveStar(),))
        @test_throws ArgumentError Simulation(n=16, particles=(MassiveStar(gravitating=true),))
        @test_throws ArgumentError Simulation(n=16, T=Float32, particles=(MassiveStar(),))
        # each type would read the state after the other's deposit
        @test_throws ArgumentError Simulation(n=16, particles=(MassiveStar(name=:a),
                                                               MassiveStar(name=:b, scheme=SNThermalOnly())))
        # the kernel is a sphere only on cubic cells
        @test_throws ArgumentError Simulation(n=(16, 16, 32), xhi=(1.0, 1.0, 1.0), particles=(MassiveStar(),))
        @test Simulation(n=(16, 16, 32), xhi=(1.0, 1.0, 2.0), particles=(MassiveStar(),)) isa Simulation
        @test_throws ArgumentError SNThermalOnly(M_ej=0.0)
        @test_throws ArgumentError SNThermalOrThermalMomentum(X_H=1.5)
        @test_throws ArgumentError SNThermalOrThermalMomentum(p_term=0.0)
    end

    @testset "sn_remnant: one n for every side, or one for each" begin
        L = 64SN_PC
        cube = P.sn_remnant(; n=12, L)[1]
        @test cube.grid.n == (12, 12, 12)
        @test all(cube.grid.dx .≈ L / 12)
        # different numbers: cubic cells, L the longest side, and the star still explodes
        sim = P.sn_remnant(; n=(10, 12, 16), L)[1]
        @test sim.grid.n == (10, 12, 16)
        @test all(sim.grid.dx .≈ L / 16)
        @test sim.diag.supernovae == 1
    end

    @testset "remnants against the empirical terminal momentum, and overcooling" begin
        # Sec. 4.4 of He et al. (2026) at n_H = 10, on a box of 128 pc (32^3): the composite
        # scheme within 25% of the empirical relation; heat alone radiates away
        pmax(scheme) = begin
            sim, tmax = P.sn_remnant(; n_H=10.0, n=32, L=128SN_PC, scheme)
            c = P.sn_center(sim)
            p = 0.0
            while sim.t < tmax
                step!(sim, min(timestep(sim), tmax - sim.t))
                p = max(p, radial_momentum(sim, c))
            end
            p / P.sn_terminal_momentum(10.0)
        end
        @test 0.75 < pmax(SNThermalOrThermalMomentum()) < 1.25
        @test pmax(SNThermalOnly()) < 0.3
    end

    @testset "no allocation on a step without a supernova" begin
        # KernelAbstractions is loaded (top of this file), so the check holds in any order
        sim = sn_box()
        sim.particles.star.death_time[1] = 1e30
        particle_feedback!(sim, 0.0, 1.0)
        @test @allocated(particle_feedback!(sim, 0.0, 1.0)) == 0
    end
end
