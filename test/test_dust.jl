# Dust-gas thermal coupling (`BateKetoDust`), solved by `BracketedCoupling` as
# one equation in the dust temperature. `docs/radiation.md` states the method;
# these are the properties it has to keep.

using Honghu: CouplingState, SVec, solve_coupling, gas_scale, dust_energy_balance

"One cell with a dust model, in code units: `K = coefficient rho^2`."
function dust_cell(; NG=4, opacity=ConstantOpacity(1.0), Tgas=1.0, Trad=0.5, rho=10.0,
                   coefficient=1.0, dt=1.0)
    grp = NG == 1 ? Honghu.GREY : RadiationGroups(0.1, 20.0, NG)
    Erad = (Trad^4) * planck_fractions(grp, max(Trad, 1e-10), 1.0) +
           SVec{NG,Float64}(ntuple(_ -> 1e-20, NG)...)
    z = zero(SVec{NG,Float64})
    one_ = SVec{NG,Float64}(ntuple(_ -> 1.0, NG)...)
    dust = BateKetoDust(; coefficient)
    CouplingState{NG,NG + 1,Float64,typeof(opacity),typeof(dust)}(Tgas, Erad, z, z, rho,
                                                                  1.0, opacity, dt, 1.0,
                                                                  one_, 1.0, 1.0, grp,
                                                                  1e-10, 1e-30, dust)
end

# the same cell without dust
nodust(s::CouplingState{NG,M,T,O}) where {NG,M,T,O} =
    CouplingState{NG,M,T,O}(s.Egas, s.Erad, s.src, s.work, s.rho, s.cv, s.opacity, s.dt,
                            s.c, s.chat, s.a_rad, s.k_B, s.groups, s.Tfloor, s.Efloor)

total_energy(s, Egas, Erad) = Egas + Honghu.dot(gas_scale(s), Erad)

const DUST_OPACITIES = (ConstantOpacity(1.0),
                        PowerLawOpacity(kappa0=1.0, rho0=1.0, T0=1.0, m=0.0, n=2.0))

@testset "dust-gas coupling" begin
    @testset "conserves energy exactly and converges everywhere" begin
        # Energy is conserved by construction at every iterate, so to round-off;
        # the tolerance is on the *share* of it between gas and radiation, and is
        # checked against a solve a thousand times tighter.
        nfail = 0
        worst_energy = 0.0
        worst_state = 0.0
        for NG in (1, 4), op in DUST_OPACITIES, Tg in (0.01, 1.0, 10.0), Tr in (0.0, 1.0, 5.0),
            rho in (1e-4, 1.0, 1e4, 1e8), K in (0.0, 1.0, 1e8)
            s = dust_cell(; NG, opacity=op, Tgas=Tg, Trad=Tr, rho, coefficient=K / rho^2)
            r = solve_coupling(BracketedCoupling(), s)
            ref = solve_coupling(BracketedCoupling(tolerance=1e-12), s)
            E0 = total_energy(s, s.Egas, s.Erad)
            nfail += !r.converged
            worst_energy = max(worst_energy, abs(total_energy(s, r.Egas, r.Erad) / E0 - 1))
            worst_state = max(worst_state, abs(r.Egas - ref.Egas) / E0)
        end
        @test nfail == 0
        @test worst_energy < 1e-13
        @test worst_state < 1.01e-9
    end

    @testset "strong coupling recovers the dust-free solve" begin
        # K -> infinity locks the dust to the gas, and the radiation then couples
        # at the gas temperature with the same opacity law: the dust-free problem.
        for NG in (1, 4), op in (ConstantOpacity(1.0),
                                 PowerLawOpacity(kappa0=1.0, rho0=1.0, T0=1.0, m=0.0, n=-1.5)),
            (Tg, Tr) in ((1.0, 0.1), (0.3, 2.0))
            s = dust_cell(; NG, opacity=op, Tgas=Tg, Trad=Tr, coefficient=1e12 / 100)
            r = solve_coupling(BracketedCoupling(tolerance=1e-12), s)
            plain = solve_coupling(BracketedCoupling(tolerance=1e-12), nodust(s))
            @test r.Egas ≈ plain.Egas rtol = 1e-11
            @test r.Tdust ≈ r.Egas / s.cv rtol = 1e-11
        end
    end

    @testset "no coupling leaves the gas alone" begin
        # K = 0: the gas is isolated, and the dust comes to radiative equilibrium
        # with the field. There is no regime switch for this; it is the same
        # equation with a zero coefficient.
        for NG in (1, 4), op in DUST_OPACITIES, (Tg, Tr) in ((1.0, 0.1), (0.3, 2.0))
            s = dust_cell(; NG, opacity=op, Tgas=Tg, Trad=Tr, coefficient=0.0)
            r = solve_coupling(BracketedCoupling(tolerance=1e-12), s)
            @test r.converged
            @test abs(r.Egas - s.Egas) <= 1e-12 * total_energy(s, s.Egas, s.Erad)
            # and the dust balance holds: the net exchange with the radiation is zero
            H, = dust_energy_balance(s, r.Tdust)
            @test abs(H) <= 1e-12 * total_energy(s, s.Egas, s.Erad)
        end
    end

    @testset "the march picks the root connected to the old state" begin
        # With kappa ~ T_d^2 the dust balance itself has three roots here, at
        # T_d = 0.0114, 0.134 and 0.738 -- equilibria of the model, not of the
        # discretisation. Starting from the gas temperature, as Quokka does,
        # returns the cold one.
        s = dust_cell(; NG=4, opacity=DUST_OPACITIES[2], Tgas=0.01, Trad=1.0, rho=1.0,
                      coefficient=1.0)
        r = solve_coupling(BracketedCoupling(), s)
        @test r.converged
        @test 0.0113 < r.Tdust < 0.0115
    end

    @testset "only BracketedCoupling solves it" begin
        dust = BateKetoDust(coefficient=1.0)
        for coupling in (QuokkaCoupling(), AdaptiveCoupling())
            @test_throws ArgumentError RadiationPhysics(; c=1.0, a_rad=1.0,
                                                        opacity=ConstantOpacity(1.0),
                                                        coupling, dust)
            @test_throws ArgumentError solve_coupling(coupling, dust_cell())
        end
        @test_throws ArgumentError BateKetoDust(coefficient=-1.0)
        @test_throws ArgumentError BateKetoDust(coefficient=1.0, particle_mass=0.0)
    end

    @testset "allocates nothing" begin
        run(s) = solve_coupling(BracketedCoupling(), s).Egas
        s = dust_cell()
        run(s)
        @test minimum(@allocated(run(s)) for _ in 1:3) == 0
    end

    @testset "the dust pays the work of the radiation force" begin
        # Moving gas in a beam along its motion, uniform and periodic, so that only the
        # coupling acts. The dust absorbs the photons, so both `v . F` terms, the work in
        # the group energies and the kinetic energy of the gas, are the dust's.
        function beam(; coefficient=nothing, groups=Honghu.GREY, dt=6.25e-4, n=5, kw...)
            dust = coefficient === nothing ? Honghu.NoDust() : BateKetoDust(; coefficient)
            rad = RadiationPhysics(; c=20.0, chat=5.0, a_rad=1.0, groups, dust,
                                   opacity=PowerLawOpacity(kappa0=30.0, n=-0.5), kw...)
            sim = Simulation(n=(4, 1, 1), radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.5),
                             boundaries=Boundaries(Periodic()))
            set_initial_conditions!((x, y, z) -> (rho=0.16, vx=2.0, p=0.064, Erad=1.7, Fx=17.0),
                                    sim)
            foreach(_ -> step!(sim, dt), 1:n)
            return sim
        end
        temp(sim) = gas_temperature(sim)[1]
        for groups in (Honghu.GREY, RadiationGroups(0.1, 20.0, 4))
            # Without collisions the gas is accelerated and exchanges no heat, so its
            # temperature is exact. The outer iteration lags the work to 1e-8 of itself:
            # measured 7.6e-10 with 20 iterations. Charged to the gas, the two terms took
            # its temperature from 0.4 to 0.23.
            sim = beam(; coefficient=0.0, groups, max_outer_iterations=20)
            @test first(field(sim, :vx))[1] > 2.04
            @test temp(sim) ≈ 0.4 rtol = 1e-8
            @test sim.diag.newton_failures == 0
            # Locked to the gas, the dust gives the dust-free answer. The two differ in
            # when the kinetic energy leaves the gas within a step, a first-order
            # difference: measured 9.3e-3 at this step and 6.5e-4 at a sixteenth of it.
            gap(r) = abs(temp(beam(; coefficient=1e10, groups, dt=6.25e-4 / r, n=5r)) -
                         temp(beam(; groups, dt=6.25e-4 / r, n=5r)))
            @test gap(16) < gap(1) / 12
        end
        # The opacity is the dust's: hot or cold gas, an opacity that rises or falls with
        # temperature, thin to thick over the step, the flux along the motion or against it.
        # The terms of order v/c, with the opacity held at another temperature than the one
        # being solved for, left the solve without a root in such cells or gave it a false
        # one. With weak collisions a thick cell has a hot root and a cold one, between
        # which the outer iteration must not alternate.
        nfail, worst_heat, worst_total = 0, 0.0, 0.0
        for (groups, chat) in ((Honghu.GREY, 1e3), (RadiationGroups(0.1, 20.0, 4), 100.0)),
            Tg in (0.01, 1.0, 100.0), n in (4.0, 2.0, 0.0, -0.5), kappa0 in (1e-3, 1.0, 1e5),
            v in (1.0, -30.0, 100.0), coefficient in (0.0, 1.0)

            rad = RadiationPhysics(; c=1e3, chat, a_rad=1.0, groups, dust=BateKetoDust(; coefficient),
                                   opacity=PowerLawOpacity(; kappa0, n))
            sim = Simulation(n=(4, 1, 1), radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.5),
                             boundaries=Boundaries(Periodic()))
            set_initial_conditions!((x, y, z) -> (rho=1.0, vx=v, p=Tg, Erad=1.0, Fx=500.0), sim)
            total() = (t = conserved_totals(sim); t.energy_gas + 1e3 / chat * t.energy_rad)
            E0 = total()
            step!(sim, 1e-3)
            nfail += sim.diag.newton_failures
            coefficient == 0 && (worst_heat = max(worst_heat, abs(temp(sim) / Tg - 1)))
            worst_total = max(worst_total, abs(total() / E0 - 1))
        end
        @test nfail == 0
        # What the last of the five outer iterations leaves, measured 1.7e-7 of the heat of
        # the gas, and what the combination of the IMEX stages drops, 3.0e-7 (the
        # same without dust).
        @test worst_heat < 2e-6
        @test worst_total < 1e-6
        # The dust pays however little it is: at a work below the round-off of the
        # radiation energy the outer iteration must not stop before the terms are in the
        # solve, which would charge the gas 2.3e-5 of its heat. Measured 5.5e-8.
        rad = RadiationPhysics(; c=1e3, a_rad=1.0, dust=BateKetoDust(coefficient=0.0),
                               opacity=ConstantOpacity(1e-6))
        sim = Simulation(n=(4, 1, 1), radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.5),
                         boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=1.0, vx=1e-3, p=1e-9, Erad=1.0, Fx=500.0), sim)
        step!(sim, 7e-5)
        @test temp(sim) ≈ 1e-9 rtol = 1e-6
        # A solve without a root keeps the old state: the radiation is not spent on the
        # kinetic energy, which the driver settles, and gives the dust its temperature.
        s0 = dust_cell(; opacity=PowerLawOpacity(; kappa0=1.0, n=-0.5))
        s = typeof(s0)(ntuple(i -> getfield(s0, i), 16)..., s0.work + 1e6, s0.drag, s0.Tstart)
        r = solve_coupling(BracketedCoupling(), s)
        @test !r.converged
        @test r.Erad == s.Erad
        @test r.Tdust ≈ (sum(s.Erad) / s.a_rad)^(1 / 4)
        # less the kinetic energy at the opacity of that temperature, as the driver adds it
        absorp = last(Honghu.coupling_coefficients(s, r.Tdust))
        @test r.Egas ≈ s.Egas - dot(Honghu.force_scale(absorp, s.dt * s.chat), s.kinetic) rtol = 1e-14
        # Thick, fast and with a steep opacity: the dust stays hot and drags the radiation
        # along. With the opacity of the drag held at the last temperature, the solve fell
        # to cold, transparent dust, and the force vanished without a failure. The energy
        # is that of the same run with 100 steps in place of 10: measured 1.07110 for both,
        # against 1.00000 when the force is lost.
        function dragged(nstep)
            rad = RadiationPhysics(; c=1e3, a_rad=1.0, dust=BateKetoDust(coefficient=0.0),
                                   opacity=PowerLawOpacity(; kappa0=1e5, n=4.0))
            sim = Simulation(n=(4, 1, 1), radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.5),
                             boundaries=Boundaries(Periodic()))
            set_initial_conditions!((x, y, z) -> (rho=1.0, vx=225.0, p=1.0, Erad=1.0), sim)
            foreach(_ -> step!(sim, 1e-4 / nstep), 1:nstep)
            @test sim.diag.newton_failures == 0
            return conserved_totals(sim).energy_rad
        end
        @test dragged(10) ≈ dragged(100) rtol = 1e-3
        @test dragged(10) > 1.05
        # What the last pass leaves to the gas is counted when it matters: cold gas in fast
        # motion, which needs more than the default five passes (measured: 26% of its heat
        # with five and 3e-5 with twenty).
        function cold(max_outer_iterations)
            rad = RadiationPhysics(; c=1e3, a_rad=1.0, dust=BateKetoDust(coefficient=0.0),
                                   opacity=ConstantOpacity(1.0), max_outer_iterations)
            sim = Simulation(n=(4, 1, 1), radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.5),
                             boundaries=Boundaries(Periodic()))
            set_initial_conditions!((x, y, z) -> (rho=1.0, vx=300.0, p=1e-6, Erad=1.0, Fx=500.0),
                                    sim)
            step!(sim, 7e-5)
            return sim
        end
        @test cold(5).diag.newton_failures > 0
        @test cold(20).diag.newton_failures == 0
        @test temp(cold(20)) ≈ 1e-6 rtol = 1e-3
        # One pass alone would leave the gas to pay: a run with dust makes two at least.
        @test temp(beam(; coefficient=0.0, max_outer_iterations=1)) ==
              temp(beam(; coefficient=0.0, max_outer_iterations=2))
        # The drag of each group is its own: in a thick cell in motion, dust locked to the gas
        # gives every group the energy of the dust-free solve.
        function spectrum(dust)
            rad = RadiationPhysics(; c=1e3, a_rad=1.0, dust, groups=RadiationGroups(0.1, 20.0, 4),
                                   opacity=ConstantOpacity(1e3))
            sim = Simulation(n=(4, 1, 1), radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.5),
                             boundaries=Boundaries(Periodic()))
            set_initial_conditions!((x, y, z) -> (rho=1.0, vx=200.0, p=1.0, Erad=1.0), sim)
            foreach(_ -> step!(sim, 1e-5), 1:10)
            return [first(field(sim, Symbol(:Erad_, g)))[1] for g in 1:4]
        end
        locked, plain = spectrum(BateKetoDust(coefficient=1e10)), spectrum(Honghu.NoDust())
        @test maximum(abs, locked ./ plain .- 1) < 1e-7       # measured 6.4e-10
    end

    @testset "RadDust against the error-controlled solve" begin
        # Quokka's RadDust (grey) and RadDustMG (four groups), with B = a T^4;
        # the reference integrates the model's own ODE. Compared over the whole
        # history, so that an error at any time counts. Measured: 2.19e-4 at
        # dt = 1e-8, 1.11e-4 at 5e-9 and 5.60e-5 at 2.5e-9 (cfl_radiation 0.8,
        # 0.4, 0.2), grey and four groups alike, so the error is the first-order
        # error of the step and the bound 1e-3 is a margin of 4.6 over it. With
        # a constant opacity the answer does not depend on the grouping.
        for groups in (Honghu.GREY, RadiationGroups([1e-3, 0.1, 1.0, 10.0, 1e3]))
            sim, tmax = P.rad_dust(; groups)
            ts = Float64[]
            Tg = Float64[]
            Er = Float64[]
            while sim.t < tmax * (1 - 1e-12)
                step!(sim, min(timestep(sim), tmax - sim.t))
                push!(ts, sim.t)
                push!(Tg, gas_temperature(sim)[1])
                push!(Er, first(field(sim, :Erad))[1])
            end
            Tref, Eref = P.rad_dust_reference(ts; groups)
            err = (sum(abs.(Tg .- Tref)) + sum(abs.(Er .- Eref))) /
                  (sum(abs.(Tref)) + sum(abs.(Eref)))
            @test err < 1e-3
            @test sim.diag.newton_failures == 0
            @test Tg[end] ≈ Tref[end] rtol = 1e-6
        end
    end
end
