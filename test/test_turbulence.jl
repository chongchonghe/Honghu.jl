# Turbulence driving (`src/turbulence.jl`, `TurbulentDriving`).

using Honghu: has_mhd, interior_box, _advance_pattern!, _evaluate_pattern!, IRHO, IMX, IMY, IMZ, IEGAS

# A driven box with its pattern for time `t` evaluated, nothing else done.
function turb_pattern_sim(ndim, t=0.0; n=8, vdisp=(-1.0, -1.0, -1.0), kwargs...)
    nn = ntuple(d -> d <= ndim ? n : 1, 3)
    sim = Simulation(n=nn, boundaries=Boundaries(Periodic()),
                     turbulence=TurbulentDriving(; velocity_dispersion=0.2, auto_amplitude=false,
                                                 kwargs...))
    set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0), sim)
    d = sim.turbulence
    _advance_pattern!(d, 0.0, (-1.0, -1.0, -1.0))
    t > 0 && _advance_pattern!(d, t, vdisp)
    _evaluate_pattern!(d, sim.hw.backend, interior_box(sim.grid))
    return sim
end

turb_interior(sim, A) = A[:, interior_box(sim.grid)...]
turb_total(sim, v) = sum(sim.U[v, interior_box(sim.grid)...])

@testset "turbulence driving" begin
    @testset "the pattern is TurbGen's" begin
        # test/data/turbgen: TurbGen.h, Quokka's copy, compiled with turbgen_ref.cpp, at
        # every 7th cell of an n^ndim unit box. Same seed and parameters, so the same modes,
        # the same random sequence and the same sums: the measured difference is 8e-16 of
        # the field's maximum, round-off from TurbGen's projection summing k^2 ndim times.
        cases = [("A", 3, 8, 0.77, (spectrum=:paraboloid, solenoidal_weight=0.5, wavenumbers=(1, 3), seed=140281)),
                 ("B", 2, 16, 0.6, (spectrum=:band, solenoidal_weight=1.0, wavenumbers=(1, 3), seed=42)),
                 ("C", 3, 8, 0.3, (spectrum=:power_law, solenoidal_weight=0.0, wavenumbers=(1, 4), seed=7)),
                 ("D", 1, 32, 0.0, (spectrum=:band, solenoidal_weight=0.5, wavenumbers=(1, 4), seed=99)),
                 # half-integer shells, rounded away from zero, but for k_min = 1.5, which
                 # TurbGen's margin puts just below the tie
                 ("H", 2, 16, 0.3, (spectrum=:power_law, solenoidal_weight=0.3, wavenumbers=(1.5, 4.5), seed=5)),
                 ("G", 2, 16, 0.3, (spectrum=:power_law, solenoidal_weight=0.3, wavenumbers=(2.5, 4.5), seed=5)),
                 # the amplitude factor, TurbGen's `ampl_factor^1.5`, and its adjustment to a
                 # given dispersion (E), or kept (F)
                 ("E", 3, 8, 0.77, (spectrum=:band, solenoidal_weight=0.5, wavenumbers=(1, 3), seed=140281,
                                    amplitude=0.2, auto_amplitude=true, vdisp=(0.1, 0.15, 0.05))),
                 ("F", 2, 16, 0.6, (spectrum=:band, solenoidal_weight=1.0, wavenumbers=(1, 3), seed=42, amplitude=0.3))]
        for (name, ndim, n, t, kw) in cases
            sim = turb_pattern_sim(ndim, t; n, kw...)
            a = reshape(turb_interior(sim, sim.turbulence.acc), 3, :)
            rows = [parse.(Float64, split(l)) for l in eachline(joinpath(@__DIR__, "data", "turbgen", name * ".txt"))
                    if !startswith(l, "#")]
            ref = reduce(hcat, (r[2:4] for r in rows))
            got = a[:, Int.(first.(rows))]
            @test maximum(abs, got .- ref) <= 1e-14 * maximum(abs, ref)
        end
    end

    @testset "the modes of a shell do not depend on the box length" begin
        # |k| on the shell's edge is in, whatever the round-off of 2pi / L: 30 lattice points
        # have |k| = 3, and 122 have 1 <= |k| <= 3
        for (shell, count) in (((3, 3), 30), ((1, 3), 122)), L in (1.0, 0.3, 0.7, 3.0, 1.2e19, 3.086e18)
            p = TurbulentDriving(velocity_dispersion=1, spectrum=:band, wavenumbers=shell)
            @test length(Honghu._turb_modes(p, 3, (L, L, L), 1)[1]) == count
        end
    end

    @testset "the weight of the mean does not underflow" begin
        # rho^2 is below Float32's range at the densities of the ISM in g/cm^3
        U, acc, rhoA = zeros(Float32, 5, 1, 1, 1), ones(Float32, 3, 1, 1, 1), fill(1f-21, 1, 1, 1, 1)
        U[IRHO, 1, 1, 1] = 1f-21
        @test Honghu._turb_force_sums(1, 1, 1, U, acc, rhoA)[2] ≈ 5f-22
    end

    @testset "solenoidal and compressive modes" begin
        # Federrath et al. (2010) eq. 6, exactly: with weight 1 each mode's coefficients
        # are normal to k, with weight 0 parallel to it, to round-off
        for (w, ndim) in ((1.0, 3), (0.0, 3), (1.0, 2), (0.0, 2))
            d = turb_pattern_sim(ndim; solenoidal_weight=w).turbulence
            c = d.coef_host
            for m in 1:length(d.modes)
                k = collect(d.modes[m])
                for o in (1, 4)
                    a = c[o+1:o+3, m]
                    if w == 1
                        @test abs(sum(k .* a)) <= 1e-14 * sqrt(sum(abs2, k)) * maximum(abs, c[2:7, m])
                    elseif ndim == 3
                        x = (k[2] * a[3] - k[3] * a[2], k[3] * a[1] - k[1] * a[3], k[1] * a[2] - k[2] * a[1])
                        @test maximum(abs, x) <= 1e-14 * sqrt(sum(abs2, k)) * maximum(abs, c[2:7, m])
                    else
                        @test abs(k[1] * a[2] - k[2] * a[1]) <= 1e-14 * sqrt(sum(abs2, k)) * maximum(abs, c[2:7, m])
                    end
                end
            end
        end
    end

    @testset "the OU process has its stationary variance" begin
        # x_{n+1} = f x_n + sigma sqrt(1 - f^2) z_n keeps Var x = sigma^2. The phases of
        # all modes over 400 patterns, 2 per t_turb (f = e^-0.5, so a correlation of ~2
        # patterns): about 1.2e5 samples worth ~4e4 independent ones, a standard error of
        # 0.7% on the variance; the measured error is 0.4%, the bound 3%.
        sim = turb_pattern_sim(3; updates_per_turnover=2)
        d = sim.turbulence
        s2, cnt = 0.0, 0
        for p in 1:400
            _advance_pattern!(d, p * d.dt_pattern, (-1.0, -1.0, -1.0))
            s2 += sum(abs2, d.ou)
            cnt += length(d.ou)
        end
        @test d.step == 400
        @test s2 / cnt ≈ d.ou_var^2 rtol = 0.03
    end

    @testset "the forcing conserves momentum and heats nothing" begin
        for (label, kw) in (("hydro", (;)), ("MHD", (mhd=true,)),
                            ("Boris", (mhd=true, boris=AdaptiveBoris(0.5))))
            sim = Simulation(; n=(16, 16, 16), boundaries=Boundaries(Periodic()),
                             turbulence=TurbulentDriving(velocity_dispersion=0.3), kw...)
            mhd = get(kw, :mhd, false)
            set_initial_conditions!(sim) do x, y, z
                s = (rho=1 + 0.5sinpi(2x) * cospi(2y), vx=0.1sinpi(2z), p=1.0)
                mhd ? merge(s, (bx=0.5,)) : s
            end
            mom(s) = map(v -> turb_total(s, v), (IMX, IMY, IMZ))
            eint(s) = first(field(s, :internal_energy))
            p0 = mom(sim)
            for _ in 1:20
                step!(sim)
            end
            M = turb_total(sim, IRHO)
            v = sqrt(sum(abs2, velocity_dispersion(sim)))
            @test v > 0.01
            # on a periodic box the fluxes conserve momentum exactly (with a Boris
            # correction they conserve (rho + rho_A) u instead), and the forcing, less its
            # weighted mean, adds none: what is left is round-off of sums over 4096 cells
            if label != "Boris"
                @test all(abs.(mom(sim) .- p0) .<= 1e-12 * M * v)
            end
            # one kick alone: no momentum (rho u, the gas's own, with Boris too), and only
            # the kinetic energy changes (`_kick_cell!`)
            p1, e0 = mom(sim), eint(sim)
            B0 = has_mhd(sim) ? deepcopy(sim.B.b) : nothing
            turbulence_step!(sim, sim.t, 0.01)
            @test all(abs.(mom(sim) .- p1) .<= 1e-13 * M * v)
            @test isapprox(eint(sim), e0; rtol=1e-12)
            has_mhd(sim) && @test all(sim.B.b[d] == B0[d] for d in 1:3)
            @test nrepaired(sim) == 0
        end
    end

    @testset "without removing the mean, the bias is the net momentum the forcing gave" begin
        sim = Simulation(n=(16, 16, 1), boundaries=Boundaries(Periodic()),
                         turbulence=TurbulentDriving(velocity_dispersion=0.3, remove_mean_flow=false))
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.8sinpi(2x) * sinpi(2y), p=1.0), sim)
        p0 = turb_total(sim, IMX), turb_total(sim, IMY)
        for _ in 1:10
            turbulence_step!(sim, sim.t, 0.05)
        end
        M = turb_total(sim, IRHO)
        b = sim.turbulence.bias
        @test abs(b[1]) > 0
        @test (turb_total(sim, IMX) - p0[1]) / M ≈ b[1] rtol = 1e-10
        @test (turb_total(sim, IMY) - p0[2]) / M ≈ b[2] rtol = 1e-10
    end

    @testset "a direction the pattern does not push keeps its amplitude" begin
        # a slab L/4 deep: its k_z are multiples of 4, outside the shell, so compressive
        # driving has a_z = 0 exactly and v_z stays 0, which no amplitude can adjust
        sim = Simulation(n=(8, 8, 4), xhi=(1.0, 1.0, 0.25), boundaries=Boundaries(Periodic()),
                         turbulence=TurbulentDriving(velocity_dispersion=0.2, solenoidal_weight=0))
        set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0), sim)
        d = sim.turbulence
        for p in 0:4
            turbulence_step!(sim, (p + 0.5) * d.dt_pattern, 0.01)
        end
        @test all(k -> k[3] == 0, d.modes)
        @test d.step == 4
        # its pattern is of this time: a state of another run is refused
        quokka = read_quokka(joinpath(@__DIR__, "data", "quokka", "mini", "plt0000002"))
        @test_throws "already begun" load_quokka!(sim, quokka)
        @test d.amplitude[3] == 1 && d.amplitude[1] != 1 && all(isfinite, d.amplitude)
        @test all(isfinite, turb_interior(sim, sim.U))
        @test all(iszero, turb_interior(sim, sim.U)[IMZ, :, :, :])
        # with a bulk flow along z its dispersion is the round-off of the bulk flow, well
        # above the round-off of the other two
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.1sinpi(2x), vz=0.7, p=1.0), sim)
        for p in 5:104
            turbulence_step!(sim, (p + 0.5) * d.dt_pattern, 1e-4)
        end
        @test d.amplitude[3] == 1 && all(isfinite, turb_interior(sim, sim.U))
        # and a solenoidal field drives every direction of a cube, a compressive one too
        for w in (0, 0.5, 1)
            q = Simulation(n=(8, 8, 8), boundaries=Boundaries(Periodic()),
                           turbulence=TurbulentDriving(velocity_dispersion=1, solenoidal_weight=w)).turbulence
            @test all(a -> Honghu._drives(q, a), 1:3)
        end
    end

    @testset "stop_time ends the driving" begin
        sim, _ = P.turbulent_box(n=8, stop_time=0.05)
        U0 = copy(sim.U)
        turbulence_step!(sim, 0.05, 0.01)
        @test sim.U == U0
        turbulence_step!(sim, 0.0, 0.01)
        @test sim.U != U0
    end

    @testset "a restart repeats the run to the bit" begin
        mktempdir() do dir
            a, _ = P.turbulent_box(n=8)
            for _ in 1:15
                step!(a)
            end
            f = save_checkpoint(a, joinpath(dir, "turb"))
            for _ in 1:15
                step!(a)
            end
            b, _ = P.turbulent_box(n=8)
            load_checkpoint!(b, f)
            @test !b.turbulence.valid
            for _ in 1:15
                step!(b)
            end
            @test b.U == a.U
            @test b.turbulence.ou == a.turbulence.ou && b.turbulence.amplitude == a.turbulence.amplitude
            # the file's step counts its own patterns, so another pattern refuses it and
            # leaves the simulation as it was; what does not fix the pattern may change
            for kw in ((updates_per_turnover=5,), (velocity_dispersion=0.3,), (solenoidal_weight=0.0,),
                       (wavenumbers=(1, 3),), (spectrum=:band,))
                e, _ = P.turbulent_box(; n=8, kw...)
                U0, ou0 = copy(e.U), copy(e.turbulence.ou)
                @test_throws ErrorException load_checkpoint!(e, f)
                @test e.U == U0 && e.turbulence.ou == ou0 && e.t == 0
            end
            e, _ = P.turbulent_box(n=8, stop_time=100.0, auto_amplitude=false)
            load_checkpoint!(e, f)
            @test e.t > 0 && e.turbulence.ou != P.turbulent_box(n=8)[1].turbulence.ou
            # a run without driving refuses the file, and the reverse
            c, _ = P.sod_shock_tube(nx=8)
            @test_throws ErrorException load_checkpoint!(c, f)
            g = save_checkpoint(c, joinpath(dir, "sod"))
            d, _ = P.turbulent_box(n=8)
            @test_throws ErrorException load_checkpoint!(d, g)
        end
    end

    @testset "the box settles at the target dispersion" begin
        # Quokka's test (`testTurbulence.cpp`): within 7.5% of the target at t = 10, four
        # turnover times. At 16^3 the measured dispersion is within 1.3%.
        sim, tmax = P.turbulent_box(n=16)
        run!(sim; tmax, verbose=false)
        v = sqrt(sum(abs2, velocity_dispersion(sim)))
        @test abs(v - 0.2) / 0.2 < 0.075
        @test nrepaired(sim) == 0
    end

    @testset "arguments" begin
        @test_throws ArgumentError TurbulentDriving(velocity_dispersion=-1)
        @test_throws ArgumentError TurbulentDriving(velocity_dispersion=1, spectrum=:flat)
        @test_throws ArgumentError TurbulentDriving(velocity_dispersion=1, solenoidal_weight=2)
        @test_throws ArgumentError TurbulentDriving(velocity_dispersion=1, wavenumbers=(3, 1))
        # k = 0 would be a uniform acceleration of infinite weight, its projection 0/0
        @test_throws ArgumentError TurbulentDriving(velocity_dispersion=1, wavenumbers=(0, 2))
        # a parabola of no width and a solenoidal field in 1D gave a forcing of NaN too
        @test_throws ArgumentError TurbulentDriving(velocity_dispersion=1, wavenumbers=(3, 3))
        @test_throws ArgumentError Simulation(n=(8, 1, 1), turbulence=TurbulentDriving(velocity_dispersion=1, solenoidal_weight=1))
        # a single shell is fine for a flat spectrum
        a = turb_pattern_sim(3; wavenumbers=(3, 3), spectrum=:band).turbulence.acc
        @test all(isfinite, a) && maximum(abs, a) > 0
        @test_throws ArgumentError TurbulentDriving(velocity_dispersion=1, dispersion_weighting=:density)
        @test_throws ArgumentError TurbulentDriving(velocity_dispersion=1, seed=0)
        @test_throws ArgumentError Simulation(n=(8, 8, 8), turbulence=:on)
        @test_throws ArgumentError Simulation(n=(8, 8, 8), hydro=false, radiation=RadiationPhysics(; c=1.0, chat=1.0, a_rad=1e-6,
                                                                                       opacity=ConstantOpacity(1.0)),
                                              turbulence=TurbulentDriving(velocity_dispersion=1))
        @test_throws ArgumentError Simulation(n=(8, 1, 8), turbulence=TurbulentDriving(velocity_dispersion=1))
        @test_throws ArgumentError Simulation(n=(8, 8, 8), turbulence=TurbulentDriving(velocity_dispersion=1, wavenumbers=(0.2, 0.5)))
        @test_throws ArgumentError turbulence_step!(P.sod_shock_tube(nx=8)[1], 0.0, 0.1)
    end

    @testset "a component of the dispersion at zero leaves its amplitude alone" begin
        # a flow along x only: adjusting y's amplitude to its zero dispersion would set it
        # to Inf, and the field to NaN
        sim = Simulation(n=(8, 8, 8), boundaries=Boundaries(Periodic()),
                         turbulence=TurbulentDriving(velocity_dispersion=0.2))
        set_initial_conditions!((x, y, z) -> (rho=1.0, vx=0.1sinpi(2y), p=1.0), sim)
        d = sim.turbulence
        a0 = d.amplitude
        Honghu._advance_pattern!(d, 0.5 * d.t_turb, velocity_dispersion(sim))
        @test d.amplitude[2] == a0[2] && d.amplitude[3] == a0[3]
        @test d.amplitude[1] != a0[1]
        turbulence_step!(sim, 0.5 * d.t_turb, 1e-3)
        @test all(isfinite, sim.U)
    end

    @testset "the dispersion is weighted by volume, or by mass" begin
        # half the box at rho = 1 with v = +-0.6 along x, half at rho = 3 with +-0.2, and a
        # bulk flow of 5, which a variance about its own mean does not see:
        # volume (0.36 + 0.04) / 2 = 0.2, mass (0.36 + 3 * 0.04) / 4 = 0.12
        build = w -> begin
            s = Simulation(n=(8, 8, 8), boundaries=Boundaries(Periodic()),
                           turbulence=TurbulentDriving(velocity_dispersion=0.2, dispersion_weighting=w))
            set_initial_conditions!((x, y, z) -> (rho=x < 0.5 ? 1.0 : 3.0, p=1.0,
                                                  vx=5 + (y < 0.5 ? 1 : -1) * (x < 0.5 ? 0.6 : 0.2)), s)
            s
        end
        s = build(:volume)
        @test velocity_dispersion(s)[1] ≈ sqrt(0.2) rtol = 1e-12
        @test velocity_dispersion(s; weighting=:mass)[1] ≈ sqrt(0.12) rtol = 1e-12
        @test_throws ArgumentError velocity_dispersion(s; weighting=:density)
        @test TurbulentDriving(velocity_dispersion=1).dispersion_weighting === :volume
        # the adjustment aims with the weighting asked for: the lower dispersion drives harder
        amps = map((:volume, :mass)) do w
            q, ref = build(w), build(w).turbulence
            t = 0.5 * ref.t_turb
            Honghu._advance_pattern!(ref, t, velocity_dispersion(q; weighting=w))
            turbulence_step!(q, t, 1e-6)
            @test q.turbulence.amplitude == ref.amplitude
            ref.amplitude[1]
        end
        @test amps[2] > amps[1]
    end

    @testset "the time step counts the speed the driving adds" begin
        # gas at rest driven at Mach 20: with the step of the sound speed alone the Courant
        # number after a step is well above the C asked for. At C = 0.4: at the default 0.9
        # PPM leaves cells at this Mach number to the floors, whose sound speed then sets the
        # step, and the test would measure those
        s, _ = Honghu.Problems.turbulent_box(n=16, velocity_dispersion=20.0, amplitude=1.0, cfl=0.4)
        hydro_dt = q -> Honghu._hydro_timestep_cons(q.U, q.eos, q.grid, q.cfl)
        worst = 0.0
        for _ in 1:20
            dt = timestep(s)
            S, A = s.cfl / hydro_dt(s), Honghu._turb_max_rate(s, s.t)
            @test (S + A * dt) * dt ≈ s.cfl rtol = 1e-12
            step!(s, dt)
            worst = max(worst, s.cfl * dt / hydro_dt(s))
        end
        @test worst < 1.25 * s.cfl
        @test nrepaired(s) == 0
        # asking for the time step does not change the run: not before its first pattern,
        # nor where that pattern depends on the state (t > 0.1 t_turb)
        for t0 in (0.0, 0.5)
            a, b = map(1:2) do _
                q, _ = Honghu.Problems.turbulent_box(n=8, velocity_dispersion=2.0)
                set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0, vx=sinpi(2y), vy=sinpi(2z),
                                                      vz=sinpi(2x)), q)
                q.t = t0 * q.turbulence.t_turb
                q
            end
            for _ in 1:3
                @test timestep(a) == timestep(a)
                step!(a, 1e-3)
                step!(b, 1e-3)
            end
            @test a.U == b.U && a.turbulence.seed == b.turbulence.seed
        end
        # and nothing is added once the driving has stopped
        s, _ = Honghu.Problems.turbulent_box(n=8, velocity_dispersion=20.0, stop_time=0.0)
        @test timestep(s) == hydro_dt(s)
    end
end
