# Hydrodynamics in single precision (`T = Float32`) and in mixed precision
# (`flux_precision = Float32`: the conserved state in Float64, the sweeps in Float32). The
# problems and, wherever the test does not say why not, the tolerances are those that
# `test_hydro.jl` holds a Float64 run to; `docs/tests-hydrodynamics.md` has the errors of all
# three side by side.

import KernelAbstractions
import Random

const SINGLE = (; T=Float32)
const MIXED = (; flux_precision=Float32)
const PRECISIONS = ("single" => SINGLE, "mixed" => MIXED)
const _KADEV = Honghu.KABackend(KernelAbstractions.CPU())

"Relative changes of the mass and the total energy, and the x momentum gained per unit mass."
function _drift(sim, t0)
    t1 = conserved_totals(sim)
    return (abs(t1.mass / t0.mass - 1), abs(t1.energy_total / t0.energy_total - 1),
            abs(t1.momentum[1] - t0.momentum[1]) / t0.mass)
end

@testset "shock tubes in $name precision" for (name, kw) in PRECISIONS
    # Toro's five at 200 cells, with the tolerances of Float64: the L1 errors of the
    # three precisions agree to 1e-4 of themselves
    cases = (((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2, 0.01),
             ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15, 0.01),
             ((1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 0.012, 0.10),
             ((1.0, 0.0, 0.01), (1.0, 0.0, 100.0), 0.035, 0.10),
             ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095), 0.035, 0.30))
    for (L, R, tmax, tol) in cases
        function l1(; kws...)
            sim = Simulation(; n=(200, 1, 1), eos=IdealGas(gamma=1.4), boundaries=Boundaries(Outflow()), kws...)
            set_initial_conditions!(sim) do x, y, z
                x < 0.5 ? (rho=L[1], vx=L[2], p=L[3]) : (rho=R[1], vx=R[2], p=R[3])
            end
            run!(sim; tmax, verbose=false)
            @test nrepaired(sim) == 0
            @test eltype(sim.U) === get(kws, :T, Float64)
            pr = primitives(sim)
            @test all(>(0), pr[IRHO, :, 1, 1]) && all(>(0), pr[IPRE, :, 1, 1])
            return sum(1:200) do i
                r, _, _ = P.sod_exact((i - 0.5) / 200, Float64(sim.t); rhoL=L[1], uL=L[2], pL=L[3],
                                      rhoR=R[1], uR=R[2], pR=R[3], gamma=1.4)
                abs(pr[IRHO, i, 1, 1] - r) / 200
            end
        end
        e = l1(; kw...)
        @test e < tol
        @test e ≈ l1() rtol = 1e-3       # measured at most 1e-4
    end
end

@testset "a uniform flow and the three directions in $name precision" for (name, kw) in PRECISIONS
    sim = Simulation(; n=(8, 8, 8), boundaries=Boundaries(Periodic()), kw...)
    set_initial_conditions!(sim) do x, y, z
        (rho=1.5, vx=0.4, vy=-0.2, vz=0.3, p=2.0)
    end
    U0 = copy(sim.U)
    run!(sim; tmax=0.2, verbose=false)
    # Round-off of the sweeps does not reach a uniform state: the fluxes of all faces are equal
    @test sim.U[:, Honghu.interior_box(sim.grid)...] == U0[:, Honghu.interior_box(sim.grid)...]
    # the same tube along x, y and z: the arithmetic is the same, so the bits are
    profiles = map(1:3) do D
        s = sod_along(D; nx=128, kw...)
        run!(s; tmax=0.2, verbose=false)
        profile(s, D)
    end
    @test profiles[1] == profiles[2] == profiles[3]
end

@testset "conservation in $name precision" for (name, kw) in PRECISIONS
    # Mixed precision conserves as Float64 does: the two cells of a face take the same number.
    # In single precision the state itself rounds: 1e-6 is 16 units in its last place, measured
    # 3e-8 over the 170 steps.
    tol = name == "mixed" ? 1e-12 : 1e-6
    for dev in (false, true), nscalars in (0, 2)
        dev && name == "single" && nscalars == 2 && continue      # the same kernel as mixed's
        sim, _ = P.kelvin_helmholtz(; n=64, nscalars, kw...)
        dev && (sim = Honghu.on_backend(sim, _KADEV))
        t0 = conserved_totals(sim)
        run!(sim; tmax=dev ? 0.1 : 0.3, verbose=false)
        @test all(<(tol), _drift(sim, t0))
        @test nrepaired(sim) == 0
    end
end

@testset "Sedov blast in $name precision" for (name, kw) in PRECISIONS
    ref, tmax = P.sedov_blast(n=32)
    run!(ref; tmax, verbose=false)
    sim, _ = P.sedov_blast(; n=32, kw...)
    t0 = conserved_totals(sim)
    @test t0.energy_total ≈ 1 rtol = 2e-5
    run!(sim; tmax, verbose=false)
    # measured 5e-8 in single precision and 1e-12 in mixed
    @test all(<(name == "mixed" ? 1e-10 : 1e-6), _drift(sim, t0))
    @test nrepaired(sim) == 0
    a, b = primitives(sim)[IRHO, :, :, :], primitives(ref)[IRHO, :, :, :]
    @test argmax(view(a, 16:32, 16, 16)) == argmax(view(a, 16, 16:32, 16)) == argmax(view(a, 16, 16, 16:32))
    # the largest difference anywhere, over the peak density
    @test maximum(abs, a .- b) < 1e-3 * maximum(b)
end

@testset "linear sound wave in $name precision" for (name, kw) in PRECISIONS
    # The amplitude is 1e-4, not the 1e-6 of the Float64 test: a density of 1 + 1e-6 has one
    # and a half digits of the wave in Float32 (eps = 1.2e-7), whatever the scheme. 1e-4 is what
    # the published mixed-precision test of Kratos takes (Wang 2025, arXiv:2501.02317).
    function err(n; kws...)
        sim, tmax = P.linear_wave(; n, amplitude=1e-4, cfl=0.4, kws...)
        U0 = copy(sim.U)
        run!(sim; tmax, verbose=false)
        @test nrepaired(sim) == 0
        return Float64(P.linear_wave_errors(sim, U0).rms) / 1e-4
    end
    e16, e32 = err(16; kw...), err(32; kw...)
    # the bounds of Float64 (0.043 and order 1.84), wider by the round-off of a single-precision
    # state: measured 0.048 and 1.68 in single, 0.043 and 1.85 in mixed
    @test e32 < (name == "mixed" ? 0.05 : 0.055)
    @test log2(e16 / e32) > (name == "mixed" ? 1.7 : 1.55)
end

@testset "round-off does not build up in single precision" begin
    # 2400 steps of SSP-RK3. With the weights 1/3 and 2/3 rounded one by one they add to more than
    # one, and the mean density grows by 3e-8 a step; and a plain running sum of the time step
    # leaves the clock 5e-5 behind the gas.
    @test all(all(a + b == 1 for (a, b, _) in Honghu._tableau_in(Float32, i))
              for i in (ForwardEuler(), SSPRK2(), SSPRK3()))
    @test Honghu._tableau_in(Float64, SSPRK3()) === Honghu.tableau(SSPRK3())
    err(kw) = begin
        sim, tmax = P.smooth_advection(; nx=256, integrator=SSPRK3(), kw...)
        m0 = conserved_totals(sim).mass
        run!(sim; tmax, verbose=false)
        rho = Float64.(primitives(sim)[IRHO, :, 1, 1])
        e = sum(abs(rho[i] - (1 + 0.5sinpi(2 * (i - 0.5) / 256))) for i in 1:256) / 256
        return e, abs(conserved_totals(sim).mass / m0 - 1)
    end
    e64, _ = err((;))
    e32, dm = err(SINGLE)
    @test e32 < 1.3e64                   # measured 1.1; 1.6 with the weights rounded one by one
    @test dm < 1e-5                      # measured 6.2e-6, 2.6e-9 a step; 7e-5 with the weights rounded
    @test first(err(MIXED)) ≈ e64 rtol = 1e-3
    # the clock alone
    sim = Simulation(n=(8, 1, 1), T=Float32)
    for _ in 1:10^6
        Honghu._advance_clock!(sim, 1.0f-6)
    end
    @test sim.t ≈ 10^6 * Float64(1.0f-6) rtol = eps(Float32)
    sim.t = 0                            # a clock set by hand starts without the old carry
    Honghu._advance_clock!(sim, 0.5f0)
    @test sim.t == 0.5f0
end

@testset "interstellar gas in CGS units in $name precision" for (name, kw) in PRECISIONS
    # Sod's tube at 1e-24 g/cm^3, 10 km/s and 1 pc. The product of two density differences is
    # 1e-48, below the smallest Float32: a limiter that tests its sign sees zero, every slope with
    # it, and the error is 2.2 times that of the tube in units of order one.
    rho0, v0, L = 1e-24, 1e6, 3.0857e18
    e(sim, unit) = sum(abs(Float64(primitives(sim)[IRHO, i, 1, 1]) / unit - P.sod_exact((i - 0.5) / 128, 0.2)[1])
                       for i in 1:128) / 128
    for reconstruction in (PPM(), PLM(), PLM(VanLeer()))
        one_, tmax = P.sod_shock_tube(; n=128, reconstruction)
        run!(one_; tmax, verbose=false)
        sim = Simulation(; n=(128, 1, 1), xhi=(L, L, L), eos=IdealGas(gamma=1.4), reconstruction,
                         boundaries=Boundaries(Outflow()), floors=Floors(rho=1e-30, pressure=1e-20), kw...)
        set_initial_conditions!(sim) do x, y, z
            x < L / 2 ? (rho=rho0, p=rho0 * v0^2) : (rho=0.125rho0, p=0.1rho0 * v0^2)
        end
        run!(sim; tmax=0.2L / v0, verbose=false)
        # measured 1% in single precision, where the smallest changes per second underflow
        @test e(sim, rho0) ≈ e(one_, 1.0) rtol = 0.03
        @test nrepaired(sim) == 0
        # the volume of a cell, 2e53 cm^3, is out of the range of Float32. The mass is measured to 8e-5
        # in single precision, whose smallest changes underflow
        for s in (sim, Honghu.on_backend(sim, _KADEV))
            @test conserved_totals(s).mass ≈ 0.5625rho0 * L^3 rtol = 5e-4
        end
        @test Honghu._conserved_totals_device(sim).mass ≈ conserved_totals(sim).mass rtol = 1e-12
    end
end

@testset "cold gas in fast motion" begin
    # A wave of density carried at uniform pressure. The energy flux in Float32 carries an error of
    # 1e-7 of the total energy, 0.8 M^2 times the internal energy.
    function perr(M; kw...)
        p0 = 1 / (5 / 3 * M^2)
        s = Simulation(; n=(256, 1, 1), boundaries=Boundaries(Periodic()), kw...)
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.3sinpi(2x), vx=0.8, vy=0.6, p=p0), s)
        run!(s; tmax=0.2, verbose=false)
        @test nrepaired(s) == 0
        return maximum(abs, Float64.(primitives(s)[IPRE, :, 1, 1]) ./ p0 .- 1)
    end
    @test perr(100; MIXED...) < 5e-3
    @test perr(100; SINGLE...) < 5e-2
    # and up to Mach 1000 in single precision with the entropy: measured 9%, 1e-9 in Float64
    s, tmax = P.cold_compression(; dual_energy=DualEnergy(), SINGLE...)
    run!(s; tmax, verbose=false)
    q = Float64.(primitives(s))
    @test all(x -> abs(x - 1) < 0.15, q[IPRE, :, 1, 1] ./ q[IRHO, :, 1, 1] .^ (5 / 3) .* (5 / 3 * 1e6))
    # gas at the pressure floor reads no pressure below zero: the floors divide as the reader does
    for kw in (SINGLE, MIXED, (;))
        s = Simulation(; n=(64, 1, 1), boundaries=Boundaries(Periodic()), kw...)
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.3x, vx=1 + x, vy=0.3, p=1e-20), s)
        @test minimum(primitives(s)[IPRE, :, 1, 1]) >= 0
        step!(s)
        @test minimum(primitives(s)[IPRE, :, 1, 1]) >= 0 && isfinite(timestep(s))
    end
end

@testset "a run in $name precision continues from a checkpoint to the bit" for (name, kw) in PRECISIONS
    # with the part of the time that a Float32 clock cannot hold
    mk() = P.kelvin_helmholtz(; n=16, kw...)[1]
    a = mk()
    foreach(_ -> step!(a), 1:15)
    path = joinpath(mktempdir(), "c.honghu")
    save_checkpoint(a, path)
    b = load_checkpoint!(mk(), path)
    @test Honghu._clock(a) == Honghu._clock(b) && a.t === b.t
    name == "single" && @test a.run.clock_low != 0
    for _ in 1:40
        step!(a)
        step!(b)
    end
    box = Honghu.interior_box(a.grid)
    @test a.t === b.t && a.U[:, box...] == b.U[:, box...]
end

@testset "the van Leer slope in single precision" begin
    # A reflection of the stencil swaps the differences and their signs, and the slope changes sign,
    # to the bit. It is the slope of Float64 to round-off, at any scale and for any ratio of the two:
    # an error of the round-off of the larger one could make the edge of a thin cell negative.
    rng = Random.Xoshiro(7)
    lim = VanLeer()
    ok = map(1:10^4) do _
        a, b = randn(rng, Float32) * 10.0f0^rand(rng, -20:5), randn(rng, Float32)
        b *= abs(a) * 10.0f0^rand(rng, -9:9)
        s, d = Honghu.limit(lim, a, b), Honghu.limit(lim, Float64(a), Float64(b))
        s == -Honghu.limit(lim, -b, -a), isapprox(s, d; rtol=1e-6)
    end
    @test all(first, ok) && all(last, ok)
    @test Honghu.limit(lim, 0.0f0, 0.0f0) === 0.0f0 && Honghu.limit(lim, 1.0f0, 0.0f0) === 0.0f0
    @test Honghu.limit(lim, 1.0f-40, 1.0f-40) in (0.0f0, 1.0f-40)      # no infinity from the inverse
end

@testset "the device path in $name precision" for (name, kw) in PRECISIONS
    # The step of a device, on the CPU: a single-precision stage computes the fluxes from the
    # conserved state inside its update, mixed precision stores them and sums them as pairs. The
    # order of the arithmetic is not that of `CPUThreads`, so the two agree to the round-off of
    # the sweeps, grown over 20 steps.
    problems = (() -> P.kelvin_helmholtz(; n=32, kw...)[1],
                () -> P.kelvin_helmholtz(; n=32, riemann=LLF(), reconstruction=PLM(), kw...)[1],
                () -> P.kelvin_helmholtz(; n=32, flattening=true, nscalars=1, kw...)[1],
                () -> P.sedov_blast(; n=16, kw...)[1], () -> P.sod_shock_tube(; n=64, kw...)[1],
                # stages stored over the state that they read
                () -> P.kelvin_helmholtz(; n=32, integrator=ForwardEuler(), cfl=0.1, kw...)[1],
                () -> P.kelvin_helmholtz(; n=32, integrator=SSPRK3(), kw...)[1])
    for mk in problems
        host, dev = mk(), Honghu.on_backend(mk(), _KADEV)
        for _ in 1:20
            step!(host)
            step!(dev)
        end
        box = Honghu.interior_box(host.grid)
        a, b = view(dev.U, :, box...), view(host.U, :, box...)
        @test maximum(abs, a .- b) < 2e-5 * maximum(abs, b)
        @test nrepaired(dev) == nrepaired(host) == 0
        @test dev.t ≈ host.t rtol = 1e-5
    end
    # and the floors: gas below them is repaired in the state that the next stage reads
    mk() = begin
        s = Simulation(; n=(16, 4, 4), floors=Floors(rho=1e-3, pressure=1e-3), boundaries=Boundaries(Periodic()), kw...)
        set_initial_conditions!(s) do x, y, z
            0.4 < x < 0.6 ? (rho=1.0, vx=3.0, p=1e-2) : (rho=2e-3, vx=-3.0, p=1.1e-3)
        end
        s
    end
    host, dev = mk(), Honghu.on_backend(mk(), _KADEV)
    for _ in 1:10
        step!(host, 0.002)
        step!(dev, 0.002)
    end
    box = Honghu.interior_box(host.grid)
    @test all(isfinite, view(dev.U, :, box...))
    @test view(dev.U, :, box...) ≈ view(host.U, :, box...) rtol = 1e-4
    @test minimum(view(dev.U, IRHO, box...)) >= dev.floors.rho
    @test nrepaired(host) > 0 && nrepaired(dev) > 0      # the case does reach the floors
end

@testset "what mixed precision refuses" begin
    @test_throws ArgumentError Simulation(; n=(8, 1, 1), T=Float32, flux_precision=Float64)
    @test_throws ArgumentError Simulation(; n=(8, 1, 1), mhd=true, MIXED...)
    @test_throws ArgumentError Simulation(; n=(8, 1, 1), dual_energy=DualEnergy(), MIXED...)
    # a table in Float64: refused in single precision, and run by mixed
    eos = TabulatedEOS()
    @test_throws ArgumentError Simulation(; n=(8, 1, 1), eos, T=Float32)
    s = Simulation(; n=(8, 1, 1), eos, floors=Floors(rho=1e-30, pressure=1e-20), MIXED...)
    set_initial_conditions!((x, y, z) -> (rho=1e-24, p=1e-12), s)
    step!(s)
    @test all(isfinite, primitives(s))
    @test Simulation(n=(8, 1, 1), flux_precision=Float64).hw.prim isa Array{Float64}
    sim = Simulation(; n=(8, 1, 1), MIXED...)
    @test eltype(sim.U) === Float64 && eltype(sim.hw.prim) === Float32
end
