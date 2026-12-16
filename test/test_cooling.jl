# Radiative cooling from the resampled Grackle table (`src/cooling.jl`).

using Honghu: fast_lg, fast_pow2, inverse_fast_pow2, cooling_step!, IEGAS, IMX

const COOL_TABLE = read_cooling_table()

# Temperature history of a `resampled_cooling` run at its middle cell, Quokka's record:
# the initial temperature 1e7 K, then one value per step.
function cooling_history(; kwargs...)
    sim, tmax = P.resampled_cooling(; table=COOL_TABLE, kwargs...)
    ts, Ts = [0.0], [1.0e7]
    while sim.t < tmax
        step!(sim, min(timestep(sim), tmax - sim.t))
        push!(ts, sim.t)
        push!(Ts, gas_temperature(sim)[sim.grid.n[1]÷2, 1, 1])
    end
    return sim, ts, Ts
end

# Quokka's error measure (`testResampledCoolingTest.cpp`): the reference interpolated
# linearly onto the simulation's times, held at its ends, then the relative L1 norm.
function cooling_error(ts, Ts, tr, Tr)
    Ti = map(ts) do t
        t <= tr[1] && return Tr[1]
        t >= tr[end] && return Tr[end]
        i = searchsortedlast(tr, t)
        w = (t - tr[i]) / (tr[i+1] - tr[i])
        (1 - w) * Tr[i] + w * Tr[i+1]
    end
    return sum(abs.(Ts .- Ti)) / sum(abs.(Ti))
end

@testset "cooling" begin
    @testset "Quokka's fast log" begin
        # exact at powers of two, and pow2 inverts lg there
        for n in -40:40
            @test fast_lg(2.0^n) == n
            @test fast_pow2(Float64(n)) == 2.0^n
        end
        # monotone and continuous across a power of two
        @test fast_lg(prevfloat(2.0)) < 1 < fast_lg(nextfloat(2.0))
        for x in (1e-30, 3.7e-5, 0.9, 1.0, 42.0, 6.02e23)
            @test fast_pow2(inverse_fast_pow2(x)) ≈ x rtol = 1e-14
        end
    end

    @testset "table" begin
        t = COOL_TABLE
        @test t.n == (30, 200)
        @test t.X_H ≈ 1 / (1 + 0.1 * 3.971) rtol = 1e-6
        @test t.include_pe
        # at a node the interpolation returns the stored value (the rate linearly, the
        # temperature through pow2 of its stored fast log)
        raw = readlines(Honghu.DEFAULT_COOLING_TABLE)[14:end]
        for (i1, i2) in ((1, 1), (7, 50), (30, 200), (15, 123))
            rho = fast_pow2(t.cmin[1] + (i1 - 1) * t.dc[1])
            e = fast_pow2(t.cmin[2] + (i2 - 1) * t.dc[2])
            rate = parse(Float64, split(raw[i2], ',')[i1])
            T = parse(Float64, split(raw[200+i2], ',')[i1])
            @test cooling_rate(t, rho, rho * e) / rho^2 ≈ rate rtol = 1e-12
            @test table_temperature(t, rho, rho * e) ≈ T rtol = 1e-12
        end
        # clamped outside the table, not extrapolated
        rho = 1e-24
        @test table_temperature(t, rho, rho * 1e30) == table_temperature(t, rho, rho * t.eint_max)
        # the inverse: table_eint finds the energy of a temperature to round-off
        for rho in (1e-27, 1e-24, 1e-21), T in (30.0, 8000.0, 2e6)
            @test table_temperature(t, rho, table_eint(t, rho, T)) ≈ T rtol = 1e-10
        end
        @test table_eint(t, 1e-24, 1e-3) == 1e-24 * t.eint_min
        @test_throws ArgumentError read_cooling_table(joinpath(@__DIR__, "runtests.jl"))
        # an axis of one node cannot be interpolated
        bad = tempname()
        open(bad, "w") do io
            println(io, "2\n1,2\n2\nrho,eint\ncooling_rate,temperature\ng/cm^3,erg/g\nerg/cm^3/s/(g/cm^3)^2,K")
            println(io, "1e-30,1e8\n1e-20,1e16\nfast_log,fast_log")
            for _ in 1:4
                println(io, "1.0")
            end
        end
        @test_throws ArgumentError read_cooling_table(bad)
    end

    @testset "TabulatedEOS" begin
        eos = TabulatedEOS(COOL_TABLE)
        rho, T = 2e-24, 5e3
        eint = Honghu.eint_from_temperature(eos, rho, T)
        @test Honghu.temperature(eos, rho, eint) ≈ T rtol = 1e-10
        @test Honghu.pressure(eos, rho, eint) == (5 / 3 - 1) * eint
        # the heat capacity is that of an ideal gas of a mean molecular weight between
        # ionized and neutral (the table's T(e) has kinks at its nodes, so a narrower
        # difference than Quokka's half cell measures one segment, not the trend)
        mu = rho * Honghu.CGS.k_B / ((5 / 3 - 1) * Honghu.CGS.m_u * Honghu.heat_capacity(eos, rho, T))
        @test 0.5 < mu < 1.4
    end

    # Quokka's ResampledCoolingTest: hot, isochoric gas cools from 1e7 K; Quokka requires
    # T_final / T_0 < 0.1 and a relative L1 error below 2% against Grackle's own history.
    @testset "isochoric cooling against Grackle" begin
        tr, Tr = P.cooling_reference()
        for mhd in (false, true)
            sim, ts, Ts = cooling_history(; mhd)
            err = cooling_error(ts, Ts, tr, Tr)
            @test Ts[end] / Ts[1] < 0.1
            @test err < 0.02
            @test sim.diag.cool_failures == 0
            @test nrepaired(sim) == 0
            # density and momentum are untouched, and the field keeps its energy
            @test all(==(1e-26), sim.U[Honghu.IRHO, sim.grid.lo[1]:sim.grid.hi[1], 1, 1])
            @test all(iszero, sim.U[IMX, sim.grid.lo[1]:sim.grid.hi[1], 1, 1])
            if mhd
                i = sim.grid.lo[1]
                @test Honghu.magnetic_energy(sim.B, i, 1, 1) ≈ 5.264491941623788e-6^2 / 2 rtol = 1e-14
            end
        end
    end

    # Quokka's own run of the same test (3D, 8^3, MHD, its tabulated EOS and integrator)
    # agrees much more closely than Grackle does, the interpolation being the same.
    @testset "isochoric cooling against Quokka" begin
        lines = filter(l -> !startswith(l, '#'), readlines(joinpath(@__DIR__, "data", "quokka",
                                                                    "resampled_cooling.txt")))
        tq = [parse(Float64, split(l)[1]) for l in lines]
        Tq = [parse(Float64, split(l)[2]) for l in lines]
        _, ts, Ts = cooling_history(; mhd=true)
        @test cooling_error(ts, Ts, tq, Tq) < 5e-4
    end

    @testset "the integrator converges" begin
        # one cooling call over a long step equals many short ones, to the tolerance
        function cooled(nsub)
            sim, _ = P.resampled_cooling(; table=COOL_TABLE, n=(4, 1, 1))
            for _ in 1:nsub
                cooling_step!(sim, 1e16 / nsub)
            end
            return gas_temperature(sim)[2, 1, 1]
        end
        T0 = gas_temperature(P.resampled_cooling(; table=COOL_TABLE, n=(4, 1, 1))[1])[2, 1, 1]
        T1, T64 = cooled(1), cooled(64)
        @test T1 < T0
        @test T1 ≈ T64 rtol = 2e-3
        # the temperature floor holds whatever the step
        c = ResampledCooling(COOL_TABLE; temperature_floor=5e5)
        sim2 = Simulation(; n=(4, 1, 1), xhi=(1e23, 1e23, 1e23), eos=TabulatedEOS(COOL_TABLE),
                          cooling=c)
        set_initial_conditions!((x, y, z) -> (rho=1e-26, T=1e7), sim2)
        cooling_step!(sim2, 1e17)
        @test all(gas_temperature(sim2) .≈ 5e5)
    end

    @testset "Strang order and refusals" begin
        # Quokka's order: the cooling before the user's sources on the way out and after
        # them on the way back, so the forward hook sees gas that has cooled, and the
        # reverse hook gas that has not yet
        seen = Float64[]
        hook(sim, t, dt, order) = push!(seen, sim.U[IEGAS, 4, 1, 1])
        sim, _ = P.resampled_cooling(; table=COOL_TABLE, n=(4, 1, 1), strang_sources=hook)
        E0 = sim.U[IEGAS, 4, 1, 1]
        step!(sim, 1e15)
        @test seen[1] < E0
        @test seen[2] > sim.U[IEGAS, 4, 1, 1]
        # a read does not perturb
        U0 = copy(sim.U)
        gas_temperature(sim); timestep(sim); show(IOBuffer(), sim); show(IOBuffer(), sim.diag)
        @test sim.U == U0
        @test_throws ArgumentError Simulation(n=4, cooling=1)
        @test_throws ArgumentError Simulation(n=4, eos=TabulatedEOS(COOL_TABLE),
                                              radiation=RadiationPhysics(c=1.0, a_rad=1.0,
                                                                         opacity=ConstantOpacity(1.0)))
        # a gas with no internal energy left is still raised to the temperature floor
        cz = ResampledCooling(COOL_TABLE; temperature_floor=1e4)
        sz = Simulation(; n=(4, 1, 1), xhi=(1e23, 1e23, 1e23), eos=TabulatedEOS(COOL_TABLE), cooling=cz)
        set_initial_conditions!((x, y, z) -> (rho=1e-26, T=1e6), sz)
        sz.U[IEGAS, sz.grid.lo[1], 1, 1] = 0.0
        cooling_step!(sz, 1e10)
        @test gas_temperature(sz)[1, 1, 1] ≈ 1e4 rtol = 1e-8
        @test_throws ArgumentError Simulation(n=4, hydro=false, radiation=RadiationPhysics(c=1.0, a_rad=1.0,
                                                                                   opacity=ConstantOpacity(1.0)),
                                              cooling=ResampledCooling(COOL_TABLE))
        @test_throws ArgumentError ResampledCooling(COOL_TABLE; temperature_floor=-1)
        # without a floor the integrator could carry the energy below zero, where the
        # table's rate is constant and the error estimate vanishes
        @test_throws ArgumentError ResampledCooling(COOL_TABLE; temperature_floor=0)
    end
end
