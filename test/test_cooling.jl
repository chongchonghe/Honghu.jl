# Radiative cooling (`src/tables.jl`, `TabulatedEOS`, `src/cooling*.jl`).

using Honghu: _inverse_fast_pow2, integrate_cooling, IEGAS, IMX, IRHO
using HDF5: HDF5     # for Quokka's HDF5 table; the reader is a package extension

const COOL_TABLE = read_cooling_table()
const COOL_EOS = TabulatedEOS(COOL_TABLE)
const COOL_F = ResampledCooling(COOL_TABLE)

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

# One cell's energy after `dt` by `solver`, raised to the floor as the driver does.
function cooled_energy(solver, rho, T, dt; heat=0.0, Tfloor=2.7)
    E0 = Honghu.eint_from_temperature(COOL_EOS, rho, T)
    Ef = Honghu.eint_from_temperature(COOL_EOS, rho, Tfloor)
    E, n, ok = integrate_cooling(solver, COOL_F, COOL_EOS, rho, heat, E0, dt, Ef)
    return max(E, Ef), n, ok
end

const YR = Honghu.CGS.year

@testset "cooling" begin
    @testset "fast log" begin
        for n in -40:40
            @test fast_lg(2.0^n) == n
            @test fast_pow2(Float64(n)) == 2.0^n
        end
        @test fast_lg(prevfloat(2.0)) < 1 < fast_lg(nextfloat(2.0))
        for x in (1e-30, 3.7e-5, 0.9, 1.0, 42.0, 6.02e23)
            @test fast_pow2(_inverse_fast_pow2(x)) ≈ x rtol = 1e-14
            @test fast_pow2(fast_lg(x)) ≈ x rtol = 1e-14
        end
    end

    @testset "table" begin
        t = COOL_TABLE
        g = t.grid
        @test g.n == (30, 200)
        @test COOL_F.X_H ≈ 1 / (1 + 0.1 * 3.971) rtol = 1e-6
        @test COOL_F.include_pe
        # at a node the interpolation returns the stored value
        for (i1, i2) in ((1, 1), (7, 50), (30, 200), (15, 123))
            rho = fast_pow2(g.cmin[1] + (i1 - 1) * g.dc[1])
            e = fast_pow2(g.cmin[2] + (i2 - 1) * g.dc[2])
            @test net_heating_rate(COOL_F, COOL_EOS, rho, rho * e) / rho^2 ≈ t["cooling_rate"][i1, i2] rtol = 1e-12
            @test Honghu.temperature(COOL_EOS, rho, rho * e) ≈ t["temperature"][i1, i2] rtol = 1e-12
        end
        # clamped outside the table, not extrapolated
        rho = 1e-24
        @test Honghu.temperature(COOL_EOS, rho, rho * 1e30) == Honghu.temperature(COOL_EOS, rho, rho * t.hi[2])
        @test_throws ArgumentError t["no_such_output"]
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
        @test_throws ArgumentError read_table(bad)
        # the default table ships gzip-compressed; its plain text reads to the same table
        @test endswith(Honghu.DEFAULT_COOLING_TABLE, ".csv.gz")
        plain = tempname() * ".csv"
        write(plain, Honghu._open_text(read, Honghu.DEFAULT_COOLING_TABLE))
        p = read_cooling_table(plain)
        @test p.grid == t.grid && p.lo == t.lo && p.hi == t.hi && p.attributes == t.attributes
        @test p["cooling_rate"] == t["cooling_rate"] && p["temperature"] == t["temperature"]
        rm(plain)
    end

    @testset "Quokka's HDF5 table" begin
        # Quokka's file as it ships, read by the HDF5 extension: the same table as the CSV
        # converted from it, bit for bit, and the outputs the CSV leaves out
        h = read_cooling_table(Honghu.COOLING_TABLE_HDF5)
        t = COOL_TABLE
        @test h.grid == t.grid && h.lo == t.lo && h.hi == t.hi && h.inputs == t.inputs
        @test h["cooling_rate"] == t["cooling_rate"]
        @test h["temperature"] == t["temperature"]
        @test sort!(collect(keys(h.outputs))) ==
              ["cooling_rate", "entropy", "pressure", "sound_speed", "temperature"]
        @test h.source == t.source == "CloudyData_UVB=HM2012_resampled.h5"
        f = ResampledCooling(h)
        @test f.X_H == COOL_F.X_H && f.include_pe == COOL_F.include_pe
        @test TabulatedEOS(h).lgT == COOL_EOS.lgT
        # Quokka's layout, not the CSV's, whatever the extension's case
        @test_throws ArgumentError read_table(Honghu.COOLING_TABLE_HDF5; group="tab2")
        # a table the readers refuse, written in Quokka's layout: linear spacing
        bad = tempname() * ".H5"
        HDF5.h5open(bad, "w") do file
            g = HDF5.create_group(file, "tab1")
            for (k, v) in ("Ndim" => Int32(2), "Nout" => Int32(1), "Nx" => Int32[2, 3],
                           "xlo" => [1.0, 1.0], "xhi" => [2.0, 2.0],
                           "spacing" => ["linear", "linear"])
                HDF5.attrs(g)[k] = v
            end
            g["data"] = zeros(3, 2, 1)        # [Nout, Nx[1], Nx[2]] row-major
        end
        @test_throws ArgumentError read_table(bad)
        # without the extension the reader names the package to load
        @test_throws "using HDF5" Honghu._read_table_hdf5(nothing, nothing)
    end

    @testset "TabulatedEOS" begin
        eos = COOL_EOS
        # the inverse of the temperature is exact, not iterated: the round trip holds to
        # round-off, and outside the range the table's ends are returned
        for rho in (1e-33, 1e-27, 1e-24, 1e-21), T in (30.0, 8000.0, 2e6, 3e8)
            e = Honghu.eint_from_temperature(eos, rho, T)
            @test Honghu.temperature(eos, rho, e) ≈ T rtol = 1e-14
        end
        @test Honghu.eint_from_temperature(eos, 1e-24, 1e-3) == 1e-24 * COOL_TABLE.lo[2]
        @test Honghu.eint_from_temperature(eos, 1e-24, 1e12) == 1e-24 * COOL_TABLE.hi[2]
        rho, T = 2e-24, 5e3
        eint = Honghu.eint_from_temperature(eos, rho, T)
        @test Honghu.pressure(eos, rho, eint) == (5 / 3 - 1) * eint
        # the heat capacity of an ideal gas of a mean molecular weight between ionized
        # and neutral
        mu = rho * Honghu.CGS.k_B / ((5 / 3 - 1) * Honghu.CGS.m_u * Honghu.heat_capacity(eos, rho, T))
        @test 0.5 < mu < 1.4
        @test !has_constant_heat_capacity(eos)
        @test has_constant_heat_capacity(IdealGas())
        @test_throws ArgumentError TabulatedEOS(COOL_TABLE; gamma=1.0)
    end

    # ExactCooling integrates the interpolated rate exactly, so a tighter Heun-Euler
    # converges to it; Quokka's default tolerances leave an error of up to ~1e-2, and at
    # long steps run out of substeps where the exact solver never does
    @testset "ExactCooling is exact" begin
        tight(tol) = HeunEulerCooling(; reltol=tol, abstol_fraction=tol, max_steps=10^8)
        cells = [(10.0^lr, 10.0^lT, dt) for lr in -30:3:-21, lT in 1.5:1.5:8.5,
                 dt in (1e3YR, 1e5YR, 1e7YR)]
        err(solver) = maximum(cells) do (rho, T, dt)
            abs(cooled_energy(ExactCooling(), rho, T, dt)[1] / cooled_energy(solver, rho, T, dt)[1] - 1)
        end
        e8, e10 = err(tight(1e-8)), err(tight(1e-10))
        @test e8 < 1e-5
        @test e10 < 1e-7
        @test e10 < e8 / 10
        @test all(c -> cooled_energy(ExactCooling(), c...)[3], cells)
        # with a heating that balances the cooling inside a table cell (near 5600 K here,
        # reached after about 1e14 s) the energy stops at the root and does not cross it,
        # however long the step
        rho = 1e-24
        E1, _, ok1 = cooled_energy(ExactCooling(), rho, 1e6, 1e15; heat=1e-26)
        E2, _, ok2 = cooled_energy(ExactCooling(), rho, 1e6, 1e18; heat=1e-26)
        @test 5e3 < Honghu.temperature(COOL_EOS, rho, E2) < 6e3
        @test ok1 && ok2
        @test E1 ≈ E2 rtol = 1e-10
        @test abs(net_heating_rate(COOL_F, COOL_EOS, rho, E2) + 1e-26) < 1e-8 * 1e-26
        # a root on a table node: the cell below heats, the cell above cools by 2^-79, so
        # the rate of the cell below evaluated at the node is +1e-14 by round-off. Gas on
        # the node stays there; before the guard it was carried one table cell down
        g = COOL_TABLE.grid
        rho = fast_pow2(g.cmin[1] + 28 * g.dc[1])
        M = fill(-1.0, g.n...)
        M[:, 1:100] .= 1.0
        M[:, 101] .= -2.0^-79
        fnode = ResampledCooling(g, M, 0.7, false, "a root on node 100")
        xj = Honghu._node(g, 2, 100)
        Ej, n, ok = integrate_cooling(ExactCooling(), fnode, COOL_EOS, rho, 0.0, rho * fast_pow2(xj),
                                      1e45, 1e-3 * rho * COOL_TABLE.lo[2])
        @test ok
        @test abs(fast_lg(Ej / rho) - xj) < 1e-12 * g.dc[2]
        # a step is the same as two half steps (the flow property of an exact solution)
        for (rho, T, dt) in ((1e-26, 1e7, 1e7YR), (1e-22, 3e3, 1e4YR), (1e-29, 1e5, 1e8YR))
            Ea = cooled_energy(ExactCooling(), rho, T, dt)[1]
            Eh = cooled_energy(ExactCooling(), rho, T, dt / 2)[1]
            Ef = Honghu.eint_from_temperature(COOL_EOS, rho, 2.7)
            Eb = max(integrate_cooling(ExactCooling(), COOL_F, COOL_EOS, rho, 0.0, Eh, dt / 2, Ef)[1], Ef)
            @test Ea ≈ Eb rtol = 1e-12
        end
    end

    # Quokka's ResampledCoolingTest: hot, isochoric gas cools from 1e7 K; Quokka requires
    # T_final / T_0 < 0.1 and a relative L1 error below 2% against Grackle's own history.
    @testset "isochoric cooling against Grackle" begin
        tr, Tr = P.cooling_reference()
        for mhd in (false, true)
            sim, ts, Ts = cooling_history(; mhd)
            @test Ts[end] / Ts[1] < 0.1
            @test cooling_error(ts, Ts, tr, Tr) < 0.02
            @test sim.diag.cool_failures == 0
            @test nrepaired(sim) == 0
            # density and momentum are untouched, and the field keeps its energy
            @test all(==(1e-26), sim.U[IRHO, sim.grid.lo[1]:sim.grid.hi[1], 1, 1])
            @test all(iszero, sim.U[IMX, sim.grid.lo[1]:sim.grid.hi[1], 1, 1])
            mhd && @test Honghu.magnetic_energy(sim.B, sim.grid.lo[1], 1, 1) ≈
                         5.264491941623788e-6^2 / 2 rtol = 1e-14
        end
    end

    # Quokka's own run of the same test (3D, 8^3, MHD); with Quokka's integrator the
    # final temperature matches to ten digits
    @testset "isochoric cooling against Quokka" begin
        lines = filter(l -> !startswith(l, '#'),
                       readlines(joinpath(@__DIR__, "data", "quokka", "resampled_cooling.txt")))
        tq = [parse(Float64, split(l)[1]) for l in lines]
        Tq = [parse(Float64, split(l)[2]) for l in lines]
        for solver in (HeunEulerCooling(), ExactCooling())
            _, ts, Ts = cooling_history(; mhd=true, solver)
            @test cooling_error(ts, Ts, tq, Tq) < 5e-4
            @test Ts[end] ≈ Tq[end] rtol = 1e-9
        end
    end

    # A power law cools an ideal gas along a closed form; Heun-Euler's error follows its
    # tolerance
    @testset "power-law cooling against the exact solution" begin
        for alpha in (-0.5, 0.5), (reltol, bound) in ((1e-4, 2e-3), (1e-7, 2e-6))
            sim, tmax = P.power_law_cooling(; n=(4, 1, 1), alpha,
                                            solver=HeunEulerCooling(; reltol, abstol_fraction=reltol))
            run!(sim; tmax, verbose=false)
            T = gas_temperature(sim)[2, 1, 1]
            Tex = P.power_law_cooling_exact(sim, sim.t)
            @test Tex ≈ 1e5 rtol = 1e-12
            @test abs(T / Tex - 1) < bound
        end
        @test_throws ArgumentError PowerLawCooling(; Lambda0=-1.0, alpha=0.5)
        # a cell's work count is packed in 30 bits, so the solvers refuse a cap above it
        @test HeunEulerCooling(; max_steps=2^30 - 1).max_steps == 2^30 - 1
        @test_throws ArgumentError HeunEulerCooling(; max_steps=2^30)
        @test ExactCooling(; max_segments=2^30 - 1).max_segments == 2^30 - 1
        @test_throws ArgumentError ExactCooling(; max_segments=2^30)
        @test_throws ArgumentError ExactCooling(; max_segments=0)
        @test_throws ArgumentError Cooling(PowerLawCooling(; Lambda0=1e-22, alpha=0.5);
                                           solver=ExactCooling())
    end

    @testset "the temperature floor" begin
        c = Cooling(COOL_F; temperature_floor=5e5)
        for solver in (ExactCooling(), HeunEulerCooling())
            sim = Simulation(; n=(4, 1, 1), xhi=(1e23, 1e23, 1e23), eos=COOL_EOS,
                             cooling=Cooling(COOL_F; solver, temperature_floor=5e5))
            set_initial_conditions!((x, y, z) -> (rho=1e-26, T=1e7), sim)
            cooling_step!(sim, 1e17)
            @test all(gas_temperature(sim) .≈ 5e5)
            @test nrepaired(sim) == 0   # cooling to the floor is the floor, not a repair
        end
        # a gas with no internal energy left is still raised to the floor, and the raise
        # counts as a repair, since enforce_floors! will no longer see the cell
        sz = Simulation(; n=(4, 1, 1), xhi=(1e23, 1e23, 1e23), eos=COOL_EOS,
                        cooling=Cooling(COOL_F; temperature_floor=1e4))
        set_initial_conditions!((x, y, z) -> (rho=1e-26, T=1e6), sz)
        sz.U[IEGAS, sz.grid.lo[1], 1, 1] = 0.0
        n0 = nrepaired(sz)
        stats = cooling_step!(sz, 1e10)
        @test gas_temperature(sz)[1, 1, 1] ≈ 1e4 rtol = 1e-12
        @test stats.repairs == 1 && nrepaired(sz) == n0 + 1
        # a cell already at the floor whose gas still cools there (here by a negative
        # uniform heating, as a table that cools at its lowest energy would) stays at the
        # floor at once; without the stop the exact walk ran down to e = 0 and failed
        rho = 1e-21
        Efl = Honghu.eint_from_temperature(COOL_EOS, rho, 2.7)
        for solver in (ExactCooling(), HeunEulerCooling())
            E, n, ok = integrate_cooling(solver, COOL_F, COOL_EOS, rho, -1e-20, Efl, 1e12, Efl)
            @test E == Efl && ok && n <= 1
        end
        # a power law with alpha < 0 diverges at T = 0; Heun-Euler still stops at the floor
        # instead of freezing its substep at zero and exhausting max_steps
        sim, tmax = P.power_law_cooling(; n=(4, 1, 1), alpha=-0.5)
        run!(sim; tmax=20tmax, verbose=false)
        @test sim.diag.cool_failures == 0
        @test all(gas_temperature(sim) .≈ 2.7)
        @test_throws ArgumentError Cooling(COOL_F; temperature_floor=0)
        @test_throws ArgumentError Cooling(COOL_F; temperature_floor=-1)
        @test occursin("ExactCooling", sprint(show, c))
    end

    @testset "Strang order and refusals" begin
        # the cooling before the user's sources on the way out and after them on the way
        # back, so the forward hook sees gas that has cooled and the reverse hook gas that
        # has not yet
        seen = Float64[]
        hook(sim, t, dt, order) = push!(seen, sim.U[IEGAS, 4, 1, 1])
        sim, _ = P.resampled_cooling(; table=COOL_TABLE, n=(4, 1, 1), strang_sources=hook)
        E0 = sim.U[IEGAS, 4, 1, 1]
        step!(sim, 1e15)
        @test seen[1] < E0
        @test seen[2] > sim.U[IEGAS, 4, 1, 1]
        @test sim.diag.cool_cells == 2 * 4
        reset_diagnostics!(sim)
        @test sim.diag.cool_cells == 0 && sim.diag.steps == 0
        # a read does not perturb
        U0 = copy(sim.U)
        gas_temperature(sim); timestep(sim); show(IOBuffer(), sim); show(IOBuffer(), sim.diag)
        @test sim.U == U0
        rad = RadiationPhysics(c=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0))
        @test_throws ArgumentError Simulation(n=4, cooling=1)
        @test_throws ArgumentError Simulation(n=4, cooling=COOL_F)
        @test_throws ArgumentError Simulation(n=4, eos=COOL_EOS, radiation=rad)
        @test_throws ArgumentError Simulation(n=4, hydro=false, radiation=rad, cooling=Cooling(COOL_F))
        @test_throws ArgumentError Simulation(n=4, T=Float32, cooling=Cooling(COOL_F))
        @test_throws ArgumentError cooling_step!(Simulation(n=4), 1.0)
    end
end
