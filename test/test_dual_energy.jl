# The dual energy formalism (`src/dual_energy.jl`): a modified entropy evolved beside the
# total energy. The physics tests use flows without shocks, in which `p / rho^gamma` of
# every cell keeps its initial value: an exact reference whatever the resolution.

const _P = Honghu.Problems

"The largest relative departure of `p / rho^gamma` from `K0` over the interior."
function _entropy_error(sim, K0)
    q = primitives(sim)
    gam = Honghu.adiabatic_index(sim.eos)
    return maximum(abs, view(q, 5, :, :, :) ./ view(q, 1, :, :, :) .^ gam ./ K0 .- 1)
end
_energy(sim) = conserved_totals(sim).energy_gas

@testset "options and storage" begin
    @test DualEnergy().eta == 0.01
    @test_throws ArgumentError DualEnergy(eta=-0.1)
    @test_throws ArgumentError DualEnergy(eta=1.0)
    @test_throws ArgumentError DualEnergy(eta=NaN)
    rad = RadiationPhysics(c=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0))
    @test_throws ArgumentError Simulation(n=(8, 1, 1), hydro=false, radiation=rad, dual_energy=DualEnergy())
    sim = Simulation(n=(8, 1, 1), nscalars=2, dual_energy=DualEnergy())
    set_initial_conditions!((x, y, z) -> (rho=2.0, p=3.0, X=(0.25, 0.75)), sim)
    @test sim.nscalars == 2 && Honghu.nhydrovars(sim) == Honghu.NHYDRO + 2
    # what a user reads has the user's rows
    @test size(primitives(sim), 1) == Honghu.NHYDRO + 2
    @test length(conserved_totals(sim).scalars) == 2
    step!(sim)
    i = sim.grid.lo[1]
    @test sim.hw.dual.K[1, i, 1, 1] ≈ 3 / 2^(5 / 3) rtol = 1e-14
    @test Simulation(n=(8, 1, 1), T=Float32, dual_energy=DualEnergy()).dual_energy isa DualEnergy{Float32}
end

@testset "cold compression keeps its entropy" begin
    # Without the formalism the pressure is the truncation error of the energy: every run
    # below needs the floors, and is wrong by a factor. With it the error is round-off:
    # 1e-10 of a relative internal energy of 1e-6 is 1e-16 of E.
    for recon in (PLM(), PPM()), n in (64, 128), riemann in (HLLC(), LLF())
        off, tmax = _P.cold_compression(; n, reconstruction=recon, riemann)
        run!(off; tmax, verbose=false)
        @test nrepaired(off) > 0
        @test _entropy_error(off, 0.6e-6) > 1
        on, _ = _P.cold_compression(; n, reconstruction=recon, riemann, dual_energy=DualEnergy())
        e0 = _energy(on)
        run!(on; tmax, verbose=false)
        @test nrepaired(on) == 0
        @test on.diag.dual_energy_cells > 0
        @test _entropy_error(on, 0.6e-6) < 1e-8
        # (measured 2e-10)
        # the price: the energy moves by the truncation error, at most 1% here (measured
        # 0.2% at n = 64 with PLM and HLLC)
        @test abs(_energy(on) / e0 - 1) < 0.01
    end
    # the metric of the problem, and the state of the default
    sim, tmax = _P.cold_compression(; n=64, dual_energy=DualEnergy())
    run!(sim; tmax, verbose=false)
    @test Honghu.default_metrics(_P.cold_compression).entropy_error(sim) < 1e-8
end

@testset "the entropy is advected with the gas, whatever the stages" begin
    # A sine of entropy carried once around the box at Mach 1000 and more, where the entropy
    # gives every cell its pressure. A stage that read the entropy of another stage would
    # carry it at the wrong speed, or not at all.
    for (integrator, cfl) in ((SSPRK2(), 0.3), (SSPRK3(), 0.3), (ForwardEuler(), 0.02)), mhd in (false, true)
        sim = Simulation(; n=(64, 1, 1), boundaries=Boundaries(Periodic()), reconstruction=PLM(), integrator,
                         cfl, mhd, dual_energy=DualEnergy())
        ic(x, y, z) = (rho=1.0, vx=1.0, p=4e-7 * (1 + 0.5sinpi(2x)))
        set_initial_conditions!(ic, sim)
        p0 = primitives(sim)[5, :, 1, 1]
        run!(sim; tmax=1.0, verbose=false)
        @test nrepaired(sim) == 0
        # the truncation error of PLM at 64 cells: measured 0.0035
        @test Honghu.relative_l1(primitives(sim)[5, :, 1, 1], p0) < 0.01
        # The entropy stored is that of the new state, not of the step before: a stale one
        # would be reset from `E`, which costs it digits and shows nowhere else. `E` holds the
        # pressure to 1e-9 here; a step moves it by 1e-3.
        q = primitives(sim)
        K = view(sim.hw.dual.K, 1, Honghu.interior_box(sim.grid)...)
        @test K ≈ q[5, :, :, :] ./ q[1, :, :, :] .^ sim.eos.gamma rtol = 1e-7
    end
end

# The entropy `K` of a sine of pressure carried at Mach 77 and more in Float32, in units of the
# density `d` and the speed `v`, and the simulation.
function _carried_entropy(d::Float32, v::Float32, reconstruction)
    sim = Simulation(; n=(32, 1, 1), T=Float32, eos=IdealGas(gamma=5.0f0 / 3, cv=1.0f0),
                     boundaries=Boundaries(Periodic()), reconstruction, riemann=LLF(),
                     floors=Floors(rho=1.0f-6 * d, pressure=1.0f-12 * d * v * v), dual_energy=DualEnergy())
    set_initial_conditions!((x, y, z) -> (rho=d, vx=v, p=1.0f-4 * d * v * v * (1 + 0.5f0 * sinpi(2x))), sim)
    for _ in 1:20
        step!(sim, 0.003f0 / v)
    end
    return Float64.(sim.hw.dual.K[1, Honghu.interior_box(sim.grid)...]) .* Float64(d)^(2 / 3) ./ Float64(v)^2, sim
end

@testset "single precision at interstellar densities" begin
    # In CGS units rho^gamma, the square of a momentum and that of a difference of the entropy
    # are all outside the range of Float32 here. The same run with density and speed 1, where
    # nothing is, is the reference.
    for d in (1.0f-24, 1.0f-26), recon in (PLM(VanLeer()), PLM(), PPM())
        cgs, sim = _carried_entropy(d, 1.0f6, recon)
        ref, _ = _carried_entropy(1.0f0, 1.0f0, recon)
        @test nrepaired(sim) == 0
        @test sim.diag.dual_energy_cells == 20 * 2 * 32     # every cell, every stage
        # the entropy starts from the pressure in `E`, known to the round-off of `E`, 6e-8 of an
        # energy 3000 times the internal one: measured 3e-4
        @test cgs ≈ ref rtol = 5e-3
        # and it has moved with the gas, by 0.06 of the box: a sine that had stayed is 0.13 off
        x = coordinates(sim.grid, 1)
        @test vec(cgs) ≈ [1e-4 * (1 + 0.5sinpi(2 * (xi - 0.06))) for xi in x] rtol = 0.01      # measured 2e-3
    end
end

@testset "cold compression in a strong field" begin
    # plasma beta 1.3e-7, with the ideal solver, the diffusive one, and the Boris correction
    for kw in ((;), (; riemann=LLFMHD()), (; reconstruct_eint=true), (; flattening=true),
               (; boris=AdaptiveBoris(5.0)), (; boris=GlobalBoris(5.0)))
        off, tmax = _P.cold_compression(; n=64, field=3.0, kw...)
        run!(off; tmax, verbose=false)
        @test nrepaired(off) > 0
        on, _ = _P.cold_compression(; n=64, field=3.0, dual_energy=DualEnergy(), kw...)
        run!(on; tmax, verbose=false)
        @test nrepaired(on) == 0
        # round-off of an energy 1e7 times the internal one, per step; measured 1.6e-9
        @test _entropy_error(on, 0.6e-6) < 2e-8
    end
end

@testset "cold vortices in a strong field, two dimensions" begin
    # Mach 250, but a tenth of the Alfven speed, in a field of 1 out of the plane and loops
    # of 0.3 in it (beta 2e-7), in each plane: the switch and the entropy's flux along every
    # pair of directions. No shock forms by t = 0.1, so the entropy stays uniform.
    for (a, b, c) in ((1, 2, 3), (2, 3, 1), (3, 1, 2)), dual in (nothing, DualEnergy())
        sim = Simulation(; n=ntuple(d -> d == c ? 1 : 32, 3), boundaries=Boundaries(Periodic()),
                         mhd=true, dual_energy=dual)
        at(d, s) = ntuple(q -> q == d ? s : 0.0, 3)
        potential(x...) = at(c, 0.3 * (cospi(4x[a]) / 4pi + cospi(2x[b]) / 2pi))
        set_initial_conditions!(sim; vector_potential=potential) do x...
            v = at(a, -0.1sinpi(2x[b])) .+ at(b, 0.1sinpi(2x[a]))
            f = at(c, 1.0)
            (rho=1.0, vx=v[1], vy=v[2], vz=v[3], p=1e-7, bx=f[1], by=f[2], bz=f[3])
        end
        run!(sim; tmax=0.1, verbose=false)
        if dual === nothing
            @test nrepaired(sim) > 0
            @test _entropy_error(sim, 1e-7) > 1
        else
            @test nrepaired(sim) == 0
            @test _entropy_error(sim, 1e-7) < 2e-8      # round-off; measured 1.6e-9
        end
    end
end

@testset "the entropy stays positive beside shocks" begin
    # Stirred gas at Mach 1000: after its shocks form at t = 0.16 a stage can take more
    # entropy out of a cell than it holds. Without the entropy of the step's start to fall
    # back on, the floors repaired 4278 cells here.
    sim = Simulation(; n=(32, 32, 32), boundaries=Boundaries(Periodic()), reconstruction=PLM(),
                     dual_energy=DualEnergy())
    set_initial_conditions!((x, y, z) -> (rho=1.0, vx=sinpi(2y), vy=sinpi(2z), vz=sinpi(2x), p=6e-7), sim)
    run!(sim; tmax=0.23, verbose=false)
    @test nrepaired(sim) == 0
    @test all(>(0), view(sim.hw.dual.K, 1, Honghu.interior_box(sim.grid)...))
end

@testset "a negative density is floored and counted" begin
    # as without the formalism, when a user leaves one between two steps
    for dual in (nothing, DualEnergy())
        sim = Simulation(; n=(16, 1, 1), boundaries=Boundaries(Periodic()), dual_energy=dual)
        set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0), sim)
        sim.U[1, sim.grid.lo[1]+4, 1, 1] = -1.0
        Honghu.advance_hydro!(sim, 1e-6)
        @test sim.diag.floors_hydro > 0
    end
end

@testset "directions, mass and momentum" begin
    # The same flow along each axis, and mass and momentum exact on a periodic box, through
    # a Mach 1000 shock
    ref = nothing
    for d in 1:3
        n = ntuple(a -> a == d ? 32 : a == mod1(d + 1, 3) ? 4 : 1, 3)
        sim = Simulation(; n, boundaries=Boundaries(Periodic()), dual_energy=DualEnergy(),
                         reconstruction=PLM(), cfl=0.4)
        v(s) = ntuple(a -> a == d ? 0.5 + sinpi(2s) : 0.0, 3)
        set_initial_conditions!(sim) do x, y, z
            u = v((x, y, z)[d])
            (rho=1.0, vx=u[1], vy=u[2], vz=u[3], p=1e-6)
        end
        t0 = conserved_totals(sim)
        run!(sim; tmax=0.3, verbose=false)          # past the shock
        t1 = conserved_totals(sim)
        @test nrepaired(sim) == 0
        @test t1.mass ≈ t0.mass rtol = 1e-13
        @test t1.momentum[d] ≈ t0.momentum[d] rtol = 1e-13
        q = primitives(sim)
        prof = [q[r, (a == d ? i : 1 for a in 1:3)...] for r in (1, 1 + d, 5), i in 1:32]
        # the same operations in another order at most (measured 0)
        ref === nothing ? (ref = prof) : @test prof ≈ ref rtol = 1e-11
    end
end

@testset "off and on agree where the total energy holds" begin
    # Sod: e/E is above the threshold everywhere, so the total energy is used and conserved
    # as before, and the gas is the bits of the run without the entropy
    a, tmax = _P.sod_shock_tube(; n=64)
    b, _ = _P.sod_shock_tube(; n=64, dual_energy=DualEnergy())
    for s in (a, b)
        run!(s; tmax, verbose=false)
    end
    @test b.diag.dual_energy_cells == 0
    ir = a.grid.lo[1]:a.grid.hi[1]
    @test a.U[1:5, ir, 1, 1] == b.U[1:5, ir, 1, 1]
    # Sedov: cold gas ahead of the shock takes the entropy; the radius stays
    s, tm = _P.sedov_blast(; n=32, dual_energy=DualEnergy())
    e0 = _energy(s)
    run!(s; tmax=tm, verbose=false)
    @test nrepaired(s) == 0
    @test -0.03 < _energy(s) / e0 - 1 <= 1e-12       # measured -1.2%
    # the metric moves by whole cells: 0.036, as without the formalism, and more than 0.05 a cell away
    @test abs(Honghu.default_metrics(_P.sedov_blast).radius_error(s)) < 0.05
end

@testset "eta = 0 leaves every module's bits" begin
    # With eta = 0 the total energy is used wherever it gives a positive internal energy, so
    # the entropy is carried and never read, and the run is the plain one to the bit: the
    # row reaches no module that would take it for a scalar or for its last species.
    warm(x, y, z) = (rho=1 + 0.3sinpi(2x), vx=0.2, vy=-0.1sinpi(2y), p=1 + 0.2sinpi(2y))
    magnetised(x, y, z) = (; warm(x, y, z)..., bx=0.5, by=0.3, X=(0.3, 0.7))
    per = Boundaries(Periodic())
    box(ic; n=(16, 16, 16), kw...) = d -> begin
        s = Simulation(; n, dual_energy=d, kw...)
        set_initial_conditions!(ic, s)
        s
    end
    rad = RadiationPhysics(c=10.0, chat=5.0, a_rad=1.0, opacity=ConstantOpacity(1.0), beta_order=1)
    makers = [
        "MHD, Boris, scalars, driving, gravity" =>
            box(magnetised; boundaries=per, mhd=true, nscalars=2, boris=AdaptiveBoris(1.0),
                gravity=SelfGravity(G=0.1), turbulence=TurbulentDriving(velocity_dispersion=0.3)),
        "radiation" => box((x, y, z) -> (; warm(x, y, z)..., Erad=1.0); boundaries=per, radiation=rad),
        "chemistry" => d -> _P.stromgren_iliev(; test=2, n=8, hydro=true, dual_energy=d)[1],
        "flattening, tiled" => d -> _P.sedov_blast(; n=20, flattening=true, tile=(4, 5, 3), dual_energy=d)[1],
        "sinks" => d -> _P.sink_formation(; dual_energy=d)[1],
        "supernova" => d -> _P.sn_remnant(; n=16, n_H=0.1, dual_energy=d)[1],
    ]
    for (name, mk) in makers
        a, b = mk(nothing), mk(DualEnergy(eta=0.0))
        for _ in 1:3
            dt = timestep(a)
            @test timestep(b) == dt
            step!(a, dt)
            step!(b, dt)
        end
        nv = size(a.U, 1)
        ir = Honghu.interior_box(a.grid)
        ok = b.diag.dual_energy_cells == 0 && a.U[:, ir...] == b.U[1:nv, ir...] && a.R == b.R
        ok || @info "the entropy changed the run" name b.diag.dual_energy_cells
        @test ok
    end
end

@testset "sources reach the entropy" begin
    # a kick leaves the internal energy, and so the entropy, alone; heat resets it. Round-off
    # of an energy 3e5 times the internal one: measured at most 7e-11
    mk(; kw...) = begin
        s = Simulation(; n=(16, 4, 1), boundaries=Boundaries(Periodic()), dual_energy=DualEnergy(), kw...)
        set_initial_conditions!((x, y, z) -> (rho=1.0, vx=1.0, p=1e-6), s)
        s
    end
    for (src, K) in ((CellSource((u, x, y, z, t, dt, o) -> u), 1.0),
                     (CellSource((u, x, y, z, t, dt, o) -> (u[1], u[2], u[3], u[4], u[5] + 1.5e-6 * dt)), 2.0))
        s = mk(; strang_sources=src)
        run!(s; tmax=1.0, verbose=false)
        @test _entropy_error(s, K * 1e-6) < 1e-8
    end
    s = mk(; external_gravity=(0.0, -1.0, 0.0))
    run!(s; tmax=1.0, verbose=false)
    @test primitives(s)[3, 1, 1, 1] ≈ -1.0 rtol = 1e-12
    @test _entropy_error(s, 1e-6) < 1e-8
    # a user who edits the energy between steps is followed too
    s = mk()
    s.U[5, :, :, :] .+= 1.5e-6
    step!(s)
    @test _entropy_error(s, 2e-6) < 1e-8
    # reading the state does not change it
    U0 = copy(s.U)
    primitives(s); field(s, :pressure); conserved_totals(s); timestep(s)
    @test s.U == U0
end

@testset "held boundaries carry the entropy" begin
    # cold gas streaming through held faces, given without the entropy's row; measured 1e-11
    in_ = (1.0, 1.0, 0.0, 0.0, 0.5 + 1.5e-6)
    for bc in (Fixed(in_), FunctionBC((x, y, z, t) -> in_))
        s = Simulation(; n=(32, 1, 1), boundaries=Boundaries((bc, Outflow()), (Periodic(), Periodic()),
                                                             (Periodic(), Periodic())),
                       dual_energy=DualEnergy())
        set_initial_conditions!((x, y, z) -> (rho=1.0, vx=1.0, p=1e-6), s)
        run!(s; tmax=1.5, verbose=false)
        @test _entropy_error(s, 1e-6) < 1e-8
    end
end

@testset "checkpoint" begin
    for field in (0.0, 3.0)
        mk() = _P.cold_compression(; n=32, field, dual_energy=DualEnergy())[1]
        a = mk()
        foreach(_ -> step!(a), 1:5)
        file = joinpath(mktempdir(), "dual.honghu")
        save_checkpoint(a, file)
        b = mk()
        load_checkpoint!(b, file)
        foreach(_ -> (step!(a); step!(b)), 1:5)
        @test a.U == b.U && a.hw.dual.K == b.hw.dual.K
        # the state has the same rows without the entropy: the flag tells the two files apart
        plain = _P.cold_compression(; n=32, field)[1]
        @test size(plain.U) == size(a.U)
        @test_throws "holds the entropy" load_checkpoint!(plain, file)
        save_checkpoint(plain, file)
        @test_throws "holds no entropy" load_checkpoint!(mk(), file)
    end
end
