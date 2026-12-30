# Allocation regression tests for the hot kernels.
#
# These exist because of a real bug: an inner closure in `radiation_source_step!`
# captured variables that were assigned in several places, so Julia boxed them
# and every Newton iteration heap-allocated -- 12 kB per cell, 406 MB and 200 ms
# per source step at 32^3. Nothing in the physics tests noticed, because the
# answers were right; only the run time was destroyed.
#
# The kernels are not literally allocation-free once threading is on:
# `Threads.@threads` allocates task objects, and the ghost-cell views are
# heap-allocated SubArrays. Both are O(threads) or O(faces), not O(cells). So
# the assertion is on allocation *per cell*, which stays flat as the grid grows
# and blows up the moment something is boxed.

# Base's `@allocated` after a warm-up call is the right tool here; BenchmarkTools
# is used for the timing table in `benchmarks.jl`, where its warm-up and
# minimum-over-samples statistics actually matter.

import FFTW                          # the transforms of `FFTPoisson` on the CPU

"Bytes allocated per interior cell by `f()`, after warm-up."
function bytes_per_cell(f, sim)
    f()                                     # compile and warm up
    ncells = prod(sim.grid.n)
    minimum(@allocated(f()) for _ in 1:3) / ncells
end

@testset "hot kernels do not allocate per cell" begin
    # A generous bound: the boxing bug was 12416 B/cell, threading overhead on a
    # 24^3 grid is well under 1 B/cell.
    LIMIT = 8.0

    sim = Simulation(n=(24, 24, 24), boundaries=Boundaries(Periodic()), tile=Honghu.DEFAULT_TILE)
    set_initial_conditions!(sim) do x, y, z
        (rho=1 + 0.2 * sinpi(2x), vx=0.3, vy=-0.1, vz=0.2, p=1.0)
    end
    hw = sim.hw
    g = sim.grid
    Honghu.cons2prim!(hw.prim, sim.U, sim.eos, g)

    @test bytes_per_cell(() -> Honghu.cons2prim!(hw.prim, sim.U, sim.eos, g),
                         sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.enforce_floors!(sim.U, sim.eos, g, sim.floors),
                         sim) < LIMIT
    for recon in (PCM(), PLM(), PPM())
        @test bytes_per_cell(() -> Honghu.reconstruct!(hw.qL, hw.qR, hw.prim, recon,
                                                       Val(1), g, Honghu.NHYDRO), sim) < LIMIT
    end
    @test bytes_per_cell(() -> Honghu.hydro_fluxes!(hw.flux, hw.qL, hw.qR, hw.prim,
                                                    sim.eos, sim.riemann, Val(1), g), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.flux_divergence!(hw.dU, hw.flux, Val(1), g,
                                                       Honghu.NHYDRO), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.combine!(sim.U, 0.5, hw.U0, 0.5, sim.U, 0.1,
                                               hw.dU, g, Honghu.NHYDRO), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.hydro_timestep(hw.prim, sim.eos, g, 0.4), sim) < LIMIT
    # The kernels a device runs, here on the CPU: the time step from `U`, the floors fused
    # with the conversion, and the ghost cells as cell kernels (`_ghost_cell!`, which
    # `CPUSerial` launches where `CPUThreads` copies slabs). Each is a `launch_reduce` or
    # a `launch!`, whose chunked partial results must not grow with the grid.
    @test bytes_per_cell(() -> Honghu._hydro_timestep_cons(sim.U, sim.eos, g, 0.4), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu._floor_cons2prim!(hw.prim, sim.U, sim.eos, g, sim.floors,
                                                        nothing, Honghu.CPUThreads()), sim) < LIMIT
    for be in (Honghu.CPUThreads(), Honghu.CPUSerial())
        @test bytes_per_cell(() -> Honghu.enforce_floors!(sim.U, sim.eos, g, sim.floors;
                                                          backend=be), sim) < LIMIT
        @test bytes_per_cell(() -> Honghu.fill_ghosts!(sim.U, sim.boundaries, g;
                                                       momentum_blocks=1, backend=be), sim) < LIMIT
    end
    # The tiled sweep, which the simulation uses by default from 8 threads. (A boxed capture in its
    # spawn loop costs bytes per task, not per cell, so this cannot see the race
    # that would follow; `test_parallel.jl`'s bit-identity tests can, with threads.)
    @test hw.tiling !== nothing
    scratch = (hw.qL, hw.qR, hw.flux)
    for D in 1:3, tiles in (hw.tiling, nothing)     # tiled, and one whole-grid box
        @test bytes_per_cell(() -> Honghu.hydro_sweep!(hw.dU, hw.prim, scratch, PPM(), sim.eos,
                                                       sim.riemann, Val(D), g, Honghu.NHYDRO, 0,
                                                       D == 1, nothing, Honghu.CPUThreads(),
                                                       tiles), sim) < LIMIT
    end
end

@testset "scalar kernels do not allocate per cell" begin
    LIMIT = 8.0
    sim = Simulation(n=(24, 24, 24), nscalars=2, boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=1 + 0.2sinpi(2x), vx=0.3, p=1.0, X=(0.4, 0.6)), sim)
    hw, g, nv = sim.hw, sim.grid, Honghu.nhydrovars(sim)
    Honghu.cons2prim!(hw.prim, sim.U, sim.eos, g, 2)
    Honghu.reconstruct!(hw.qL, hw.qR, hw.prim, PPM(), Val(1), g, nv)
    @test bytes_per_cell(() -> Honghu.cons2prim!(hw.prim, sim.U, sim.eos, g, 2), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.hydro_fluxes!(hw.flux, hw.qL, hw.qR, hw.prim, sim.eos,
                                                    sim.riemann, Val(1), g, 2), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.enforce_floors!(sim.U, sim.eos, g, sim.floors, 2), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.enforce_scalar_floors!(sim.U, g, 2), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.enforce_scalar_floors!(sim.U, g, 2, true), sim) < LIMIT
    # ... and the kernels a device runs: the floors through `CPUSerial`, the held faces
    # (`_held_ghost_cell!`, which `CPUSerial` launches where `CPUThreads` fills slabs)
    # and a `CellSource`
    be = Honghu.CPUSerial()
    @test bytes_per_cell(() -> Honghu.enforce_scalar_floors!(sim.U, g, 2, true; backend=be), sim) < LIMIT
    held = Boundaries((Fixed((1.0, 0.0, 0.0, 0.0, 1.5, 0.4, 0.6)), Outflow()),
                      (FunctionBC((x, y, z, t) -> (1.0, 0.0, t, 0.0, 1.5 + t^2 / 2, x, y)), Periodic()),
                      (Periodic(), Periodic()))
    @test bytes_per_cell(() -> Honghu.fill_ghosts!(sim.U, held, g, 0.5; momentum_blocks=1,
                                                   backend=be), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu._floor_cons2prim!(hw.prim, sim.U, sim.eos, g, sim.floors,
                                                        nothing, Honghu.CPUThreads(), 2), sim) < LIMIT
    for D in 1:3   # the Riemann kernel of a device with the scalar fluxes, on `FaceStates`
        qL = Honghu.FaceStates{:L}(hw.prim, PPM(), Val(D))
        qR = Honghu.FaceStates{:R}(hw.prim, PPM(), Val(D))
        @test bytes_per_cell(() -> Honghu.launch!(be, Honghu.face_ranges(g, Val(D)),
                                                  Honghu._hydro_scalar_flux_cell!, hw.flux, qL, qR,
                                                  hw.prim, sim.eos, sim.riemann, Val(D), 5 / 3,
                                                  true, true, Val(2)), sim) < LIMIT
    end
    src = CellSource((u, x, y, z, t, dt, order) -> (u[1], u[2], u[3], u[4] - u[1] * dt, u[5], u[6], u[7]))
    @test bytes_per_cell(() -> Honghu._user_source!(src, sim, 0.0, 0.1, SourceForward), sim) < LIMIT
end

@testset "dual energy kernels do not allocate per cell" begin
    LIMIT = 8.0
    for mhd in (false, true)
        s = Simulation(n=(24, 24, 24), nscalars=1, mhd=mhd, dual_energy=DualEnergy(),
                       boundaries=Boundaries(Periodic()))
        set_initial_conditions!(s) do x, y, z
            gas = (rho=1 + 0.2sinpi(2x), vx=sinpi(2y), p=1e-6, X=(0.5,))
            mhd ? (; gas..., bx=0.5) : gas
        end
        g, be, dual = s.grid, s.hw.backend, s.dual_energy
        dw = s.hw.dual
        @test bytes_per_cell(() -> Honghu.refresh_entropy!(dw.K, s.hw.prim, s.U, s.eos, g, true, be), s) < LIMIT
        @test bytes_per_cell(() -> Honghu.choose_energy!(dw.K1, dw.K, dw, s.U, s.eos, dual, g, s.B, be), s) < LIMIT
    end
end

@testset "MHD kernels do not allocate per cell" begin
    LIMIT = 8.0
    rad = RadiationPhysics(c=10.0, chat=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0),
                           beta_order=1)
    sim = Simulation(n=(24, 24, 24), mhd=true, radiation=rad, boundaries=Boundaries(Periodic()))
    set_initial_conditions!(sim; vector_potential=(x, y, z) -> (0.0, 0.0, 0.1sinpi(2x))) do x, y, z
        (rho=1 + 0.2sinpi(2x), vx=0.3, p=1.0, Erad=1.0, bx=0.5)
    end
    hw, g, B = sim.hw, sim.grid, sim.B
    Honghu.cons2prim!(hw.prim, sim.U, sim.eos, g; bfield=B)
    @test bytes_per_cell(() -> Honghu.cons2prim!(hw.prim, sim.U, sim.eos, g; bfield=B), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.enforce_floors!(sim.U, sim.eos, g, sim.floors; bfield=B),
                         sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.hydro_timestep(hw.prim, sim.eos, g, 0.4; bfield=B), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.radiation_source_step!(sim.U, sim.R, sim.rw.chat, sim.eos,
                                                             rad, g, 1e-3, nothing, 0.0,
                                                             sim.floors; bfield=B), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.fill_ghosts!(B, sim.boundaries, g), sim) < LIMIT

    # the CT stage: the sweeps with their face arrays, the EMFs and the induction
    Honghu.mhd_prepare!(sim)
    @test bytes_per_cell(() -> Honghu.mhd_prepare!(sim), sim) < LIMIT
    for D in 1:3
        @test bytes_per_cell(() -> Honghu._fused_mhd_fluxes!(hw.flux, sim, Val(D)), sim) < LIMIT
    end
    foreach(d -> copyto!(sim.mw.B0[d], B[d]), 1:3)        # as advance_hydro! does
    upd = (0.5, nothing, 0.5, 1e-4)
    @test bytes_per_cell(() -> Honghu.constrained_transport!(sim, upd), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.hydro_rhs!(hw.dU, sim.U, sim), sim) < LIMIT
    for riemann in (HLLMHD(), LLFMHD())
        s = Simulation(n=(24, 24, 24), mhd=true, riemann=riemann, boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.2sinpi(2x), vx=0.3, p=1.0, bx=0.5), s)
        @test bytes_per_cell(() -> Honghu.hydro_rhs!(s.hw.dU, s.U, s), s) < LIMIT
    end
    # with mass scalars and a dual energy, the fused update of a stage (`_launch_dual_update!`)
    s = Simulation(n=(32, 32, 32), mhd=true, nscalars=2, dual_energy=DualEnergy(), boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=1 + 0.2sinpi(2x), vx=0.3, p=1e-6, bx=0.5, X=(0.4, 0.6)), s)
    copyto!(s.hw.U0, s.U)
    upd = (0.5, s.hw.U0, 0.5, 1e-4)
    @test bytes_per_cell(() -> Honghu.hydro_rhs!(s.hw.dU, s.U, s; update=upd), s) < LIMIT
    # the Boris correction: the inertia of a step and the right-hand side with its stage update.
    # A whole right-hand side, here and with flattening below, makes enough threaded launches
    # that their fixed cost (task objects, ~0.1 MB with four threads on Julia 1.10, the same
    # at any grid size) is 8 B/cell at 24^3; 32^3 keeps that under half the limit.
    s = Simulation(n=(32, 32, 32), mhd=true, boris=AdaptiveBoris(1.0), boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=1 + 0.2sinpi(2x), vx=0.3, p=1.0, bx=0.5), s)
    dtb = timestep(s)
    Honghu.boris_inertia!(s, dtb)
    @test bytes_per_cell(() -> Honghu.boris_inertia!(s, dtb), s) < LIMIT
    @test bytes_per_cell(() -> timestep(s), s) < LIMIT   # the step's bound, a launch_reduce
    copyto!(s.hw.U0, s.U)
    upd = (0.5, s.hw.U0, 0.5, 1e-4)
    @test bytes_per_cell(() -> Honghu.hydro_rhs!(s.hw.dU, s.U, s; update=upd), s) < LIMIT
    # the momentum sources with a Boris correction: the kicks of (rho + rho_A) u, external and
    # self-gravity, and the correction of a user's source
    for gravity in (nothing, SelfGravity(G=1.0))
        sg = Simulation(n=(24, 24, 24), mhd=true, boris=AdaptiveBoris(1.0), boundaries=Boundaries(Periodic()),
                        gravity=gravity, external_gravity=(0.0, -1.0, 0.5))
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.2sinpi(2x), vx=0.3, p=1.0, bx=0.5), sg)
        Honghu.boris_inertia!(sg, timestep(sg))
        @test bytes_per_cell(() -> Honghu.apply_gravity!(sg, 1e-3), sg) < LIMIT
    end
    copyto!(s.hw.U0, s.U)
    s.U[Honghu.IMX, :, :, :] .+= 1e-3
    @test bytes_per_cell(() -> Honghu.launch!(Honghu.CPUThreads(), Honghu.interior_box(s.grid),
                                              Honghu._boris_source_cell!, s.U, s.hw.U0, s.mw.rhoA), s) < LIMIT
    # shock flattening, in the MHD sweep (with eint) and in the hydro sweep, on a converging flow
    for mhd in (true, false)
        s = Simulation(n=(32, 32, 32), mhd=mhd, flattening=true, reconstruct_eint=mhd, boundaries=Boundaries(Periodic()))
        ic(x, y, z) = (rho=1 + 0.5sinpi(2x), vx=-sinpi(2x), p=1 + 0.8cospi(2x))
        set_initial_conditions!(mhd ? (x, y, z) -> (; ic(x, y, z)..., bx=0.5) : ic, s)
        @test bytes_per_cell(() -> Honghu.hydro_rhs!(s.hw.dU, s.U, s), s) < LIMIT
        # ... and the kernels a device runs: the coefficients, and the fused fluxes that
        # flatten the face states as they read them (`FaceStates` with `chi`)
        h = s.hw
        @test bytes_per_cell(() -> Honghu.flattening_coefficients!(h.chi, h.chid, h.prim, s.eos, s.grid,
                                                                   Val(mhd); backend=Honghu.CPUSerial()), s) < LIMIT
        mhd || @test bytes_per_cell(() -> Honghu._fused_hydro_rhs!(h.dU, h.prim, (h.flux, h.qL, h.qR), s.reconstruction,
                                                                   s.eos, s.riemann, s.grid, Honghu.nhydrovars(s), 0,
                                                                   nothing, Honghu.CPUSerial(), h.chi), s) < LIMIT
        mhd && @test bytes_per_cell(() -> Honghu._fused_mhd_fluxes!(h.flux, s, Val(1)), s) < LIMIT
    end
    # single and mixed precision: the sweeps of the CPU, and the kernels of a device, a stage from
    # the conserved state alone and one whose Float32 fluxes update a Float64 state
    for kw in ((; T=Float32), (; flux_precision=Float32))
        s = Simulation(; n=(32, 32, 32), boundaries=Boundaries(Periodic()), kw...)
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.2sinpi(2x), vx=0.3, p=1.0), s)
        h, T = s.hw, eltype(s.U)
        @test bytes_per_cell(() -> Honghu.hydro_rhs!(h.dU, s.U, s), s) < LIMIT
        update = (T(0.5), s.U, T(0.5), s.U, T(1e-3), h.U0)
        @test bytes_per_cell(() -> Honghu._fused_hydro_rhs!(h.dU, h.prim, (h.flux, h.qL, h.qR), s.reconstruction,
                                                            Honghu._sweep_eos(s), s.riemann, s.grid, 5, 0, update,
                                                            Honghu.CPUSerial()), s) < LIMIT
        T === Float32 &&
            @test bytes_per_cell(() -> Honghu._state_hydro_stage!(s.U, s.reconstruction, s.eos, s.riemann, s.grid,
                                                                  s.floors, update, Honghu.CPUSerial()), s) < LIMIT
    end

    # outflow: the ghost faces integrated across the boundary, and the ghost energies
    out = Simulation(n=(24, 24, 24), mhd=true, boundaries=Boundaries(Outflow()))
    set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0, bx=x, by=-y), out)
    @test bytes_per_cell(() -> Honghu.fill_ghosts!(out.B, out.boundaries, out.grid), out) < LIMIT
    @test bytes_per_cell(() -> Honghu.mhd_ghost_energy!(out.U, out.B, out.boundaries, out.grid),
                         out) < LIMIT
    # ... and the kernels a device runs in their place (`CPUSerial` takes the kernel path)
    @test bytes_per_cell(() -> Honghu.fill_ghosts!(out.B, out.boundaries, out.grid;
                                                   backend=Honghu.CPUSerial()), out) < LIMIT
    @test bytes_per_cell(() -> Honghu.mhd_ghost_energy!(out.U, out.B, out.boundaries, out.grid;
                                                        backend=Honghu.CPUSerial()), out) < LIMIT
    per = Simulation(n=(24, 24, 24), mhd=true, boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0, bx=0.5), per)
    @test bytes_per_cell(() -> Honghu.fill_ghosts!(per.B, per.boundaries, per.grid;
                                                   backend=Honghu.CPUSerial()), per) < LIMIT
    # the divergence of the field into a buffer (`divergence_b` allocates its result), and
    # the specific internal energy of a sweep with `reconstruct_eint`
    dvb = zeros(per.grid.n...)
    divb() = Honghu.launch!(Honghu.CPUThreads(), Honghu.interior_box(per.grid),
                            Honghu._divergence_b_cell!, dvb, per.B, per.grid.dx, per.grid.ng)
    @test bytes_per_cell(divb, per) < LIMIT
    pr = copy(per.hw.prim)
    @test bytes_per_cell(() -> Honghu.pressure_to_eint!(pr, per.eos, per.grid), per) < LIMIT
    # the floors and the conversion in one pass, as a device runs them with MHD
    @test bytes_per_cell(() -> Honghu._floor_cons2prim!(per.hw.prim, per.U, per.eos, per.grid,
                                                        per.floors, per.B, Honghu.CPUThreads()),
                         per) < LIMIT
end

@testset "the initial conditions of the linear wave do not allocate per cell" begin
    # `f` and `vector_potential` are called for every cell, face and edge. Those of
    # `linear_wave` once captured variables assigned in several places, which boxed them:
    # 12 kB per cell with MHD. The build is compared with the construction of the same
    # `Simulation`, whose arrays are per cell.
    P = Honghu.Problems
    n = (48, 24, 24)
    for mhd in (false, true)
        wave() = P.linear_wave(; nx=n[1], ny=n[2], nz=n[3], mhd)
        empty_sim() = Simulation(; n, mhd, xhi=(3.0, 1.5, 1.5), eos=IdealGas(; gamma=5 / 3),
                                 boundaries=Boundaries(Periodic()))
        wave()
        empty_sim()                             # compile
        setup = minimum(@allocated(wave()) for _ in 1:3) - minimum(@allocated(empty_sim()) for _ in 1:3)
        @test setup / prod(n) < 8.0
    end
end

@testset "radiation kernels do not allocate per cell" begin
    LIMIT = 8.0

    rad = RadiationPhysics(c=10.0, chat=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0),
                           beta_order=1)
    sim = Simulation(n=(24, 24, 24), radiation=rad, boundaries=Boundaries(Periodic()))
    set_initial_conditions!(sim) do x, y, z
        (rho=1 + 0.2 * sinpi(2x), vx=0.3, p=1.0, Erad=1.0, Fx=0.5)
    end
    rw = sim.rw
    g = sim.grid
    Honghu.rad_cons2prim!(rw.prim, sim.R, rad, g)

    @test bytes_per_cell(() -> Honghu.rad_cons2prim!(rw.prim, sim.R, rad, g),
                         sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.enforce_rad_floors!(sim.R, rad, g, sim.floors),
                         sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.reconstruct!(rw.qL, rw.qR, rw.prim, PPM(), Val(1),
                                                   g, Honghu.NRAD), sim) < LIMIT
    @test bytes_per_cell(() -> Honghu.rad_fluxes!(rw.flux, rw.qL, rw.qR, sim.R,
                                                  rw.chat, rad, Val(1), g), sim) < LIMIT
    # The `chat` limiter runs once per IMEX substep over the whole array, ghost
    # cells included. `group_opacities` and `_signal_sum` (through
    # `eddington_tensor`) both build `SVec`s inside the cell loop, which is
    # exactly the shape that boxed and allocated before.
    lrad = RadiationPhysics(c=10.0, chat=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0),
                            chat_limiter=StabilityBound())
    @test bytes_per_cell(() -> Honghu.update_chat!(rw.chat, sim.U, sim.R, sim.eos, lrad,
                                                   g, sim.floors, 1e-3), sim) < LIMIT

    # the one that regressed
    @test bytes_per_cell(() -> Honghu.radiation_source_step!(sim.U, sim.R, rw.chat,
                                                             sim.eos, rad, g, 1e-3,
                                                             nothing, 0.0, sim.floors), sim) < LIMIT
    # and with beta_order = 0, which takes the other branch
    rad0 = RadiationPhysics(c=10.0, chat=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0),
                            beta_order=0)
    @test bytes_per_cell(() -> Honghu.radiation_source_step!(sim.U, sim.R, rw.chat,
                                                             sim.eos, rad0, g, 1e-3,
                                                             nothing, 0.0, sim.floors), sim) < LIMIT
    # and with dust, which sends even a grey run through the multigroup driver
    # and the dust-temperature solve
    radd = RadiationPhysics(c=10.0, chat=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0),
                            beta_order=1, dust=BateKetoDust(coefficient=1.0))
    @test bytes_per_cell(() -> Honghu.radiation_source_step!(sim.U, sim.R, rw.chat,
                                                             sim.eos, radd, g, 1e-3,
                                                             nothing, 0.0, sim.floors), sim) < LIMIT
    # with a Boris inertia, in the grey driver, the multigroup one and the limiter
    rhoA = fill(0.5, 1, size(sim.U)[2:end]...)
    radm = RadiationPhysics(c=10.0, chat=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0),
                            beta_order=1, groups=RadiationGroups(0.1, 20.0, 2))
    simm = Simulation(n=(24, 24, 24), radiation=radm, boundaries=Boundaries(Periodic()))
    set_initial_conditions!(simm) do x, y, z
        (rho=1 + 0.2 * sinpi(2x), vx=0.3, p=1.0, Erad=1.0, Fx=0.5)
    end
    for (s, r) in ((sim, rad), (simm, radm))
        @test bytes_per_cell(() -> Honghu.radiation_source_step!(s.U, s.R, s.rw.chat, s.eos, r,
                                                                 s.grid, 1e-3, nothing, 0.0,
                                                                 s.floors; rhoA), s) < LIMIT
    end
    @test bytes_per_cell(() -> Honghu.update_chat!(rw.chat, sim.U, sim.R, sim.eos, lrad,
                                                   g, sim.floors, 1e-3; rhoA), sim) < LIMIT
end

@testset "a full step scales linearly in cells" begin
    # Allocation per step must not grow with the grid: if it does, something in
    # the cell loop is allocating.
    function step_bytes(n)
        sim = Simulation(n=(n, n, n), boundaries=Boundaries(Periodic()))
        set_initial_conditions!(sim) do x, y, z
            (rho=1 + 0.2 * sinpi(2x), vx=0.3, p=1.0)
        end
        step!(sim)
        minimum(@allocated(step!(sim)) for _ in 1:3)
    end
    b16 = step_bytes(16)
    b32 = step_bytes(32)
    # 32^3 has 8x the cells; allocation must stay within a small constant factor
    @test b32 < 4 * b16 + 200_000
end

@testset "chemistry step does not allocate per cell" begin
    net = HydrogenIliev2(photon_energy=29.65 * Honghu.CGS.eV)
    rad = RadiationPhysics(c=Honghu.CGS.c_light, chat=1e-3 * Honghu.CGS.c_light,
                           a_rad=Honghu.CGS.a_rad, k_B=Honghu.CGS.k_B,
                           opacity=ConstantOpacity(0.0), beta_order=0)
    for solver in (RosenbrockChem(), BackwardEulerChem())
        sim = Simulation(n=(16, 16, 16), xhi=(1e21, 1e21, 1e21), hydro=false, radiation=rad,
                         chemistry=Photochemistry(net; solver))
        m = species_masses(net)
        set_initial_conditions!((x, y, z) -> (rho=1e-3 * m[1], T=100.0,
                                              X=(0.99, 0.01m[2] / m[1], 0.01m[3] / m[1]), Erad=1e-12), sim)
        @test bytes_per_cell(() -> Honghu.chemistry_step!(sim, 1e10, 0.0), sim) < 8.0
        # ... nor the kernel of a device, whose scratch is on the stack
        rw, ch, g = sim.rw, sim.chemistry, sim.grid
        @test bytes_per_cell(() -> Honghu._chemistry_step!(Honghu.CPUSerial(), sim.U, sim.R, rw.chat, ch,
                                                           nothing, rad, g, 1e10, 0.0), sim) < 8.0
    end
end

@testset "chemistry step with OrdinaryDiffEqChem: allocation is bounded" begin
    # The one hot path that is allowed to allocate per cell: the reused OrdinaryDiffEq
    # integrator allocates inside `reinit!` and `solve!` (~350 B per cell measured on this
    # box), where the solvers above allocate nothing. The bound is an upper limit,
    # so a boxed closure or an integrator rebuilt per cell (~8 kB) still fails it.
    net = HydrogenIliev2(photon_energy=29.65 * Honghu.CGS.eV)
    rad = RadiationPhysics(c=Honghu.CGS.c_light, chat=1e-3 * Honghu.CGS.c_light,
                           a_rad=Honghu.CGS.a_rad, k_B=Honghu.CGS.k_B,
                           opacity=ConstantOpacity(0.0), beta_order=0)
    sim = Simulation(n=(16, 16, 16), xhi=(1e21, 1e21, 1e21), hydro=false, radiation=rad,
                     chemistry=Photochemistry(net; solver=OrdinaryDiffEqChem()))
    m = species_masses(net)
    set_initial_conditions!((x, y, z) -> (rho=1e-3 * m[1], T=100.0,
                                          X=(0.99, 0.01m[2] / m[1], 0.01m[3] / m[1]), Erad=1e-12), sim)
    @test bytes_per_cell(() -> Honghu.chemistry_step!(sim, 1e10, 0.0), sim) < 2048.0
end

@testset "cooling step does not allocate per cell" begin
    # the table lookups, the exact inversion of the floor temperature and both solvers
    # run in registers; hot gas cools over many pieces or substeps per cell
    for solver in (ExactCooling(), HeunEulerCooling())
        s, _ = P.resampled_cooling(n=(16, 16, 16), solver=solver)
        @test bytes_per_cell(() -> Honghu.cooling_step!(s, 1e15), s) < 8.0
    end
    s, _ = P.power_law_cooling(n=(16, 16, 16))
    @test bytes_per_cell(() -> Honghu.cooling_step!(s, 1e10), s) < 8.0
end

@testset "turbulence driving does not allocate per cell" begin
    # the kick and its sums, and a pattern update: the OU process, the dispersion and the
    # mode sum into the cached field (`_evaluate_pattern!`)
    # mode sum into the cached field (`_evaluate_pattern!`). A pattern update allocates
    # per call (about 50 kB, measured at 16^3 and 32^3, serial or threaded), the
    # same at every grid, so it is checked not to grow with the grid.
    per_pattern = map((16, 32)) do n
        s, _ = P.turbulent_box(n=n)
        step!(s)
        @test bytes_per_cell(() -> Honghu.turbulence_step!(s, s.t, 1e-3), s) < 8.0
        t = Ref(s.t)
        f = () -> Honghu.turbulence_step!(s, (t[] += s.turbulence.dt_pattern), 1e-3)
        f(); f()
        @allocated f()
    end
    @test per_pattern[2] <= per_pattern[1] + 1024
    # the time step's limit: a maximum over the cached field, once per pattern
    s, _ = P.turbulent_box(n=16)
    step!(s)
    @test bytes_per_cell(() -> (s.turbulence.amax = NaN; Honghu.timestep(s)), s) < 8.0
    @test per_pattern[2] / 32^3 < 8.0
end

@testset "a reduction through a type is not dispatched per cell" begin
    # `launch_mapreduce(Int, ...)` kept `Int` as a `DataType`, so each cell of the radiation
    # floors made a dynamic call, 20 times the cost of the floor itself. The result is then
    # not inferred; it allocates nothing, so the allocation tests do not see it.
    box = (1:4, 1:4, 1:4)
    count = @inferred Honghu.launch_mapreduce(Int, +, 0, UInt8, Honghu.CPUSerial(), box,
                                              (i, j, k) -> UInt8(i == j))
    @test count == 16
    @test isconcretetype(fieldtype(typeof(Honghu._Composed(Int, +)), :g)) ||
          fieldtype(typeof(Honghu._Composed(Int, +)), :g) === Type{Int}
end

@testset "multigrid Poisson solve does not allocate per cell" begin
    # Serially a whole solve allocates nothing that scales with anything: every level,
    # the bottom solver's vectors and the reduction buffers are built with the solver.
    # Threaded, the launches allocate their tasks, which is per launch, not per cell.
    for per in ((true, true, true), (true, false, false), (false, false, false))
        f = (i, j, k) -> sin(0.3i) * cos(0.2j) + 0.1k
        for threaded in (false, true)
            mg = Honghu.MultigridPoisson((48, 48, 48), (1 / 48, 1 / 48, 1 / 48);
                                         periodic=per, threaded)
            ir, jr, kr = Honghu.interior_ranges(mg)
            b = [f(i, j, k) for i in ir, j in jr, k in kr]
            solve!() = (mg.rhs[ir, jr, kr] .= b; fill!(mg.phi, 0.0); Honghu.poisson_solve!(mg))
            solve!()
            # the broadcast into `rhs` allocates nothing; the rest is the solve
            bytes = minimum(@allocated(solve!()) for _ in 1:3)
            if threaded
                @test bytes / 48^3 < 8.0
            else
                @test bytes < 1024
            end
        end
    end
end

@testset "isolated Poisson solve: allocation does not grow with the grid" begin
    # James's method: two multigrid solves and the boundary step between them. Their
    # threaded loops allocate per task, a fixed cost per launch that on these small
    # grids is several bytes a cell and grows as more levels become large enough to
    # thread. Doubling n multiplies the cells by 4 or 8; a per-cell allocation would
    # multiply the bytes by as much, the per-launch cost by less than 2.
    function solve_bytes(n)
        dx = ntuple(d -> 1.0 / n[1], 3)
        ob = Honghu.OpenBoundaryPoisson(n, dx)
        ir, jr, kr = Honghu.interior_ranges(ob)
        rhs = Honghu.poisson_rhs(ob)
        b = [exp(-40((i / n[1] - 0.5)^2 + (j / n[2] - 0.5)^2)) for i in ir, j in jr, k in kr]
        solve!() = (rhs[ir, jr, kr] .= b; fill!(ob.inner.phi, 0.0); fill!(ob.outer.phi, 0.0);
                    Honghu.poisson_solve!(ob))
        solve!()
        return minimum(@allocated(solve!()) for _ in 1:3)
    end
    for (a, b) in (((16, 16, 16), (32, 32, 32)), ((64, 64, 1), (128, 128, 1)))
        @test solve_bytes(b) < 2 * solve_bytes(a)
    end
end

@testset "isolated Poisson: the boundary kernels do not allocate per cell" begin
    # James's step between the two solves: the block moments, the node potentials and
    # their interpolation, each a cell kernel per face (threaded, so a cost per launch).
    n = 32
    ob = Honghu.OpenBoundaryPoisson((n, n, n), ntuple(_ -> 1.0 / n, 3))
    ir, jr, kr = Honghu.interior_ranges(ob)
    Honghu.poisson_rhs(ob)[ir, jr, kr] .= [exp(-40((i / n - 0.5)^2 + (j / n - 0.5)^2 + (k / n - 0.5)^2))
                                           for i in ir, j in jr, k in kr]
    Honghu.poisson_solve!(ob)
    boundary!() = (nb = Honghu._compute_moments!(ob); Honghu._compute_node_potential!(ob, nb);
                   Honghu._interpolate_potential!(ob))
    boundary!()
    @test minimum(@allocated(boundary!()) for _ in 1:3) / n^3 < 8.0
end

@testset "FFT Poisson solve does not allocate per cell" begin
    # the plans and the padded arrays are kept from the first solve; FFTW transforms in
    # them, and the threaded kernels allocate their tasks, per launch
    for per in ((true, true, true), (true, false, false), (false, false, false))
        fp = Honghu.FFTPoisson((48, 48, 48), (1 / 48, 1 / 48, 1 / 48); periodic=per)
        fp.rhs .= [sin(0.3i) * cos(0.2j) + 0.1k for i in 1:50, j in 1:50, k in 1:50]
        Honghu.poisson_solve!(fp)
        @test minimum(@allocated(Honghu.poisson_solve!(fp)) for _ in 1:3) / 48^3 < 8.0
    end
    # and the comparison of densities by which `:auto` keeps a potential
    sim = Simulation(n=(24, 24, 24), boundaries=Boundaries(Periodic()), gravity=SelfGravity(G=1.0))
    set_initial_conditions!((x, y, z) -> (rho=1 + 0.2 * sinpi(2x) * cospi(2y), p=1.0), sim)
    @test bytes_per_cell(() -> Honghu.apply_gravity!(sim, 1e-3), sim) < 8.0
end

@testset "self-gravity: the kick and a step do not allocate per cell" begin
    sim = Simulation(n=(24, 24, 24), boundaries=Boundaries(Periodic()), gravity=SelfGravity(G=1.0, solver=:multigrid))
    set_initial_conditions!((x, y, z) -> (rho=1 + 0.2 * sinpi(2x) * cospi(2y), p=1.0), sim)
    # the potential is cached, so this is the density check and the kick
    @test bytes_per_cell(() -> Honghu.apply_gravity!(sim, 1e-3), sim) < 8.0
    function step_bytes(n, bc, solver)
        s = Simulation(n=(n, n, n), boundaries=Boundaries(bc), gravity=SelfGravity(; G=1.0, solver))
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.2 * sinpi(2x) * cospi(2y), p=1.0), s)
        step!(s)
        minimum(@allocated(step!(s)) for _ in 1:3)
    end
    for solver in (:multigrid, :auto), bc in (Periodic(), Outflow())     # isolated: James's method, or padding
        @test step_bytes(32, bc, solver) < 4 * step_bytes(16, bc, solver) + 200_000
    end
end

@testset "external gravity: the kick does not allocate per cell, alone or with self-gravity" begin
    lumpy(x, y, z) = (rho=1 + 0.2 * sinpi(2x) * cospi(2y), p=1.0)
    for gravity in (nothing, SelfGravity(G=1.0))
        sim = Simulation(n=(24, 24, 24), boundaries=Boundaries(Periodic()), gravity=gravity,
                         external_gravity=(0.0, -1.0, 0.5))
        set_initial_conditions!(lumpy, sim)
        @test bytes_per_cell(() -> Honghu.apply_gravity!(sim, 1e-3), sim) < 8.0
    end
end

import FFTW             # the transforms of `SelfGravity(solver = :fft)` on the CPU
using Random

@testset "sinks: accretion does not allocate, nor the formation scan per cell" begin
    Random.seed!(6)
    function ssim(np; n=24, start=0.0)
        sm = Simulation(n=(n, n, n), boundaries=Boundaries(Periodic()), gravity=SelfGravity(G=1.0),
                        particles=(Sink(creation_start_time=start),))
        set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0), sm)
        add_particles!(sm, :sink; x=rand(np), y=rand(np), z=rand(np), mass=1e-6 .* rand(np),
                       vx=randn(np), vy=randn(np), vz=randn(np))
        return sm
    end
    bytes(f) = (f(); minimum(@allocated(f()) for _ in 1:3))
    # accretion alone: nothing
    a = ssim(200; start=Inf)
    @test bytes(() -> Honghu.sink_step!(a, 1e-6)) == 0
    # the formation scan (no cell is Jeans unstable here) costs its threads' tasks only,
    # the same for ten times the sinks and eight times the cells
    s = ssim(200)
    big = ssim(2000; n=48)
    @test bytes_per_cell(() -> Honghu.sink_step!(s, 1e-6), s) < 8.0
    @test bytes(() -> Honghu.sink_step!(s, 1e-6)) == bytes(() -> Honghu.sink_step!(big, 1e-6))
    @test length(s.particles.sink) == 200
end

@testset "supernovae: a step with one allocates the same on any grid" begin
    # The buffer holds only the cells the kernel touches, so the cost of an explosion
    # (the buffer and the flooring pass's tasks, about 54 kB on 4 threads, 64 kB on 16) does not grow with the grid.
    function snsim(n)
        C = Honghu.CGS
        L = n * 4C.parsec
        sm = Simulation(; n=(n, n, n), xhi=(L, L, L), eos=IdealGas(gamma=5 / 3, cv=cv_from_mu(1.0, 5 / 3)),
                        boundaries=Boundaries(Periodic()), particles=(MassiveStar(),))
        rho = C.m_u / Honghu._SN_X_H
        set_initial_conditions!((x, y, z) -> (rho=rho, p=rho * C.k_B * 100 / C.m_u), sm)
        xc = (n ÷ 2 + 0.5) * 4C.parsec
        add_particles!(sm, :star; x=xc, y=xc, z=xc, mass=1e4C.M_sun, death_time=0.0)
        return sm
    end
    explode(sm) = () -> (sm.particles.star.stage[1] = SN_PROGENITOR; Honghu.particle_feedback!(sm, 0.0, 1.0))
    bytes(f) = (f(); minimum(@allocated(f()) for _ in 1:3))
    small, big = snsim(16), snsim(32)
    @test bytes(explode(small)) == bytes(explode(big))
    @test bytes(explode(small)) < 100_000
    # the remnant's radial momentum as a device reduction, here on the CPU's threads
    c = Honghu.Problems.sn_center(big)
    @test bytes_per_cell(() -> Honghu._radial_momentum_device(big, c), big) < 8.0
end

@testset "particles: deposit, kick, drift and boundaries do not allocate per particle" begin
    Random.seed!(5)
    pt = Gravitating(name=:p)
    function psim(np; bc=Periodic())
        s = Simulation(n=(16, 16, 16), hydro=false, boundaries=Boundaries(bc),
                       gravity=SelfGravity(G=1.0), particles=(pt,))
        set_initial_conditions!((x, y, z) -> (rho=0.0, p=1.0), s)
        add_particles!(s, :p; x=rand(np), y=rand(np), z=rand(np), mass=rand(np),
                       vx=randn(np), vy=randn(np), vz=randn(np))
        return s
    end
    per_particle(f, s) = (f(); @allocated(f()) / length(s.particles.p))
    s = psim(5000)
    pm = s.gw.pm
    Honghu.update_potential!(s)
    @test per_particle(() -> Honghu.deposit_particles!(pm, s), s) < 8.0
    @test per_particle(() -> Honghu._deposit_if_moved!(pm, s), s) < 8.0     # the check alone
    @test bytes_per_cell(() -> Honghu.particle_acceleration!(pm, s), s) < 8.0
    @test per_particle(() -> Honghu.kick_particles!(pm, s, 1e-4), s) < 8.0
    @test per_particle(() -> Honghu.drift_particles!(s, 1e-4), s) < 8.0     # with the boundaries
    @test per_particle(() -> Honghu.particle_timestep(s, Inf), s) < 8.0
    @test per_particle(() -> particle_totals(s), s) < 8.0
    # removal at an outflow face compacts in place
    o = psim(5000; bc=Outflow())
    Honghu.drift_particles!(o, 0.0)
    @test per_particle(() -> Honghu.drift_particles!(o, 1e-3), o) < 8.0
    # what a step allocates does not grow with the number of particles
    step_bytes(np) = (s = psim(np); step!(s); minimum(@allocated(step!(s)) for _ in 1:3))
    @test step_bytes(20_000) < step_bytes(2_000) + 50_000
end
