# The device path of the hydro sweep, checked without a device: the same
# simulations, once with the default `CPUThreads` backend and once with their
# sweeps launched as KernelAbstractions kernels on KA's own CPU backend. The cell
# kernels and their arithmetic are the same, so the answer must be the same to
# the bit. `test/gpu/gpu_sweep.jl` runs the same kernels on a CUDA GPU.

# KernelAbstractions comes from `test/ka`, which `runtests.jl` puts on the load
# path; set it up with `julia --project=test/ka -e 'using Pkg; Pkg.resolve();
# Pkg.instantiate()'`, and again when `test/ka/Project.toml` changes.
using KernelAbstractions: KernelAbstractions
using Random: Random

function _portable_blast(; kw...)
    sim = Simulation(; n=(14, 11, 9), nscalars=2, kw...)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2
        (rho=1.0, p=r2 < 0.04 ? 10.0 : 0.1, X=(r2 < 0.04 ? 0.9 : 0.2, r2 < 0.04 ? 0.1 : 0.8))
    end
    return sim
end

@testset "KernelAbstractions backend equals CPUThreads" begin
    P = Honghu.Problems
    ka = Honghu.KABackend(KernelAbstractions.CPU())
    makers = [
        "sedov 3D" => () -> P.sedov_blast(; n=20)[1],
        "sedov 3D tiled" => () -> P.sedov_blast(; n=20, tile=(4, 5, 3))[1],
        "kh 2D" => () -> P.kelvin_helmholtz(; n=32)[1],
        "sod 1D" => () -> P.sod_shock_tube(; n=64)[1],
        "scalars" => () -> _portable_blast(),
        "plm" => () -> P.sedov_blast(; n=16, reconstruction=PLM())[1],
        "flattening" => () -> P.sedov_blast(; n=20, flattening=true)[1],
    ]
    for (name, mk) in makers
        a, b = mk(), mk()
        b.hw.backend = ka
        # a tile asked for is not used off the CPU backend: the GPU's box is the grid
        @test !Honghu._uses_tiles(b.hw, b.reconstruction)
        for _ in 1:3
            dt = Honghu.timestep(a)
            step!(a, dt)
            step!(b, dt)
        end
        ok = a.U == b.U
        ok || @info "KernelAbstractions and CPUThreads differ" name maximum(abs, a.U .- b.U)
        @test ok
    end
end

# A whole simulation moved to the device path with `on_backend`: every pass of the
# step (ghosts, floors, conversion, the fused fluxes and update, the time step) runs
# as a KernelAbstractions kernel on KA's CPU backend, and must give the bits of
# `CPUThreads`, whatever the workgroup boxes. `test/amdgpu/sedov_gpu.jl` runs it on
# an AMD GPU.
function _reflecting_blast()
    sim = Simulation(; n=(12, 10, 8), boundaries=Boundaries(Reflecting()), reconstruction=PLM())
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.3)^2 + (y - 0.6)^2 + (z - 0.5)^2
        (rho=1.0 + x, vx=0.3, vy=-0.2, p=r2 < 0.04 ? 10.0 : 0.1)
    end
    return sim
end

@testset "ghost cells as cell kernels equal the slab copies" begin
    # A face with more ghost cells than interior cells wraps more than once: the slab
    # copies then read ghost cells filled by an earlier copy, which a kernel filling the
    # whole face at once must not (`_ghost_source`).
    backends = (Honghu.CPUSerial(), Honghu.KABackend(KernelAbstractions.CPU()))
    for bc in (Periodic(), Outflow(), Reflecting()), recon in (PLM(), PPM()),
        n in ((2, 2, 2), (3, 2, 1), (8, 5, 4))
        # a reflecting wall narrower than its ghost layer mirrors into the other wall's
        # ghosts, which are not filled yet: no answer to compare
        bc isa Reflecting && n != (8, 5, 4) && continue
        sim = Simulation(; n, boundaries=Boundaries(bc), reconstruction=recon)
        g = sim.grid
        A = rand(Honghu.NHYDRO, g.dims...)
        Honghu.fill_ghosts!(A, sim.boundaries, g; momentum_blocks=1)
        for be in backends
            B = rand(Honghu.NHYDRO, g.dims...)
            B[:, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]] .=
                A[:, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]]
            Honghu.fill_ghosts!(B, sim.boundaries, g; momentum_blocks=1, backend=be)
            @test B == A
        end
    end
end

@testset "on_backend runs the whole step on the device path" begin
    P = Honghu.Problems
    backends = [Honghu.KABackend(KernelAbstractions.CPU()),
                Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2),
                                 sweep_workgroupsize=((8, 2, 1), (2, 4, 2), (2, 2, 4)))]
    makers = [
        "sedov PLM" => () -> P.sedov_blast(; n=16, reconstruction=PLM())[1],
        "sedov PPM" => () -> P.sedov_blast(; n=16)[1],
        "reflecting" => _reflecting_blast,
        "kh 2D" => () -> P.kelvin_helmholtz(; n=32)[1],
        "sod 1D" => () -> P.sod_shock_tube(; n=64)[1],
        # periodic, with fewer cells along y and z (2) than PPM's ghost cells (3)
        "linear wave, 4x2x2" => () -> P.linear_wave(; nx=4, ny=2, nz=2, amplitude=0.1)[1],
    ]
    for (name, mk) in makers, be in backends
        a = mk()
        b = Honghu.on_backend(mk(), be)
        @test b.hw.backend === be
        for _ in 1:3
            dt = Honghu.timestep(a)
            @test Honghu.timestep(b) == dt
            step!(a, dt)
            step!(b, dt)
        end
        ok = a.U == b.U
        ok || @info "on_backend differs from CPUThreads" name maximum(abs, a.U .- b.U)
        @test ok
        @test nrepaired(b) == nrepaired(a)
        # and back: the host copy continues the run as the CPU one does
        c = Honghu.on_backend(b, Honghu.CPUThreads())
        @test c.U == a.U && c.t == a.t && c.step == a.step
        step!(a)
        step!(c)
        @test c.U == a.U
    end
    ka = Honghu.KABackend(KernelAbstractions.CPU())
    for (what, mk) in [
        "radiation" => () -> P.marshak_wave(; n=16)[1],
        "a Boris correction" => () -> P.orszag_tang(; n=8, boris=AdaptiveBoris(1.0))[1],
        "mass scalars" => _portable_blast,
        "flattening" => () -> P.sedov_blast(; n=8, flattening=true)[1],
        "a tabulated EOS" => () -> Simulation(; n=8, eos=TabulatedEOS()),
    ]
        @test_throws ArgumentError Honghu.on_backend(mk(), ka)
    end
end

# Ideal MHD on the device path: the sweeps with their face arrays, the EMFs, the induction
# update, the ghost faces of the field (periodic, and outflow with the normal faces
# integrated outward), the ghost energies, the time step and `divergence_b`. Run once with
# the backend swapped on host arrays, and once moved with `on_backend`, with workgroup boxes.
function _mhd_outflow_blast(; kw...)
    sim = Simulation(; n=(10, 9, 8), mhd=true, boundaries=Boundaries(Outflow()), kw...)
    set_initial_conditions!(sim; vector_potential=(x, y, z) -> (0.1sinpi(2y), 0.05cospi(2z), 0.1sinpi(2x))) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2
        (rho=1.0 + 0.3x, vx=0.2, vz=-0.1, p=r2 < 0.04 ? 10.0 : 0.1, bx=0.5, by=0.2)
    end
    return sim
end

@testset "MHD on the KernelAbstractions backend equals CPUThreads" begin
    P = Honghu.Problems
    makers = [
        "brio-wu 1D" => () -> P.brio_wu(; n=64)[1],
        "brio-wu 1D PCM HLLMHD" => () -> P.brio_wu(; n=64, reconstruction=PCM(), riemann=HLLMHD())[1],
        "orszag-tang 2D" => () -> P.orszag_tang(; n=32)[1],
        "orszag-tang 2D PLM LLFMHD" => () -> P.orszag_tang(; n=32, reconstruction=PLM(), riemann=LLFMHD())[1],
        "linear wave PLM LLFMHD" => () -> P.linear_wave(; n=8, mhd=true, reconstruction=PLM(VanLeer()),
                                                        riemann=LLFMHD(), amplitude=0.1)[1],
        "linear wave PPM HLLD" => () -> P.linear_wave(; n=8, mhd=true, amplitude=0.1)[1],
        "linear wave PCM HLLMHD, 4x2x2" => () -> P.linear_wave(; nx=4, ny=2, nz=2, mhd=true,
                                                               reconstruction=PCM(), riemann=HLLMHD(),
                                                               amplitude=0.1)[1],
        "linear wave PLM HLLD, 4x2x2" => () -> P.linear_wave(; nx=4, ny=2, nz=2, mhd=true,
                                                             reconstruction=PLM(), amplitude=0.1)[1],
        "outflow blast 3D" => _mhd_outflow_blast,
        "outflow blast 3D eint" => () -> _mhd_outflow_blast(; reconstruction=PLM(), reconstruct_eint=true),
    ]
    backends = [Honghu.KABackend(KernelAbstractions.CPU()),
                Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2),
                                 sweep_workgroupsize=((8, 2, 1), (2, 4, 2), (2, 2, 4)))]
    for (name, mk) in makers
        # the backend swapped on the host arrays: the three-pass sweeps of the CPU
        # path become fused ones off it, so this checks `FaceStates` in the MHD sweep
        a, b = mk(), mk()
        b.hw.backend = backends[1]
        for _ in 1:3
            dt = Honghu.timestep(a)
            step!(a, dt)
            step!(b, dt)
        end
        ok = a.U == b.U && all(d -> a.B[d] == b.B[d], 1:3)
        ok || @info "MHD: KernelAbstractions and CPUThreads differ" name maximum(abs, a.U .- b.U)
        @test ok
        @test Honghu.divergence_b(b) == Honghu.divergence_b(a)
        for be in backends
            a = mk()
            b = Honghu.on_backend(mk(), be)
            for _ in 1:3
                dt = Honghu.timestep(a)
                @test Honghu.timestep(b) == dt
                step!(a, dt)
                step!(b, dt)
            end
            c = Honghu.on_backend(b, Honghu.CPUThreads())
            ok = c.U == a.U && all(d -> c.B[d] == a.B[d], 1:3)
            ok || @info "MHD: on_backend differs from CPUThreads" name maximum(abs, c.U .- a.U)
            @test ok
            @test nrepaired(b) == nrepaired(a)
            @test Honghu.divergence_b(b) == Honghu.divergence_b(a)
            @test maximum(abs, Honghu.divergence_b(b)) < 1e-12
            # and back: the host copy continues the run as the CPU one does
            step!(a)
            step!(c)
            @test c.U == a.U && all(d -> c.B[d] == a.B[d], 1:3)
        end
    end
end

@testset "ghost faces as cell kernels equal the slab copies" begin
    # More ghost faces than cells (a periodic box two cells wide, PPM's four ghosts)
    # wraps more than once; outflow integrates the normal faces outward.
    for bc in (Periodic(), Outflow()), recon in (PCM(), PPM()), n in ((2, 2, 2), (3, 2, 1), (6, 5, 4))
        sim = Simulation(; n, mhd=true, boundaries=Boundaries(bc), reconstruction=recon)
        g = sim.grid
        A = sim.B
        foreach(d -> A[d] .= rand(size(A[d])...), 1:3)
        Honghu.fill_ghosts!(A, sim.boundaries, g)
        for be in (Honghu.CPUSerial(), Honghu.KABackend(KernelAbstractions.CPU()))
            B = Honghu.MagneticField(map(copy, A.b), A.o)
            # scramble every ghost face, keeping the interior ones
            for d in 1:3
                ghost = trues(size(B[d]))
                ghost[:, ntuple(e -> g.lo[e]:(g.hi[e] + A.o[d][e]), 3)...] .= false
                B[d][ghost] .= rand(count(ghost))
            end
            Honghu.fill_ghosts!(B, sim.boundaries, g; backend=be)
            @test all(d -> B[d] == A[d], 1:3)
        end
    end
end

# Self-gravity and a uniform external field on the device path. The solver's norms and
# the mean of a periodic right-hand side are the device's own reductions (`mapreduce`),
# which on KA's CPU backend add in another order than `CPUThreads`' rows: the potentials
# then agree to the solver's tolerance, not to the bit, so these runs solve to 1e-11 (near
# round-off at 16^3) and compare each variable to 1e-10 of its scale, the potential to
# 1e-9. The external kick alone has no reduction
# and stays bit for bit.
function _gravity_blast(; n=(12, 10, 8), bc=Periodic(), gravity=SelfGravity(G=1.0, reltol=1e-11, abstol=0.0),
                        external_gravity=nothing, reconstruction=PLM())
    bcs = bc isa Tuple ? Boundaries(map(b -> (b, b), bc)...) : Boundaries(bc)
    sim = Simulation(; n, boundaries=bcs, reconstruction, gravity, external_gravity)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.6)^2 + (z - 0.5)^2
        (rho=1.0 + 4exp(-r2 / 0.02), vx=0.1, p=r2 < 0.02 ? 2.0 : 0.5)
    end
    return sim
end

_close(a, b; rtol=1e-10) = all(v -> maximum(abs, view(a, v, :, :, :) .- view(b, v, :, :, :)) <=
                                    rtol * maximum(abs, view(a, v, :, :, :)), axes(a, 1))

@testset "self-gravity and an external field on the device path" begin
    P = Honghu.Problems
    tight = SelfGravity(G=1.0, reltol=1e-11, abstol=0.0)
    backends = [Honghu.KABackend(KernelAbstractions.CPU()),
                Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2),
                                 sweep_workgroupsize=((8, 2, 1), (2, 4, 2), (2, 2, 4)))]
    makers = [
        "periodic 3D" => () -> _gravity_blast(),
        # G as `jeans_wave` sets it for kJ/k = 1/2 in 3D, the tolerance tightened
        "jeans wave 3D" => () -> P.jeans_wave(; n=(16, 16, 16), kJ_over_k=0.5, amplitude=1e-2,
                                              gravity=SelfGravity(G=3pi / 4, reltol=1e-11, abstol=0.0))[1],
        "mixed (periodic x)" => () -> _gravity_blast(; bc=(Periodic(), Reflecting(), Reflecting())),
        "isolated 3D" => () -> _gravity_blast(; n=(16, 8, 8), bc=Reflecting()),
        "collapse" => () -> P.spherical_collapse(; n=16, gravity=tight)[1],
        "isolated 2D" => () -> _gravity_blast(; n=(16, 12, 1), bc=Outflow()),
        "isolated 1D" => () -> _gravity_blast(; n=(32, 1, 1), bc=Outflow()),
        "self and external" => () -> _gravity_blast(; external_gravity=(0.0, -1.0, 0.5)),
        "external alone" => () -> _gravity_blast(; gravity=nothing, external_gravity=(0.2, -1.0, 0.5)),
    ]
    for (name, mk) in makers, be in backends
        a = mk()
        b = Honghu.on_backend(mk(), be)
        @test b.hw.backend === be
        b.gw === nothing || @test Honghu._backend(b.gw.solver) === be
        for _ in 1:3
            dt = Honghu.timestep(a)
            step!(a, dt)
            step!(b, dt)
        end
        exact = a.gw === nothing
        # the device's cache sees the same density changes as the CPU's: one solve each
        exact || @test b.diag.gravity_solves == a.diag.gravity_solves
        ok = exact ? a.U == b.U : _close(a.U, b.U)
        ok || @info "gravity: on_backend differs from CPUThreads" name maximum(abs, a.U .- b.U)
        @test ok
        if !exact
            @test isapprox(Honghu.gravitational_potential(b), Honghu.gravitational_potential(a);
                           rtol=1e-9)
        end
        # and back: the host copy continues the run as the CPU one does
        c = Honghu.on_backend(b, Honghu.CPUThreads())
        @test c.U == b.U && c.t == a.t && c.step == a.step
        c.gw === nothing || @test Honghu._backend(c.gw.solver) isa Honghu.CPUThreads
        step!(a)
        step!(c)
        @test exact ? c.U == a.U : _close(a.U, c.U)
    end
end

@testset "Poisson solvers on the device path" begin
    ka = Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2))
    f(x, y, z) = exp(-30((x - 0.45)^2 + (y - 0.55)^2 + (z - 0.5)^2))
    for (n, mk) in [
        ((16, 16, 16), (n, dx) -> Honghu.MultigridPoisson(n, dx; periodic=(true, true, true))),
        ((16, 16, 16), (n, dx) -> Honghu.MultigridPoisson(n, dx; periodic=(true, false, false))),
        ((12, 10, 1), (n, dx) -> Honghu.MultigridPoisson(n, dx; periodic=(false, false, false))),
        ((16, 16, 16), (n, dx) -> Honghu.OpenBoundaryPoisson(n, dx)),
        # 150 blocks: the device's runs of the node sums hold three blocks, the last empty
        ((40, 40, 40), (n, dx) -> Honghu.OpenBoundaryPoisson(n, dx)),
        ((16, 16, 1), (n, dx) -> Honghu.OpenBoundaryPoisson(n, dx)),
        ((32, 1, 1), (n, dx) -> Honghu.OpenBoundaryPoisson(n, dx)),
    ]
        dx = ntuple(d -> 1.0 / n[1], 3)
        a = mk(n, dx)
        b = Honghu._poisson_to(ka, mk(n, dx))
        ir, jr, kr = Honghu.interior_ranges(a)
        g = Honghu._ghosts(n)
        rhs = [f((i - g[1] - 0.5) * dx[1], (j - g[2] - 0.5) * dx[2], (k - g[3] - 0.5) * dx[3])
               for i in ir, j in jr, k in kr]
        Honghu.poisson_rhs(a)[ir, jr, kr] .= rhs
        Honghu.poisson_rhs(b)[ir, jr, kr] .= rhs
        Honghu.poisson_solve!(a; reltol=1e-12)
        Honghu.poisson_solve!(b; reltol=1e-12)
        @test isapprox(b.phi, a.phi; rtol=1e-10)
        # a NaN in the right-hand side throws on the device too, not a NaN potential
        Honghu.poisson_rhs(b)[ir[2], jr[1], kr[1]] = NaN
        @test_throws ErrorException Honghu.poisson_solve!(b)
    end
end

# Gas, self-gravity and gravitating particles, some of them about to cross a face.
function _particle_blast(; n=(12, 10, 8), bc=Periodic(), np=60)
    bcs = bc isa Tuple ? Boundaries(map(b -> (b, b), bc)...) : Boundaries(bc)
    sim = Simulation(; n, boundaries=bcs, reconstruction=PLM(),
                     gravity=SelfGravity(G=1.0, reltol=1e-11, abstol=0.0),
                     particles=(Gravitating(name=:p),))
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.6)^2 + (z - 0.5)^2
        (rho=1.0 + 4exp(-r2 / 0.02), vx=0.1, p=r2 < 0.02 ? 2.0 : 0.5)
    end
    rng = Random.Xoshiro(7)
    x = [rand(rng, np - 4); 0.999; 0.001; 0.5; 0.5]
    y = [rand(rng, np - 4); 0.5; 0.5; 0.999; 0.001]
    z = rand(rng, np)
    vx = [randn(rng, np - 4); 3.0; -3.0; 0.0; 0.0]
    vy = [randn(rng, np - 4); 0.0; 0.0; 3.0; -3.0]
    add_particles!(sim, :p; x, y, z, mass=0.05 .* rand(rng, np), vx, vy, vz=randn(rng, np))
    return sim
end

@testset "gravitating particles on the device path" begin
    backends = [Honghu.KABackend(KernelAbstractions.CPU()),
                Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2),
                                 sweep_workgroupsize=((8, 2, 1), (2, 4, 2), (2, 2, 4)))]
    makers = [
        "periodic" => () -> _particle_blast(),
        "isolated, outflow" => () -> _particle_blast(; n=(16, 8, 8), bc=Outflow()),
        "mixed, reflecting" => () -> _particle_blast(; bc=(Periodic(), Reflecting(), Outflow())),
        "2D" => () -> _particle_blast(; n=(16, 12, 1), bc=Outflow()),
    ]
    # The device deposit adds atomically, in an order of its own: the density, and the
    # potential solved for it, agree to round-off, and the solver's tolerance.
    pclose(a, b) = all(c -> isapprox(getproperty(b, c), getproperty(a, c); rtol=1e-10, atol=1e-13),
                       (:x, :y, :z, :vx, :vy, :vz, :mass))
    for (name, mk) in makers, be in backends
        a = mk()
        b = Honghu.on_backend(mk(), be)
        @test b.particles.p !== a.particles.p
        for _ in 1:4
            dt = Honghu.timestep(a)
            @test isapprox(Honghu.timestep(b), dt; rtol=1e-10)
            step!(a, dt)
            step!(b, dt)
        end
        @test length(b.particles.p) == length(a.particles.p)
        @test b.diag.particles_lost == a.diag.particles_lost
        @test b.diag.gravity_solves == a.diag.gravity_solves
        ok = _close(a.U, b.U) && pclose(a.particles.p, b.particles.p)
        ok || @info "particles: on_backend differs from CPUThreads" name maximum(abs, a.U .- b.U)
        @test ok
        name == "isolated, outflow" && @test a.diag.particles_lost > 0
        tb, ta = particle_totals(b), particle_totals(a)
        @test isapprox(tb.mass, ta.mass; rtol=1e-14)
        # particles added and removed on the device form
        for s in (a, b)
            add_particles!(s, :p; x=0.3, y=0.4, z=0.6, mass=0.1, vx=0.5)
            remove_particles!(s.particles.p, [isodd(i) for i in 1:length(s.particles.p)])
        end
        @test pclose(a.particles.p, b.particles.p)
        # and back: the host copy continues the run as the CPU one does
        c = Honghu.on_backend(b, Honghu.CPUThreads())
        @test c.U == b.U && c.particles.p.x == b.particles.p.x
        @test Honghu._backend(c.gw.solver) isa Honghu.CPUThreads
        dt = Honghu.timestep(a)
        step!(a, dt)
        step!(c, dt)
        @test _close(a.U, c.U) && pclose(a.particles.p, c.particles.p)
    end
    # a step that leaves the particles where they were keeps the potential
    b = Honghu.on_backend(_particle_blast(), backends[1])
    step!(b, 1e-3)
    n = b.diag.gravity_solves
    Honghu.update_potential!(b)
    @test b.diag.gravity_solves == n
    # what has no device kernel yet is refused by name
    ka = backends[1]
    star = Simulation(n=(8, 8, 8), particles=(MassiveStar(),))
    @test_throws r"supernova feedback" Honghu.on_backend(star, ka)
end

# Gas at P = 1 (Jeans stable, rho_J = 50) with three sinks whose zones overlap, one of
# them beside a cell above the Jeans density that accretion clamps, and two peaks
# outside every zone, at a tie, which form one sink.
function _sink_portable(; bc=Periodic(), mhd=false, sink=Sink())
    sim = Simulation(; n=(16, 16, 16), boundaries=Boundaries(bc), mhd, reconstruction=PLM(),
                     riemann=mhd ? HLLD() : HLLC(),
                     gravity=SelfGravity(G=1.0, reltol=1e-11, abstol=0.0), particles=(sink,))
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.3)^2 + (y - 0.3)^2 + (z - 0.3)^2
        hot = (abs(x - 0.71875) < 0.04 && abs(y - 0.71875) < 0.04 && 0.65 < z < 0.75)
        merge((rho=hot ? 400.0 : 1.0 + 80exp(-r2 / 0.002), vx=0.2, vy=-0.1, p=1.0),
              mhd ? (bx=0.5, by=0.2, bz=0.0) : (;))
    end
    add_particles!(sim, :sink; x=[0.27, 0.33, 0.30], y=[0.30, 0.29, 0.36], z=[0.3, 0.31, 0.27],
                   mass=[0.05, 0.02, 0.0], vx=[0.0, 0.3, -0.2], vy=0.1)
    return sim
end

@testset "sinks on the device path" begin
    backends = [Honghu.KABackend(KernelAbstractions.CPU()),
                Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2),
                                 sweep_workgroupsize=((8, 2, 1), (2, 4, 2), (2, 2, 4)))]
    makers = [
        "periodic" => () -> _sink_portable(),
        "outflow, MHD" => () -> _sink_portable(; bc=Outflow(), mhd=true),
        "uniform kernel" => () -> _sink_portable(; sink=Sink(kernel=:uniform)),
    ]
    # The device adds the requests of overlapping zones atomically, in an order of its
    # own, and sums over each zone by its own reduction: the gas and the sinks agree
    # to round-off, and the potential solved for them to the solver's tolerance.
    comps = (:x, :y, :z, :vx, :vy, :vz, :mass, :mdot, :Lx, :Ly, :Lz)
    sclose(a, b) = length(a) == length(b) &&
                   all(c -> isapprox(getproperty(b, c), getproperty(a, c); rtol=1e-10, atol=1e-14),
                       comps)
    total(s) = (h = Honghu.on_backend(s, Honghu.CPUThreads()); g = h.grid;
                sum(big, @view h.U[1, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]]) *
                prod(g.dx) + sum(big, h.particles.sink.mass))
    for (name, mk) in makers, be in backends
        a = mk()
        b = Honghu.on_backend(mk(), be)
        m0 = total(b)
        for _ in 1:3
            dt = Honghu.timestep(a)
            step!(a, dt)
            step!(b, dt)
        end
        @test b.diag.sinks_formed == a.diag.sinks_formed == 1
        @test isapprox(b.diag.mass_accreted, a.diag.mass_accreted; rtol=1e-10)
        ok = _close(a.U, b.U) && sclose(a.particles.sink, b.particles.sink)
        ok || @info "sinks: on_backend differs from CPUThreads" name maximum(abs, a.U .- b.U)
        @test ok
        # gas plus sinks keep their mass on the device path (all boundaries are closed
        # to mass but the outflow, whose loss the step does not count here)
        name == "outflow, MHD" || @test abs(total(b) - m0) / m0 < 1e-14
        # the buffers are clear between steps
        @test all(iszero, b.sw.rate) && all(iszero, b.sw.count) && !any(b.sw.flag)
        # and back: the host copy continues the run as the CPU one does
        c = Honghu.on_backend(b, Honghu.CPUThreads())
        @test c.U == b.U && c.particles.sink.mass == b.particles.sink.mass
        @test c.sw isa Honghu.SinkWorkspace{Float64,Array{Float64,3}}
        dt = Honghu.timestep(a)
        step!(a, dt)
        step!(c, dt)
        @test _close(a.U, c.U) && sclose(a.particles.sink, c.particles.sink)
    end
end
