# The device path of the hydro sweep, checked without a device: the same
# simulations, once with the default `CPUThreads` backend and once with their
# sweeps launched as KernelAbstractions kernels on KA's own CPU backend. The cell
# kernels and their arithmetic are the same, so the answer must be the same to
# the bit. `test/gpu/gpu_sweep.jl` runs the same kernels on a CUDA GPU.

# KernelAbstractions comes from `test/ka`, which `runtests.jl` puts on the load
# path; set it up with `julia --project=test/ka -e 'using Pkg; Pkg.resolve();
# Pkg.instantiate()'`, and again when `test/ka/Project.toml` changes.
using KernelAbstractions: KernelAbstractions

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

# The Boris corrections on the device path: the inertia of the step (a cell kernel over the
# ghosts too), the two-inertia solvers, the stage update in the Boris variables and the
# step's bound (a max, the same in any order), on a low-beta blast where `rho_A > 0` in most
# cells. A user's source runs only with the backend swapped on the host arrays (`on_backend`
# refuses `strang_sources`), which checks its Boris kernel too.
# a blast in the x-z plane, the middle direction inactive
function _boris_xz_blast()
    sim = Simulation(; n=(12, 1, 10), mhd=true, boris=GlobalBoris(0.2), boundaries=Boundaries(Outflow()))
    set_initial_conditions!(sim; vector_potential=(x, y, z) -> (0.0, 0.1sinpi(2x) * cospi(2z), 0.0)) do x, y, z
        r2 = (x - 0.4)^2 + (z - 0.6)^2
        (rho=1.0 + 0.3x, vx=0.2, vz=-0.1, p=r2 < 0.04 ? 10.0 : 0.1, bx=0.5, bz=0.2)
    end
    return sim
end

# a uniform push along x, as a user's source
function _boris_push_x!(sim, t, dt, order)
    sim.U[Honghu.IMX, :, :, :] .+= dt .* sim.U[Honghu.IRHO, :, :, :]
    return nothing
end

@testset "Boris corrections on the KernelAbstractions backend equal CPUThreads" begin
    P = Honghu.Problems
    makers = [
        "outflow blast GlobalBoris HLLD" => () -> _mhd_outflow_blast(; boris=GlobalBoris(0.2)),
        "outflow blast AdaptiveBoris HLLD PPM" => () -> _mhd_outflow_blast(; boris=AdaptiveBoris(0.2), reconstruction=PPM()),
        "outflow blast RempelBoris LLFMHD" => () -> _mhd_outflow_blast(; boris=RempelBoris(0.2), riemann=LLFMHD()),
        "outflow blast AdaptiveBoris HLLMHD eint" => () -> _mhd_outflow_blast(; boris=AdaptiveBoris(0.2), riemann=HLLMHD(),
                                                                         reconstruction=PLM(), reconstruct_eint=true),
        "outflow blast AdaptiveBoris SSPRK3" => () -> _mhd_outflow_blast(; boris=AdaptiveBoris(0.2), integrator=SSPRK3()),
        "orszag-tang 2D AdaptiveBoris" => () -> P.orszag_tang(; n=16, boris=AdaptiveBoris(0.5))[1],
        "x-z blast GlobalBoris, y inactive" => () -> _boris_xz_blast(),
        "brio-wu 1D AdaptiveBoris" => () -> P.brio_wu(; n=64, boris=AdaptiveBoris(0.5))[1],
    ]
    backends = [Honghu.KABackend(KernelAbstractions.CPU()),
                Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2),
                                 sweep_workgroupsize=((8, 2, 1), (2, 4, 2), (2, 2, 4)))]
    for (name, mk) in makers
        for be in backends
            a = mk()
            b = Honghu.on_backend(mk(), be)
            for _ in 1:3
                dt = Honghu.timestep(a)
                @test Honghu.timestep(b) == dt
                step!(a, dt)
                step!(b, dt)
            end
            # the correction is at work, and its inertia is the CPU's to the bit
            @test maximum(a.mw.rhoA) > 0
            @test Array(b.mw.rhoA) == a.mw.rhoA
            c = Honghu.on_backend(b, Honghu.CPUThreads())
            ok = c.U == a.U && all(d -> c.B[d] == a.B[d], 1:3)
            ok || @info "Boris: on_backend differs from CPUThreads" name maximum(abs, c.U .- a.U)
            @test ok
            @test nrepaired(b) == nrepaired(a)
            # and back: the host copy continues the run as the CPU one does
            step!(a)
            step!(c)
            @test c.U == a.U && all(d -> c.B[d] == a.B[d], 1:3) && c.mw.rhoA == a.mw.rhoA
        end
    end
    # a user's source with a correction, its impulse on (rho + rho_A) u as a cell kernel
    a, b = _mhd_outflow_blast(; boris=AdaptiveBoris(0.2), strang_sources=_boris_push_x!),
           _mhd_outflow_blast(; boris=AdaptiveBoris(0.2), strang_sources=_boris_push_x!)
    b.hw.backend = backends[2]
    for _ in 1:3
        dt = Honghu.timestep(a)
        @test Honghu.timestep(b) == dt
        step!(a, dt)
        step!(b, dt)
    end
    @test a.U == b.U && all(d -> a.B[d] == b.B[d], 1:3)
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
