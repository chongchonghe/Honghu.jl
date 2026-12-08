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
        "MHD" => () -> P.brio_wu(; n=32)[1],
        "mass scalars" => _portable_blast,
        "flattening" => () -> P.sedov_blast(; n=8, flattening=true)[1],
    ]
        @test_throws ArgumentError Honghu.on_backend(mk(), ka)
    end
end
