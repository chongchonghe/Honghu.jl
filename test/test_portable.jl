# The device path of the hydro sweep, checked without a device: the same
# simulations, once with the default `CPUThreads` backend and once with their
# sweeps launched as KernelAbstractions kernels on KA's own CPU backend. The cell
# kernels and their arithmetic are the same, so the answer must be the same to
# the bit. `test/gpu/gpu_sweep.jl` runs the same kernels on a CUDA GPU.

# KernelAbstractions comes from `test/ka`, which `runtests.jl` puts on the load
# path; set it up with `julia --project=test/ka -e 'using Pkg; Pkg.resolve();
# Pkg.instantiate()'`, and again when `test/ka/Project.toml` changes.
import FFTW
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

# Mass scalars with every held boundary and a user source of one cell: an inflow held
# at a constant state on the low x face (`Fixed`), a state of position and time on the
# y faces (`FunctionBC`), outflow on the high x face and reflecting walls along z, and
# a `CellSource` that kicks the gas along -z and decays the first scalar.
_held_y(x, y, z, t) = (1.0 + 0.1x, 0.0, 0.2 * (1 + t), 0.0, 1.5 + 0.02 * (1 + t)^2 / (1.0 + 0.1x),
                       0.3 * (1.0 + 0.1x), 0.7 * (1.0 + 0.1x))
_kick_decay(u, x, y, z, t, dt, order) = (u[1], u[2], u[3], u[4] - u[1] * dt,
                                         u[5] - u[4] * dt + u[1] * dt^2 / 2,
                                         u[6] * (order == SourceForward ? 1 - dt : 1 - 2dt), u[7])
# Every face held: a constant inflow on the low x face and a state of position and time
# on the five others.
_held_all(x, y, z, t) = (1.0 + 0.1y, 0.1 * (1 + t), 0.0, -0.05z, 1.5 + (0.01 * (1 + t)^2 +
                         0.0025 * z^2) / (2 * (1.0 + 0.1y)), 0.2, 0.8 * (1.0 + 0.1y))
function _held_blast(; recon=PLM(), source=CellSource(_kick_decay), n=(12, 10, 8),
                     riemann=HLLC(), all_held=false, dual_energy=nothing)
    inflow = Fixed((1.0, 0.5, 0.0, 0.0, 1.5 + 0.125, 0.9, 0.1))
    held = FunctionBC(all_held ? _held_all : _held_y)
    b = all_held ? Boundaries((inflow, held), (held, held), (held, held)) :
        Boundaries((inflow, Outflow()), (held, held), (Reflecting(), Reflecting()))
    sim = Simulation(; n, nscalars=2, boundaries=b, reconstruction=recon, riemann, dual_energy,
                     strang_sources=source)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2
        (rho=1.0 + 0.2y, vx=0.2, p=r2 < 0.04 ? 10.0 : 0.6, X=(r2 < 0.04 ? 1.0 : 0.0, 0.5))
    end
    return sim
end

# Cold gas stirred in a strong oblique field, where the entropy gives the internal energy.
function _cold_mhd(; kw...)
    sim = Simulation(; n=(12, 10, 8), boundaries=Boundaries(Periodic()), mhd=true,
                     dual_energy=DualEnergy(), kw...)
    set_initial_conditions!(sim) do x, y, z
        (rho=1.0 + 0.2sinpi(2z), vx=sinpi(2y), vy=0.5sinpi(2x), vz=0.3, p=1e-6, bx=1.0, by=0.5, bz=0.2)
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
        "held boundaries, a cell source" => () -> _held_blast(),
        "plm" => () -> P.sedov_blast(; n=16, reconstruction=PLM())[1],
        "flattening" => () -> P.sedov_blast(; n=20, flattening=true)[1],
        # the fused sweep flattens the scalar rows as the CPU's pass does
        "scalars flattening" => () -> _portable_blast(; reconstruction=PLM(), flattening=true),
        # cells on both sides of the threshold, with the scalars. The entropy's `exp` and `log`
        # are POCL's on this backend, whose last bits differ for some 7% of arguments, by
        # up to 1.1e-15, so these are compared to 1e-12 (measured 3e-17: few cells take `E` from it)
        "dual energy" => () -> _portable_blast(; dual_energy=DualEnergy(eta=0.1)),
        "dual energy, held boundaries" => () -> _held_blast(; dual_energy=DualEnergy(eta=0.1)),
        "dual energy, MHD" => () -> _cold_mhd(),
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
        ok = startswith(name, "dual energy") ? isapprox(a.U, b.U; rtol=1e-12) : a.U == b.U
        ok || @info "KernelAbstractions and CPUThreads differ" name maximum(abs, a.U .- b.U)
        @test ok
    end
end

# A whole simulation moved to the device path with `on_backend`: every pass of the
# step (ghosts, floors, conversion, the fused fluxes and update, the time step) runs
# as a KernelAbstractions kernel on KA's CPU backend, and must give the bits of
# `CPUThreads`, whatever the workgroup boxes. `test/amdgpu/sedov_gpu.jl` runs it on
# an AMD GPU.
function _reflecting_blast(; kw...)
    sim = Simulation(; n=(12, 10, 8), boundaries=Boundaries(Reflecting()), reconstruction=PLM(), kw...)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.3)^2 + (y - 0.6)^2 + (z - 0.5)^2
        (rho=1.0 + x, vx=0.3, vy=-0.2, p=r2 < 0.04 ? 10.0 : 0.1)
    end
    return sim
end

# a 2D blast whose shock the flattening acts on, with outflow boundaries
function _blast_2d()
    sim = Simulation(; n=(24, 20, 1), boundaries=Boundaries(Outflow()), flattening=true)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.45)^2 + (y - 0.55)^2
        (rho=1.0 + 0.2y, vx=0.1, p=r2 < 0.03 ? 10.0 : 0.1)
    end
    return sim
end

# A blast in CGS units with the cooling table's temperature (`TabulatedEOS`): a hot sphere
# of 1e7 K in gas of 1e4 K at 1e-24 g cm^-3, in a box 10 pc across, set by temperature so
# that the table's inverse sets the energies. Its device form carries the table as a device
# array. With `mhd = true`, a field of plasma beta about 1 in the ambient gas.
const _TABLE_EOS = TabulatedEOS()
function _tabulated_blast(; mhd=false, eos=_TABLE_EOS, kw...)
    L = 10 * Honghu.CGS.parsec
    sim = Simulation(; n=(12, 10, 8), xhi=(L, L, L), eos, mhd, kw...)
    ic = (x, y, z) -> begin
        r2 = (x - 0.4L)^2 + (y - 0.5L)^2 + (z - 0.6L)^2
        (rho=1e-24 * (1 + x / L), vx=1e5, T=r2 < (0.2L)^2 ? 1e7 : 1e4)
    end
    if mhd
        set_initial_conditions!(ic, sim; vector_potential=(x, y, z) -> (0.0, 0.0, 2e-6 * y))
    else
        set_initial_conditions!(ic, sim)
    end
    return sim
end

# An EOS that a device kernel cannot take: a gamma-law gas whose gamma sits in a host
# array, with no `_map_tables` method to move it.
struct _HostOnlyEOS <: Honghu.AbstractEOS
    gamma::Vector{Float64}
end
Honghu.pressure(e::_HostOnlyEOS, rho, eint) = (e.gamma[1] - 1) * eint
Honghu.internal_energy(e::_HostOnlyEOS, rho, p) = p / (e.gamma[1] - 1)
Honghu.soundspeed(e::_HostOnlyEOS, rho, p) = sqrt(e.gamma[1] * p / rho)
Honghu.adiabatic_index(e::_HostOnlyEOS) = e.gamma[1]
# One that moves its table but keeps a host field, a `String`, as a table's `source`.
struct _NamedTableEOS{M} <: Honghu.AbstractEOS
    lgT::M
    source::String
end
Honghu._map_tables(f, e::_NamedTableEOS) = _NamedTableEOS(f(e.lgT), e.source)
# One that keeps such a field on the host and hands kernels a form without it.
struct _SourcedEOS{M,S} <: Honghu.AbstractEOS
    lgT::M
    source::S
end
Honghu._map_tables(f, e::_SourcedEOS) = _SourcedEOS(f(e.lgT), e.source)
Honghu._kernel_form(e::_SourcedEOS) = _SourcedEOS(e.lgT, nothing)

# The table read inside a kernel: the temperature of the cell and the energy it inverts to.
@inline function _table_lookup_cell!(i, j, k, Tout, eout, rho, e, eos)
    @inbounds begin
        r = rho[i, j, k]
        T = Honghu.temperature(eos, r, r * e[i, j, k])
        Tout[i, j, k] = T
        eout[i, j, k] = Honghu.eint_from_temperature(eos, r, T)
    end
    return nothing
end

# A cooling law that holds a host array and has no `_map_tables`: refused on a device.
struct _HostOnlyCooling <: Honghu.AbstractCoolingFunction
    Lambda::Vector{Float64}
end
Honghu.net_heating_rate(f::_HostOnlyCooling, eos, rho, eint) = -f.Lambda[1] * rho^2
Honghu.hydrogen_mass_fraction(::_HostOnlyCooling) = 0.7

# One that moves its table but keeps its file name, a `String`, with no `_kernel_form` to
# drop it: refused on a device, as `_NamedTableEOS` is.
struct _NamedTableCooling{M} <: Honghu.AbstractCoolingFunction
    rate::M
    source::String
end
Honghu._map_tables(f, c::_NamedTableCooling) = _NamedTableCooling(f(c.rate), c.source)
Honghu.net_heating_rate(f::_NamedTableCooling, eos, rho, eint) = -f.rate[1, 1] * rho^2
Honghu.hydrogen_mass_fraction(::_NamedTableCooling) = 0.7

# The same blast cooling (`cooling_step!` as a cell kernel): the table's law integrated
# exactly with the table's temperature, the same by the Heun-Euler pair with a uniform
# heating, and a power law with an ideal gas. The hot sphere cools by about a tenth of
# its energy in a step, through several pieces of the table per cell.
const _COOL_LAW = ResampledCooling()
_cooling_blast(; kw...) = _tabulated_blast(; cooling=Cooling(_COOL_LAW), kw...)
_heun_blast(; kw...) = _tabulated_blast(; cooling=Cooling(_COOL_LAW; solver=HeunEulerCooling(),
                                                          heating_rate=1e-26), kw...)
_power_law_blast() =
    _tabulated_blast(; eos=IdealGas(; gamma=5 / 3, cv=cv_from_mu(0.6, 5 / 3)),
                     cooling=Cooling(PowerLawCooling(; Lambda0=1e-22, T0=1e6, alpha=0.5)))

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
    # held faces, at a time other than zero, with mass scalars
    sim = _held_blast(; recon=PPM())
    g = sim.grid
    A = rand(Honghu.nhydrovars(sim), g.dims...)
    Honghu.fill_ghosts!(A, sim.boundaries, g, 0.3; momentum_blocks=1)
    for be in (Honghu.CPUSerial(), Honghu.KABackend(KernelAbstractions.CPU()))
        B = rand(size(A)...)
        B[:, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]] .=
            A[:, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]]
        Honghu.fill_ghosts!(B, sim.boundaries, g, 0.3; momentum_blocks=1, backend=be)
        @test B == A
        # a state of the wrong length is reported on the host, before the launch
        @test_throws DimensionMismatch Honghu.fill_ghosts!(B[1:5, :, :, :], sim.boundaries, g;
                                                           momentum_blocks=1, backend=be)
    end
end

# The scalar floors as a cell kernel: the same numbers as clipping each scalar in place
# and then scaling the cell to `rho`, which is what the threaded loop it replaced did.
@testset "scalar floors as a cell kernel" begin
    sim = Simulation(; n=(9, 7, 5), nscalars=3)
    g = sim.grid
    U = randn(size(sim.U)...)
    U[Honghu.IRHO, :, :, :] .= abs.(U[Honghu.IRHO, :, :, :])
    U[Honghu.scalar_index(2), 3, 3, 3] = NaN
    for renormalise in (false, true)
        ref = copy(U)
        nref = 0
        for k in axes(ref, 4), j in axes(ref, 3), i in axes(ref, 2)
            bad = false
            for s in 1:3
                q = Honghu.scalar_index(s)
                ref[q, i, j, k] >= 0 || (ref[q, i, j, k] = 0.0; bad = true)
            end
            nref += bad
            renormalise || continue
            tot = 0.0
            for s in 1:3
                tot += ref[Honghu.scalar_index(s), i, j, k]
            end
            rho = ref[Honghu.IRHO, i, j, k]
            if tot > 0 && rho > 0 && tot != rho
                for s in 1:3
                    ref[Honghu.scalar_index(s), i, j, k] *= rho / tot
                end
            end
        end
        for be in (Honghu.CPUThreads(), Honghu.CPUSerial(), Honghu.KABackend(KernelAbstractions.CPU()))
            V = copy(U)
            @test Honghu.enforce_scalar_floors!(V, g, 3, renormalise; backend=be) == nref
            @test isequal(V, ref)
        end
    end
    # ... and fused with the gas floors and the conversion, as a device's right-hand side
    # runs them: cells reset by the density floor, energies floored, scalars clipped
    U[Honghu.IRHO, 2:3, 2, 2] .= (-1.0, NaN)
    U[Honghu.IEGAS, :, :, :] .= abs.(U[Honghu.IEGAS, :, :, :]) .- 0.5
    for renormalise in (false, true), be in (Honghu.CPUThreads(), Honghu.KABackend(KernelAbstractions.CPU()))
        A, B = copy(U), copy(U)
        pa, pb = zero(U), zero(U)
        nh = Honghu.enforce_floors!(A, sim.eos, g, sim.floors, 3)
        ns = Honghu.enforce_scalar_floors!(A, g, 3, renormalise)
        Honghu.cons2prim!(pa, A, sim.eos, g, 3)
        @test Honghu._floor_cons2prim!(pb, B, sim.eos, g, sim.floors, nothing, be, 3, renormalise) == (nh, ns)
        @test nh > 0 && ns > 0
        @test isequal(B, A) && isequal(pb, pa)
    end
end

struct _HostOnlyBC <: Honghu.BoundaryCondition end
_array_bc_sim(v) = Simulation(; n=8, boundaries=Boundaries(FunctionBC((x, y, z, t) -> Tuple(v))))
Honghu.fill_face!(A, ::_HostOnlyBC, g, dir, side, t) = Honghu.fill_face!(A, Outflow(), g, dir, side, t)

# Self-gravity in a periodic magnetised box with an AdaptiveBoris correction at work (v_A
# about 0.7 in the ambient gas, above c_B0 = 0.2). Its z-faces have Bz = 0, where one
# Alfven root of the two-inertia HLLD is S_M itself: the case that once rounded a face from
# HLLD to HLL and moved the state by 2e-2 for an ulp of difference in the kick.
function _boris_gravity_blast(; kw...)
    sim = Simulation(; n=(12, 10, 8), mhd=true, boris=AdaptiveBoris(0.2), reconstruction=PLM(),
                     boundaries=Boundaries(Periodic()),
                     gravity=SelfGravity(G=1.0, reltol=1e-11, abstol=0.0, solver=:multigrid), kw...)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.6)^2 + (z - 0.5)^2
        (rho=1.0 + 4exp(-r2 / 0.02), vx=0.1, p=r2 < 0.02 ? 2.0 : 0.5, bx=0.7, by=0.2)
    end
    return sim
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
        # shock flattening, its coefficients computed and applied by the fused sweep
        "sedov PPM flattening" => () -> P.sedov_blast(; n=16, flattening=true)[1],
        "sedov PLM flattening" => () -> P.sedov_blast(; n=16, reconstruction=PLM(), flattening=true)[1],
        "reflecting flattening" => () -> _reflecting_blast(; flattening=true),
        "2D blast flattening" => _blast_2d,
        # ... and of the scalar rows, which the CPU's flattening pass moves with the gas
        "mass scalars, flattening" => () -> _portable_blast(; reconstruction=PLM(), flattening=true),
        "tabulated EOS, CGS" => _tabulated_blast,
        "tabulated EOS, CGS, LLF" => () -> _tabulated_blast(; reconstruction=PLM(), riemann=LLF()),
        "cooling, ExactCooling" => _cooling_blast,
        "cooling, HeunEulerCooling" => _heun_blast,
        "cooling, power law" => _power_law_blast,
        # cooling beside the flattening of the fused sweep
        "cooling, flattening" => () -> _cooling_blast(; flattening=true),
        "mass scalars" => _portable_blast,
        "held boundaries, a cell source, PLM" => _held_blast,
        "held boundaries, a cell source, PPM" => () -> _held_blast(; recon=PPM()),
        "mass scalars, LLF" => () -> _held_blast(; riemann=LLF()),
        "mass scalars, PCM" => () -> _held_blast(; recon=PCM()),
        "every face held" => () -> _held_blast(; all_held=true),
        "held boundaries, 2D" => () -> _held_blast(; n=(12, 10, 1),
                                               source=CellSource((u, x, y, z, t, dt, order) -> u)),
        "dual energy" => () -> _portable_blast(; dual_energy=DualEnergy(eta=0.1)),
        "dual energy, held boundaries" => () -> _held_blast(; dual_energy=DualEnergy(eta=0.1)),
        "dual energy, MHD" => _cold_mhd,
        "dual energy, Boris" => () -> _cold_mhd(; boris=AdaptiveBoris(2.0)),
        # one and three stages take their own way through the arrays of a step
        "dual energy, SSPRK3" => () -> _portable_blast(; dual_energy=DualEnergy(eta=0.1), integrator=SSPRK3()),
        "dual energy, MHD, SSPRK3" => () -> _cold_mhd(; integrator=SSPRK3()),
        "dual energy, MHD, ForwardEuler" => () -> _cold_mhd(; integrator=ForwardEuler(), cfl=0.1),
    ]
    # The power law's `^` is POCL's on KernelAbstractions' CPU backend, not Julia's: `x^0.5`
    # differs from Julia's in the last bit for about 1.7% of arguments. This setup happens
    # to agree to the bit today, but nothing holds it there, and Heun-Euler's accept test
    # can turn a last-bit difference into another substep sequence. So that case is compared
    # to 1e-8 of each variable's scale (far above round-off, far below the pair's reltol of
    # 1e-4), and its substep counts are not compared. The entropy of `DualEnergy` holds an `exp`
    # of a `log` too. Every other case is the CPU's to the bit.
    near(x, y) = all(v -> maximum(abs, view(x, v, :, :, :) .- view(y, v, :, :, :)) <=
                          1e-8 * maximum(abs, view(y, v, :, :, :)), axes(y, 1))
    for (name, mk) in makers, be in backends
        exact = name != "cooling, power law" && !startswith(name, "dual energy")
        same(x, y) = exact ? x == y : near(x, y)
        a = mk()
        b = Honghu.on_backend(mk(), be)
        @test b.hw.backend === be
        for _ in 1:3
            dt = Honghu.timestep(a)
            @test exact ? Honghu.timestep(b) == dt : isapprox(Honghu.timestep(b), dt; rtol=1e-8)
            step!(a, dt)
            step!(b, dt)
        end
        ok = same(b.U, a.U)
        ok || @info "on_backend differs from CPUThreads" name maximum(abs, a.U .- b.U)
        @test ok
        @test nrepaired(b) == nrepaired(a)
        # the cooling's work, reduced on the device
        @test (b.diag.cool_cells, b.diag.cool_failures) == (a.diag.cool_cells, a.diag.cool_failures)
        @test !exact || (b.diag.cool_steps, b.diag.cool_max) == (a.diag.cool_steps, a.diag.cool_max)
        # flattening acted, and the device kept its fused right-hand side
        b.hw.chi === nothing || @test b.hw.chi == a.hw.chi && minimum(a.hw.chi) < 1 && Honghu._fuses_rhs(b)
        # and back: the host copy continues the run as the CPU one does
        c = Honghu.on_backend(b, Honghu.CPUThreads())
        @test c.U == b.U && c.t == b.t && c.step == a.step && same(c.U, a.U)
        dt = Honghu.timestep(a)
        step!(a, dt)
        step!(c, dt)
        @test same(c.U, a.U)
    end
    ka = Honghu.KABackend(KernelAbstractions.CPU())
    for (what, mk) in [
        "an EOS holding a host array" => () -> Simulation(; n=8, eos=_HostOnlyEOS([5 / 3])),
        "a cooling law with a host array" =>
            () -> Simulation(; n=8, cooling=Cooling(_HostOnlyCooling([1e-22]))),
        "a cooling law with a host string" =>
            () -> Simulation(; n=8, cooling=Cooling(_NamedTableCooling(fill(1e-22, 2, 2), "a table"))),
        # a source that loops over the cells on the host, and a boundary with no cell kernel
        "a function source" => () -> _held_blast(; source=(sim, t, dt, order) -> nothing),
        "a user boundary" => () -> Simulation(; n=8, boundaries=Boundaries(_HostOnlyBC())),
        # a function holding an array cannot go to a device
        "a FunctionBC holding an array" => () -> _array_bc_sim([1.0, 0, 0, 0, 1]),
    ]
        @test_throws ArgumentError Honghu.on_backend(mk(), ka)
    end
end

# The device form of a table-holding struct: `on_backend` moves the table and brings it
# back as a host `Array`, and the extension's `Adapt.adapt_structure` converts the table
# with the struct, as a GPU's kernel launch does to a device array. A kernel launched
# through `launch!` reads the moved table as the host reads its own. A struct that is not
# isbits once its tables are moved is not `_device_ready`.
struct _ViewAdaptor end
KernelAbstractions.Adapt.adapt_storage(::_ViewAdaptor, A::Array) = view(A, :, :)

@testset "a tabulated EOS has a device form" begin
    eos = _TABLE_EOS
    a = KernelAbstractions.Adapt.adapt(_ViewAdaptor(), eos)
    @test a isa TabulatedEOS && a.lgT isa SubArray && a.lgT == eos.lgT && a.grid == eos.grid
    @test Honghu.temperature(a, 1e-24, 1e-12) == Honghu.temperature(eos, 1e-24, 1e-12)
    @test Honghu.eint_from_temperature(a, 1e-24, 1e4) == Honghu.eint_from_temperature(eos, 1e-24, 1e4)
    @test KernelAbstractions.Adapt.adapt(_ViewAdaptor(), IdealGas()) === IdealGas()
    sim = _tabulated_blast()
    ka = Honghu.KABackend(KernelAbstractions.CPU())
    b = Honghu.on_backend(sim, ka)
    @test b.eos.lgT == eos.lgT && b.eos.lgT !== eos.lgT   # a copy, made by `to_backend`
    c = Honghu.on_backend(b, Honghu.CPUThreads())
    @test c.eos.lgT isa Matrix{Float64} && c.eos.lgT == eos.lgT
    @test Honghu._device_ready(eos) && Honghu._device_ready(IdealGas())
    @test !Honghu._device_ready(_HostOnlyEOS([1.0]))
    @test !Honghu._device_ready(_NamedTableEOS(eos.lgT, "cooling table"))
    s = _SourcedEOS(eos.lgT, "cooling table")
    @test Honghu._device_ready(s)
    @test Honghu._tables_to(ka, s).source == "cooling table"      # the host keeps it
    k = KernelAbstractions.Adapt.adapt(_ViewAdaptor(), s)           # a kernel does not
    @test k.source === nothing && k.lgT isa SubArray && isbitstype(typeof(Honghu._map_tables(Honghu._isbits_array, k)))

    # densities and specific energies across the table and beyond its edges on both axes
    rho = [10.0^(-36 + 18 * (i - 1) / 11) for i in 1:12, j in 1:10, k in 1:3]
    e = [10.0^(8 + 10 * (j - 1) / 9) * (1 + 0.1k) for i in 1:12, j in 1:10, k in 1:3]
    Tref = [Honghu.temperature(eos, rho[I], rho[I] * e[I]) for I in CartesianIndices(rho)]
    eref = [Honghu.eint_from_temperature(eos, rho[I], Tref[I]) for I in CartesianIndices(rho)]
    for be in (ka, Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2)))
        mv(A) = Honghu.to_backend(be, A)
        T, E = mv(zero(rho)), mv(zero(rho))
        Honghu.launch!(be, (1:12, 1:10, 1:3), _table_lookup_cell!, T, E, mv(rho), mv(e),
                       Honghu._tables_to(be, eos))
        @test Array(T) == Tref && Array(E) == eref
    end
end

# A cooling's table goes the same way, and its file name, a `String` no device kernel can
# take, stays on the host: the kernel's argument has none (`_kernel_form`).
@testset "a cooling table has a device form" begin
    c = Cooling(_COOL_LAW; heating_rate=1e-26)
    for x in (c, c.f)
        a = KernelAbstractions.Adapt.adapt(_ViewAdaptor(), x)
        f = a isa Cooling ? a.f : a
        @test f isa ResampledCooling && f.rate isa SubArray && f.rate == _COOL_LAW.rate
        @test f.source === nothing && f.grid == _COOL_LAW.grid && f.X_H == _COOL_LAW.X_H
    end
    a = KernelAbstractions.Adapt.adapt(_ViewAdaptor(), c)
    @test a.heating_rate == c.heating_rate && a.solver === c.solver
    @test Honghu.net_heating_rate(a.f, _TABLE_EOS, 1e-24, 1e-12) ==
          Honghu.net_heating_rate(c.f, _TABLE_EOS, 1e-24, 1e-12)
    @test Honghu.integrate_cooling(ExactCooling(), a.f, _TABLE_EOS, 1e-24, 0.0, 1e-9, 1e12, 1e-14) ==
          Honghu.integrate_cooling(ExactCooling(), c.f, _TABLE_EOS, 1e-24, 0.0, 1e-9, 1e12, 1e-14)
    sim = _cooling_blast()
    b = Honghu.on_backend(sim, Honghu.KABackend(KernelAbstractions.CPU()))
    @test b.cooling.f.rate == c.f.rate && b.cooling.f.rate !== sim.cooling.f.rate
    @test b.cooling.f.source == c.f.source        # the host keeps the name
    h = Honghu.on_backend(b, Honghu.CPUThreads())
    @test h.cooling.f.rate isa Matrix{Float64} && h.cooling.f.rate == c.f.rate
    @test Honghu._device_ready(c) && Honghu._device_ready(Cooling(PowerLawCooling(; Lambda0=1e-22, alpha=0.5)))
    @test !Honghu._device_ready(Cooling(_HostOnlyCooling([1e-22])))
    @test !Honghu._device_ready(Cooling(_NamedTableCooling(fill(1e-22, 2, 2), "a table")))
end

# Ideal MHD on the device path: the sweeps with their face arrays, the EMFs, the induction
# update, the ghost faces of the field (periodic, and outflow with the normal faces
# integrated outward), the ghost energies, the time step and `divergence_b`. Run once with
# the backend swapped on host arrays, and once moved with `on_backend`, with workgroup boxes.
function _mhd_outflow_blast(; kw...)
    sim = Simulation(; n=(10, 9, 8), mhd=true, boundaries=Boundaries(Outflow()), kw...)
    set_initial_conditions!(sim; vector_potential=(x, y, z) -> (0.1sinpi(2y), 0.05cospi(2z), 0.1sinpi(2x))) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2
        X = ntuple(_ -> r2 < 0.04 ? 0.8 : 0.1, sim.nscalars)
        (rho=1.0 + 0.3x, vx=0.2, vz=-0.1, p=r2 < 0.04 ? 10.0 : 0.1, bx=0.5, by=0.2, X=X)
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
        "outflow blast 3D flattening" => () -> _mhd_outflow_blast(; flattening=true),
        "outflow blast 3D eint PLM flattening" => () -> _mhd_outflow_blast(; reconstruction=PLM(), reconstruct_eint=true,
                                                                           flattening=true),
        "tabulated EOS, CGS, eint" => () -> _tabulated_blast(; mhd=true, reconstruction=PLM(),
                                                             reconstruct_eint=true),
        # the cooling leaves the field's energy alone (`magnetic_energy` in the kernel)
        "cooling, CGS" => () -> _cooling_blast(; mhd=true),
        "cooling, CGS, flattening" => () -> _cooling_blast(; mhd=true, flattening=true),
        # mass scalars take the unfused MHD sweeps on a device (`_fuses_mhd_rhs`)
        "outflow blast 3D, scalars" => () -> _mhd_outflow_blast(; nscalars=2),
        "outflow blast 3D, scalars, flattening" => () -> _mhd_outflow_blast(; nscalars=2, flattening=true),
    ]
    backends = [Honghu.KABackend(KernelAbstractions.CPU()),
                Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2),
                                 sweep_workgroupsize=((8, 2, 1), (2, 4, 2), (2, 2, 4)))]
    # `ExactCooling` calls `log1p` and `expm1`, which are POCL's on KernelAbstractions' CPU
    # backend and differ from Julia's in the last bit for some arguments. At some time steps a
    # cell meets one: the energy of two cells differs in its last bit after a closing half
    # step of the cooling, and the next step carries that to the other variables and the
    # field (1.8e-16 of the energy's scale after three steps). So the two cases with cooling
    # are compared to 1e-12 of each variable's scale, the others to the bit.
    near(x, y) = all(v -> maximum(abs, view(x, v, :, :, :) .- view(y, v, :, :, :)) <=
                          1e-12 * maximum(abs, view(y, v, :, :, :)), axes(y, 1))
    nearb(x, y) = maximum(abs, x .- y) <= 1e-12 * maximum(abs, y)
    for (name, mk) in makers
        exact = !startswith(name, "cooling")
        same(x, y) = exact ? x.U == y.U && all(d -> x.B[d] == y.B[d], 1:3) :
                     near(x.U, y.U) && all(d -> nearb(x.B[d], y.B[d]), 1:3)
        # in units of the largest |b| over a cell: the cooling cases are in CGS, where the
        # divergence itself is of order 1e-24
        same_div(x, y) = exact ? Honghu.divergence_b(x) == Honghu.divergence_b(y) :
                         maximum(abs, Honghu.divergence_b(x) .- Honghu.divergence_b(y)) * minimum(x.grid.dx) <=
                         1e-12 * maximum(b -> maximum(abs, b), x.B.b)
        # the backend swapped on the host arrays: the three-pass sweeps of the CPU
        # path become fused ones off it, so this checks `FaceStates` in the MHD sweep
        a, b = mk(), mk()
        b.hw.backend = backends[1]
        for _ in 1:3
            dt = Honghu.timestep(a)
            step!(a, dt)
            step!(b, dt)
        end
        ok = same(b, a)
        ok || @info "MHD: KernelAbstractions and CPUThreads differ" name maximum(abs, a.U .- b.U)
        @test ok
        @test same_div(b, a)
        for be in backends
            a = mk()
            b = Honghu.on_backend(mk(), be)
            for _ in 1:3
                dt = Honghu.timestep(a)
                @test exact ? Honghu.timestep(b) == dt : isapprox(Honghu.timestep(b), dt; rtol=1e-12)
                step!(a, dt)
                step!(b, dt)
            end
            c = Honghu.on_backend(b, Honghu.CPUThreads())
            # flattening acted, and the device kept its fused right-hand side
            c.hw.chi === nothing || @test (exact ? c.hw.chi == a.hw.chi : c.hw.chi ≈ a.hw.chi) && minimum(a.hw.chi) < 1 &&
                                        Honghu._fuses_mhd_faces(b) && (b.nscalars > 0 || Honghu._fuses_mhd_rhs(b))
            ok = same(c, a)
            ok || @info "MHD: on_backend differs from CPUThreads" name maximum(abs, c.U .- a.U)
            @test ok
            @test nrepaired(b) == nrepaired(a)
            @test same_div(b, a)
            @test maximum(abs, Honghu.divergence_b(b)) < 1e-12
            # and back: the host copy continues the run as the CPU one does
            step!(a)
            step!(c)
            @test same(c, a)
        end
    end
end

# The Boris corrections on the device path: the inertia of the step (a cell kernel over the
# ghosts too), the two-inertia solvers, the stage update in the Boris variables and the
# step's bound (a max, the same in any order), on a low-beta blast where `rho_A > 0` in most
# cells. A user's source runs on the device as a `CellSource`, and as a function only with the
# backend swapped on the host arrays (`on_backend` refuses a function source), which checks
# its Boris kernel too. With mass scalars the stage update goes through the sweeps.
# a blast in the x-z plane, the middle direction inactive
function _boris_xz_blast()
    sim = Simulation(; n=(12, 1, 10), mhd=true, boris=GlobalBoris(0.2), boundaries=Boundaries(Outflow()))
    set_initial_conditions!(sim; vector_potential=(x, y, z) -> (0.0, 0.1sinpi(2x) * cospi(2z), 0.0)) do x, y, z
        r2 = (x - 0.4)^2 + (z - 0.6)^2
        (rho=1.0 + 0.3x, vx=0.2, vz=-0.1, p=r2 < 0.04 ? 10.0 : 0.1, bx=0.5, bz=0.2)
    end
    return sim
end

# a uniform push along x as a cell source: the momentum and the kinetic energy of rho g dt
_boris_cell_push(u, x, y, z, t, dt, order) = (u[1], u[2] + u[1] * dt, u[3], u[4],
                                              u[5] + u[2] * dt + u[1] * dt^2 / 2)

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
        "outflow blast AdaptiveBoris, two mass scalars" => () -> _mhd_outflow_blast(; boris=AdaptiveBoris(0.2), nscalars=2),
        "outflow blast AdaptiveBoris, a CellSource" => () -> _mhd_outflow_blast(; boris=AdaptiveBoris(0.2),
                                                                               strang_sources=CellSource(_boris_cell_push)),
        # shock flattening with a correction, as the paper's light-corona runs use it
        "outflow blast AdaptiveBoris, flattening" => () -> _mhd_outflow_blast(; boris=AdaptiveBoris(0.2), flattening=true,
                                                                              reconstruct_eint=true),
        # a uniform field's kick on (rho + rho_A) u as a cell kernel (no reduction: to the bit)
        "outflow blast AdaptiveBoris, an external field" => () -> _mhd_outflow_blast(; boris=AdaptiveBoris(0.2),
                                                                                     external_gravity=(0.0, -0.5, 0.2)),
        # CGS: v_A = 2e6 cm/s in the ambient gas, above c_B0, so the table's EOS meets rho_A > 0
        "tabulated EOS, CGS, AdaptiveBoris" => () -> _tabulated_blast(; mhd=true, boris=AdaptiveBoris(3e5),
                                                                      reconstruction=PLM()),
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

# Self-gravity and a uniform external field on the device path. The solver's norms and
# the mean of a periodic right-hand side are the device's own reductions (`mapreduce`),
# which on KA's CPU backend add in another order than `CPUThreads`' rows: the potentials
# then agree to the solver's tolerance, not to the bit, so these runs solve to 1e-11 (near
# round-off at 16^3) and compare each variable to 1e-10 of its scale, the potential to
# 1e-9. The external kick alone has no reduction
# and stays bit for bit.
function _gravity_blast(; n=(12, 10, 8), bc=Periodic(), gravity=SelfGravity(G=1.0, reltol=1e-11, abstol=0.0, solver=:multigrid),
                        external_gravity=nothing, reconstruction=PLM(), nscalars=0)
    bcs = bc isa Tuple ? Boundaries(map(b -> (b, b), bc)...) : Boundaries(bc)
    sim = Simulation(; n, boundaries=bcs, reconstruction, gravity, external_gravity, nscalars)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.6)^2 + (z - 0.5)^2
        w = (rho=1.0 + 4exp(-r2 / 0.02), vx=0.1, p=r2 < 0.02 ? 2.0 : 0.5)
        nscalars == 0 ? w : (; w..., X=ntuple(s -> r2 < 0.02 ? 0.7 : 0.2 / s, nscalars))
    end
    return sim
end

_close(a, b; rtol=1e-10) = all(v -> maximum(abs, view(a, v, :, :, :) .- view(b, v, :, :, :)) <=
                                    rtol * maximum(abs, view(a, v, :, :, :)), axes(a, 1))

@testset "self-gravity and an external field on the device path" begin
    P = Honghu.Problems
    tight = SelfGravity(G=1.0, reltol=1e-11, abstol=0.0, solver=:multigrid)
    backends = [Honghu.KABackend(KernelAbstractions.CPU()),
                Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2),
                                 sweep_workgroupsize=((8, 2, 1), (2, 4, 2), (2, 2, 4)))]
    makers = [
        "periodic 3D" => () -> _gravity_blast(),
        # G as `jeans_wave` sets it for kJ/k = 1/2 in 3D, the tolerance tightened, to 1e-10:
        # its small amplitude puts 1e-11 at the round-off floor of the residual
        "jeans wave 3D" => () -> P.jeans_wave(; n=(16, 16, 16), kJ_over_k=0.5, amplitude=1e-2,
                                              gravity=SelfGravity(G=3pi / 4, reltol=1e-10, abstol=0.0, solver=:multigrid))[1],
        "mixed (periodic x)" => () -> _gravity_blast(; bc=(Periodic(), Reflecting(), Reflecting())),
        "isolated 3D" => () -> _gravity_blast(; n=(16, 8, 8), bc=Reflecting()),
        "collapse" => () -> P.spherical_collapse(; n=16, gravity=tight)[1],
        "isolated 2D" => () -> _gravity_blast(; n=(16, 12, 1), bc=Outflow()),
        "isolated 1D" => () -> _gravity_blast(; n=(32, 1, 1), bc=Outflow()),
        "FFT, periodic" => () -> _gravity_blast(; gravity=SelfGravity(G=1.0, solver=:fft)),
        "FFT, mixed" => () -> _gravity_blast(; bc=(Periodic(), Reflecting(), Reflecting()),
                                             gravity=SelfGravity(G=1.0, solver=:fft)),
        "FFT, isolated 3D" => () -> _gravity_blast(; bc=Outflow(), gravity=SelfGravity(G=1.0, solver=:fft)),
        "FFT, isolated 2D" => () -> _gravity_blast(; n=(16, 12, 1), bc=Outflow(),
                                                   gravity=SelfGravity(G=1.0, solver=:fft)),
        # loose enough that a potential is kept over some of the steps
        "auto" => () -> _gravity_blast(; gravity=SelfGravity(G=1.0, solver=:auto, reltol=0.05, abstol=0.0)),
        "self and external" => () -> _gravity_blast(; external_gravity=(0.0, -1.0, 0.5)),
        "external alone" => () -> _gravity_blast(; gravity=nothing, external_gravity=(0.2, -1.0, 0.5)),
        # the kicks write the momenta and the energy only: the scalar rows ride in U untouched
        "self and external, scalars" => () -> _gravity_blast(; external_gravity=(0.0, -1.0, 0.5), nscalars=2),
        "external alone, scalars" => () -> _gravity_blast(; gravity=nothing, external_gravity=(0.2, -1.0, 0.5),
                                                           nscalars=2),
        # the kicks of (rho + rho_A) u with the potential of a device's solve
        "self-gravity, MHD with AdaptiveBoris" => _boris_gravity_blast,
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
        Honghu.has_mhd(a) && (ok &= all(d -> _close(a.B[d], Array(b.B[d])), 1:3))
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
        ((16, 10, 12), (n, dx) -> Honghu.FFTPoisson(n, dx; periodic=(true, true, true))),
        ((16, 10, 12), (n, dx) -> Honghu.FFTPoisson(n, dx; periodic=(true, false, false))),
        ((16, 10, 12), (n, dx) -> Honghu.FFTPoisson(n, dx; periodic=(false, false, false))),
        ((16, 10, 1), (n, dx) -> Honghu.FFTPoisson(n, dx; periodic=(false, false, false))),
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
const _TIGHT_MULTIGRID = SelfGravity(G=1.0, reltol=1e-11, abstol=0.0, solver=:multigrid)
function _particle_blast(; n=(12, 10, 8), bc=Periodic(), np=200, nscalars=0, gravity=_TIGHT_MULTIGRID, kw...)
    bcs = bc isa Tuple ? Boundaries(map(b -> (b, b), bc)...) : Boundaries(bc)
    sim = Simulation(; n, boundaries=bcs, reconstruction=PLM(), nscalars, gravity,
                     particles=(Gravitating(name=:p),), kw...)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.6)^2 + (z - 0.5)^2
        X = nscalars == 0 ? nothing : ntuple(q -> q == 1 ? (r2 < 0.02 ? 0.9 : 0.1) : 0.05, nscalars)
        (rho=1.0 + 4exp(-r2 / 0.02), vx=0.1, p=r2 < 0.02 ? 2.0 : 0.5, X=X)
    end
    return _add_blast_particles!(sim; np)
end

# `np` particles in a box of side `L`: masses up to `0.05M`, speeds of order `V`, and four
# fast ones a thousandth of the box from the x and y faces, moving out.
function _add_blast_particles!(sim; np=200, L=1.0, M=1.0, V=1.0)
    rng = Random.Xoshiro(7)
    x = L .* [rand(rng, np - 4); 0.999; 0.001; 0.5; 0.5]
    y = L .* [rand(rng, np - 4); 0.5; 0.5; 0.999; 0.001]
    z = L .* rand(rng, np)
    vx = V .* [randn(rng, np - 4); 3.0; -3.0; 0.0; 0.0]
    vy = V .* [randn(rng, np - 4); 0.0; 0.0; 3.0; -3.0]
    add_particles!(sim, :p; x, y, z, mass=0.05M .* rand(rng, np), vx, vy, vz=V .* randn(rng, np))
    return sim
end

# The CGS blast of `_tabulated_blast` (`TabulatedEOS`, a periodic box 10 pc across) with
# self-gravity and particles of up to 5% of the box's mass, at 1 km/s.
function _tabulated_particle_blast(; kw...)
    L = 10 * Honghu.CGS.parsec
    sim = _tabulated_blast(; boundaries=Boundaries(Periodic()),
                           gravity=SelfGravity(G=Honghu.CGS.G_grav, reltol=1e-11, abstol=0.0, solver=:multigrid),
                           particles=(Gravitating(name=:p),), kw...)
    return _add_blast_particles!(sim; L, M=1e-24 * L^3, V=1e5)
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
        # the default solver, an FFT for every change of the density with particles
        "periodic, default solver" => () -> _particle_blast(; gravity=SelfGravity(G=1.0)),
        "mixed, default solver" => () -> _particle_blast(; bc=(Periodic(), Reflecting(), Outflow()), gravity=SelfGravity(G=1.0)),
        "isolated, default solver" => () -> _particle_blast(; n=(16, 8, 8), bc=Outflow(), gravity=SelfGravity(G=1.0)),
        # More particles than a workgroup holds (`PARTICLE_WORKGROUP = 64`), so that the
        # KernelAbstractions CPU backend runs several groups and their atomic adds
        # interleave; 1000 makes a deposit redone for nothing miss the density cache.
        "periodic, 1000 particles" => () -> _particle_blast(; np=1000),
        # the scalar rows ride through the device step with the particles' kicks
        "with a mass scalar" => () -> _particle_blast(; nscalars=1),
        # with every other part of the step that runs on a device
        "a CellSource" => () -> _particle_blast(; nscalars=2, strang_sources=CellSource(_kick_decay)),
        "hydro = false" => () -> _particle_blast(; hydro=false),
        "TabulatedEOS, CGS" => () -> _tabulated_particle_blast(),
        "cooling, CGS" => () -> _tabulated_particle_blast(; cooling=Cooling(_COOL_LAW)),
        "MHD with AdaptiveBoris" => () -> _add_blast_particles!(_boris_gravity_blast(; particles=(Gravitating(name=:p),))),
    ]
    # The device deposit adds atomically, in an order of its own: the density, and the
    # potential solved for it, agree to round-off, and the solver's tolerance.
    pclose(a, b) = all(c -> isapprox(getproperty(b, c), getproperty(a, c); rtol=1e-10, atol=1e-13),
                       (:x, :y, :z, :vx, :vy, :vz, :mass))
    for (name, mk) in makers, be in backends
        a = mk()
        b0 = mk()
        b = Honghu.on_backend(b0, be)
        # the copy's particles are its own, on a device and on the CPU alike
        @test b.particles.p.x !== b0.particles.p.x
        @test Honghu.on_backend(b0, Honghu.CPUThreads()).particles.p.x !== b0.particles.p.x
        for _ in 1:4
            dt = Honghu.timestep(a)
            @test isapprox(Honghu.timestep(b), dt; rtol=1e-10)
            step!(a, dt)
            step!(b, dt)
        end
        @test length(b.particles.p) == length(a.particles.p)
        @test b.diag.particles_lost == a.diag.particles_lost
        @test isapprox(b.diag.particle_mass_lost, a.diag.particle_mass_lost; rtol=1e-12)
        @test all(isapprox.(b.diag.particle_momentum_lost, a.diag.particle_momentum_lost; rtol=1e-12, atol=1e-15))
        @test b.diag.gravity_solves == a.diag.gravity_solves
        ok = _close(a.U, b.U) && pclose(a.particles.p, b.particles.p)
        ok || @info "particles: on_backend differs from CPUThreads" name maximum(abs, a.U .- b.U)
        @test ok
        startswith(name, "isolated") && @test a.diag.particles_lost > 0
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
    b = Honghu.on_backend(_particle_blast(; np=1000), backends[1])
    step!(b, 1e-3)
    n = b.diag.gravity_solves
    Honghu.update_potential!(b)
    @test b.diag.gravity_solves == n
    # The deposit is kept while no particle changes, whatever the mesh holds, and replaced
    # once one does: a cell of the mesh set off by 1e-6 stays off, then is deposited again
    # (to round-off: the atomic adds of a new deposit land in an order of their own).
    pm = b.gw.pm
    c = argmax(pm.rhop)
    v0 = pm.rhop[c]
    pm.rhop[c] = v0 * (1 + 1e-6)
    Honghu._deposit_if_moved!(pm, b)
    @test pm.rhop[c] == v0 * (1 + 1e-6)
    b.particles.p.x[1] += 1e-3
    Honghu._deposit_if_moved!(pm, b)
    @test isapprox(pm.rhop[c], v0; rtol=1e-12)
    # what has no device kernel yet is refused by name
    ka = backends[1]
    # held faces (`Fixed`, `FunctionBC`) say nothing of a particle that crosses them: moving
    # particles refuse them on any backend, before a device is involved
    held = Boundaries((Fixed((1.0, 0.5, 0.0, 0.0, 1.625, 0.9, 0.1)), Outflow()),
                      (FunctionBC(_held_y), Outflow()), (Periodic(), Periodic()))
    for bc in (held, Boundaries((Outflow(), Outflow()), (FunctionBC(_held_y), Outflow()), (Periodic(), Periodic())))
        @test_throws r"particles need Periodic, Outflow or Reflecting" Simulation(n=(16, 8, 8), nscalars=2,
            boundaries=bc, gravity=SelfGravity(G=1.0), particles=(Gravitating(),))
    end
end

# Supernova feedback: a 16^3 periodic box of 4 pc cells, uniform or lumpy gas moving at
# `u`, and stars near the middle with their death times in the first step.
function _sn_box(; scheme=SNThermalOrThermalMomentum(), boundaries=Boundaries(Periodic()), mhd=false,
                 u=(2e6, 0.0, -1e6), lumpy=true, xstar=(8.99, 8.5, 8.2), x2=(5.5, 1.5, 13.5), nscalars=0)
    pc, msun = Honghu.CGS.parsec, Honghu.CGS.M_sun
    L = 64pc
    sim = Simulation(; n=(16, 16, 16), xhi=(L, L, L), eos=IdealGas(gamma=5 / 3, cv=cv_from_mu(1.0, 5 / 3)),
                     boundaries, mhd, riemann=mhd ? HLLD() : HLLC(), particles=(MassiveStar(; scheme),), nscalars)
    rho0 = Honghu.CGS.m_u / Honghu._SN_X_H
    p0 = rho0 * Honghu.CGS.k_B * 100 / Honghu.CGS.m_u
    rho(x, y) = lumpy ? rho0 * (1 + 0.5 * sin(5e-19 * x) * cos(7e-19 * y + 1)) : rho0
    if mhd
        set_initial_conditions!((x, y, z) -> (rho=rho(x, y), vx=u[1], vy=u[2], vz=u[3], p=p0, bx=1e-6), sim)
    elseif nscalars > 0
        set_initial_conditions!((x, y, z) -> (rho=rho(x, y), vx=u[1], vy=u[2], vz=u[3], p=p0,
                                              X=(x < 32pc ? 0.9 : 0.2, x < 32pc ? 0.1 : 0.8)), sim)
    else
        set_initial_conditions!((x, y, z) -> (rho=rho(x, y), vx=u[1], vy=u[2], vz=u[3], p=p0), sim)
    end
    # by default the second star's kernel overlaps no other's; `x2` can make them share cells
    add_particles!(sim, :star; x=[xstar[1], x2[1], 2.1] .* 4pc, y=[xstar[2], x2[2], 8.0] .* 4pc,
                   z=[xstar[3], x2[3], 8.0] .* 4pc, mass=[20, 30, 5] .* msun, vx=[1e7, 1e6, 0.0],
                   vy=[-3e6, 0.0, 0.0], vz=[2e6, 0.0, 0.0], death_time=[0.5, 0.5, 1e30])
    return sim
end

@testset "supernova feedback on the device path" begin
    backends = [Honghu.KABackend(KernelAbstractions.CPU()),
                Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2),
                                 sweep_workgroupsize=((8, 2, 1), (2, 4, 2), (2, 2, 4)))]
    vol(s) = Honghu.cellvolume(s.grid)
    tot(s) = map(v -> sum(@view(s.U[v, Honghu.interior_box(s.grid)...])) * vol(s), 1:5)
    makers = [
        "composite" => () -> _sn_box(),
        "composite, no smoothing" => () -> _sn_box(; scheme=SNThermalOrThermalMomentum(smooth_velocity=false)),
        "thermal only" => () -> _sn_box(; scheme=SNThermalOnly()),
        "outflow, near a face" => () -> _sn_box(; boundaries=Boundaries(Outflow()), xstar=(0.5, 8.5, 8.5)),
        "periodic, across a face" => () -> _sn_box(; xstar=(15.6, 8.5, 0.3)),
        # two explosions in one step whose kernels share cells: one buffer, summed, and
        # the mass and momentum conserved as for two apart
        "overlapping pair" => () -> _sn_box(; x2=(10.5, 9.5, 7.5)),
        "MHD" => () -> _sn_box(; mhd=true),
        # the ejecta take the mass fractions of the gas they join (`_sn_scalars!`)
        "mass scalars" => () -> _sn_box(; nscalars=2),
    ]
    for (name, mk) in makers, be in backends
        a = mk()
        b = Honghu.on_backend(mk(), be)
        T0 = tot(a)
        # the deposit alone: the host's arithmetic on the gathered blocks, and the
        # limiter as a kernel over the buffer's cells, so the same to the bit
        Honghu.particle_feedback!(a, 0.0, 1.0)
        Honghu.particle_feedback!(b, 0.0, 1.0)
        @test b.U == a.U
        @test b.diag.supernovae == a.diag.supernovae == 2
        @test (b.diag.sn_mass_lost, b.diag.sn_energy_lost) == (a.diag.sn_mass_lost, a.diag.sn_energy_lost)
        @test all(c -> getproperty(b.particles.star, c) == getproperty(a.particles.star, c),
                  (:mass, :stage, :death_time))
        # test_supernova.jl's invariants on the device form: the mass and energy of
        # two explosions, counted where they fall outside an outflow face
        Mej = 20 * Honghu.CGS.M_sun
        T1 = tot(b)
        @test T1[1] - T0[1] + b.diag.sn_mass_lost ≈ Mej rtol = 1e-10
        name == "outflow, near a face" && @test b.diag.sn_mass_lost > 0
        # heat alone adds E_sn and the ejecta's kinetic energy as they are
        name == "thermal only" &&
            @test T1[5] - T0[5] ≈ 2e51 + 10 * Honghu.CGS.M_sun * (1e14 + 9e12 + 4e12 + 1e12) / 2 rtol = 1e-10
        # and the ejecta's momentum: the radial momenta cancel (1e-12 of P_snr, as there)
        if name != "outflow, near a face"
            pej = 10 * Honghu.CGS.M_sun .* (1e7 + 1e6, -3e6, 2e6)
            for d in 1:3
                @test T1[1+d] - T0[1+d] ≈ pej[d] atol = 1e-12 * 2.8e5 * Honghu.CGS.M_sun * 1e5
            end
        end
        @test nrepaired(b) == 0
        if b.nscalars > 0
            # each scalar grows with the density, so the mass fractions stay where they were
            ir = Honghu.interior_box(b.grid)
            X(s, n) = s.U[5+n, ir...] ./ s.U[1, ir...]
            a0 = mk()
            @test all(n -> isapprox(X(b, n), X(a0, n); rtol=1e-13), 1:2)
        end
        # a step on, with nothing to explode
        dt = Honghu.timestep(a)
        step!(a, dt)
        step!(b, dt)
        @test b.U == a.U
        # and back: the host copy continues the run as the CPU one does, and explodes the
        # third star as the CPU does
        c = Honghu.on_backend(b, Honghu.CPUThreads())
        for s in (a, c)
            s.particles.star.death_time[3] = 0.0
            step!(s, dt)
        end
        @test c.U == a.U && c.diag.supernovae == a.diag.supernovae == 3
    end
    # the target's case, small: a supernova remnant with cooling, shock flattening and
    # self-gravity, its star gravitating. The solver's reductions are the device's, so
    # the state agrees to the solver's tolerance.
    P = Honghu.Problems
    mk() = P.sn_remnant(; n=16, L=64 * Honghu.CGS.parsec, gravitating=true,
                        gravity=SelfGravity(G=Honghu.CGS.G_grav, reltol=1e-11, abstol=0.0, solver=:multigrid))[1]
    a = mk()
    b = Honghu.on_backend(mk(), backends[2])
    @test radial_momentum(b, P.sn_center(b)) == radial_momentum(a, P.sn_center(a))
    for _ in 1:3
        dt = Honghu.timestep(a)
        step!(a, dt)
        step!(b, dt)
    end
    @test _close(a.U, b.U)
    pa = radial_momentum(a, P.sn_center(a))
    @test isapprox(radial_momentum(b, P.sn_center(b)), pa; rtol=1e-10)
    # the device's form of it, a reduction (KA's CPU backend keeps host arrays, so
    # `radial_momentum` itself takes the host's loop): the same sum in another order
    @test isapprox(Honghu._radial_momentum_device(b, P.sn_center(b)), radial_momentum(b, P.sn_center(b));
                   rtol=1e-12)
end

# A driven box for the device-path test: Quokka's at 8^3, or a 2D one with the
# amplitude adjusted from the mass-weighted dispersion.
function _turb_box(case)
    if case === :twod
        s = Simulation(n=(16, 16, 1), boundaries=Boundaries(Periodic()),
                       turbulence=TurbulentDriving(velocity_dispersion=0.2, updates_per_turnover=100,
                                                   dispersion_weighting=:mass))
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.3sinpi(2x), p=1.0), s)
        return s
    elseif case === :boris
        # a field strong enough for an inertia in every cell, so that the kick and the
        # sums it takes the mean from use `rhoA`
        s = Simulation(n=(8, 8, 8), eos=IdealGas(gamma=1.001), boundaries=Boundaries(Periodic()),
                       mhd=true, boris=AdaptiveBoris(0.5),
                       turbulence=TurbulentDriving(velocity_dispersion=0.2, wavenumbers=(2, 3),
                                                   amplitude=0.2, updates_per_turnover=100))
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.5sinpi(2x), p=1 / 1.001, bx=2.0), s)
        return s
    end
    return Honghu.Problems.turbulent_box(n=8, updates_per_turnover=100)[1]
end

@testset "turbulence driving on the device path" begin
    backends = [Honghu.KABackend(KernelAbstractions.CPU()),
                Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2))]
    # 100 patterns per turnover, so that 30 steps see several, the last ones adjusted
    for case in (:hydro, :boris, :twod), be in backends
        a = _turb_box(case)
        b = Honghu.on_backend(_turb_box(case), be)
        for _ in 1:30
            dt = Honghu.timestep(a)
            step!(a, dt)
            step!(b, dt)
        end
        @test a.turbulence.step == b.turbulence.step > 3
        # the pattern is the same arithmetic per cell, but the dispersion and the mean the
        # kick removes are sums in the device's order: the state agrees to round-off
        # compounded over 30 steps (measured 5e-13 of the momentum's scale)
        @test _close(a.U, b.U; rtol=1e-11)
        @test all(isapprox.(a.turbulence.amplitude, b.turbulence.amplitude; rtol=1e-12))
        @test isapprox(Honghu.timestep(a), Honghu.timestep(b); rtol=1e-11)
        case === :boris && @test all(>(0), a.mw.rhoA[1, Honghu.interior_box(a.grid)...])
        # one kick on the device gives the gas no momentum (the mean is the device's sum)
        box = Honghu.interior_box(b.grid)
        mom() = [sum(b.U[v, box...]) for v in (Honghu.IMX, Honghu.IMY, Honghu.IMZ)]
        p0, scale = mom(), sum(abs, b.U[Honghu.IMX, box...])
        U0 = copy(b.U)
        turbulence_step!(b, b.t, 0.01)
        @test b.U != U0
        @test maximum(abs, mom() .- p0) <= 1e-12 * scale
        # and back to the host, which continues the run
        c = Honghu.on_backend(b, Honghu.CPUThreads())
        step!(c, Honghu.timestep(c))
        @test c.turbulence.step >= b.turbulence.step
    end
end

_cell_dependent_length(u, x, y, z, t, dt, order) = x > 0.5 ? u : (u[1], u[2], u[3], u[4])
_throws_on_ones(u, x, y, z, t, dt, order) =
    u[5] > u[1] ? Tuple(collect(u)) : throw(DomainError(u[5], "no internal energy"))

# A `CellSource` is the function source it stands for: the same arithmetic per cell,
# called by the simulation instead of looped over by the user.
function _kick_decay!(sim, t, dt, order)
    g = sim.grid
    for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
        u = ntuple(n -> sim.U[n, i, j, k], 7)
        x, y, z = Honghu.cellcenter(g, i, j, k)
        sim.U[:, i, j, k] .= _kick_decay(u, x, y, z, t, dt, order)
    end
    return nothing
end

_heat_by_t(u, x, y, z, t, dt, order) = Base.setindex(u, u[5] + t, 5)
function _heat_by_t!(sim, t, dt, order)
    g = sim.grid
    sim.U[5, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]] .+= t
    return nothing
end

@testset "a CellSource is the function source it stands for" begin
    a = _held_blast(; source=_kick_decay!)
    b = _held_blast()
    for _ in 1:3
        dt = Honghu.timestep(a)
        step!(a, dt)
        step!(b, dt)
    end
    @test a.U == b.U
    # a function of the wrong length is caught when the simulation is built
    @test_throws DimensionMismatch Simulation(; n=8, strang_sources=CellSource((u, x, y, z, t, dt, order) -> (u..., 0.0)))
    @test_throws DimensionMismatch Simulation(; n=8, strang_sources=CellSource((u, x, y, z, t, dt, order) -> (u[1], u[2], u[3], u[4])))
    # ... also where inference does not give the length
    @test_throws DimensionMismatch Simulation(; n=8, strang_sources=CellSource((u, x, y, z, t, dt, order) -> Tuple(collect(u)[1:4])))
    # a length that depends on the cell (a Union of tuple types) is refused
    @test_throws ArgumentError Simulation(; n=8, strang_sources=CellSource(_cell_dependent_length))
    # where inference does not give the length and `f` throws on a state of ones, the
    # check says so rather than passing the error on
    err = try
        Simulation(; n=8, strang_sources=CellSource(_throws_on_ones))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("could not be checked", err.msg)
    # the times it is given are the function form's (the step's start before the advance,
    # its end after it: the trapezoid rule); a source that heats by `t` tells them apart
    c = _held_blast(; source=CellSource(_heat_by_t))
    d = _held_blast(; source=_heat_by_t!)
    times = Float64[]
    e = _held_blast(; source=(sim, t, dt, order) -> push!(times, t))
    for s in (c, d, e)
        s.t = 0.25
        step!(s, 0.5e-3)
    end
    @test c.U == d.U
    @test times == [0.25, 0.25 + 0.5e-3]
end

# Gas at P = 1 (Jeans stable, rho_J = 50) with three sinks whose zones overlap, one of
# them beside a cell above the Jeans density that accretion clamps, and two peaks
# outside every zone, at a tie, which form one sink. The mass scalars leave with the
# gas, at fixed mass fraction.
function _sink_portable(; bc=Periodic(), mhd=false, sink=Sink(), nscalars=0, gravity=_TIGHT_MULTIGRID)
    sim = Simulation(; n=(16, 16, 16), boundaries=Boundaries(bc), mhd, nscalars,
                     reconstruction=PLM(), riemann=mhd ? HLLD() : HLLC(),
                     gravity, particles=(sink,))
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.3)^2 + (y - 0.3)^2 + (z - 0.3)^2
        hot = (abs(x - 0.71875) < 0.04 && abs(y - 0.71875) < 0.04 && 0.65 < z < 0.75)
        merge((rho=hot ? 400.0 : 1.0 + 80exp(-r2 / 0.002), vx=0.2, vy=-0.1, p=1.0),
              mhd ? (bx=0.5, by=0.2, bz=0.0) : (;),
              nscalars > 0 ? (X=(0.3 + 0.4 * (x > 0.5),),) : (;))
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
        "mass scalar" => () -> _sink_portable(; nscalars=1),
        "periodic, default solver" => () -> _sink_portable(; gravity=SelfGravity(G=1.0)),
        "outflow, default solver" => () -> _sink_portable(; bc=Outflow(), gravity=SelfGravity(G=1.0)),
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
        startswith(name, "outflow") || @test abs(total(b) - m0) / m0 < 1e-14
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

# Cold gas at the density floor, Jeans unstable and tied with its neighbours but with no
# mass above what it would keep (rho <= rho_keep), so the scan flags none of it (on a
# device a flag costs a copy to the host); two peaks that form two sinks in one step,
# and a sink in warm gas whose zone wraps the periodic faces at a corner of the box.
function _sink_formation_portable()
    sim = Simulation(; n=(16, 16, 16), boundaries=Boundaries(Periodic()),
                     floors=Floors(rho=1e-3, pressure=1e-12),
                     gravity=SelfGravity(G=1.0), particles=(Sink(),))
    set_initial_conditions!(sim) do x, y, z
        peak(x0, y0, z0) = max(abs(x - x0), abs(y - y0), abs(z - z0)) < 1 / 32
        # warm gas, Jeans stable, about the sink across the faces
        d(u, u0) = (r = abs(u - u0); min(r, 1 - r))
        near = d(x, 0.02)^2 + d(y, 0.03)^2 + d(z, 0.98)^2 < 0.04
        rho = peak(0.53125, 0.40625, 0.65625) ? 5.0 : peak(0.21875, 0.78125, 0.40625) ? 3.0 :
              near ? 0.5 : 1e-3
        (rho=rho, vx=0.1, vy=-0.05, p=near ? 1.0 : 1e-10)
    end
    add_particles!(sim, :sink; x=0.02, y=0.03, z=0.98, mass=0.01, vx=0.1)
    return sim
end

@testset "sink formation and periodic zones on the device path" begin
    for be in (Honghu.KABackend(KernelAbstractions.CPU()),
               Honghu.KABackend(KernelAbstractions.CPU(); workgroupsize=(4, 2, 2)))
        a = _sink_formation_portable()
        b = Honghu.on_backend(_sink_formation_portable(), be)
        for _ in 1:2
            Honghu.sink_step!(a, 1e-2)
            Honghu.sink_step!(b, 1e-2)
        end
        @test a.diag.sinks_formed == b.diag.sinks_formed == 2
        # the scan of the floor gas flags only the peaks
        @test Honghu.launch_reduce(+, 0, be, Honghu.interior_box(b.grid), Honghu._sink_candidate_cell,
                                   b.sw.flag, b.sw.count, b.U, b.B, b.eos, b.grid, 1.0,
                                   maximum(b.grid.dx), 3, b.sw.periodic, b.floors.rho) == 0
        b.sw.flag .= false
        @test length(b.particles.sink) == 3
        @test isapprox(b.diag.mass_accreted, a.diag.mass_accreted; rtol=1e-10)
        @test a.diag.mass_accreted > 0
        @test _close(a.U, b.U)
        for c in (:x, :y, :z, :vx, :vy, :vz, :mass, :Lx, :Ly, :Lz)
            @test isapprox(getproperty(b.particles.sink, c), getproperty(a.particles.sink, c);
                           rtol=1e-10, atol=1e-14)
        end
        @test all(iszero, b.sw.rate) && all(iszero, b.sw.count) && !any(b.sw.flag)
    end
end

# What reads or sets the state besides a step, on a simulation moved to the device path.
# KernelAbstractions' CPU backend keeps host arrays, so this holds the kernels and the
# round trips; `test/amdgpu/diagnostics_gpu.jl` runs the same on a GPU, where an element
# read of a device array throws.
@testset "diagnostics, output and initial conditions on the device path" begin
    be = Honghu.KABackend(KernelAbstractions.CPU())
    init(x, y, z) = (rho=1 + 0.3x, vx=0.2, p=1 + y, bx=1.0, by=0.3, X=(x, 1 - x))
    function mk()
        sim = Simulation(; n=(8, 8, 8), mhd=true, nscalars=2, boundaries=Boundaries(Periodic()),
                         gravity=SelfGravity(G=1.0), particles=(Gravitating(),))
        set_initial_conditions!(init, sim)
        add_particles!(sim, :gravitating; x=[0.3, 0.7], y=0.4, z=0.5, mass=0.1, vx=0.1)
        return sim
    end
    a = mk()
    step!(a)
    b = Honghu.on_backend(a, be)
    for v in available_fields(a)
        @test field(b, v)[1] == field(a, v)[1]
    end
    @test primitives(b) == primitives(a)
    # the device's reduction, which `conserved_totals` takes for a state off the host: the
    # same sums in another order
    ta, tb = conserved_totals(a), Honghu._conserved_totals_device(b)
    @test keys(ta) == keys(tb)
    @test all(k -> all(isapprox.(ta[k], tb[k]; rtol=1e-13, atol=1e-15)), keys(ta))
    mktempdir() do dir
        fa, fb = save_checkpoint(a, joinpath(dir, "a")), save_checkpoint(b, joinpath(dir, "b"))
        @test read(fa) == read(fb)
        @test read(write_vtk(a, joinpath(dir, "a"))) == read(write_vtk(b, joinpath(dir, "b")))
        c = Honghu.on_backend(mk(), be)
        load_checkpoint!(c, fa)
        @test c.U == a.U && all(d -> c.B[d] == a.B[d], 1:3) && c.t == a.t
        @test c.particles.gravitating.x == a.particles.gravitating.x
        set_initial_conditions!(init, c)
        @test c.U == mk().U
    end
end

# A single cell has no sweep: the stage is the combination of the two states alone,
# checked here on states that differ. That no host-only loop is left in the step shows only
# on a device array, in `test/amdgpu/diagnostics_gpu.jl`.
@testset "a single cell on the device path" begin
    heat = CellSource((u, x, y, z, t, dt, order) -> (u[1], u[2], u[3], u[4], u[5] + 0.1dt))
    for kw in ((; strang_sources=heat), (; mhd=true))
        mk() = (s = Simulation(; n=(1, 1, 1), boundaries=Boundaries(Periodic()), kw...);
                set_initial_conditions!((x, y, z) -> (rho=1.0, vx=0.3, p=1.0, (haskey(kw, :mhd) ? (bx=0.1, by=0.2, bz=0.3) : (;))...), s))
        a, b = mk(), Honghu.on_backend(mk(), Honghu.KABackend(KernelAbstractions.CPU()))
        U0 = copy(a.U)
        foreach(_ -> (step!(a, 0.1); step!(b, 0.1)), 1:3)
        @test a.U == b.U
        # nothing flows: only the source changes the cell, by 0.1 t to round-off
        @test a.U[1:4, 1, 1, 1] == U0[1:4, 1, 1, 1]
        @test isapprox(a.U[5, 1, 1, 1] - U0[5, 1, 1, 1], haskey(kw, :mhd) ? 0.0 : 0.03; atol=1e-14)
        for s in (a, b)
            U = copy(s.U)
            B = haskey(kw, :mhd) ? map(copy, s.B.b) : ()
            foreach((B0, b) -> B0 .= 2 .* b, haskey(kw, :mhd) ? s.mw.B0 : (), B)
            Honghu.hydro_rhs!(fill(NaN, size(U)), U, s; update=(0.25, 2 .* s.U, 0.75, 0.1))
            @test U == 0.25 .* (2 .* s.U) .+ 0.75 .* s.U
            @test all(d -> s.B.b[d] == 0.25 .* (2 .* B[d]) .+ 0.75 .* B[d], eachindex(B))
        end
    end
end

# A state from a table, defined at the high x face only: `sqrt` throws at the low one. The
# name is for the host, so a kernel receives the struct without it.
struct _HighFace{V,S}
    state::V
    name::S
end
(s::_HighFace)(x, y, z, t) = (sqrt(x); Tuple(s.state))
Honghu._map_tables(f, s::_HighFace) = _HighFace(f(s.state), s.name)
Honghu._kernel_form(s::_HighFace) = _HighFace(s.state, nothing)

# A boundary whose function reads a table: the table moves with the simulation.
@testset "a boundary with a table on the device path" begin
    mk() = Honghu.Problems.bonnor_ebert(; n=8, gravity=SelfGravity(G=1.0, reltol=1e-12, abstol=0.0, solver=:multigrid))[1]
    a, b = mk(), Honghu.on_backend(mk(), Honghu.KABackend(KernelAbstractions.CPU()))
    @test b.boundaries.x[1].f.psi !== a.boundaries.x[1].f.psi
    @test b.boundaries.x[1].f.psi == a.boundaries.x[1].f.psi
    for _ in 1:3
        dt = Honghu.timestep(a)
        step!(a, dt)
        step!(b, dt)
    end
    # `exp` is POCL's on KernelAbstractions' CPU backend, and the potential is the solver's
    # to its tolerance (reltol 1e-12)
    @test _close(a.U, b.U; rtol=1e-10)
    # A function with a table is called on the host once, to count its rows, and only at its
    # own face: `_HighFace` is defined at the high x face alone.
    move(state) = Honghu.on_backend(
        Simulation(; n=8, boundaries=Boundaries(x=(Outflow(), FunctionBC(_HighFace(state, "inflow"))),
                                                y=(Outflow(), Outflow()))),
        Honghu.KABackend(KernelAbstractions.CPU()))
    @test move([1.0, 0.0, 0.0, 0.0, 1.0]).boundaries.x[2].f.name == "inflow"
    kernel_bc = KernelAbstractions.Adapt.adapt(_ViewAdaptor(), FunctionBC(_HighFace([1.0], "inflow")))
    @test kernel_bc.f.name === nothing && kernel_bc.f.state isa SubArray
    @test_throws DimensionMismatch move([1.0, 0.0])
end
