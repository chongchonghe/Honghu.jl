# Radiation and photochemistry on the device path, checked without a device: the same
# simulation with `CPUThreads` and with every kernel launched on KernelAbstractions' own CPU
# backend. `test/amdgpu/radiation_gpu.jl` and `photochemistry_gpu.jl` run the same on a GPU,
# where also an allocation or a call that a kernel cannot make shows.

using KernelAbstractions: KernelAbstractions

# A 3D radiation-hydrodynamic flow that reaches every kernel of the module: gas and
# radiation out of equilibrium, a moving gas, reflecting and outflow faces, a scalar.
_rad_heat(x, y, z, t) = 0.1x * (1 + t)
function _rad_flow(; ng=1, limiter=ConstantChat(), mhd=false, boris=nothing, beta_order=1,
                   coupling=BracketedCoupling(), dust=Honghu.NoDust(), source=nothing,
                   wavespeed_correction=false, opacity=nothing, kw...)
    groups = ng == 1 ? Honghu.GREY : RadiationGroups(0.1, 20.0, ng)
    op = opacity === nothing ? PowerLawOpacity(kappa0=30.0, rho0=1.0, T0=1.0, m=0.0, n=-0.5) : opacity
    rad = RadiationPhysics(; c=20.0, chat=5.0, a_rad=1.0, groups, beta_order, coupling,
                           chat_limiter=limiter, wavespeed_correction, opacity=op, dust)
    b = mhd ? Boundaries(Periodic()) :
        Boundaries((Reflecting(), Outflow()), (Periodic(), Periodic()), (Outflow(), Outflow()))
    field = mhd ? (bx=0.5, by=0.2, bz=0.1) : (;)
    sim = Simulation(; n=(10, 8, 6), radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.5), nscalars=1,
                     boundaries=b, source, mhd, boris, kw...)
    set_initial_conditions!(sim) do x, y, z
        hot = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2 < 0.06
        (; rho=1 + 0.5sinpi(2x), vx=0.3, vy=-0.2sinpi(2y), p=hot ? 3.0 : 0.5,
         Erad=hot ? 5.0 : 0.1, Fx=0.3, X=(0.3,), field...)
    end
    return sim
end

"The largest difference of a row of `a` and `b` over the row's largest value in `b`."
_rowdiff(a, b) = maximum(maximum(abs, view(a, v, :, :, :) .- view(b, v, :, :, :)) /
                         max(maximum(abs, view(b, v, :, :, :)), floatmin()) for v in axes(b, 1))
_interior(sim, A) = (g = sim.grid; view(A, :, ntuple(d -> g.lo[d]:g.hi[d], 3)...))
_diag(sim) = [getfield(sim.diag, f) for f in fieldnames(typeof(sim.diag))]

const _RAD_KA = Honghu.KABackend(KernelAbstractions.CPU())

@testset "radiation on the device path" begin
    P = Honghu.Problems
    makers = [
        "grey" => _rad_flow,
        "grey, a source, beta_order 0" => () -> _rad_flow(; source=_rad_heat, beta_order=0),
        "grey, StabilityBound" => () -> _rad_flow(; limiter=StabilityBound()),
        "grey, StabilityBound in flux form" => () -> _rad_flow(; limiter=StabilityBound(flux_form=true)),
        "grey, wavespeed correction" => () -> _rad_flow(; wavespeed_correction=true),
        "grey, MHD" => () -> _rad_flow(; mhd=true),
        "multigroup, a source" => () -> _rad_flow(; ng=3, source=_rad_heat, limiter=StabilityBound()),
        "multigroup, optical depth fit" => () -> _rad_flow(; ng=3, limiter=OpticalDepthFit(s=1.0, p=2.0)),
        "multigroup, QuokkaCoupling" => () -> _rad_flow(; ng=3, coupling=QuokkaCoupling()),
        "multigroup, dust" => () -> _rad_flow(; ng=3, dust=BateKetoDust(coefficient=1e2)),
        "multigroup, MHD, Boris" => () -> _rad_flow(; ng=3, mhd=true, boris=GlobalBoris(3.0)),
        # a large `eta`, so that some cells do take their energy from the entropy
        "grey, dual energy" => () -> _rad_flow(; dual_energy=DualEnergy(eta=0.5)),
        "multigroup, MHD, dual energy" => () -> _rad_flow(; ng=3, mhd=true, dual_energy=DualEnergy(eta=0.5)),
        # past 10 and 31 entries `ntuple` and `map` build arrays, which a kernel cannot
        "32 groups" => () -> _rad_flow(; ng=32),
        "a user's opacity" => () -> _rad_flow(; opacity=UserOpacity((rho, T) -> 10.0 / (1 + T))),
        "held faces, 2D" => () -> P.radiation_shadow(; n=20)[1],
        "Marshak wall" => () -> P.marshak_wave(; n=32)[1],
        "energy step" => () -> P.radhydro_shock_super(; n=32, chat_limiter=StabilityBound(energy_step=true))[1],
    ]
    for (name, mk) in makers
        @testset "$name" begin
            a, b = mk(), Honghu.on_backend(mk(), _RAD_KA)
            @test b.R !== a.R && b.hw.backend === _RAD_KA
            for _ in 1:3
                dt = timestep(a)
                @test timestep(b) ≈ dt rtol = 1e-10
                step!(a, dt)
                step!(b, dt)
            end
            # POCL's `^`, `exp` and `log` differ from Julia's in the last bit, and an iteration
            # to 1e-9 or finer may turn that into a few parts in 1e13 (measured at most 1e-13).
            @test _rowdiff(_interior(a, b.U), _interior(a, a.U)) < 1e-10
            @test _rowdiff(_interior(a, b.R), _interior(a, a.R)) < 1e-10
            @test b.diag.newton_cells == a.diag.newton_cells
            if Honghu.has_dual_energy(a)
                @test b.diag.dual_energy_cells == a.diag.dual_energy_cells > 0
                @test _rowdiff(_interior(a, b.hw.dual.K), _interior(a, a.hw.dual.K)) < 1e-10
            end
            @test b.diag.newton_iterations ≈ a.diag.newton_iterations rtol = 1e-3
            @test b.diag.newton_failures == a.diag.newton_failures == 0
            # In a free stream the flux sits on its limit `|F| = c E`, and round-off decides
            # which cells the floor counts, so the count is compared only as none or some.
            @test (b.diag.floors_rad == 0) == (a.diag.floors_rad == 0)
            # and back on the host, where the run goes on as the CPU's
            c = Honghu.on_backend(b, Honghu.CPUThreads())
            step!(a, a.dt)
            step!(c, a.dt)
            @test c.R isa Array && _rowdiff(_interior(a, c.R), _interior(a, a.R)) < 1e-10
        end
    end

    # The transport keeps the radiation energy of a periodic box to round-off, on a device
    # as on the host; no opacity, so the gas takes none.
    rad = RadiationPhysics(c=5.0, chat=5.0, a_rad=1.0, opacity=ConstantOpacity(0.0))
    sim = Simulation(n=(12, 10, 8), radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.5),
                     boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=1 + 0.5sinpi(2x), vx=0.3, p=1.0,
                                          Erad=1 + 0.5sinpi(2y), Fx=0.5), sim)
    b = Honghu.on_backend(sim, _RAD_KA)
    before = Honghu._conserved_totals_device(b)
    @test before.energy_rad ≈ conserved_totals(sim).energy_rad rtol = 1e-14
    foreach(_ -> step!(b), 1:5)
    @test Honghu._conserved_totals_device(b).energy_rad ≈ before.energy_rad rtol = 1e-13
    @test maximum(abs, b.R .- sim.R) > 1e-2           # it did move
end

@testset "what the radiation of a device cannot be" begin
    moved(sim) = Honghu.on_backend(sim, _RAD_KA)
    refused(what, sim) = @test_throws what moved(sim)
    refused("AdaptiveCoupling", _rad_flow(; ng=3, coupling=AdaptiveCoupling()))
    refused("33 radiation groups", _rad_flow(; ng=33))
    refused("DenseSolve", _rad_flow(; ng=3, coupling=QuokkaCoupling(linsolve=Honghu.DenseSolve())))
    refused("root-finder ITP", _rad_flow(; ng=3, coupling=BracketedCoupling(root_finder=BracketingNonlinearSolve.ITP())))
    # the grey driver has its own solve, so its coupling is not asked
    @test moved(_rad_flow(; coupling=AdaptiveCoupling())) isa Simulation
    table = [1.0, 2.0]
    refused("opacity UserOpacity", _rad_flow(; opacity=UserOpacity((rho, T) -> table[1])))
    refused("radiation source", _rad_flow(; source=(x, y, z, t) -> table[1]))
end

# A single-precision run: the couplings keep a Float64 tolerance, which the root-finder must
# take. The state is Float32 throughout, and both backends agree to its round-off.
@testset "multigroup radiation in single precision on the device path" begin
    function mk()
        rad = RadiationPhysics(c=20.0f0, chat=5.0f0, a_rad=1.0f0, k_B=1.0f0, tolerance=1.0f-6,
                               groups=RadiationGroups(0.1f0, 20.0f0, 3), opacity=ConstantOpacity(3.0f0),
                               coupling=BracketedCoupling(tolerance=1e-5))
        sim = Simulation(; T=Float32, n=(8, 6, 4), radiation=rad, eos=IdealGas(gamma=5.0f0 / 3, cv=1.5f0),
                         boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=1 + 0.5sinpi(2x), vx=0.3, p=1 + 0.5sinpi(2y), Erad=1.0), sim)
        return sim
    end
    a, b = mk(), Honghu.on_backend(mk(), _RAD_KA)
    for _ in 1:2
        dt = timestep(a)
        step!(a, dt)
        step!(b, dt)
    end
    @test eltype(b.R) == Float32 && a.diag.newton_failures == b.diag.newton_failures == 0
    @test _rowdiff(_interior(a, b.U), _interior(a, a.U)) < 1e-4       # 1e-5 of the energy, twice
    @test _rowdiff(_interior(a, b.R), _interior(a, a.R)) < 1e-4
end

# A user's opacity that holds a table: `_map_tables` moves it, as for an equation of state.
struct _TableKappa{V}
    kappa::V
end
@inline (k::_TableKappa)(rho, T) = @inbounds k.kappa[1] + k.kappa[2] * T
Honghu._map_tables(f, k::_TableKappa) = _TableKappa(f(k.kappa))

@testset "an opacity with a table on the device path" begin
    mk() = _rad_flow(; opacity=UserOpacity(_TableKappa([10.0, 2.0])))
    a, b = mk(), Honghu.on_backend(mk(), _RAD_KA)
    @test b.radiation.opacity.planck.kappa !== a.radiation.opacity.planck.kappa
    for _ in 1:2
        dt = timestep(a)
        step!(a, dt)
        step!(b, dt)
    end
    @test _rowdiff(_interior(a, b.R), _interior(a, a.R)) < 1e-12
end

# A network that a user writes, with no band, in a magnetized box: A -> B with a rate that
# depends on the temperature, so the burn reads the internal energy without the field's.
struct _WarmDecay <: Honghu.AbstractNetwork end
Honghu.nspecies(::_WarmDecay) = 2
Honghu.nbands(::_WarmDecay) = 0
Honghu.species_mass(::_WarmDecay, s) = 1.0
_warm_rate(u) = 5 * u[3] / (1 + u[3])
Honghu.chem_rhs!(du, u, ::_WarmDecay, cell) =
    (k = _warm_rate(u); du[1] = -k * u[1]; du[2] = k * u[1]; du[3] = -0.1u[3]; nothing)
Honghu.chem_jacobian!(J, u, ::_WarmDecay, cell) =
    (k = _warm_rate(u); dk = 5 / (1 + u[3])^2; fill!(J, 0.0);
     J[1, 1] = -k; J[2, 1] = k; J[1, 3] = -dk * u[1]; J[2, 3] = dk * u[1]; J[3, 3] = -0.1; nothing)
Honghu.chem_scales!(s, u, ::_WarmDecay, cell) = (fill!(s, 1.0); nothing)
Honghu.chem_internal_energy(::_WarmDecay, u::AbstractVector) = u[3]
Honghu.network_temperature(::_WarmDecay, n, eint) = eint
Honghu.network_eint(::_WarmDecay, n, T) = T
function _bandless_mhd(solver)
    rad = RadiationPhysics(c=20.0, chat=5.0, a_rad=1.0, opacity=ConstantOpacity(0.0), beta_order=0)
    sim = Simulation(; n=(8, 6, 6), mhd=true, radiation=rad, boundaries=Boundaries(Periodic()),
                     chemistry=Photochemistry(_WarmDecay(); solver))
    set_initial_conditions!((x, y, z) -> (rho=1 + 0.3sinpi(2x), vx=0.3, p=1 + 0.5sinpi(2y), bx=1.0,
                                          by=0.4, Erad=0.5, X=(0.9, 0.1)), sim)
    return sim
end

@testset "photochemistry on the device path" begin
    P = Honghu.Problems
    # At its default tolerance the controller of `RosenbrockChem` turns a last bit of a rate
    # into 1e-4 of the state (its docstring); at 1e-5 the two backends must agree to that.
    ros = RosenbrockChem(reltol=1e-5)
    makers = [
        "static gas, isothermal" => s -> P.stromgren_iliev(; test=1, n=6, solver=s)[1],
        "static gas, heated" => s -> P.stromgren_iliev(; test=2, n=6, solver=s)[1],
        "D-type front" => s -> P.dtype_front(; n=6, solver=s)[1],
        "a network without bands, MHD" => _bandless_mhd,
    ]
    for (name, mk) in makers, (s, tol) in ((ros, 1e-5), (BackwardEulerChem(), 1e-8))
        @testset "$name, $(nameof(typeof(s)))" begin
            a, b = mk(s), Honghu.on_backend(mk(s), _RAD_KA)
            @test b.cw === nothing
            for _ in 1:3
                dt = timestep(a)
                step!(a, dt)
                step!(b, dt)
            end
            # POCL's `exp` and `^` in the rates again; the network is stiff, so a last bit
            # in a rate is worth more in a trace species than in the coupling
            @test _rowdiff(_interior(a, b.U), _interior(a, a.U)) < tol
            @test _rowdiff(_interior(a, b.R), _interior(a, a.R)) < tol
            @test b.diag.chem_cells == a.diag.chem_cells > 0
            @test b.diag.chem_steps ≈ a.diag.chem_steps rtol = 1e-2
            @test b.diag.chem_failures == a.diag.chem_failures == 0
            nbands(a.chemistry.network) == 0 || @test P.ionized_radius(b) ≈ P.ionized_radius(a) rtol = tol
            c = Honghu.on_backend(b, Honghu.CPUThreads())        # its workspaces come back
            step!(c, a.dt)
            @test all(isfinite, c.U) && c.chemistry.solver === s
        end
    end
    # the temperature through the network, and the reads and the files of radiation
    a = P.dtype_front(; n=6)[1]
    step!(a)
    b = Honghu.on_backend(a, _RAD_KA)
    for v in available_fields(a)
        @test field(b, v)[1] ≈ field(a, v)[1] rtol = 1e-14
    end
    @test Honghu._conserved_totals_device(b).energy_rad ≈ conserved_totals(a).energy_rad rtol = 1e-13
    mktempdir() do dir
        fa, fb = save_checkpoint(a, joinpath(dir, "a")), save_checkpoint(b, joinpath(dir, "b"))
        @test read(fa) == read(fb)
        c = Honghu.on_backend(P.dtype_front(; n=6)[1], _RAD_KA)
        load_checkpoint!(c, fa)
        @test c.R == a.R && c.U == a.U
    end
    @test_throws "OrdinaryDiffEqChem" Honghu.on_backend(P.dtype_front(; n=6, solver=OrdinaryDiffEqChem())[1], _RAD_KA)
end
