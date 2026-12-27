# Hydrostatic equilibrium: the uniform external gravity, an isothermal atmosphere in
# it, and a Bonnor-Ebert sphere. A Godunov scheme keeps neither equilibrium exactly,
# so the tests measure the drift against the analytic state and ask that it converge.

using Honghu.Problems: isothermal_atmosphere, atmosphere_errors, bonnor_ebert,
                       bonnor_ebert_measures

@testset "external gravity: construction and its errors" begin
    @test Simulation(n=(8, 8, 1), external_gravity=(0.0, -1.0, 0.0)).external_gravity === (0.0, -1.0, 0.0)
    @test Simulation(n=8, external_gravity=[-2, 0, 0], T=Float32).external_gravity === (-2.0f0, 0.0f0, 0.0f0)
    @test Simulation(n=8).external_gravity === nothing
    @test_throws ArgumentError Simulation(n=(8, 1, 1), external_gravity=(0.0, -1.0, 0.0))  # inactive y
    @test_throws ArgumentError Simulation(n=8, external_gravity=(1.0, 0.0))
    @test_throws ArgumentError Simulation(n=8, external_gravity=(Inf, 0.0, 0.0))
    @test_throws ArgumentError Simulation(n=8, hydro=false, external_gravity=(1.0, 0.0, 0.0),
                                          radiation=RadiationPhysics(c=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0)))
    @test :gy in available_fields(Simulation(n=(8, 8, 1), external_gravity=(0.0, -1.0, 0.0)))
end

@testset "external gravity: a uniform gas falls freely, its internal energy untouched" begin
    g = (0.3, -1.0, 0.5)
    sim = Simulation(n=(8, 8, 8), boundaries=Boundaries(Periodic()), external_gravity=g)
    set_initial_conditions!((x, y, z) -> (rho=2.0, vx=0.1, p=1.0), sim)
    p0 = primitives(sim)[Honghu.IPRE, :, :, :]
    for _ in 1:10
        step!(sim, 0.01)
    end
    for (d, f) in enumerate((:vx, :vy, :vz))
        v, _ = field(sim, f)
        @test all(v .≈ (d == 1 ? 0.1 : 0.0) + g[d] * sim.t)
    end
    @test primitives(sim)[Honghu.IPRE, :, :, :] ≈ p0 rtol = 1e-12
    @test field(sim, :gz)[1] == fill(0.5, 8, 8, 8)
end

@testset "external gravity: adds to self-gravity, for the gas and the particles" begin
    lumpy(x, y, z) = (rho=1 + 0.3 * sinpi(2x) * cospi(2y), p=1.0)
    gext = (0.0, -0.7, 0.2)
    s1 = Simulation(n=(16, 16, 16), boundaries=Boundaries(Periodic()), gravity=SelfGravity(G=1.0))
    s2 = Simulation(n=(16, 16, 16), boundaries=Boundaries(Periodic()), gravity=SelfGravity(G=1.0),
                    external_gravity=gext)
    for s in (s1, s2)
        set_initial_conditions!(lumpy, s)
    end
    for (d, f) in enumerate((:gx, :gy, :gz))
        @test field(s2, f)[1] ≈ field(s1, f)[1] .+ gext[d] atol = 1e-14
    end
    in = ntuple(d -> s1.grid.lo[d]:s1.grid.hi[d], 3)
    rho = s1.U[Honghu.IRHO, in...]
    Honghu.apply_gravity!(s1, 0.1)
    Honghu.apply_gravity!(s2, 0.1)
    for d in 1:3
        @test s2.U[1+d, in...] ≈ s1.U[1+d, in...] .+ 0.1 .* rho .* gext[d] atol = 1e-13
    end
    # a particle feels the field on top of its gravity: the same particle without it
    pt = Gravitating(name=:p)
    v = map(((0.0, 0.0, 0.0), gext)) do ge
        sp = Simulation(n=(16, 16, 16), hydro=false, boundaries=Boundaries(Periodic()),
                        gravity=SelfGravity(G=1.0), particles=(pt,), external_gravity=ge)
        set_initial_conditions!((x, y, z) -> (rho=0.0, p=1.0), sp)
        add_particles!(sp, :p; x=[0.3, 0.7], y=[0.6, 0.5], z=[0.45, 0.2], mass=[1.0, 2.0],
                       vx=[0.0, 0.0], vy=[0.0, 0.0], vz=[0.0, 0.0])
        Honghu.apply_gravity!(sp, 0.1)
        (sp.particles.p.vx, sp.particles.p.vy, sp.particles.p.vz)
    end
    for d in 1:3
        @test v[2][d] ≈ v[1][d] .+ 0.1 * gext[d] atol = 1e-14
    end
end

# The largest mean Mach number over the run, and the density error at the end: an acoustic
# mode launched at the start makes the Mach number at one time depend on its phase.
function _atmosphere_run(n; kw...)
    sim, tmax = isothermal_atmosphere(; n, kw...)
    peak = 0.0
    for c in 1:20
        run!(sim; tmax=c * tmax / 20, verbose=false)
        peak = max(peak, atmosphere_errors(sim).mean_mach)
    end
    return (mach=peak, density=atmosphere_errors(sim).density, repaired=nrepaired(sim), sim=sim)
end

@testset "isothermal atmosphere: the drift converges at second order" begin
    errs = map(_atmosphere_run, (32, 64, 128))
    @test all(e -> e.repaired == 0, errs)
    @test errs[3].mach < 2e-4
    @test errs[3].density < 1e-4
    for q in (:mach, :density), m in 1:2
        @test log2(errs[m][q] / errs[m+1][q]) > 1.8
    end
end

@testset "isothermal atmosphere: the same bits along x, y and z; oblique converges" begin
    rho = map(((64, 1, 1), (1, 64, 1), (1, 1, 64))) do n
        sim, tmax = isothermal_atmosphere(; n)
        run!(sim; tmax, verbose=false)
        vec(field(sim, :density)[1])
    end
    @test rho[1] == rho[2] == rho[3]
    errs = map(n -> _atmosphere_run((n, n, 1)), (32, 64))
    @test log2(errs[1].mach / errs[2].mach) > 1.8
    @test log2(errs[1].density / errs[2].density) > 1.8
end

@testset "Bonnor-Ebert: the Lane-Emden integration" begin
    # the critical sphere: rho_c / rho_edge = 14.04 at xi = 6.451 (Bonnor 1956)
    _, psi, psiR = Honghu.Problems._bonnor_ebert_table(6.451, 10.0, 8.0)
    @test exp(psiR) ≈ 14.04 rtol = 1e-3
    @test_throws ArgumentError bonnor_ebert(xi_max=7.0)
    # any real parameters, a single-precision one included, give the same sphere
    @test bonnor_ebert(n=8, xi_max=5.0f0, contrast=10)[1].U == bonnor_ebert(n=8)[1].U
end

@testset "Bonnor-Ebert: the sphere stays, closer with resolution" begin
    ms = map((16, 32)) do n
        sim, tmax = bonnor_ebert(; n, crossings=1)
        m0 = bonnor_ebert_measures(sim)
        run!(sim; tmax, verbose=false)
        @test nrepaired(sim) == 0
        m = bonnor_ebert_measures(sim)
        (rho=abs(m.rho_c / m0.rho_c - 1), radius=abs(m.radius / m0.radius - 1), mach=m.mean_mach)
    end
    @test ms[2].rho < 0.1
    @test ms[2].radius < 0.05
    @test ms[2].rho < ms[1].rho / 2
    @test ms[2].radius < ms[1].radius
    @test ms[2].mach < ms[1].mach
end
