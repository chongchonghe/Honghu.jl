# The time-weighted Boris correction of MHD: the characteristic speeds, the rule for
# gamma_A, the fluxes between cells of different inertia, and the step. Every helper
# is defined here, so the file also runs on its own:
#   julia --project=. -t 4 -e 'using Test, Honghu; const P = Honghu.Problems; include("test/test_boris.jl")'

using Random

@testset "Boris speeds and the rule" begin
    for (u, c, g) in ((1.5, 3.04, 10.0), (-0.7, 1.2, 1.0), (0.0, 2.0, 4.0), (3.0, 0.5, 1e4))
        lm, lp = Honghu.boris_speeds(u, c, g)
        @test (g * lp - u) * (lp - u) ≈ c^2 && (g * lm - u) * (lm - u) ≈ c^2 && lm < lp
    end
    @test Honghu.boris_signal_speed(0.3, 2.0, 1.0) ≈ 2.3                 # ideal: |u| + c_f
    @test Honghu.boris_signal_speed(0.0, 2.0, 4.0) ≈ 1.0                 # at rest: c_f / sqrt(g)
    w, cf, S = 0.4, 3.0, 1.1
    g = Honghu.needed_gamma(w, cf, S)
    @test Honghu.boris_signal_speed(w, cf, g) ≈ S
    @test Honghu.needed_gamma(w, cf, 5.0) == 1                          # ideal fits
    @test Honghu.needed_gamma(w, cf, 0.4) == Inf                         # S* <= w
    for (rho, b2) in ((1.0, 9.0), (1e-4, 1.0), (1.0, 0.0))
        gf = Honghu.floor_gamma(2.0, rho, b2)
        @test 1 <= Honghu.rempel_gamma(2.0, rho, b2) <= gf
        ga = Honghu.boris_gamma(AdaptiveBoris(2.0), rho, b2, w, cf, S)
        @test 1 <= ga <= gf
    end
    # a step longer than the floor allows: the floor, never Inf (Review Focus 1)
    @test Honghu.boris_gamma(AdaptiveBoris(2.0), 1.0, 9.0, 0.4, 3.0, 0.3) == Honghu.floor_gamma(2.0, 1.0, 9.0)
    @test Honghu.floor_gamma(Inf, 1.0, 9.0) == 1 && Honghu.rempel_gamma(Inf, 1.0, 9.0) == 1
end

# --- the fluxes between cells of different inertia ----------------------------------------

# One side of an interface in canonical form, `E` the physical total energy (field included).
function bstate(rho, u, v, w, p, by, bz, bx; gam=5 / 3)
    E = p / (gam - 1) + rho * (u^2 + v^2 + w^2) / 2 + (bx^2 + by^2 + bz^2) / 2
    HydroState(rho, u, v, w, p, sqrt(gam * p / rho), E, by, bz)
end

# The ideal-MHD flux along x of one state, which is also the flux of the time-weighted system.
function bphys(s, bx)
    pt = s.P + (bx^2 + s.by^2 + s.bz^2) / 2
    (s.rho * s.u, s.rho * s.u^2 + pt - bx^2, s.rho * s.u * s.v - bx * s.by,
     s.rho * s.u * s.w - bx * s.bz, s.u * (s.E + pt) - bx * (s.u * bx + s.v * s.by + s.w * s.bz))
end

bmirror(s) = HydroState(s.rho, -s.u, s.v, s.w, s.P, s.cs, s.E, s.by, s.bz)

# The two Boris characteristics of one side, with its own inertia.
function bside_speeds(s, bx, rhoA; gam=5 / 3)
    cf = Honghu.fast_magnetosonic_speed(gam, s.rho, s.P, bx, s.by, s.bz)
    Honghu.boris_speeds(s.u, cf, 1 + rhoA / s.rho)
end

@testset "two-inertia HLL and LLF" begin
    gam = 5 / 3
    for solver in (HLLMHD(), LLFMHD())
        # a uniform state gives the physical flux for any pair of inertias
        for (st, bx) in ((bstate(1.0, 0.3, -0.2, 0.1, 0.8, 0.5, -0.7, 0.9), 0.9),
                         (bstate(0.4, -1.1, 0.6, 0.0, 2.0, 0.0, 1.3, -0.5), -0.5)),
            (ra, rb) in ((0.0, 5.0), (3.0, 3.0), (10.0, 0.1))
            F, _, _ = Honghu.mhd_flux(solver, st, st, gam, bx, 0.0, ra, rb)
            @test all(Tuple(F) .≈ bphys(st, bx))
        end
        # no inertia on either side: the ideal flux, to the bit
        sL = bstate(1.0, 0.4, 0.3, -0.2, 1.0, 1.0, 0.2, 0.75)
        sR = bstate(0.125, -0.1, 0.0, 0.5, 0.1, -1.0, 0.4, 0.75)
        @test Honghu.mhd_flux(solver, sL, sR, gam, 0.75, 0.0, 0.0, 0.0) ===
              Honghu.mhd_flux(solver, sL, sR, gam, 0.75, 0.0)
        # mirror symmetry, the inertias swapped with the states
        F, am, ap = Honghu.mhd_flux(solver, sL, sR, gam, 0.75, 0.0, 0.5, 4.0)
        G, bm, bp = Honghu.mhd_flux(solver, bmirror(sR), bmirror(sL), gam, -0.75, 0.0, 4.0, 0.5)
        @test F[1] ≈ -G[1] && F[2] ≈ G[2] && F[3] ≈ -G[3] && F[4] ≈ -G[4] && F[5] ≈ -G[5]
        @test (am, ap) == (bp, bm)
        # the bounding speeds are the extremes of the two sides' own Boris characteristics
        lmL, lpL = bside_speeds(sL, 0.75, 0.5)
        lmR, lpR = bside_speeds(sR, 0.75, 4.0)
        @test am ≈ -min(0.0, lmL, lmR) && ap ≈ max(0.0, lpL, lpR)
        # every wave moving right: no left-going bound
        fL = bstate(1.0, 5.0, 0.1, -0.2, 1.0, 0.3, 0.2, 0.5)
        fR = bstate(0.5, 5.0, 0.0, 0.1, 0.4, -0.3, 0.1, 0.5)
        F, am, _ = Honghu.mhd_flux(solver, fL, fR, gam, 0.5, 0.0, 2.0, 7.0)
        @test am == 0
        # ... and HLL, unlike LLF's symmetric fan, returns the upwind flux
        solver isa HLLMHD && @test all(Tuple(F) .≈ bphys(fL, 0.5))
    end
end

@testset "two-inertia HLLD" begin
    gam = 5 / 3
    for (st, bx) in ((bstate(1.0, 0.3, -0.2, 0.1, 0.8, 0.5, -0.7, 0.9), 0.9),
                     (bstate(0.4, -1.1, 0.6, 0.0, 2.0, 0.0, 1.3, -0.5), -0.5),
                     (bstate(0.7, 0.2, 0.3, -0.4, 1.0, 0.8, 0.6, 0.0), 0.0)),
        (ra, rb) in ((0.0, 5.0), (3.0, 3.0), (10.0, 0.1))
        F, _, _ = Honghu.mhd_flux(HLLD(), st, st, gam, bx, 0.0, ra, rb)
        @test all(isapprox.(Tuple(F), bphys(st, bx); rtol=1e-12, atol=1e-13))
    end
    sL = bstate(1.0, 0.4, 0.3, -0.2, 1.0, 1.0, 0.2, 0.75)
    sR = bstate(0.125, -0.1, 0.0, 0.5, 0.1, -1.0, 0.4, 0.75)
    @test Honghu.mhd_flux(HLLD(), sL, sR, gam, 0.75, 0.0, 0.0, 0.0) ===
          Honghu.mhd_flux(HLLD(), sL, sR, gam, 0.75, 0.0)
    F, am, ap = Honghu.mhd_flux(HLLD(), sL, sR, gam, 0.75, 0.0, 0.5, 4.0)
    G, bm, bp = Honghu.mhd_flux(HLLD(), bmirror(sR), bmirror(sL), gam, -0.75, 0.0, 4.0, 0.5)
    @test F[1] ≈ -G[1] && F[2] ≈ G[2] && F[3] ≈ -G[3] && F[4] ≈ -G[4] && F[5] ≈ -G[5]
    @test (am, ap) == (bp, bm)
    # the same bounding speeds as the two-inertia HLL
    @test (am, ap) == Base.tail(Honghu.mhd_flux(HLLMHD(), sL, sR, gam, 0.75, 0.0, 0.5, 4.0))
    fL = bstate(1.0, 5.0, 0.1, -0.2, 1.0, 0.3, 0.2, 0.5)
    fR = bstate(0.5, 5.0, 0.0, 0.1, 0.4, -0.3, 0.1, 0.5)
    F, am, _ = Honghu.mhd_flux(HLLD(), fL, fR, gam, 0.5, 0.0, 2.0, 7.0)
    @test all(Tuple(F) .≈ bphys(fL, 0.5)) && am == 0
    # with MM21's weight at zero it is the two-inertia HLL flux
    for (a, b, bx) in ((sL, sR, 0.75), (bstate(1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 1.0),
                                        bstate(0.25, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 1.0), 1.0))
        F, _, _ = Honghu.mhd_flux(HLLD(), a, b, gam, bx, -1e300, 0.5, 4.0)
        G, _, _ = Honghu.mhd_flux(HLLMHD(), a, b, gam, bx, 0.0, 0.5, 4.0)
        @test all(isapprox.(Tuple(F), Tuple(G); rtol=1e-14, atol=1e-15))
    end
    # a stationary contact with equal inertias: no mass or energy crosses it
    cL = bstate(1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 1.0)
    cR = bstate(0.25, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 1.0)
    F, _, _ = Honghu.mhd_flux(HLLD(), cL, cR, gam, 1.0, 0.0, 2.0, 2.0)
    @test abs(F[1]) < 1e-14 && abs(F[5]) < 1e-14
    # a stationary rotational discontinuity (u = B_n / sqrt(rho), the transverse field
    # turned by 90 degrees) is one of the time-weighted system for any uniform inertia,
    # since the fluxes are ideal: the Alfven speeds of Eq. tw_hlld_inner resolve it
    rL = bstate(1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0)
    rR = bstate(1.0, 1.0, -1.0, 1.0, 1.0, 0.0, 1.0, 1.0)
    F, _, _ = Honghu.mhd_flux(HLLD(), rL, rR, gam, 1.0, 0.0, 2.0, 2.0)
    @test all(isapprox.(Tuple(F), bphys(rL, 1.0); atol=1e-13))
    F, _, _ = Honghu.mhd_flux(HLLMHD(), rL, rR, gam, 1.0, 0.0, 2.0, 2.0)
    @test !isapprox(F[3], bphys(rL, 1.0)[3]; atol=1e-3)
    # S_M outside the fan makes the star density negative: no exception (Quokka's sqrt gives NaN),
    # and the negative density sends the flux to the HLL fallback
    st = bstate(1.0, 0.0, 0.1, 0.0, 1.0, 0.5, 0.0, 1.0)
    r = Honghu._hlldb_star(st, -1.0, -2.0, 1.25, st.E, st.E, 0.5, -1.0, -2.0, 1.25, 1.0, 1.0)
    @test r.rho < 0
    # The Alfven speeds bracket S_M exactly, for any state: with Bx = 0 one root is S_M
    # itself, and Quokka's form of the root rounded it outside in 19% of these cases, which
    # sent the face to the HLL fallback, an O(1) change of the flux for an ulp of input.
    rng = Xoshiro(7)
    ordered = true
    for _ in 1:20000
        s = bstate(0.1 + 3rand(rng), randn(rng), randn(rng), randn(rng), 0.1 + rand(rng), randn(rng), randn(rng), 0.0)
        S_M = randn(rng)
        rhoA = 10rand(rng)
        bx = rand(rng) < 0.5 ? 0.0 : 1e-9randn(rng)
        l = Honghu._hlldb_star(s, S_M - 5.0, -1.0, 1.0, s.E, s.E, rhoA, -1.0, S_M, 1.0, bx, bx^2)
        r = Honghu._hlldb_star(s, S_M + 5.0, 1.0, 1.0, s.E, s.E, rhoA, 1.0, S_M, 1.0, bx, bx^2)
        # a negative star density goes to HLL whatever the speeds (`ordered` in `mhd_flux`)
        (l.rho > 0 && r.rho > 0) && (ordered &= l.S_alf <= S_M <= r.S_alf)
    end
    @test ordered
    # and so the flux is continuous at Bx = 0: an ulp of input moves it by round-off. Over
    # the 200 floats around u = 0.21 the flux moves by at most 5e-15; with Quokka's form of
    # the root some of them fall to HLL and it jumps by 0.8.
    sL = bstate(1.3, 0.21, -0.4, 0.0, 0.9, 0.3, 0.0, 0.0)
    sR = bstate(0.8, -0.15, 0.2, 0.0, 0.6, -0.2, 0.0, 0.0)
    F, _, _ = Honghu.mhd_flux(HLLD(), sL, sR, gam, 0.0, 0.0, 2.0, 3.0)
    u = 0.21
    for _ in 1:100
        u = prevfloat(u)
    end
    for _ in 1:200
        G, _, _ = Honghu.mhd_flux(HLLD(), bstate(1.3, u, -0.4, 0.0, 0.9, 0.3, 0.0, 0.0), sR, gam, 0.0, 0.0, 2.0, 3.0)
        @test all(isapprox.(Tuple(G), Tuple(F); rtol=1e-12, atol=1e-14))
        u = nextfloat(u)
    end
end

# --- the correction in a simulation -----------------------------------------------------------

# The largest ideal fast speed of a state over the three directions, as the rule takes it.
bfast(gam, rho, p, b) = maximum(Honghu.fast_magnetosonic_speed(gam, rho, p, b[mod1(d, 3)], b[mod1(d + 1, 3)],
                                                                b[mod1(d + 2, 3)]) for d in 1:3)

# A uniform 1D state: rho = 1, v_A = 3 (field along x), c_s = 0.5, u = 1.5 along x.
function buniform(boris; n=16, cfl=0.3)
    sim = Simulation(n=(n, 1, 1), mhd=true, boris=boris, cfl=cfl, boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=1.0, p=0.15, vx=1.5, bx=3.0), sim)
    sim
end

@testset "Boris configuration and inertia" begin
    gam = 5 / 3
    @test_throws ArgumentError Simulation(n=(8, 1, 1), boris=GlobalBoris(1.0))       # no MHD
    @test_throws ArgumentError Simulation(n=(8, 1, 1), mhd=true, boris=AdaptiveBoris(0.0))
    # momentum sources are allowed: they kick (rho + rho_A) u (testsets "Boris with momentum
    # sources" and "Boris with radiation")
    @test Simulation(n=(8, 1, 1), mhd=true, boris=AdaptiveBoris(1.0), gravity=SelfGravity(G=1.0),
                     external_gravity=(-1.0, 0.0, 0.0), boundaries=Boundaries(Periodic()),
                     strang_sources=(s, t, dt, o) -> nothing).boris == AdaptiveBoris(1.0)
    sim = Simulation(n=(8, 1, 1), mhd=true)
    @test sim.boris === nothing && sim.mw.rhoA === nothing
    @test !(:gamma_A in available_fields(sim))

    # the global inertia, in every cell of the array, ghosts included
    sim = buniform(GlobalBoris(1.0))
    Honghu.boris_inertia!(sim, 1e-3)
    @test all(sim.mw.rhoA .≈ 9.0)
    # the step of the scalar bound, from the floor
    cf = bfast(gam, 1.0, 0.15, (3.0, 0.0, 0.0))
    @test timestep(sim) ≈ 0.3 * sim.grid.dx[1] / Honghu.boris_signal_speed(1.5, cf, 10.0)
    sim = buniform(RempelBoris(1.0))
    @test timestep(sim) ≈ 0.3 * sim.grid.dx[1] / Honghu.boris_signal_speed(1.5, cf, Honghu.rempel_gamma(1.0, 1.0, 9.0))
    @test :gamma_A in available_fields(sim)
    g, _ = field(sim, :gamma_A)
    @test size(g) == (16, 1, 1) && all(g .== 1)                   # before the first step

    # adaptive, two densities in pressure balance: the dense gas runs ideal MHD at the
    # floor step, the light gas takes the floor inertia
    sim = Simulation(n=(32, 1, 1), mhd=true, boris=AdaptiveBoris(2.0), cfl=0.3,
                     boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=x < 0.5 ? 1.0 : 1e-4, p=0.006, bx=1.0), sim)
    lo, hi = sim.grid.lo[1], sim.grid.hi[1]
    dense, light = lo:(lo+15), (lo+16):hi
    dt = timestep(sim)
    Honghu.boris_inertia!(sim, dt)
    rA = sim.mw.rhoA[1, :, 1, 1]
    @test all(rA[dense] .== 0)
    @test all(isapprox.(rA[light], 1 / 4; rtol=1e-10))               # B^2 / c_B0^2
    # the default Courant factor with a Boris correction is 0.9/D: the scalar step lets the
    # directional Courant sum reach D C, and HLLD with SSP-RK2 grows a grid checkerboard above 1
    # (review 2026-11-23); an explicit cfl is kept, and runs without a correction, whose
    # step sums the directions itself, take 0.3D on cubic cells
    @test Simulation(n=(8, 8, 8), mhd=true, boris=AdaptiveBoris(1.0)).cfl ≈ 0.3
    @test Simulation(n=(8, 8, 1), mhd=true, boris=AdaptiveBoris(1.0)).cfl ≈ 0.45
    @test Simulation(n=(8, 1, 1), mhd=true, boris=GlobalBoris(1.0)).cfl ≈ 0.9
    @test Simulation(n=(8, 8, 8), mhd=true, boris=AdaptiveBoris(1.0), cfl=0.4).cfl == 0.4
    @test Simulation(n=(8, 8, 8), mhd=true).cfl ≈ 0.9
    @test Simulation(n=(8, 8, 1)).cfl ≈ 0.6
    @test Simulation(n=(8, 1, 1)).cfl ≈ 0.3
    # cells four times longer in y and z: the same 0.3 along x, 0.3 (1 + 1/4 + 1/4) in the sum
    @test Simulation(n=(8, 8, 8), xhi=(1.0, 4.0, 4.0)).cfl ≈ 0.45
    cb = Simulation(n=(8, 8, 8), mhd=true, boris=AdaptiveBoris(1.0), integrator=SSPRK2(), reconstruct_eint=true,
                    boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=1.0, bx=0.1, by=0.1, bz=0.1,
                                          p=0.6 + 1e-7 * (isodd(floor(Int, 8x) + floor(Int, 8y) + floor(Int, 8z)) ? 1 : -1)), cb)
    pamp(s) = (p = field(s, :pressure)[1]; (maximum(p) - minimum(p)) / 2)
    a0 = pamp(cb)
    for _ in 1:5
        step!(cb)
    end
    @test pamp(cb) < a0
    # the budget: beta = 1 is a hyperparameter, not an option; a corrected cell uses the whole
    # budget S* = C h / dt, the Courant number C of the cell that sets the step
    @test Honghu.BORIS_SAFETY == 1
    @test_throws MethodError AdaptiveBoris(2.0; safety=0.9)
    s1 = Simulation(n=(8, 1, 1), mhd=true, boris=AdaptiveBoris(0.5), cfl=0.3, boundaries=Boundaries(Periodic()))  # floor 37, not binding
    set_initial_conditions!((x, y, z) -> (rho=1.0, p=0.15, bx=3.0), s1)    # c_f = 3.04 at rest
    dt1 = 0.3 * s1.grid.dx[1] / 2.0                                          # a budget C h / dt = 2
    Honghu.boris_inertia!(s1, dt1)
    gA = 1 + s1.mw.rhoA[1, s1.grid.lo[1], 1, 1]
    @test Honghu.boris_signal_speed(0.0, bfast(5 / 3, 1.0, 0.15, (3.0, 0.0, 0.0)), gA) ≈ 2.0
    # no cell exceeds the budget: the light gas (rho = 0.25) sets the step at its floor, the
    # middle one (0.4, need 1.25 below its floor 1.625) is corrected to run at the budget, and
    # the dense one runs ideal MHD below it
    s2 = Simulation(n=(32, 1, 1), mhd=true, boris=AdaptiveBoris(2.0), cfl=0.3, boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=x < 1 / 3 ? 1.0 : x < 2 / 3 ? 0.4 : 0.25, p=0.006, bx=1.0), s2)
    dt2 = timestep(s2)
    Honghu.boris_inertia!(s2, dt2)
    budget = 0.3 * s2.grid.dx[1] / dt2
    nu = map(s2.grid.lo[1]:s2.grid.hi[1]) do i
        rho = s2.U[1, i, 1, 1]
        cf = bfast(5 / 3, rho, 0.006, (1.0, 0.0, 0.0))
        g = 1 + s2.mw.rhoA[1, i, 1, 1] / rho
        (Honghu.boris_signal_speed(0.0, cf, g) / budget, g > 1 && !(g ≈ Honghu.floor_gamma(2.0, rho, 1.0)))
    end
    @test all(r <= 1 + 1e-12 for (r, _) in nu)
    @test any(last, nu) && all(r ≈ 1 for (r, below) in nu if below)
    # a step ten times the floor step: every inertia finite and at most the floor (Review Focus 1)
    Honghu.boris_inertia!(sim, 10dt)
    rA = sim.mw.rhoA[1, :, 1, 1]
    @test all(isfinite, rA) && all(rA[dense] .≈ 1 / 4) && all(rA[light] .≈ 1 / 4)

    # a cell with no field takes no inertia in any mode (Review Focus 2)
    for b in (GlobalBoris(1.0), AdaptiveBoris(1.0), RempelBoris(1.0))
        s = Simulation(n=(8, 1, 1), mhd=true, boris=b, boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0, vx=0.5), s)
        Honghu.boris_inertia!(s, timestep(s))
        @test all(s.mw.rhoA .== 0)
    end

    # a Float32 run with a Float64 c_B0: the step is a Float32, the same on every backend and
    # thread count (a serial or one-thread reduction once kept the cells' Float64 maximum)
    for b in (GlobalBoris(0.3), AdaptiveBoris(0.3), RempelBoris(0.3))
        s = Simulation(n=(8, 8, 1), T=Float32, eos=IdealGas(gamma=5.0f0 / 3, cv=1.0f0), mhd=true, boris=b,
                       boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=1.0f0 + 0.3f0 * sinpi(2x) * cospi(2y), p=0.1f0, vx=0.2f0,
                                              bx=1.0f0, by=0.3f0), s)
        dt = timestep(s)                                          # fills the primitives
        @test dt isa Float32
        @test all(be -> Honghu.boris_timestep(s.hw.prim, s.eos, s.grid, s.cfl, s.B, s.boris; backend=be) === dt,
                  (Honghu.CPUSerial(), Honghu.CPUThreads()))
    end
end

# The Orszag-Tang vortex of test_mhd.jl, with a correction (`nz > 1`: a thin periodic 3D box).
function bot(; n=32, nz=1, boris=nothing, riemann=HLLD(), reconstruction=PPM(), integrator=SSPRK2(), cfl=nothing,
             kw...)
    sim = Simulation(; n=(n, n, nz), mhd=true, boris=boris, riemann=riemann, reconstruction=reconstruction,
                     integrator=integrator, eos=IdealGas(gamma=5 / 3), boundaries=Boundaries(Periodic()), cfl=cfl,
                     kw...)
    b0 = 1 / sqrt(4pi)
    set_initial_conditions!(sim) do x, y, z
        (rho=25 / (36pi), p=5 / (12pi), vx=-sinpi(2y), vy=sinpi(2x), bx=-b0 * sinpi(2y), by=b0 * sinpi(4x))
    end
    sim
end

binterior(sim, A) = A[:, sim.grid.lo[1]:sim.grid.hi[1], sim.grid.lo[2]:sim.grid.hi[2], sim.grid.lo[3]:sim.grid.hi[3]]

# The largest |div b| dx / max|b| over the interior.
function bdivb(sim)
    d = Honghu.divergence_b(sim)
    bmax = maximum(maximum(abs, sim.B[e]) for e in 1:3)
    maximum(abs, d) * minimum(sim.grid.dx[e] for e in 1:3 if sim.grid.active[e]) / bmax
end

# The sums over the interior of the Boris-conserved variables, with the inertia of the step.
function bsums(sim)
    U, rA = binterior(sim, sim.U), binterior(sim, sim.mw.rhoA)
    rho = U[1, :, :, :]
    v = [U[1+d, :, :, :] ./ rho for d in 1:3]
    v2 = v[1] .^ 2 .+ v[2] .^ 2 .+ v[3] .^ 2
    (sum(rho), [sum(U[1+d, :, :, :] .+ rA[1, :, :, :] .* v[d]) for d in 1:3]...,
     sum(U[5, :, :, :] .+ rA[1, :, :, :] .* v2 ./ 2))
end

# --- the kernels that update the state in place ------------------------------------------

# An array that counts the loads of entries the current kernel call has already stored. A
# kernel that loads such an entry is not a defect of the kernel in exact arithmetic, but LLVM's
# loop vectoriser miscompiled one: on a CPU with AVX-512 it merged the loads of rho and the
# momentum that the Boris stage update made after storing them into one wide load placed
# before the wide store, so they read the old state (a uniform flow lost its velocity). This
# is checked on every CPU, whereas the wrong answer appears only on AVX-512 ones.
struct ReadBackCheck{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    data::A
    stored::Set{NTuple{N,Int}}
    readbacks::Base.RefValue{Int}
end
ReadBackCheck(A::AbstractArray{T,N}) where {T,N} = ReadBackCheck(A, Set{NTuple{N,Int}}(), Ref(0))
Base.size(A::ReadBackCheck) = size(A.data)
function Base.getindex(A::ReadBackCheck{T,N}, I::Vararg{Int,N}) where {T,N}
    I in A.stored && (A.readbacks[] += 1)
    return A.data[I...]
end
function Base.setindex!(A::ReadBackCheck{T,N}, v, I::Vararg{Int,N}) where {T,N}
    push!(A.stored, I)
    return (A.data[I...] = v)
end
_readback_wrap(x) = x
_readback_wrap(A::Array{<:Any,3}) = ReadBackCheck(A)
_readback_wrap(A::Array{<:Any,4}) = ReadBackCheck(A)
_readback_wrap(t::Tuple) = map(_readback_wrap, t)
_readback_arrays!(v, x) = v
_readback_arrays!(v, A::ReadBackCheck) = push!(v, A)
_readback_arrays!(v, t::Tuple) = (foreach(x -> _readback_arrays!(v, x), t); v)

# The loads, over the cells of `box`, of entries the same call of the kernel `f` stored.
function readbacks(f, box, args...)
    w = map(_readback_wrap, args)
    arrays = _readback_arrays!(ReadBackCheck[], w)
    for k in box[3], j in box[2], i in box[1]
        foreach(A -> empty!(A.stored), arrays)
        f(i, j, k, w...)
    end
    return sum(A -> A.readbacks[], arrays)
end

@testset "in-place kernels read back nothing they stored" begin
    rng = Random.MersenneTwister(7)
    n = 16
    box = (1:n, 1:1, 1:1)
    for nvar in (5, 7)                                  # with two mass scalars
        U0, U = 0.5 .+ rand(rng, nvar, n, 1, 1), 0.5 .+ rand(rng, nvar, n, 1, 1)
        dU, flux = rand(rng, nvar, n, 1, 1), rand(rng, nvar, n + 1, 1, 1)
        # every other cell ideal (rho_A = 0), the rest corrected up to rho_A/rho = 1e4
        rhoA = reshape([isodd(i) ? 0.0 : 10.0^(4rand(rng)) for i in 1:n], 1, n, 1, 1)
        for ow in (Val(true), Val(false)), upd in ((0.25, U0, 0.75, U, 0.4), nothing)
            @test readbacks(Honghu._divergence_cell!, box, dU, flux, Val(1), 0.3, Val(nvar), ow,
                            upd) == 0
        end
        # the stage of an MHD step (`_fused_mhd_rhs!`), with the divergence along all three
        # directions, with the Boris inertia and without
        f1, f2, f3 = rand(rng, nvar, n + 1, 1, 1), rand(rng, nvar, n, 2, 1), rand(rng, nvar, n, 1, 2)
        args3 = (f1, f2, f3, (0.3, 0.2, 0.1), Val(true), Val(true), Val(true), Val(nvar))
        for rA in (rhoA, nothing)
            @test readbacks(Honghu._divergence3_cell!, box, dU, args3..., (0.25, U0, 0.75, U, 0.4),
                            rA) == 0
            # through `launch!`, which runs a row as a vector loop, the same as a scalar loop
            # over the cells, to the bit (this failed on AVX-512 CPUs only)
            Ul, Us = copy(U), copy(U)
            Honghu.launch!(Honghu.CPUThreads(), box, Honghu._divergence3_cell!, dU, args3...,
                           (0.25, U0, 0.75, Ul, 0.4), rA)
            for i in 1:n
                Honghu._divergence3_cell!(i, 1, 1, dU, args3..., (0.25, U0, 0.75, Us, 0.4), rA)
            end
            @test Ul == Us
            rA === nothing && continue
            # against the stage without a correction: the same bits in the rows of the mass
            # scalars, and in every row where rho_A = 0. Where it is not, the stage combines
            # (rho + rho_A) u, to round-off.
            Ui = copy(U)
            Honghu.launch!(Honghu.CPUThreads(), box, Honghu._divergence3_cell!, dU, args3...,
                           (0.25, U0, 0.75, Ui, 0.4), nothing)
            @test Ul[6:end, :, :, :] == Ui[6:end, :, :, :]
            @test Ul[:, 1:2:n, :, :] == Ui[:, 1:2:n, :, :]
            @test Ul[:, 2:2:n, :, :] != Ui[:, 2:2:n, :, :]
            for i in 2:2:n, m in 2:4
                A = rA[1, i, 1, 1]
                q(W) = W[m, i, 1, 1] * (1 + A / W[1, i, 1, 1])
                d = -(0.3 * (f1[m, i+1, 1, 1] - f1[m, i, 1, 1]) + 0.2 * (f2[m, i, 2, 1] - f2[m, i, 1, 1]) +
                      0.1 * (f3[m, i, 1, 2] - f3[m, i, 1, 1]))
                @test q(Ul) ≈ 0.25 * q(U0) + 0.75 * q(U) + 0.4 * d rtol = 1e-12
            end
            # ... and E + rho_A u^2 / 2; the density is that of the stage without a correction
            @test Ul[1, :, :, :] == Ui[1, :, :, :]
            for i in 2:2:n
                e(W) = W[5, i, 1, 1] + rA[1, i, 1, 1] * sum(abs2, W[2:4, i, 1, 1]) / W[1, i, 1, 1]^2 / 2
                d = -(0.3 * (f1[5, i+1, 1, 1] - f1[5, i, 1, 1]) + 0.2 * (f2[5, i, 2, 1] - f2[5, i, 1, 1]) +
                      0.1 * (f3[5, i, 1, 2] - f3[5, i, 1, 1]))
                @test e(Ul) ≈ 0.25 * e(U0) + 0.75 * e(U) + 0.4 * d rtol = 1e-12
            end
        end
        @test readbacks(Honghu._uniform_kick_cell!, box, U, 0.1, (0.3, -0.2, 0.5), rhoA) == 0
        @test readbacks(Honghu._uniform_kick_cell!, box, U, 0.1, (0.3, -0.2, 0.5), nothing) == 0
        @test readbacks(Honghu._boris_source_cell!, box, U, U0, rhoA) == 0

        # the other in-place kernels that update an array they also read
        phi = rand(rng, n + 2, 3, 3)
        @test readbacks(Honghu._gravity_kick_cell!, box, U, phi, 0.1, (0.5, 0.5, 0.5), (-1, -1, -1),
                        (0.3, -0.2, 0.5), rhoA, Val((true, true, true))) == 0
        qL, qR, prim = (rand(rng, nvar, n + 1, 1, 1) for _ in 1:3)
        chi = reshape(rand(rng, n), n, 1, 1)
        @test readbacks(Honghu._flatten_cell!, box, qL, qR, prim, chi, Val(1), Val(nvar)) == 0
    end
    # the inertia of a step, a kernel over the ghosts too
    sb = Simulation(; n=(8, 6, 4), mhd=true, boris=AdaptiveBoris(0.3), boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=1 + 0.5sinpi(2x), vy=0.2, p=0.01, bx=0.6, bz=0.3), sb)
    gb = sb.grid
    @test readbacks(Honghu._boris_inertia_cell!, (1:gb.dims[1], 1:gb.dims[2], 1:gb.dims[3]), sb.mw.rhoA,
                    sb.U, sb.B, sb.eos, sb.boris, 0.5) == 0
    Bd, B0d, E1, E2 = (rand(rng, 1, n + 1, 2, 2) for _ in 1:4)
    @test readbacks(Honghu._induction_face!, box, Bd, B0d, E1, E2, (0, 1, 0), (0, 0, 1),
                    0.1, 0.2, 0.25, 0.75, 0.4) == 0
    out, x, y = (rand(rng, n, 1, 1) for _ in 1:3)
    @test readbacks(Honghu._xpay_cell!, box, out, x, 0.3, y) == 0
    phi, rhs = rand(rng, n + 2, 3, 3), rand(rng, n + 2, 3, 3)
    lo, hi, idx2 = (2, 2, 2), (n + 1, 2, 2), (1.0, 1.0, 1.0)
    for colour in 0:1
        @test readbacks(Honghu._gsrb_cell!, (1:cld(n, 2), 2:2, 2:2), phi, rhs, lo, hi, idx2, -6.0,
                        (0.0, 0.0, 0.0), colour, Val((true, true, true))) == 0
    end
end

@testset "the Boris stage" begin
    # c_B0 = Inf is ideal MHD, to the bit, at the same steps
    ideal, ref = bot(), bot(boris=GlobalBoris(Inf))
    dt = timestep(ideal)
    for _ in 1:20
        step!(ideal, dt)
        step!(ref, dt)
    end
    @test ref.U == ideal.U && all(ref.B.b[d] == ideal.B.b[d] for d in 1:3)

    # a uniform flow at a large extra inertia (rho_A/rho = 1e16) keeps its velocity: the physical
    # momentum is rho_new u, not m_B - rho_A u, whose two terms cancel (review 2026-11-23)
    for integ in (ForwardEuler(), SSPRK2())
        s = Simulation(n=(8, 1, 1), mhd=true, boris=GlobalBoris(0.01), reconstruction=PCM(), riemann=HLLMHD(),
                       integrator=integ, boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=1e-12, p=0.001, bx=1.0, vx=0.001), s)
        step!(s)
        @test all(isapprox.(field(s, :vx)[1], 0.001; rtol=1e-12)) && nrepaired(s) == 0
    end

    # a contact moving through a jump of rho_A (density 1 and 1e-4, adaptive at c_B0 = 3: the
    # dense gas runs ideal MHD, the light gas has gamma_A ~ 1e3): the velocity, the pressure and
    # the field stay uniform. Exact in exact arithmetic; the round-off grows with gamma_A
    # (measured 8e-13 here, against 3e-14 in ideal MHD; 1e-11 at c_B0 = 1, gamma_A ~ 1e4),
    # whereas an inconsistent flux at this jump would put the velocity off at order one.
    for riemann in (HLLD(), HLLMHD(), LLFMHD())
        sim = Simulation(n=(64, 1, 1), mhd=true, boris=AdaptiveBoris(3.0), riemann=riemann,
                         boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=0.25 < x < 0.75 ? 1e-4 : 1.0, p=0.1, vx=0.7, vy=0.2,
                                              bx=0.8, by=0.6), sim)
        for _ in 1:50
            step!(sim)
        end
        @test maximum(abs, field(sim, :vx)[1] .- 0.7) < 1e-11
        @test maximum(abs, field(sim, :vy)[1] .- 0.2) < 1e-11
        @test maximum(abs, field(sim, :pressure)[1] .- 0.1) < 1e-11
        @test maximum(abs, field(sim, :by)[1] .- 0.6) < 1e-11
        rA, rho = binterior(sim, sim.mw.rhoA)[1, :, 1, 1], field(sim, :density)[1][:, 1, 1]
        @test all(rA[rho .> 0.5] .== 0) && all(rA[rho .< 1e-3] .> 0.1)   # the jump is there
    end

    # one step conserves the Boris variables of that step on a periodic box
    for b in (GlobalBoris(1.0), AdaptiveBoris(1.0))
        sim = bot(boris=b)
        step!(sim)
        dt = timestep(sim)
        Honghu.boris_inertia!(sim, dt)               # the inertia the next step will freeze
        before = bsums(sim)
        step!(sim, dt)
        after = bsums(sim)
        @test all(isapprox(x, y; rtol=1e-13, atol=1e-12) for (x, y) in zip(before, after))
    end
    # every reconstruction and integrator keeps div b and needs no repair (Review Focus 4)
    for recon in (PCM(), PLM(), PPM()), integ in (ForwardEuler(), SSPRK2(), SSPRK3())
        sim = bot(boris=AdaptiveBoris(1.0), reconstruction=recon, integrator=integ)
        for _ in 1:30
            step!(sim)
        end
        @test bdivb(sim) < 1e-13
        @test nrepaired(sim) == 0
    end
    # outflow boundaries (Review Focus 3)
    # (full steps: the last step of run! is shortened to reach tmax and then needs no inertia)
    sim, tmax = P.brio_wu(n=128, gamma=5 / 3, boris=AdaptiveBoris(2.0))
    gmax = 1.0
    while sim.t < tmax
        step!(sim)
        gmax = max(gmax, maximum(field(sim, :gamma_A)[1]))
    end
    @test nrepaired(sim) == 0 && bdivb(sim) < 1e-13
    @test gmax > 1.1                                                      # the correction acted
    # 2D equals the thin periodic 3D box, at the same Courant factor (the default is 0.9/D)
    a, b = bot(boris=AdaptiveBoris(1.0), cfl=0.3), bot(nz=4, boris=AdaptiveBoris(1.0), cfl=0.3)
    for _ in 1:10
        step!(a)
        step!(b)
    end
    @test maximum(abs, binterior(a, a.U)[:, :, :, 1] .- binterior(b, b.U)[:, :, :, 1]) < 1e-14
    # a checkpoint continues to the bit (Review Focus 5)
    a = bot(boris=AdaptiveBoris(1.0))
    for _ in 1:10
        step!(a)
    end
    path = tempname() * ".honghu"
    save_checkpoint(a, path)
    b = bot(boris=AdaptiveBoris(1.0))
    load_checkpoint!(b, path)
    # the checkpoint holds no rho_A: gamma_A is unknown until the next step sets it (review 2026-11-23)
    @test all(isnan, field(b, :gamma_A)[1])
    for _ in 1:10
        step!(a)
        step!(b)
    end
    @test a.U == b.U && all(a.B.b[d] == b.B.b[d] for d in 1:3)
    rm(path)
end

# --- momentum sources: gravity and strang_sources ---------------------------------------------

# A periodic isothermal atmosphere along x: g = -G0 sin(2 pi x), given as a user source in the
# form of the gravity kick, and rho = p = exp(A (cos 2 pi x - 1)), isothermal sound speed 1, so
# rho falls from 1 to exp(-2A). MHD has no boundary that holds an atmosphere in a uniform field
# (`isothermal_atmosphere` needs `FunctionBC`), so the field turns around in a periodic box.
const BATM_A = 2.0
batm_rho(x) = exp(BATM_A * (cospi(2x) - 1))
function batm_gravity!(sim, t, dt, order)
    g, U = sim.grid, sim.U
    for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
        x = Honghu.cellcenter(g, i, j, k)[1]
        rho, px = U[Honghu.IRHO, i, j, k], U[Honghu.IMX, i, j, k]
        pn = px - dt * rho * 2pi * BATM_A * sinpi(2x)
        U[Honghu.IEGAS, i, j, k] += (pn^2 - px^2) / (2rho)
        U[Honghu.IMX, i, j, k] = pn
    end
end
function batm(; n=32, boris=nothing, B0=1.0)
    sim = Simulation(n=(n, 1, 1), mhd=true, boris=boris, cfl=0.4, reconstruction=PLM(),
                     boundaries=Boundaries(Periodic()), strang_sources=batm_gravity!)
    set_initial_conditions!((x, y, z) -> (rho=batm_rho(x), p=batm_rho(x), bx=B0), sim)
    sim
end
# the largest Mach number over the run and the L1 density error at its end
function batm_errors(sim, tmax)
    g = sim.grid
    req = [batm_rho(Honghu.cellcenter(g, i, g.lo[2], g.lo[3])[1]) for i in g.lo[1]:g.hi[1]]
    mach = 0.0
    for c in 1:10
        run!(sim; tmax=c * tmax / 10, verbose=false)
        mach = max(mach, maximum(field(sim, :mach)[1]))
    end
    (mach=mach, density=sum(abs, vec(field(sim, :density)[1]) .- req) / sum(req))
end

# The Jeans wave of `jeans_wave` with a field along it: rho_A = B0^2/c_B0^2 everywhere under the
# global correction, gamma_A = 1 + rho_A at rho0 = 1, and the time-weighted system gives
# omega^2 = (c_s^2 k^2 - 4 pi G rho0) / gamma_A. A kick of rho u instead gives
# c_s^2 k^2 / gamma_A - 4 pi G rho0, which at gamma_A = 5 and k_J/k = 1/2 grows.
function bjeans(; kJ, boris=GlobalBoris(1.0), B0=2.0, n=64)
    sim, _ = P.jeans_wave(; n, kJ_over_k=kJ, mhd=true, boris)
    set_initial_conditions!(sim) do x, y, z
        rho = 1 + 1e-4 * cospi(2x)
        (rho=rho, p=rho^(5 / 3) / (5 / 3), bx=B0)
    end
    gA = boris === nothing ? 1.0 : 1 + B0^2 / boris.c^2
    sim, (2pi)^2 * (1 - kJ^2) / gA
end

# Per cell of the interior: rho, u (3 x cells), the energy E minus the kinetic energy (the
# internal and magnetic energy, which a kick must leave), and the Boris energy E_B.
function bcells(sim)
    U, rA = binterior(sim, sim.U), binterior(sim, sim.mw.rhoA)[1, :, :, :]
    rho = U[1, :, :, :]
    u = [U[1+d, :, :, :] ./ rho for d in 1:3]
    ke = (U[2, :, :, :] .^ 2 .+ U[3, :, :, :] .^ 2 .+ U[4, :, :, :] .^ 2) ./ (2 .* rho)
    u2 = u[1] .^ 2 .+ u[2] .^ 2 .+ u[3] .^ 2
    (rho=rho, u=u, eb=U[5, :, :, :] .- ke, EB=U[5, :, :, :] .+ rA .* u2 ./ 2)
end

@testset "Boris with momentum sources" begin
    # a stratified atmosphere with gamma_A up to 15 in its light half stays in equilibrium as
    # well as without the correction: over three sound crossings the largest Mach number and the
    # density error are 1.2e-2 and 1.6e-2, against 1.5e-2 and 1.5e-2 without it. Kicking rho u
    # instead of (rho + rho_A) u lets gravity outrun the slowed pressure: 2.0 and 0.36
    tmax = 3 / sqrt(5 / 3)
    ref = batm_errors(batm(), tmax)
    s = batm(boris=AdaptiveBoris(2.0))
    Honghu.boris_inertia!(s, timestep(s))
    gA = 1 .+ binterior(s, s.mw.rhoA)[1, :, 1, 1] ./ binterior(s, s.U)[1, :, 1, 1]
    @test maximum(gA) > 10 && minimum(gA) == 1                     # corrected only where light
    e = batm_errors(s, tmax)
    @test nrepaired(s) == 0
    @test e.mach < 1.5ref.mach && e.density < 1.5ref.density

    # self-gravity: the Jeans wave of the corrected system, oscillating and growing
    for kJ in (0.5, 2.0)
        sim, w2 = bjeans(; kJ)
        tmax = w2 > 0 ? pi / sqrt(w2) : 2 / sqrt(-w2)
        run!(sim; tmax, verbose=false)
        m, _ = P.jeans_amplitude(sim; kJ_over_k=kJ)
        lin = w2 > 0 ? 1e-4 * cos(sqrt(w2) * sim.t) : 1e-4 * cosh(sqrt(-w2) * sim.t)
        @test abs(m / lin - 1) < (w2 > 0 ? 1e-3 : 3e-3)            # 3.8e-4 and 1.5e-3
    end

    # c_B0 = Inf is the run without a correction, to the bit: self-gravity, a user source
    for mk in ((b) -> bjeans(; kJ=0.5, boris=b)[1], (b) -> batm(; boris=b))
        a, b = mk(nothing), mk(GlobalBoris(Inf))
        for _ in 1:20
            step!(a, 2e-3)
            step!(b, 2e-3)
        end
        @test a.U == b.U
    end

    # a constant acceleration as a user source equals the built-in field, with the correction
    # acting (the vortex at c_B0 = 1 corrects about half the cells)
    gext = (0.3, -0.5, 0.0)
    function gsrc!(sim, t, dt, order)
        g, U = sim.grid, sim.U
        for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
            Honghu._kick_cell!(U, i, j, k, dt, gext...)
        end
    end
    a = bot(boris=AdaptiveBoris(1.0), external_gravity=gext)
    b = bot(boris=AdaptiveBoris(1.0), strang_sources=gsrc!)
    dt = timestep(a)
    for _ in 1:10
        step!(a, dt)
        step!(b, dt)
    end
    @test count(>(0), binterior(a, a.mw.rhoA)) > length(binterior(a, a.mw.rhoA)) / 4
    @test isapprox(a.U, b.U; rtol=1e-13) && nrepaired(a) == nrepaired(b) == 0
    # a source that changes only the internal energy is left as it gave it
    heat!(sim, t, dt, order) = (sim.U[Honghu.IEGAS, :, :, :] .+= 0.01 * dt; nothing)
    a = bot(boris=AdaptiveBoris(1.0), strang_sources=heat!)
    step!(a)
    b = deepcopy(a)
    Honghu.boris_inertia!(a, timestep(a))
    Honghu.apply_strang_sources!(a, a.t, 1e-3, Honghu.SourceForward)
    heat!(b, b.t, 1e-3, Honghu.SourceForward)
    @test binterior(a, a.U) == binterior(b, b.U)

    # the bookkeeping of one step on a periodic box: each kick keeps rho and the internal energy,
    # adds rho g dt/2 to (rho + rho_A) u and the work rho g . (u + u')/2 dt/2 to E_B; the advance
    # conserves both; so the step changes sum (rho + rho_A) u by M g dt and keeps the mass
    sim = bot(boris=AdaptiveBoris(1.0), external_gravity=gext)
    step!(sim)
    twin = deepcopy(sim)
    dt = timestep(sim)
    Honghu.boris_inertia!(sim, dt)
    Q0 = bsums(sim)
    for part in (:kick, :advance, :kick)
        c0 = bcells(sim)
        q0 = bsums(sim)
        part === :kick ? Honghu.apply_gravity!(sim, dt / 2) : Honghu.advance_hydro!(sim, dt)
        c1 = bcells(sim)
        q1 = bsums(sim)
        if part === :kick
            @test c1.rho == c0.rho
            @test isapprox(c1.eb, c0.eb; rtol=1e-13)
            work = sum(dt / 2 .* c0.rho .* (gext[d] .* (c0.u[d] .+ c1.u[d]) ./ 2) for d in 1:3)
            @test isapprox(c1.EB .- c0.EB, work; rtol=1e-10, atol=1e-15)
        else
            @test all(isapprox(x, y; rtol=1e-13, atol=1e-12) for (x, y) in zip(q0, q1))
        end
    end
    Q1 = bsums(sim)
    @test isapprox(Q1[1], Q0[1]; rtol=1e-14)
    for d in 1:3
        @test isapprox(Q1[1+d] - Q0[1+d], Q0[1] * gext[d] * dt; rtol=1e-10, atol=1e-12)
    end
    step!(twin, dt)
    @test twin.U == sim.U                         # the step is that sequence (no repairs here)

    # a checkpoint read leaves rho_A NaN; the next step sets it before its first kick
    a = bot(boris=AdaptiveBoris(1.0), external_gravity=gext)
    for _ in 1:5
        step!(a)
    end
    path = tempname() * ".honghu"
    save_checkpoint(a, path)
    b = bot(boris=AdaptiveBoris(1.0), external_gravity=gext)
    load_checkpoint!(b, path)
    for _ in 1:5
        step!(a)
        step!(b)
    end
    @test a.U == b.U && all(isfinite, b.U)
    rm(path)
    # Self-gravity with a correction is continuous in the state: an ulp of density in one
    # cell moves the state by round-off after a step, as without the correction. Before the
    # Alfven speeds of the two-inertia HLLD bracketed S_M exactly, the kick's round-off sent
    # z-faces (Bz = 0) between HLLD and HLL and moved the state by 2e-2. The solve goes to
    # round-off (reltol is floored there), so that a V-cycle more or less in one run cannot
    # move the potential by the solver's tolerance; measured: 2.9e-16 of max|U|, 6e-3 with
    # Quokka's form of the root.
    function bgrav()
        sim = Simulation(; n=(12, 10, 8), mhd=true, boris=AdaptiveBoris(0.2), reconstruction=PLM(),
                         boundaries=Boundaries(Periodic()), gravity=SelfGravity(G=1.0, reltol=1e-14, abstol=0.0))
        set_initial_conditions!(sim) do x, y, z
            r2 = (x - 0.4)^2 + (y - 0.6)^2 + (z - 0.5)^2
            (rho=1.0 + 4exp(-r2 / 0.02), vx=0.1, p=r2 < 0.02 ? 2.0 : 0.5, bx=0.7, by=0.2)
        end
        sim
    end
    a, b = bgrav(), bgrav()
    b.U[1, 8, 8, 8] = nextfloat(b.U[1, 8, 8, 8])
    for _ in 1:2
        dt = timestep(a)
        step!(a, dt)
        step!(b, dt)
    end
    @test maximum(a.mw.rhoA) > 0
    @test maximum(abs, a.U .- b.U) < 1e-13 * maximum(abs, a.U)
end

# --- the radiation force on a gas with extra inertia ------------------------------------------

# The radiation drag of `boris_radiation_drag`: the largest error of u(t) over the run, in units
# of v0, at the step dt, against the exact solution with the inertia `M_of`'s background
# (`boris` itself by default). GlobalBoris(1) with b_x = 1 gives rho_A = 1, gamma_A = 2.
function brad_drag_error(boris, dt; groups=Honghu.GREY, M_of=boris)
    sim, tmax, _ = P.boris_radiation_drag(; boris, groups)
    _, _, exact = P.boris_radiation_drag(; boris=M_of)
    err = 0.0
    for _ in 1:round(Int, tmax / dt)
        step!(sim, dt)
        err = max(err, abs(field(sim, :vx)[1][1] - exact(sim.t)) / 0.1)
    end
    err, sim
end

# Sum over the interior of (rho + rho_A) u_x + sum_g F_g,x / (c chat), E + rho_A u^2/2 +
# (c/chat) sum_g E_g, and E + (c/chat) sum_g E_g, with the rho_A of the last step and one
# constant chat.
function brad_sums(sim, c, chat)
    U, R = binterior(sim, sim.U), binterior(sim, sim.R)
    rA = sim.mw.rhoA === nothing ? zeros(size(U)[2:end]) : binterior(sim, sim.mw.rhoA)[1, :, :, :]
    rho = U[1, :, :, :]
    u = [U[1+d, :, :, :] ./ rho for d in 1:3]
    u2 = u[1] .^ 2 .+ u[2] .^ 2 .+ u[3] .^ 2
    ng = ngroups(sim.radiation)
    F = sum(R[Honghu.gbase(g)+Honghu.IFRX, :, :, :] for g in 1:ng)
    Er = sum(R[Honghu.gbase(g)+Honghu.IERAD, :, :, :] for g in 1:ng)
    (P=sum((rho .+ rA) .* u[1] .+ F ./ (c * chat)),
     EB=sum(U[5, :, :, :] .+ rA .* u2 ./ 2 .+ (c / chat) .* Er),
     E=sum(U[5, :, :, :] .+ (c / chat) .* Er))
end

# The Orszag-Tang vortex of `bot`, radiating, with a uniform flux along x (0.3 c E in every
# group) so that the radiation pushes the gas as a whole: grey or two groups, constant or
# limited chat.
function brad_ot(; boris=nothing, groups=Honghu.GREY, limiter=ConstantChat(), beta=1, n=32)
    sim = bot(; n, boris, radiation=RadiationPhysics(c=10.0, chat=2.0, a_rad=1.0,
                                                     opacity=ConstantOpacity(5.0), groups=groups,
                                                     chat_limiter=limiter, beta_order=beta))
    for g in 1:ngroups(sim.radiation)
        b = Honghu.gbase(g)
        @views sim.R[b+Honghu.IFRX, :, :, :] .= 0.3 * 10.0 .* sim.R[b+Honghu.IERAD, :, :, :]
    end
    sim
end

# A photoionized hydrogen box, its gas moving across a field strong enough to correct every cell.
function bchem(boris)
    CGS = Honghu.CGS
    net = HydrogenIliev1(photon_energy=13.6 * CGS.eV, isothermal=1e4)
    rad = RadiationPhysics(c=CGS.c_light, chat=1e-3 * CGS.c_light, a_rad=CGS.a_rad, k_B=CGS.k_B,
                           opacity=ConstantOpacity(0.0), beta_order=0)
    sim = Simulation(n=(8, 1, 1), xhi=(1e20, 1.0, 1.0), mhd=true, boris=boris, radiation=rad,
                     eos=IdealGas(gamma=5 / 3, cv=cv_from_mu(1.0, 5 / 3)), boundaries=Boundaries(Periodic()),
                     chemistry=Photochemistry(net; solver=BackwardEulerChem()))
    m = species_masses(net)
    rho = 1e-3 * m[1]
    set_initial_conditions!(sim) do x, y, z
        (rho=rho * (1 + 0.2 * sinpi(2x / 1e20)), T=1e4, vx=1e6 * sinpi(2x / 1e20),
         by=sqrt(rho) * 1e7, X=(1 - 1e-3, 1e-3 * m[2] / m[1], 1e-3 * m[3] / m[1]),
         Erad=1e-3 * 13.6 * CGS.eV)
    end
    sim
end
@testset "Boris with radiation" begin
    rad = RadiationPhysics(c=10.0, chat=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0))
    @test Simulation(n=(8, 1, 1), mhd=true, radiation=rad, boris=AdaptiveBoris(1.0)).boris ==
          AdaptiveBoris(1.0)
    # The drag reference needs rho_A before the run, which the adaptive correction does not fix.
    @test_throws ArgumentError P.boris_radiation_drag(boris=AdaptiveBoris(10.0))

    # The drag of radiation on a gas with extra inertia relaxes as the exact solution with
    # M = rho + rho_A, at first order in dt (the flux update reads the velocity of the start of
    # the solve), grey and in two groups. Giving the impulse to rho u instead is, in this
    # uniform box, the run with no Boris, 0.13 v0 away from the corrected solution.
    for groups in (Honghu.GREY, RadiationGroups(0.1, 20.0, 2))
        for boris in (nothing, GlobalBoris(1.0))
            e2, _ = brad_drag_error(boris, 2e-3; groups)
            e1, sim = brad_drag_error(boris, 1e-3; groups)
            @test e1 < 5e-4 && e1 < 0.6 * e2                    # 4.5e-4 and 3.1e-4
            @test nrepaired(sim) == 0
        end
    end
    @test first(brad_drag_error(nothing, 1e-3; M_of=GlobalBoris(1.0))) > 0.1

    # What the coupling conserves with the correction: (rho + rho_A) u + F/(c chat), to
    # round-off, and E + rho_A u^2/2 + (c/chat) E_rad, to the Newton tolerance less what the IMEX
    # stage combination drops (alpha (1 - alpha) (rho + rho_A) |Delta u|^2/2); the physical
    # energy loses rho_A (u0^2 - u^2)/2, as under a gravity kick. Grey, two groups, and grey with
    # dust (through the multigroup driver).
    for kw in ((;), (groups=RadiationGroups(0.1, 20.0, 2),), (dust=BateKetoDust(coefficient=1.0),)),
        boris in (nothing, GlobalBoris(1.0))
        sim, _, _ = P.boris_radiation_drag(; boris, kw...)
        step!(sim, 1e-3)
        s0 = brad_sums(sim, 10.0, 10.0)
        for _ in 1:200
            step!(sim, 1e-3)
        end
        s1 = brad_sums(sim, 10.0, 10.0)
        @test isapprox(s1.P, s0.P; rtol=1e-14)
        @test isapprox(s1.EB, s0.EB; rtol=1e-7)                       # <= 3.9e-8
        boris === nothing || @test !isapprox(s1.E, s0.E; rtol=1e-5)    # 4.5e-5
    end

    # c_B0 = Inf is the run without a correction, to the bit: grey with the velocity terms and the
    # stability-bound chat (whose momentum block reads the gas inertia), and two groups with and
    # without the velocity terms (the multigroup driver's work bookkeeping at rho_A = 0)
    for kw in ((;), (limiter=StabilityBound(),), (groups=RadiationGroups(0.1, 20.0, 2), beta=0),
               (groups=RadiationGroups(0.1, 20.0, 2), beta=1))
        a, b = brad_ot(; n=16, kw...), brad_ot(; n=16, boris=GlobalBoris(Inf), kw...)
        dt = timestep(b)
        for _ in 1:5
            step!(a, dt)
            step!(b, dt)
        end
        @test a.U == b.U && a.R == b.R && a.B.b == b.B.b
    end

    # A radiating Orszag-Tang vortex with the adaptive correction, refused before: it runs with
    # no repairs, about half its cells corrected, and every step conserves the momentum of the
    # Boris system and the radiation together
    sim = brad_ot(boris=AdaptiveBoris(1.0))
    c, chat = 10.0, 2.0
    @test brad_sums(sim, c, chat).P > 0.1                # 0.3 c E / (c chat) summed, E ~ 0.66
    for _ in 1:10
        U0, R0 = copy(sim.U), copy(sim.R)
        step!(sim)
        P1 = brad_sums(sim, c, chat).P
        U1, R1 = copy(sim.U), copy(sim.R)
        copyto!(sim.U, U0)                         # the state before the step, with its rho_A
        copyto!(sim.R, R0)
        P0 = brad_sums(sim, c, chat).P
        copyto!(sim.U, U1)
        copyto!(sim.R, R1)
        @test isapprox(P1, P0; rtol=1e-13)
    end
    @test count(>(0), binterior(sim, sim.mw.rhoA)) > length(binterior(sim, sim.mw.rhoA)) / 4
    @test nrepaired(sim) == 0 && sim.diag.newton_failures == 0

    # The momentum block of the stability-bound chat reads the gas inertia rho + rho_A: with
    # rho_A = Inf the gas cannot move, as with the momentum frozen; rho_A = 1 lies between
    # that and no correction, in a cell where the momentum block binds (a gas of large heat
    # capacity, so the energy block does not)
    rad = RadiationPhysics(c=10.0, chat=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0),
                           chat_limiter=StabilityBound(), beta_order=1)
    sim = Simulation(n=(8, 1, 1), mhd=true, boris=GlobalBoris(1.0), radiation=rad,
                     eos=IdealGas(gamma=5 / 3, cv=1e3), boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=1.0, T=1.0, vx=0.1, bx=1.0, Erad=1.0 + 0.5sinpi(2x)), sim)
    function bchat(; kw...)
        a = similar(sim.rw.chat)
        Honghu.update_chat!(a, sim.U, sim.R, sim.eos, sim.radiation, sim.grid, sim.floors, 0.1;
                            bfield=sim.B, kw...)
        a
    end
    rA(x) = fill(x, 1, size(sim.U)[2:end]...)
    ideal, frozen, corrected = bchat(), bchat(update_momentum=false), bchat(rhoA=rA(1.0))
    @test bchat(rhoA=rA(0.0)) == ideal && bchat(rhoA=rA(Inf)) == frozen
    @test all(ideal .<= corrected .<= frozen) && corrected != ideal && corrected != frozen
    # and the value: the limiter's formula on a hand-built LocalCell whose inertia ratio is
    # taken at rho + rho_A; at rho + 2 rho_A (a wrong factor) it differs
    function bchat_cell(i, inertia)
        H = Honghu
        rho, Tg = H._cell_temperature(sim.U, sim.eos, i, 1, 1, sim.floors.rho, sim.floors.pressure, sim.B)
        dxmin, _, inv3 = H._grid_scales(sim.grid)
        hcap = 4 * rad.a_rad * Tg^3 / H.heat_capacity(sim.eos, rho, Tg)
        k = H.planck_opacity(rad.opacity, rho, Tg)
        w = H.LocalCell(rad.c * 0.1, H._signal_sum(rad.closure, sim.R, i, 1, 1, 1, rad.c, inv3), rho * k,
                        rho * k, hcap, dxmin, H._radiation_inertia(rad.closure, sim.R, i, 1, 1, rad.c, inertia(rho), 1))
        rad.c * H.chat_factor(rad.chat_limiter, rad.chat / rad.c, w)
    end
    binding = 0
    for i in sim.grid.lo[1]:sim.grid.hi[1]
        @test corrected[1, i, 1, 1] == bchat_cell(i, r -> r + 1.0)
        # where the momentum block still binds at rho + rho_A (the energy block sets the rest)
        if corrected[1, i, 1, 1] != frozen[1, i, 1, 1]
            binding += 1
            @test corrected[1, i, 1, 1] != bchat_cell(i, r -> r + 2.0)
        end
    end
    @test binding >= 4

    # Chemistry runs with the correction: it moves no momentum (no thermal opacity, no velocity
    # terms), so c_B0 = Inf is the run without one to the bit, and a box with gamma_A of 85 to
    # 124 burns cleanly
    a, b, c = bchem(nothing), bchem(GlobalBoris(Inf)), bchem(GlobalBoris(1e6))
    dt = 6e11
    for _ in 1:3
        step!(a, dt)
        step!(b, dt)
        step!(c, dt)
    end
    @test a.U == b.U && a.R == b.R
    @test minimum(field(c, :gamma_A)[1]) > 50
    @test nrepaired(c) == 0 && c.diag.chem_failures == 0 && c.diag.chem_cells > 0
end

# --- linear waves on a moving background ------------------------------------------------------

# The compared field of a wave: rho for the fast wave, b_y for the Alfven wave, at the cell
# centres, from the simulation and from the exact eigenmode at time t.
function bwave_fields(sim, exact, t, kind)
    g = sim.grid
    x = [g.xlo[1] + (i - 0.5) * g.dx[1] for i in 1:g.n[1]]
    q = kind === :fast ? field(sim, :density)[1][:, 1, 1] : field(sim, :by)[1][:, 1, 1]
    qe = [kind === :fast ? exact(xi, t).rho : exact(xi, t).by for xi in x]
    q, qe, kind === :fast ? 1.0 : 0.0
end

# Relative L1 error, and the largest deviation in units of the amplitude.
function bwave_error(sim, exact, t, kind)
    q, qe, q0 = bwave_fields(sim, exact, t, kind)
    sum(abs, q .- qe) / sum(abs, qe .- q0)
end
bwave_deviation(sim, exact, t, kind, amp) = maximum(abs, -(bwave_fields(sim, exact, t, kind)[1:2]...)) / amp

@testset "waves on a moving background" begin
    # v_A = 3 c_B, c_s = 0.5 c_B, u0 = 1.5 c_B, global correction (gamma_A = 10): both waves
    # travel at the closed-form speed and converge at second order
    for kind in (:alfven, :fast)
        errs = map((32, 64)) do n
            sim, tmax, exact = P.boris_wave(n=n, kind=kind, boris=GlobalBoris(1.0), reconstruction=PPM(),
                                            integrator=SSPRK2(), cfl=0.3)
            run!(sim; tmax, verbose=false)
            bwave_error(sim, exact, tmax, kind)
        end
        @test errs[2] < 1e-2
        @test log2(errs[1] / errs[2]) > 1.8
    end
    # the stability boundary of paper Eq. boris_cfl_boundary, sharp in 1D: a fast wave with
    # cell-to-cell noise in the velocity, PCM, 250 steps (linear throughout), stable at
    # nu S = 0.98 and growing at 1.02 (measured after 150 steps: 0.09 and 45 with forward
    # Euler, 0.52 and 11 with SSP-RK2, the same with both solvers)
    for integ in (ForwardEuler(), SSPRK2()), riemann in (HLLMHD(), HLLD())
        dev(c) = begin
            sim, _, exact = P.boris_wave(n=64, kind=:fast, noise=1.0, boris=GlobalBoris(1.0),
                                         reconstruction=PCM(), integrator=integ, riemann=riemann, cfl=c)
            for _ in 1:250
                step!(sim)
            end
            bwave_deviation(sim, exact, sim.t, :fast, 1e-6)
        end
        @test dev(0.98) < 3
        @test dev(1.02) > 100
    end
end

# --- the pulse, the MMT19 vortex and the jump of inertia ----------------------------------

# Relative L1 error of b_y in the dense region (x < 0.5) of the pulse problem.
function bpulse_error(sim, exact, t)
    g = sim.grid
    x = [g.xlo[1] + (i - 0.5) * g.dx[1] for i in 1:g.n[1]]
    by = field(sim, :by)[1][:, 1, 1]
    d = x .< 0.5
    ex = exact.(x[d], t)
    sum(abs, by[d] .- ex) / sum(abs, ex)
end

@testset "Boris problems: pulse, vortex, jump" begin
    # without a pulse both problems are contacts at rest in pressure balance: they stay at rest
    for b in (nothing, GlobalBoris(2.0), AdaptiveBoris(2.0), RempelBoris(2.0))
        sim, _, _ = P.boris_pulse(n=64, rho_low=1e-4, amplitude=0.0, boris=b)
        for _ in 1:50
            step!(sim)
        end
        @test maximum(abs, field(sim, :vx)[1]) < 1e-13 && maximum(abs, field(sim, :by)[1]) < 1e-13
        sim, _, _ = P.boris_pulse(n=32, kind=:fast, amplitude=0.0, boris=b)
        for _ in 1:50
            step!(sim)
        end
        @test maximum(abs, field(sim, :vx)[1]) < 1e-13
    end
    # the pulse: the adaptive scheme has the error of ideal MHD, the global one does not
    err(b) = begin
        sim, _, exact = P.boris_pulse(n=256, rho_low=1e-2, boris=b, cfl=0.3, integrator=SSPRK2())
        tmax = 0.2                                   # the first stage: the pulse in the dense gas
        run!(sim; tmax, verbose=false)
        bpulse_error(sim, exact, tmax)
    end
    ideal, adaptive, glob = err(GlobalBoris(Inf)), err(AdaptiveBoris(4.0)), err(GlobalBoris(4.0))
    # the error of ideal MHD varies by about 10% with a 0.2% change of the step (the limiter at the
    # peak of the pulse; 0.0071 at cfl = 0.3, 0.0078 to 0.0081 at 0.29 to 0.31), so the bound leaves
    # room for that; the global correction is 20 times worse
    @test adaptive < 1.25 * ideal
    @test glob > 0.1
    # the vortex of MMT19 runs where the flow is faster than c_B0
    sim, _ = P.orszag_tang_mmt19(n=32, boris=AdaptiveBoris(1.0))
    for _ in 1:20
        step!(sim)
    end
    @test nrepaired(sim) == 0 && bdivb(sim) < 1e-13
    # the reflection of an Alfven pulse at the contact of ideal MHD, (1 - 10)/(1 + 10)
    @test P.jump_exact(kind=:alfven, u0=0.0, g1=1.0, g2=1.0).R ≈ -9 / 11
end

# --- the coronal loop and the stratified layer ------------------------------------------

@testset "Boris problems: loop, layer" begin
    # the loop: twist in layer A only, and a step keeps div b and needs no repair
    sim, _ = P.coronal_loop(n=16, boris=AdaptiveBoris(2.0))
    m = P.loop_measures(sim)
    @test m.L_A > 0 && abs(m.L_B) < 1e-6 * m.L_A && m.E_perp == 0
    for _ in 1:5
        step!(sim)
    end
    @test bdivb(sim) < 1e-13 && nrepaired(sim) == 0
    @test P.loop_measures(sim).E_perp > 0                         # the vortex twists the field
    # the layer without a driver stays at rest in every mode
    for b in (nothing, GlobalBoris(2.0), AdaptiveBoris(2.0), RempelBoris(2.0))
        sim, _, after! = P.stratified_layer(amplitude=0.0, boris=b)
        for _ in 1:100
            step!(sim)
            after!(sim)
        end
        @test maximum(abs, field(sim, :vx)[1]) < 1e-13 && maximum(abs, field(sim, :vz)[1]) < 1e-13
    end
    # the driver imposes its velocity in the four bottom cells
    sim, _, after! = P.stratified_layer(kind=:alfven, amplitude=1e-3, boris=AdaptiveBoris(2.0))
    for _ in 1:10
        step!(sim)
        after!(sim)
    end
    vz = field(sim, :vz)[1][:, 1, 1]
    @test all(vz[1:4] .≈ P.strat_driver(sim.t; amplitude=1e-3, period=1.0)) && vz[5] != vz[4]
end

@testset "reconstruction of the specific internal energy" begin
    @test_throws ArgumentError Simulation(n=(8, 1, 1), reconstruct_eint=true)          # MHD only
    @test Simulation(n=(8, 1, 1), mhd=true).mw.eint == false
    # a uniform moving state stays uniform
    sim = Simulation(n=(16, 1, 1), mhd=true, reconstruct_eint=true, boundaries=Boundaries(Periodic()))
    set_initial_conditions!((x, y, z) -> (rho=1.0, p=0.6, vx=0.4, bx=0.7, by=0.3), sim)
    for _ in 1:10
        step!(sim)
    end
    @test maximum(abs, field(sim, :pressure)[1] .- 0.6) < 1e-13
    # the coarse loop that pressure reconstruction cannot run (16^3, rho_c = 1e-3, c_B0 = 4): with
    # the internal energy reconstructed, as Quokka does, it runs to t = 0.1 without a floor repair,
    # in 23 steps (measured); `maxsteps` stops a run whose time step collapses short of t = 0.1
    sim, _ = P.coronal_loop(n=16, rho_c=1e-3, boris=AdaptiveBoris(4.0), reconstruct_eint=true,
                            reconstruction=PPM(), integrator=SSPRK2(), cfl=0.3)
    run!(sim; tmax=0.1, maxsteps=25, verbose=false)
    @test sim.t ≈ 0.1 && nrepaired(sim) == 0
end

@testset "coronal loop at a strong contact, with shock flattening" begin
    # 32^3, corona 1e-4 (v_A = 100), adaptive at c_B0 = 8: the ideal cell at the edge of the dense layer
    # runs at the budget of the step next to a corona with gamma_A ~ 200, and without flattening its
    # pressure collapses at step 60; Quokka, whose flattening acts there from step ~26, runs to t = 0.2
    sim, _ = P.coronal_loop(n=32, rho_c=1e-4, boris=AdaptiveBoris(8.0), reconstruction=PPM(), integrator=SSPRK2(),
                            riemann=HLLD(), cfl=0.3, reconstruct_eint=true, flattening=true)
    for _ in 1:150
        step!(sim)
    end
    @test minimum(field(sim, :pressure)[1]) > 0.01 && nrepaired(sim) == 0
end

# The x line of a Quokka Boris run, as test/data/quokka holds it: columns x rho vx vy vz p by bz.
bread_quokka(name) = permutedims(reduce(hcat, [parse.(Float64, split(l))
                                               for l in eachline(joinpath(@__DIR__, "data", "quokka", name * ".txt"))
                                               if !startswith(l, "#")]))

@testset "Boris shock tube against Quokka" begin
    # Brio-Wu (gamma = 5/3) with PCM at a fixed step, in Quokka's chong/adaptive-boris branch and here:
    # the two-inertia HLLD, the rule and the stage agree to the digits Quokka writes
    for (name, b) in (("boris_tube_global", GlobalBoris(2.0)), ("boris_tube_adaptive", AdaptiveBoris(2.0)))
        ref = bread_quokka(name)
        sim, _ = P.brio_wu(n=256, gamma=5 / 3, boris=b, reconstruction=PCM(), integrator=SSPRK2(), riemann=HLLD(),
                           cfl=0.3, reconstruct_eint=true)
        for _ in 1:250
            step!(sim, 4e-4)
        end
        mine = hcat((field(sim, f)[1][:, 1, 1] for f in (:density, :vx, :vy, :vz, :pressure, :by, :bz))...)
        @test maximum(abs, mine .- ref[:, 2:8]) < 1e-11
    end
end
