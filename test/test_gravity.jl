# Self-gravity: the multigrid Poisson solver, the isolated boundaries of James's
# method, and the gravity source in a simulation.
#
# FFTW is the oracle of the multigrid, and supplies the transforms of `FFTPoisson`, which is
# checked against the multigrid and against the equations it solves: on a periodic box (and with sine
# transforms along Dirichlet directions) it solves the same discrete equations as
# the multigrid, so the two must agree to the solver tolerance.

import FFTW

const _H = Honghu

# Cell-centre coordinates of interior index `m` along `d` of a grid with `n`, `dx`.
_xc(m, d, g, dx, xlo=0.0) = xlo + (m - g[d] - 0.5) * dx[d]

# A solver on the unit box (or `L`) with `rhs = f(x, y, z)` in the interior.
function _mg_problem(f, n; periodic, L=(1.0, 1.0, 1.0), xlo=(0.0, 0.0, 0.0), kw...)
    n = _H._tuple3(n)
    dx = ntuple(d -> L[d] / n[d], 3)
    mg = _H.MultigridPoisson(n, dx; periodic, kw...)
    g = _H._ghosts(n)
    ir, jr, kr = _H.interior_ranges(mg)
    for k in kr, j in jr, i in ir
        mg.rhs[i, j, k] = f(_xc(i, 1, g, dx, xlo[1]), _xc(j, 2, g, dx, xlo[2]),
                            _xc(k, 3, g, dx, xlo[3]))
    end
    return mg
end

_interior(mg) = mg.phi[_H.interior_ranges(mg)...]

# The FFT solution of the discrete problem: periodic directions by FFT, Dirichlet
# ones (order-2 ghosts, face value zero) by the sine transform DST-II, whose
# basis sin(pi m (i - 1/2) / n) is exactly the eigenvectors of that operator.
function _fft_oracle(b::Array{Float64,3}, dx, periodic)
    n = size(b)
    act = ntuple(d -> n[d] > 1, 3)
    ddims = Tuple(d for d in 1:3 if act[d] && !periodic[d])
    pdims = Tuple(d for d in 1:3 if act[d] && periodic[d])
    B = isempty(ddims) ? complex(b) : complex(FFTW.r2r(b, FFTW.RODFT10, ddims))
    isempty(pdims) || (B = FFTW.fft(B, pdims))
    lam(d, m) = !act[d] ? 0.0 :
                periodic[d] ? (2cos(2pi * (m - 1) / n[d]) - 2) / dx[d]^2 :
                (2cos(pi * m / n[d]) - 2) / dx[d]^2
    for k in 1:n[3], j in 1:n[2], i in 1:n[1]
        l = lam(1, i) + lam(2, j) + lam(3, k)
        B[i, j, k] = l == 0 ? 0.0 : B[i, j, k] / l
    end
    isempty(pdims) || (B = FFTW.ifft(B, pdims))
    x = real(B)
    isempty(ddims) || (x = FFTW.r2r(x, FFTW.RODFT01, ddims) ./ prod(2n[d] for d in ddims))
    return x
end

_maxrel(a, b) = maximum(abs, a .- b) / maximum(abs, b)

@testset "multigrid: periodic sinusoid converges at second order" begin
    # phi = sin(2 pi (x + y + z)) over the active directions, so the discrete
    # solution is the sinusoid with the discrete eigenvalue
    for (n1, n2) in (((32, 1, 1), (64, 1, 1)), ((16, 16, 1), (32, 32, 1)), ((16, 16, 16), (32, 32, 32)))
        errs = map((n1, n2)) do n
            D = count(>(1), n)
            act = n .> 1
            s(x, y, z) = sin(2pi * (act[1] * x + act[2] * y + act[3] * z))
            mg = _mg_problem((x, y, z) -> -D * (2pi)^2 * s(x, y, z), n; periodic=(true, true, true))
            st = _H.poisson_solve!(mg; reltol=1e-12)
            @test st.res <= st.target
            g = _H._ghosts(n)
            ir, jr, kr = _H.interior_ranges(mg)
            dx = 1 ./ n
            maximum(abs(mg.phi[i, j, k] - s(_xc(i, 1, g, dx), _xc(j, 2, g, dx), _xc(k, 3, g, dx)))
                    for k in kr, j in jr, i in ir)
        end
        @test log2(errs[1] / errs[2]) ≈ 2 atol = 0.06
    end
end

@testset "multigrid: Dirichlet boundaries converge at second order, every maxorder" begin
    for mo in (2, 3, 4)
        errs = map(((32, 32, 1), (64, 64, 1))) do n
            s(x, y, z) = sinpi(x) * sinpi(y)
            mg = _mg_problem((x, y, z) -> -2pi^2 * s(x, y, z), n; periodic=(false, false, false),
                             maxorder=mo)
            _H.poisson_solve!(mg; reltol=1e-12)
            g = _H._ghosts(n)
            ir, jr, kr = _H.interior_ranges(mg)
            dx = 1 ./ n
            maximum(abs(mg.phi[i, j, k] - s(_xc(i, 1, g, dx), _xc(j, 2, g, dx), 0.0))
                    for k in kr, j in jr, i in ir)
        end
        @test log2(errs[1] / errs[2]) ≈ 2 atol = 0.1
    end
end

@testset "multigrid equals the FFT solution of the same equations" begin
    rng_rhs(n) = (x, y, z) -> sin(7x + 3y^2 + 5z) + cos(11 * x * y) + 2z  # no symmetry to hide behind
    # periodic, including counts that coarsen to an odd bottom
    for n in ((32, 32, 32), (32, 16, 24), (64, 48, 1), (96, 1, 1))
        mg = _mg_problem(rng_rhs(n), n; periodic=(true, true, true), L=(1.0, 0.7, 1.3))
        b = copy(mg.rhs[_H.interior_ranges(mg)...])
        b .-= sum(b) / length(b)
        _H.poisson_solve!(mg; reltol=1e-12)
        phi = _interior(mg)
        @test _maxrel(phi, _fft_oracle(b, mg.dx, (true, true, true))) < 1e-10
        @test abs(sum(phi) / length(phi)) <= 1e-14 * maximum(abs, phi)
        # the default tolerance: the residual bound, through the operator's norm
        fill!(mg.phi, 0.0)
        mg.rhs[_H.interior_ranges(mg)...] .= b
        _H.poisson_solve!(mg)
        @test _maxrel(_interior(mg), _fft_oracle(b, mg.dx, (true, true, true))) < 1e-4
    end
    # periodic in x, Dirichlet in y and z, and Dirichlet everywhere, by sine
    # transforms: exact for order-2 ghosts only
    for per in ((true, false, false), (false, false, false), (false, true, false))
        n = (16, 24, 32)
        mg = _mg_problem(rng_rhs(n), n; periodic=per, maxorder=2)
        b = copy(mg.rhs[_H.interior_ranges(mg)...])
        _H.poisson_solve!(mg; reltol=1e-12)
        @test _maxrel(_interior(mg), _fft_oracle(b, mg.dx, per)) < 1e-10
    end
end

@testset "multigrid: the same bits on one thread and many" begin
    for per in ((true, true, true), (true, false, false))
        f = (x, y, z) -> exp(-20((x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2))
        a = _mg_problem(f, (32, 32, 32); periodic=per, threaded=true)
        b = _mg_problem(f, (32, 32, 32); periodic=per, threaded=false)
        _H.poisson_solve!(a)
        _H.poisson_solve!(b)
        @test a.phi == b.phi
    end
end

@testset "multigrid: a NaN in the right-hand side throws" begin
    # `rnorm > target` is false for a NaN, which once ended the solve at once and handed
    # back a NaN potential as solved
    f = (x, y, z) -> exp(-20((x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2))
    for per in ((true, true, true), (false, false, false))
        mg = _mg_problem(f, (16, 16, 16); periodic=per)
        mg.rhs[5, 6, 7] = NaN
        @test_throws ErrorException _H.poisson_solve!(mg)
    end
    sim = Simulation(n=(16, 16, 16), boundaries=Boundaries(Periodic()), gravity=SelfGravity(G=1.0, solver=:multigrid))
    set_initial_conditions!((x, y, z) -> (rho=1.0 + x, p=1.0), sim)
    Honghu.update_potential!(sim)                     # a good potential, cached as solved
    @test sim.gw.solved
    sim.U[Honghu.IRHO, sim.grid.lo...] = NaN
    @test_throws ErrorException Honghu.update_potential!(sim)
    # the failed solve leaves no potential behind to be read as current: every read
    # solves again, and throws again, rather than returning the last good potential
    @test !sim.gw.solved
    @test_throws ErrorException Honghu.update_potential!(sim)
    @test_throws ErrorException gravitational_potential(sim)
end

# --- isolated boundaries -----------------------------------------------------------

# A smooth compact sphere (disk in 2D) of radius R, f = (1 - r^2/R^2)^2, whose
# isolated potential is a polynomial inside and the monopole outside.
const _R = 0.3
_bump(r) = r < _R ? (1 - (r / _R)^2)^2 : 0.0

# An isolated solver on the unit box with rhs = f(x, y, z).
function _ob_problem(f, n)
    n = _H._tuple3(n)
    dx = ntuple(d -> 1.0 / n[d], 3)
    ob = _H.OpenBoundaryPoisson(n, dx)
    g = _H._ghosts(n)
    rhs = _H.poisson_rhs(ob)
    ir, jr, kr = _H.interior_ranges(ob)
    for k in kr, j in jr, i in ir
        rhs[i, j, k] = f(_xc(i, 1, g, dx), _xc(j, 2, g, dx), _xc(k, 3, g, dx))
    end
    return ob
end

# The fraction of cell (x, y, z) of size h inside the uniform sphere, by 16^3
# samples in the cells the surface crosses.
function _sphere_fraction(x, y, z, h; c=0.5, ns=16)
    r = sqrt((x - c)^2 + (y - c)^2 + (z - c)^2)
    r < _R - 0.87h && return 1.0
    r > _R + 0.87h && return 0.0
    s = 0
    for a in 1:ns, b in 1:ns, q in 1:ns
        s += (x + ((a - 0.5) / ns - 0.5) * h - c)^2 + (y + ((b - 0.5) / ns - 0.5) * h - c)^2 +
             (z + ((q - 0.5) / ns - 0.5) * h - c)^2 < _R^2
    end
    return s / ns^3
end

@testset "isolated: uniform sphere converges at second order in phi and g" begin
    # L phi = 1 inside R: phi = r^2/6 - R^2/2 inside, -R^3/(3r) outside
    phiex(r) = r < _R ? r^2 / 6 - _R^2 / 2 : -_R^3 / (3r)
    gex(r) = r < _R ? r / 3 : _R^3 / (3r^2)
    errs = map((16, 32)) do n
        h = 1 / n
        ob = _ob_problem((x, y, z) -> _sphere_fraction(x, y, z, h), (n, n, n))
        _H.poisson_solve!(ob; reltol=1e-12)
        p = ob.phi
        ep = eg = 0.0
        for k in 2:n+1, j in 2:n+1, i in 2:n+1
            x, y, z = (i - 1.5) * h - 0.5, (j - 1.5) * h - 0.5, (k - 1.5) * h - 0.5
            r = sqrt(x^2 + y^2 + z^2)
            ep += abs(p[i, j, k] - phiex(r))
            gx = (p[i+1, j, k] - p[i-1, j, k]) / 2h
            gy = (p[i, j+1, k] - p[i, j-1, k]) / 2h
            gz = (p[i, j, k+1] - p[i, j, k-1]) / 2h
            eg += abs(sqrt(gx^2 + gy^2 + gz^2) - gex(r))
        end
        (ep / n^3, eg / n^3)
    end
    @test log2(errs[1][1] / errs[2][1]) > 1.8
    @test log2(errs[1][2] / errs[2][2]) > 1.8
end

@testset "isolated: compact disk (2D) converges at second order" begin
    Q = _R^2 / 6               # the integral of the source over the disk, over 2pi
    function phiex(r)
        s = r / _R
        r >= _R && return Q * log(r)
        Q * log(_R) - _R^2 * ((1 / 4 - 1 / 8 + 1 / 36) - (s^2 / 4 - s^4 / 8 + s^6 / 36))
    end
    errs = map((32, 64)) do n
        ob = _ob_problem((x, y, z) -> _bump(hypot(x - 0.5, y - 0.5)), (n, n, 1))
        _H.poisson_solve!(ob; reltol=1e-12)
        h = 1 / n
        maximum(abs(ob.phi[i, j, 1] - phiex(hypot((i - 1.5) * h - 0.5, (j - 1.5) * h - 0.5)))
                for j in 2:n+1, i in 2:n+1)
    end
    @test log2(errs[1] / errs[2]) ≈ 2 atol = 0.1
end

@testset "isolated: 1D slab is the exact discrete Green's function sum" begin
    n = 64
    h = 1 / n
    fs = [abs((i - 0.5) * h - 0.45) < 0.2 ? 1.0 + 0.3sin(9i * h) : 0.0 for i in 1:n]
    ob = _ob_problem((x, y, z) -> 0.0, (n, 1, 1))
    _H.poisson_rhs(ob)[2:n+1, 1, 1] .= fs
    _H.poisson_solve!(ob; reltol=1e-12)
    # the 3-point Laplacian's Green's function is |x|/2 at cell-centre separations,
    # so the isolated solution is this sum, ghost cells included
    exact = [h * sum(abs(i - j) * h / 2 * fs[j] for j in 1:n) for i in 0:n+1]
    @test maximum(abs, ob.phi[:, 1, 1] .- exact) < 1e-9 * maximum(abs, exact)
end

@testset "isolated: the default reltol leaves the solver a small share of the error" begin
    # The stopping target is relative to the source. AMReX's, reltol * max(|f|, r0), let
    # the solver's error grow with the grid here, where James's second solve starts
    # from boundary values: 2.8% and 33% of the truncation error at 32^3 and 64^3,
    # against 0.1% and 0.2% now (docs/tests-gravity.md, "Cost of a solve").
    gex(r) = r < _R ? r / 3 : _R^3 / (3r^2)
    function gfield(ob, n)
        h, p = 1 / n, ob.phi
        [((p[i+1, j, k] - p[i-1, j, k]) / 2h, (p[i, j+1, k] - p[i, j-1, k]) / 2h,
          (p[i, j, k+1] - p[i, j, k-1]) / 2h) for i in 2:n+1, j in 2:n+1, k in 2:n+1]
    end
    for n in (32, 64)
        h = 1 / n
        mk() = _ob_problem((x, y, z) -> _sphere_fraction(x, y, z, h), (n, n, n))
        ref, ob = mk(), mk()
        _H.poisson_solve!(ref; reltol=1e-10)
        _H.poisson_solve!(ob)                                  # the default reltol, 1e-5
        G, Gref = gfield(ob, n), gfield(ref, n)
        rs = [sqrt(((i - 0.5)h - 0.5)^2 + ((j - 0.5)h - 0.5)^2 + ((k - 0.5)h - 0.5)^2)
              for i in 1:n, j in 1:n, k in 1:n]
        solver = sum(splat(hypot), map((a, b) -> a .- b, G, Gref))
        trunc = sum(abs.(map(splat(hypot), Gref) .- gex.(rs)))
        @test solver / trunc <= 0.05
    end
end

@testset "isolated: a tight reltol stops at the residual's round-off" begin
    # With boundary values the residual's round-off scales with |phi| / dx^2, not with
    # the source; a target of 1e-12 |f| is out of reach at n = 256 and must not throw.
    n = 256
    h = 1 / n
    fs = [abs((i - 0.5) * h - 0.45) < 0.2 ? 1.0 + 0.3sin(9i * h) : 0.0 for i in 1:n]
    ob = _ob_problem((x, y, z) -> 0.0, (n, 1, 1))
    _H.poisson_rhs(ob)[2:n+1, 1, 1] .= fs
    st = _H.poisson_solve!(ob; reltol=1e-12)
    @test st.res <= st.target
    exact = [h * sum(abs(i - j) * h / 2 * fs[j] for j in 1:n) for i in 0:n+1]
    @test maximum(abs, ob.phi[:, 1, 1] .- exact) < 1e-9 * maximum(abs, exact)
end

# James's boundary step done by brute force: the potential of every face charge at
# every face centre of the enlarged domain, with no moments and no interpolation.
function _direct_boundary!(ob)
    n, dx, ng, g = ob.n, ob.dx, ob.ngrow, _H._ghosts(ob.n)
    charges = Tuple{NTuple{3,Float64},Float64}[]
    for d in 1:3, side in 1:2
        e1, e2 = _H._others(d)
        for c in 1:n[e2], a in 1:n[e1]
            q = _H._dpdn(ob.inner.phi, d, side, a, c, n, g, dx) * dx[e1] * dx[e2]
            push!(charges, (ntuple(m -> m == d ? (side == 1 ? 0.0 : n[d] * dx[d]) :
                                        m == e1 ? (a - 0.5)dx[e1] : (c - 0.5)dx[e2], 3), q))
        end
    end
    for d in 1:3, side in 1:2
        e1, e2 = _H._others(d)
        F = ob.outer.bval[d][side]
        xd = side == 1 ? -ng[d] * dx[d] : (n[d] + ng[d]) * dx[d]
        Threads.@threads for lin in eachindex(F)
            fa, fc = Tuple(CartesianIndices(F)[lin])
            p = ntuple(m -> m == d ? xd : m == e1 ? (fa - 1 - ng[e1] + 0.5)dx[e1] :
                                (fc - 1 - ng[e2] + 0.5)dx[e2], 3)
            F[fa, fc] = -sum(q / (4pi * sqrt(sum(abs2, p .- x))) for (x, q) in charges)
        end
    end
end

@testset "isolated: James's multipole truncation alone" begin
    # The block moments (order 7), the coarse nodes and the 8-point interpolation
    # against the exact potential of the same face charges.
    for n in (16, 32)
        ob = _ob_problem((x, y, z) -> _bump(sqrt((x - 0.42)^2 + (y - 0.5)^2 + (z - 0.55)^2)), (n, n, n))
        _H.poisson_solve!(ob; reltol=1e-12)
        phiJ = copy(ob.phi)
        _direct_boundary!(ob)
        _H.poisson_solve!(ob.outer; reltol=1e-12)
        phiD = ob.outer.phi[(1:n+2).+ob.ngrow[1], (1:n+2).+ob.ngrow[2], (1:n+2).+ob.ngrow[3]]
        @test maximum(abs, phiJ .- phiD) < 1e-5 * maximum(abs, phiD)
    end
end

# Hockney & Eastwood: the density zero-padded to 2n and convolved by FFT with the
# continuum Green's function at cell-centre separations, the self term the cell
# average of the Green's function.
function _hockney_eastwood(f::Array{Float64,3}, h)
    n = size(f)
    D = count(>(1), n)
    N = map(m -> m > 1 ? 2m : 1, n)
    gr(r) = D == 3 ? -1 / (4pi * r) : log(r) / (2pi)
    pts = [((a - 0.5) / 40 - 0.5) * h for a in 1:40]
    self = D == 3 ? sum(gr(sqrt(x^2 + y^2 + z^2)) for x in pts, y in pts, z in pts) / 40^3 :
           sum(gr(hypot(x, y)) for x in pts, y in pts) / 40^2
    G = zeros(N)
    for I in CartesianIndices(G)
        r = sqrt(sum(q -> ((I[q] - 1 <= N[q] ÷ 2 ? I[q] - 1 : I[q] - 1 - N[q]) * h)^2, 1:3))
        G[I] = r == 0 ? self : gr(r)
    end
    F = zeros(N)
    F[1:n[1], 1:n[2], 1:n[3]] .= f
    return (real(FFTW.ifft(FFTW.fft(G) .* FFTW.fft(F))).*h^D)[1:n[1], 1:n[2], 1:n[3]]
end

@testset "isolated: multigrid against the Hockney-Eastwood FFT solution" begin
    # They solve different discretisations (the 7-point operator against the
    # continuum Green's function), so they agree to O(dx^2), not to the tolerance;
    # James's truncation, measured alone above, is far below that.
    for (n1, n2) in (((16, 16, 16), (32, 32, 32)), ((32, 32, 1), (64, 64, 1)))
        diffs = map((n1, n2)) do n
            ob = _ob_problem((x, y, z) -> _bump(sqrt((x - 0.42)^2 + (y - 0.5)^2 +
                                                     (n[3] > 1 ? (z - 0.55)^2 : 0.0))), n)
            f = copy(_H.poisson_rhs(ob)[_H.interior_ranges(ob)...])
            _H.poisson_solve!(ob; reltol=1e-12)
            he = _hockney_eastwood(f, 1 / n[1])
            _maxrel(ob.phi[_H.interior_ranges(ob)...], he)
        end
        @test log2(diffs[1] / diffs[2]) > 1.9
        @test diffs[2] < 1e-2
    end
end

@testset "isolated: a symmetric source gives a symmetric potential" begin
    n = 16
    ob = _ob_problem((x, y, z) -> _bump(sqrt((x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2)), (n, n, n))
    _H.poisson_solve!(ob; reltol=1e-12)
    p = ob.phi[2:n+1, 2:n+1, 2:n+1]
    s = maximum(abs, p)
    # not to the bit: red-black ordering and summation order are not mirror-symmetric
    @test maximum(abs, p .- reverse(p, dims=1)) < 1e-10 * s
    @test maximum(abs, p .- reverse(p, dims=3)) < 1e-10 * s
    @test maximum(abs, p .- permutedims(p, (2, 1, 3))) < 1e-10 * s
    @test maximum(abs, p .- permutedims(p, (3, 2, 1))) < 1e-10 * s
end

# --- the direct solver by FFT ------------------------------------------------------

# A solver on cells of size `dx` with a lumpy, sign-changing source, and its interior.
function _fft_problem(n, dx, periodic)
    fp = _H.FFTPoisson(n, dx; periodic)
    r = _H.interior_ranges(fp)
    b = [sin(0.9i + 0.2j * k) + 0.5cos(1.3j - 0.4i) + 0.3sin(0.7k) + 0.2 for i in 1:n[1], j in 1:n[2], k in 1:n[3]]
    _H.poisson_rhs(fp)[r...] .= b
    return fp, r, b
end

@testset "FFTPoisson equals the multigrid: periodic, and phi = 0 faces" begin
    # with maxorder = 2 the multigrid's ghosts are the odd images, so the equations are the
    # same and only the multigrid's tolerance is left; the ghost layer is compared too
    for (n, dx, per) in (((16, 16, 16), (0.1, 0.1, 0.1), (true, true, true)),
                         ((16, 12, 20), (0.1, 0.07, 0.05), (true, true, true)),
                         ((16, 12, 20), (0.1, 0.07, 0.05), (false, true, false)),
                         ((16, 12, 20), (0.1, 0.07, 0.05), (true, false, true)),
                         ((1, 24, 16), (1.0, 0.1, 0.2), (true, true, false)),
                         ((9, 15, 1), (0.1, 0.1, 1.0), (true, true, true)),
                         ((1, 1, 32), (1.0, 1.0, 0.1), (true, true, true)))
        fp, r, b = _fft_problem(n, dx, per)
        mg = _H.MultigridPoisson(n, dx; periodic=per, maxorder=2)
        mg.rhs[r...] .= b
        _H.poisson_solve!(mg; reltol=1e-12)
        st = _H.poisson_solve!(fp)
        @test st.cycles == 0
        @test _maxrel(fp.phi, mg.phi) < 1e-10
    end
end

@testset "the lattice Green's function solves L G = delta" begin
    for (n, dx) in (((12, 12, 12), (1.0, 1.0, 1.0)), ((12, 7, 10), (0.1, 0.03, 0.2)),
                    ((20, 20, 1), (1.0, 1.0, 1.0)), ((9, 1, 14), (0.01, 1.0, 0.03)),
                    ((1, 32, 1), (1.0, 0.1, 1.0)))
        G = _H._lattice_green(n, dx)
        act = filter(d -> n[d] > 1, 1:3)
        at(I...) = G[(abs.(I) .+ 1)...]           # even in every direction
        worst = 0.0
        for I in Iterators.product((0:(n[d] > 1 ? n[d] - 1 : 0) for d in 1:3)...)
            e(d) = ntuple(==(d), 3)
            l = sum((at((I .+ e(d))...) + at((I .- e(d))...) - 2at(I...)) / dx[d]^2 for d in act)
            worst = max(worst, abs(l - (I == (0, 0, 0))))
        end
        @test worst < 1e-10                       # 1e-13 at equal cell sizes
    end
    # Far from the source, where L G hardly shows an error: each value against half the step.
    # Round-off alone, measured at most 3e-14 here; 1e-12 leaves room for another CPU's, and
    # twice the step fails it on the flat cells, by 5e-9.
    for (n, dx) in (((1024, 2, 2), (1.0, 1.0, 1.0)), ((256, 2, 2), (1.0, 1.0, 0.01)))
        G, ref = _H._lattice_green(n, dx), _H._lattice_green(n, dx; h=0.0075)
        @test maximum(abs.(G .- ref) ./ abs.(ref)) < 1e-12
        n[1] == 256 && @test maximum(abs.(_H._lattice_green(n, dx; h=0.03) .- ref) ./ abs.(ref)) > 1e-10
    end
    # Watson's integral, and on the square lattice G(1, 1) - G(0, 0) = 1 / pi in units of -L
    @test _H._lattice_green((8, 8, 8), (1.0, 1.0, 1.0))[1] ≈ -0.252731009858663 rtol = 1e-12
    G2 = _H._lattice_green((40, 40, 1), (1.0, 1.0, 1.0))
    @test G2[2, 2, 1] - G2[1] ≈ 1 / pi rtol = 1e-12
    # the constants are the continuum's: V times -1/(4 pi r) and ln(r) / 2 pi far away
    G3 = _H._lattice_green((64, 8, 8), (0.1, 0.1, 0.1))
    @test G3[65, 1, 1] ≈ -0.1^3 / (4pi * 6.4) rtol = 1e-4
    @test G2[41, 41, 1] ≈ log(40sqrt(2)) / 2pi rtol = 1e-5
end

@testset "FFTPoisson, isolated: the multigrid's equations, without James's truncation" begin
    # the potential satisfies L phi = f in every cell, its ghost layer included, at sizes
    # that James's method refuses
    for (n, dx) in (((16, 16, 16), (0.1, 0.1, 0.1)), ((10, 7, 12), (0.1, 0.05, 0.2)),
                    ((15, 18, 1), (0.1, 0.2, 1.0)), ((1, 1, 32), (1.0, 1.0, 0.1)))
        fp, r, b = _fft_problem(n, dx, (false, false, false))
        _H.poisson_solve!(fp)
        l = map(CartesianIndices(r)) do I
            _H._laplacian(fp.phi, Tuple(I)..., ntuple(d -> n[d] > 1 ? dx[d]^-2 : 0.0, 3), Val(n .> 1))
        end
        @test _maxrel(l, b) < 1e-11
    end
    # James's method takes the boundary values from the continuum's Green's function, by
    # truncated expansions and interpolation: 9.7e-6 of the potential here
    n = 32
    ob = _ob_problem((x, y, z) -> _bump(sqrt((x - 0.42)^2 + (y - 0.5)^2 + (z - 0.55)^2)), (n, n, n))
    fp = _H.FFTPoisson((n, n, n), (1 / n, 1 / n, 1 / n); periodic=(false, false, false))
    _H.poisson_rhs(fp) .= _H.poisson_rhs(ob)
    _H.poisson_solve!(ob; reltol=1e-12)
    _H.poisson_solve!(fp)
    @test _maxrel(ob.phi, fp.phi) < 3e-5
end

@testset "FFTPoisson: a copy has plans of its own" begin
    fp, r, b = _fft_problem((8, 8, 8), (0.1, 0.1, 0.1), (false, false, false))
    _H.poisson_solve!(fp)
    phi = copy(fp.phi)
    c = deepcopy(fp)
    @test c.work === nothing && fp.work !== nothing && c.phi == phi && c.phi !== fp.phi
    _H.poisson_solve!(c)
    @test c.phi == phi && c.work.forward.plan != fp.work.forward.plan
    p = deepcopy([fp, fp])                       # one object stays one
    @test p[1] === p[2]
end

@testset "FFTPoisson: errors, and single precision" begin
    fp, r, b = _fft_problem((8, 8, 8), (0.1, 0.1, 0.1), (false, false, false))
    _H.poisson_solve!(fp)
    f32 = _H.FFTPoisson((8, 8, 8), (0.1f0, 0.1f0, 0.1f0); periodic=(false, false, false))
    _H.poisson_rhs(f32)[r...] .= b
    _H.poisson_solve!(f32)
    @test eltype(f32.phi) === Float32
    @test _maxrel(f32.phi, fp.phi) < 1e-5
    _H.poisson_rhs(fp)[3, 4, 5] = NaN
    @test_throws ErrorException _H.poisson_solve!(fp)
    # an array that no loaded package transforms: an error that says what to load, where
    # AbstractFFTs' own fallback would call itself without end
    err = try
        _H._fft_plans(reshape(1.0:8.0, 2, 2, 2), zeros(ComplexF64, 2, 2, 2), (1, 2, 3))
    catch e
        e
    end
    @test err isa ArgumentError && occursin("using FFTW", err.msg)
end

@testset "gravity: the solvers give the same run" begin
    # tight on the multigrid's side, so that the difference is the solvers' and not the
    # tolerance's; isolated, it is James's truncation
    function run_with(solver, bc, reltol)
        gravity = solver === nothing ? nothing :
                  SelfGravity(; G=2.0, solver, reltol, abstol=0.0, maxorder=2)
        sim = Simulation(; n=(16, 16, 16), boundaries=bc, gravity)
        set_initial_conditions!(sim) do x, y, z
            (rho=1.2 + 0.3sin(7x + 3y^2 + 5z) + 0.2cos(11x * y), vx=0.1, p=1.0)
        end
        for _ in 1:5
            step!(sim, 0.01)
        end
        return sim
    end
    mixed = Boundaries((Periodic(), Periodic()), (Outflow(), Outflow()), (Outflow(), Outflow()))
    for (bc, tol) in ((Boundaries(Periodic()), 1e-10), (mixed, 1e-10), (Boundaries(Outflow()), 1e-5))
        mg = run_with(:multigrid, bc, 1e-12)
        fft = run_with(:fft, bc, 1e-12)
        @test isapprox(fft.U, mg.U; rtol=tol)
        @test fft.diag.gravity_solves == mg.diag.gravity_solves == 6
        @test fft.diag.gravity_cycles == 0
        # no density stays within 1e-12, so :auto is :fft; at 0.03 it keeps a potential
        # over some steps, and the velocities change by less than that part of what gravity
        # gave them (measured 0.006; no gravity at all would be 1)
        @test run_with(:auto, bc, 1e-12).U == fft.U
        loose = run_with(:auto, bc, 0.03)
        @test 1 < loose.diag.gravity_solves < 6
        @test loose.U != fft.U
        none = run_with(nothing, bc, 1e-12)
        distance(a, b) = sqrt(sum(sum(abs2, field(a, q)[1] .- field(b, q)[1]) for q in (:vx, :vy, :vz)))
        @test distance(loose, fft) < 0.03 * distance(fft, none)
    end
end

# --- self-gravity in a simulation --------------------------------------------------

const _PG = Honghu.Problems

# Cold uniform-sphere free fall: r = r0 cos^2 b, t = (b + sin b cos b) / sqrt(2 G M / r0^3).
function _freefall_density(t; rho0=10.0, G=1.0)
    w = sqrt(2G * (4 / 3) * pi * rho0)
    b = 0.0
    for _ in 1:50
        b -= ((b + sin(b) * cos(b)) / w - t) / ((1 + cos(2b)) / w)
    end
    return rho0 / cos(b)^6
end

# A lumpy periodic state, at rest or moving, with scalars.
function _lumpy(; n=(16, 16, 16), kw...)
    sim = Simulation(; n, boundaries=Boundaries(Periodic()), kw...)
    set_initial_conditions!(sim) do x, y, z
        (rho=1 + 0.5 * sinpi(2x) * cospi(2y) + 0.3 * cospi(2z), vx=0.1 * sinpi(2y),
         vy=-0.2 * cospi(2z), vz=0.05, p=1.0 + 0.2 * sinpi(2x + 2z))
    end
    return sim
end

@testset "gravity: construction and its errors" begin
    @test_throws UndefKeywordError SelfGravity()
    @test_throws ArgumentError SelfGravity(G=0.0)
    @test_throws ArgumentError SelfGravity(G=-1.0)
    @test_throws ArgumentError Simulation(n=16, hydro=false, radiation=RadiationPhysics(c=1.0, a_rad=1.0, opacity=ConstantOpacity(1.0)),
                                          gravity=SelfGravity(G=1.0))
    # isolated 3D: James's method needs n % 8 == 0, the default solver does not
    @test_throws ArgumentError Simulation(n=12, gravity=SelfGravity(G=1.0, solver=:multigrid))
    @test Simulation(n=12, gravity=SelfGravity(G=1.0)).gw.solver isa Honghu.FFTPoisson
    # Quokka's rule over the active directions
    per = Boundaries((Periodic(), Periodic()), (Outflow(), Outflow()), (Outflow(), Outflow()))
    @test Simulation(n=16, boundaries=Boundaries(Periodic()), gravity=SelfGravity(G=1.0)).gw.kind === :periodic
    @test Simulation(n=16, boundaries=per, gravity=SelfGravity(G=1.0)).gw.kind === :mixed
    @test Simulation(n=16, gravity=SelfGravity(G=1.0)).gw.kind === :isolated
    @test Simulation(n=(16, 16, 1), boundaries=per, gravity=SelfGravity(G=1.0)).gw.kind === :mixed
    @test Simulation(n=(32, 1, 1), boundaries=per, gravity=SelfGravity(G=1.0)).gw.kind === :periodic
end

@testset "gravity: the kick changes momentum and kinetic energy only" begin
    for mhd in (false, true)
        sim = if mhd
            s = Simulation(n=(16, 16, 1), boundaries=Boundaries(Periodic()), mhd=true,
                           gravity=SelfGravity(G=1.0))
            set_initial_conditions!(s) do x, y, z
                (rho=1 + 0.5 * sinpi(2x) * cospi(2y), vx=0.1, p=1.0, bx=0.3, by=0.2 * sinpi(2x))
            end
            s
        else
            _lumpy(nscalars=2, gravity=SelfGravity(G=1.0))
        end
        U0 = copy(sim.U)
        B0 = mhd ? deepcopy(sim.B.b) : nothing
        p0 = primitives(sim)
        Honghu.apply_gravity!(sim, 0.05)
        @test sim.U[Honghu.IRHO, :, :, :] == U0[Honghu.IRHO, :, :, :]
        @test sim.U[Honghu.NHYDRO+1:end, :, :, :] == U0[Honghu.NHYDRO+1:end, :, :, :]
        @test sim.U[Honghu.IMX:Honghu.IMZ, :, :, :] != U0[Honghu.IMX:Honghu.IMZ, :, :, :]
        mhd && @test sim.B.b == B0
        # the pressure is the internal energy's, untouched up to round-off
        @test primitives(sim)[Honghu.IPRE, :, :, :] ≈ p0[Honghu.IPRE, :, :, :] rtol = 1e-12
    end
end

@testset "gravity: a periodic box conserves momentum" begin
    # sum (L phi)(D phi) = 0 for the circulant Laplacian and central difference, so
    # a kick conserves momentum up to the solver's residual, whatever the density
    for (tol, solver) in ((1e-6, :multigrid), (1e-12, :multigrid), (1e-13, :fft))
        sim = Simulation(n=(16, 16, 16), boundaries=Boundaries(Periodic()),
                         gravity=SelfGravity(; G=2.0, reltol=tol, abstol=0.0, solver))
        set_initial_conditions!(sim) do x, y, z
            (rho=1.2 + 0.3sin(7x + 3y^2 + 5z) + 0.2cos(11x * y) + 0.1z, p=1.0)
        end
        U0 = copy(sim.U)
        Honghu.apply_gravity!(sim, 1.0)
        for d in 1:3
            dP = sim.U[1+d, :, :, :] .- U0[1+d, :, :, :]
            @test abs(sum(dP)) < 100tol * sum(abs, dP)
        end
        @test abs(sum(gravitational_potential(sim))) < 1e-13 * sum(abs, gravitational_potential(sim))
    end
end

@testset "gravity: one solve per step, and a new one when the density changes ($solver)" for solver in (:multigrid, :fft)
    sim = _lumpy(gravity=SelfGravity(; G=1.0, solver))
    for _ in 1:4
        step!(sim)
    end
    @test sim.diag.gravity_solves == 5            # one at the start, one per step
    U0 = copy(sim.U)
    phi, _ = field(sim, :phi)                     # a read changes nothing, solves nothing
    @test sim.U == U0
    @test sim.diag.gravity_solves == 5
    sim.U[Honghu.IRHO, 5, 6, 7] *= 1.01           # any edit between steps
    step!(sim)
    @test sim.diag.gravity_solves == 7
    sim.U[Honghu.IRHO, 5, 6, 7] = -1.0            # ... and a floor, which changes it too
    Honghu.enforce_state!(sim)
    step!(sim)
    @test sim.diag.gravity_solves == 9
end

@testset "gravity: solver = :auto solves when the old potential fails the tolerance" begin
    @test SelfGravity(G=1.0).solver === :auto
    @test_throws ArgumentError SelfGravity(G=1.0, solver=:cg)
    # the FFT has the ghost cells of one order, so another is refused, not ignored
    @test_throws r"maxorder = 2" SelfGravity(G=1.0, maxorder=3)
    @test (SelfGravity(G=1.0).maxorder, SelfGravity(G=1.0, solver=:multigrid).maxorder) == (2, 3)
    # 4 pi G rho on a periodic box, less its mean, has norm F; a change of the density by
    # d leaves a residual of 4 pi G d
    mk(; kw...) = _lumpy(; gravity=SelfGravity(; G=1.0, reltol=1e-3, abstol=0.0, kw...))
    sim = mk()
    Honghu.update_potential!(sim)
    rho = Honghu.primitives(sim)[Honghu.IRHO, :, :, :]
    limit = 1e-3 * maximum(abs, rho .- sum(rho) / length(rho))
    bump!(s, d) = (s.U[Honghu.IRHO, 8, 8, 8] += d; Honghu.update_potential!(s); s.diag.gravity_solves)
    phi = copy(sim.gw.solver.phi)
    @test bump!(sim, 0.4limit) == 1
    @test sim.gw.solver.phi == phi
    @test bump!(sim, 0.4limit) == 1
    @test bump!(sim, 0.4limit) == 2               # the third small change passes the tolerance
    @test sim.gw.solver.phi != phi
    @test bump!(sim, 0.4limit) == 2               # counted from the new solve
    @test bump!(sim, 1.1limit) == 3
    # a potential kept is a potential of the past, which `warm_start = false` refuses
    @test (s = mk(warm_start=false); Honghu.update_potential!(s); bump!(s, 1e-3limit)) == 2
    @test_throws ErrorException bump!(sim, NaN)
    @test_throws ErrorException bump!(sim, 0.0)   # and again: a failed solve is not kept
end

@testset "gravity: restart from a checkpoint" begin
    # `:auto` warm, the default of a gas run, at a tolerance at which it keeps a potential
    # over a step; the restart, which has none, solves (measured 1.6e-4, where gravity itself
    # changes the state by 0.019)
    for (warm, solver, reltol, tol) in ((false, :multigrid, 1e-5, 0), (true, :multigrid, 1e-5, 1e-7), (false, :fft, 1e-5, 0),
                                        (false, :auto, 1e-5, 0), (true, :auto, 0.1, 5e-4))
        mk() = _lumpy(gravity=SelfGravity(; G=1.0, warm_start=warm, solver, reltol, abstol=min(reltol, 1e-5)))
        a = mk()
        for _ in 1:3
            step!(a, 0.01)
        end
        path = tempname()
        save_checkpoint(a, path)
        for _ in 1:3
            step!(a, 0.01)
        end
        b = mk()
        load_checkpoint!(b, path * ".honghu")
        for _ in 1:3
            step!(b, 0.01)
        end
        if warm
            # the restart solves from zero, the run from its last potential: equal to
            # the tolerance, not to the bit
            @test b.U ≈ a.U rtol = tol
            @test b.U != a.U
        else
            @test b.U == a.U
        end
    end
end

@testset "gravity: isolated solver, the same bits on one thread and many" begin
    f = (x, y, z) -> _bump(sqrt((x - 0.42)^2 + (y - 0.5)^2 + (z - 0.55)^2))
    a, b = _ob_problem(f, (32, 32, 32)), _ob_problem(f, (32, 32, 32))
    b = let ob = _H.OpenBoundaryPoisson((32, 32, 32), (1 / 32, 1 / 32, 1 / 32); threaded=false)
        _H.poisson_rhs(ob) .= _H.poisson_rhs(a)
        ob
    end
    _H.poisson_solve!(a)
    _H.poisson_solve!(b)
    @test a.phi == b.phi
end

@testset "gravity: Jeans wave against linear theory" begin
    # oscillating (kJ/k = 1/2, half a period) and growing (kJ/k = 2, to gamma t = 2);
    # without gravity the first would end at -0.886 A and the second at A
    for (r, tol) in ((0.5, 1e-3), (2.0, 2e-3)), n in (64, (32, 32, 1))
        sim, tmax = _PG.jeans_wave(; n, kJ_over_k=r)
        run!(sim; tmax, verbose=false)
        m, l = _PG.jeans_amplitude(sim; kJ_over_k=r)
        @test abs(m - l) < (n isa Integer ? tol : 5tol) * abs(l)
    end
end

@testset "gravity: second order in time" begin
    # fixed grid, so the spatial error is the same in every run; dt against dt/16
    amp(nsteps) = begin
        sim, tmax = _PG.jeans_wave(n=32, kJ_over_k=2.0)
        for _ in 1:nsteps
            step!(sim, tmax / nsteps)
        end
        _PG.jeans_amplitude(sim; kJ_over_k=2.0)[1]
    end
    ref = amp(256)
    e = [abs(amp(m) - ref) for m in (16, 32)]
    @test log2(e[1] / e[2]) > 1.9
end

@testset "gravity: the sphere falls freely" begin
    # Quokka's SphericalCollapse at 16^3 to t = 0.01; its core is uniform and its
    # pressure negligible, so the central density follows cold free fall
    sim, _ = _PG.spherical_collapse(n=16)
    run!(sim; tmax=0.01, verbose=false)
    rho, _ = field(sim, :density)
    @test sum(rho[8:9, 8:9, 8:9]) / 8 ≈ _freefall_density(sim.t) rtol = 1e-4
    @test nrepaired(sim) == 0
end

# --- against Quokka's SphericalCollapse ----------------------------------------------

include("quokka_hllc.jl")

_read_quokka(name) = permutedims(reduce(hcat, [parse.(Float64, split(l))
                                               for l in eachline(joinpath(@__DIR__, "data", "quokka", name * ".txt"))
                                               if !startswith(l, "#")]))

# Quokka's collapse at 16^3 with PCM, RK2 and Quokka's HLLC, run `nsteps` of `dt` in
# Quokka's order or with Strang kicks; the x line through y = z = -0.0375.
function _collapse_line(dt, nsteps, order)
    sim, _ = _PG.spherical_collapse(n=16, reconstruction=PCM(), integrator=SSPRK2(),
                                    riemann=QuokkaHLLC(),   # and Quokka's Poisson solver
                                    gravity=SelfGravity(G=1.0, reltol=1e-12, abstol=0.0, solver=:multigrid))
    for _ in 1:nsteps
        order === :quokka ? Honghu._step_quokka_order!(sim, dt) : step!(sim, dt)
    end
    @test nrepaired(sim) == 0
    return hcat(field(sim, :density)[1][:, 8, 8], field(sim, :vx)[1][:, 8, 8],
                field(sim, :phi)[1][:, 8, 8])
end

_reldiff(m, ref, w=axes(m, 1)) = [maximum(abs, m[w, c] .- ref[w, c+1]) / maximum(abs, ref[w, c+1]) for c in 1:3]

@testset "gravity: the initial potential of SphericalCollapse is Quokka's" begin
    # James's method transliterated: block moments, margin, interpolation, maxorder 4
    sim, _ = _PG.spherical_collapse(n=32, gravity=SelfGravity(G=1.0, reltol=1e-12, abstol=0.0, solver=:multigrid))
    ref = _read_quokka("collapse32_init")
    @test maximum(abs, gravitational_potential(sim)[:, 16, 16] .- ref[:, 4]) < 1e-10 * maximum(abs, ref[:, 4])
end

@testset "gravity: Quokka's order reproduces Quokka's SphericalCollapse" begin
    # The solve, the boundaries of James's method and the kick are Quokka's: in Quokka's
    # order (advance, solve, kick dt) the two codes agree to round-off over 10 steps.
    # Later a difference starts in the near-vacuum cells at the walls and grows there
    # (to 7e-7 in vx by step 100, on this line), not from the gravity: it is absent
    # for 10 steps although the kick acts from the first, and a 1e-15 perturbation of
    # Honghu's own run stays below 1e-12.
    d = _reldiff(_collapse_line(1e-4, 10, :quokka), _read_quokka("collapse16_10steps"))
    @test all(d .< 1e-11)
    d = _reldiff(_collapse_line(1e-4, 100, :quokka), _read_quokka("collapse16_t0.01_dt1e-4"))
    @test d[1] < 1e-8 && d[2] < 2e-6 && d[3] < 1e-5
end

@testset "gravity: Strang kicks differ from Quokka at first order in dt" begin
    # N Quokka steps are the Strang sequence without its first half-kick and with an
    # extra one at the end, so the difference is O(dt) and does not accumulate
    d = [_reldiff(_collapse_line(dt, round(Int, 0.004 / dt), :strang),
                  _read_quokka("collapse16_t0.004_dt" * tag), 2:15)[2]
         for (dt, tag) in ((1e-4, "1e-4"), (5e-5, "5e-5"), (2.5e-5, "2.5e-5"))]
    @test d[1] / d[2] ≈ 2 atol = 0.2
    @test d[2] / d[3] ≈ 2 atol = 0.2
end
