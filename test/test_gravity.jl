# Self-gravity: the multigrid Poisson solver, the isolated boundaries of James's
# method, and the gravity source in a simulation.
#
# FFTW is the oracle, never the solver: on a periodic box (and with sine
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
