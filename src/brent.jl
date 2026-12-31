# Brent's method as a loop that a device kernel can hold.
#
# `BracketedCoupling` hands its equation to a bracketing root-finder. The interface it
# takes one through is SciMLBase's, and its default is BracketingNonlinearSolve's `Brent`.
# The arithmetic of that method runs on a GPU; the solution object, return codes and
# verbosity around it do not compile there (GPUCompiler fails on `solve`, AMDGPU 2). So
# the loop is written out here, step for step the library's: the same points in the same
# order, and the same root and final bracket to the bit (`test/test_rootfind.jl` holds it
# to the library). The CPU runs it too, so both run the same code.
#
# Any other method goes to the library's `solve`, on the CPU only.

"""
    _bracketed_root(G, lo, hi, p, method; abstol, maxiters, flo, fhi) -> (u, left, right)

The root of `G(x, p)` in the bracket `lo < hi`, and the bracket the search ended with, by
`method`: a method of BracketingNonlinearSolve. `Brent()`, the default of
[`BracketedCoupling`](@ref), runs as the loop of this file, which also runs in a device
kernel. The caller judges convergence on what it needs small, not on a return code.
`flo` and `fhi` are `G` at `lo` and `hi`, for a caller that has them; the library's methods
evaluate them again.
"""
@inline function _bracketed_root(G::F, lo, hi, p, method; abstol, maxiters,
                                 flo=nothing, fhi=nothing) where {F}
    sol = solve(IntervalNonlinearProblem{false}(G, (lo, hi), p), method; abstol, maxiters)
    return (sol.u, sol.left, sol.right)
end

@inline function _bracketed_root(G::F, lo::T, hi::T, p, ::Brent; abstol::Real,
                                 maxiters::Int, flo=nothing, fhi=nothing) where {F,T}
    left, right = lo, hi
    tol = T(abstol)             # a solver's tolerance is a Float64 also in a Float32 run
    fl = flo === nothing ? G(left, p) : flo
    iszero(fl) && return (left, left, left)
    isnan(fl) && return (left, left, right)
    fr = fhi === nothing ? G(right, p) : fhi
    iszero(fr) && return (right, right, right)
    isnan(fr) && return (right, left, right)
    _same_signs(fl, fr) && return (left, left, right)

    # `b` is the best estimate, `c` the other end of the bracket, `a` the estimate before
    a, fa, b, fb, c, fc, d, e = _brent_order(left, fl, right, fr, right, fr, right - left,
                                             right - left)
    for _ in 1:maxiters
        (abs((c - b) / 2) < tol || nextfloat(left) == right) && return (b, left, right)
        d, e = _brent_step(a, fa, b, fb, c, fc, d, e, tol)
        xm = (c - b) / 2
        tol1 = 2 * eps(b) + tol
        # the minimum step: never less than `tol1`, taken towards the far end
        t = b + ((abs(d) > tol1 || abs(xm) <= tol1) ? d : copysign(tol1, xm))
        t = _inside(t, left, right)
        ft = G(t, p)
        iszero(ft) && return (t, t, t)
        isnan(ft) && return (t, left, right)
        if _same_signs(fl, ft)
            left, fl = t, ft
        else
            right, fr = t, ft
        end
        a, fa, b, fb, c, fc, d, e = _brent_order(b, fb, t, ft, c, fc, d, e)
    end
    return (b, left, right)
end

@inline _same_signs(x, y) = (x < 0 && y < 0) || (x > 0 && y > 0)

# Keep the root between `b` and `c`, and `b` the better of the two.
@inline function _brent_order(a, fa, b, fb, c, fc, d, e)
    if signbit(fb) == signbit(fc)
        c, fc = a, fa
        d = e = b - a
    end
    abs(fc) < abs(fb) && return (b, fb, c, fc, b, fb, d, e)
    return (a, fa, b, fb, c, fc, d, e)
end

# The next step `d` and the one before it `e` (Brent 1973, ch. 4; Numerical Recipes'
# `zbrent`): interpolate where that stays inside the bracket and shrinks faster than the
# step before last, bisect elsewhere.
@inline function _brent_step(a, fa, b, fb, c, fc, d, e, abstol)
    xm = (c - b) / 2
    tol1 = 2 * eps(b) + abstol
    (abs(xm) > tol1 && abs(e) >= tol1 && abs(fa) > abs(fb)) || return (xm, xm)
    s = fb / fa
    if a == c
        p = 2 * xm * s
        q = 1 - s
    else
        q = fa / fc
        r = fb / fc
        p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1))
        q = (q - 1) * (r - 1) * (s - 1)
    end
    p > 0 && (q = -q)
    p = abs(p)
    return 2 * p < min(3 * xm * q - abs(tol1 * q), abs(e * q)) ? (p / q, d) : (xm, xm)
end

# `t` strictly inside `(left, right)`.
@inline function _inside(t, left, right)
    isfinite(t) && left < t < right && return t
    isnan(t) && return left / 2 + right / 2
    return clamp(t, nextfloat(left), prevfloat(right))
end
