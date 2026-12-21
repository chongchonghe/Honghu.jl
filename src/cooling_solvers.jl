# The integrators of a cooling law over a step in one cell (`AbstractCoolingSolver`).
#
#   - `ExactCooling` integrates the interpolant of a `ResampledCooling` table exactly, by
#     the idea of Townsend (2009): it is the default for a table.
#   - `HeunEulerCooling` is Quokka's explicit adaptive Heun-Euler pair
#     (`rk_adaptive_integrate` with `rk12_single_step`, `math/ODEIntegrate.hpp`), for any
#     law: the generic default, and the integrator that reproduces Quokka's runs.
#
# Both integrate dE/dt = R(E) + heat at fixed density. `docs/cooling.md` §2.3 compares them.

# The most work one cell may report: `cooling_step!` packs it in 30 bits (`_cool_pack`), so
# the solvers refuse a `max_steps` or `max_segments` above it rather than let it saturate.
const _COOL_NMAX = (1 << 30) - 1

"""
    HeunEulerCooling(; reltol = 1e-4, abstol_fraction = 0.01, max_steps = 2000)

Quokka's explicit adaptive Heun-Euler pair (`rk_adaptive_integrate` with
`rk12_single_step`): Heun's method (SSP-RK2) advances the energy, its difference from the
forward Euler step estimates the error, and a substep is accepted if that error is below
`reltol E + abstol`, `abstol = abstol_fraction` times the energy of the temperature floor.
The first substep is a tenth of the cooling time, the next is scaled by the error to the
power `-1/2` (at most by 20, less after a rejection), and a cell that needs more than
`max_steps` substeps keeps the energy reached and counts as a failure (`max_steps` is at
most 2^30 - 1, what the work count of a cell holds). The defaults are
Quokka's. Two guards are Honghu's: a cooling substep that ends at or below the energy of
the temperature floor ends the integration there (the solution is monotone, so it would
not come back), and an error estimate that is not finite (a rate that diverges in the
trial step) shrinks the substep by `eta_min_multiple` instead of setting it to zero.

It needs only [`net_heating_rate`](@ref), so it integrates any
[`AbstractCoolingFunction`](@ref), and it is the default for every law but
[`ResampledCooling`](@ref). Its error is controlled, not zero; for a table,
[`ExactCooling`](@ref) is exact and cheaper.
"""
struct HeunEulerCooling <: AbstractCoolingSolver
    reltol::Float64
    abstol_fraction::Float64
    max_steps::Int
end

function HeunEulerCooling(; reltol::Real=1e-4, abstol_fraction::Real=0.01, max_steps::Integer=2000)
    reltol > 0 && abstol_fraction > 0 && max_steps > 0 ||
        throw(ArgumentError("HeunEulerCooling needs positive reltol, abstol_fraction and max_steps"))
    max_steps <= _COOL_NMAX ||
        throw(ArgumentError("max_steps must be at most $_COOL_NMAX (2^30 - 1, what a cell's work count holds), got $max_steps"))
    return HeunEulerCooling(Float64(reltol), Float64(abstol_fraction), Int(max_steps))
end

Base.show(io::IO, s::HeunEulerCooling) =
    print(io, "HeunEulerCooling(reltol = ", s.reltol, ")")

@inline function integrate_cooling(s::HeunEulerCooling, f, eos, rho, heat, E0, dt, Efloor)
    rhs(E) = net_heating_rate(f, eos, rho, E) + heat
    reltol, abstol = s.reltol, s.abstol_fraction * Efloor
    # Quokka's step controller (`rk_adaptive_integrate`), its constants included.
    eta_max, eta_errfail_prev, eta_errfail_again, eta_min_multiple = 20.0, 1.0, 0.3, 0.1
    dt_guess = 0.1 * abs(E0 / rhs(E0))
    time = zero(dt)
    h = isnan(dt_guess) ? dt : dt_guess
    y = E0
    for i in 1:s.max_steps
        time + h > dt && (h = dt - time)
        step_ok = false
        for k in 0:6
            k1 = h * rhs(y)
            k2 = h * rhs(y + k1)
            ynew = y + (k1 + k2) / 2              # Heun; its difference from Euler is the error
            epsilon = abs((k2 - k1) / 2) / (reltol * y + abstol)
            # Inf^(-1/2) is 0, which would freeze the substep at h = 0 for good. Quokka's
            # epsilon^(-1/2) as 1/sqrt: both correctly rounded on every device, where `^`
            # is a library's and differs in the last bit from one compilation to another,
            # which the accept-reject test turns into a different substep sequence.
            eta = isfinite(epsilon) ? inv(sqrt(epsilon)) : eta_min_multiple
            if epsilon < 1
                # cooled to the floor: the solution is monotone and would stay below it
                ynew < y && ynew <= Efloor && return Efloor, i, true
                y = ynew
                time += h
                h *= k == 0 ? min(eta, eta_max) : min(eta, eta_errfail_prev)
                step_ok = true
                break
            end
            k == 1 && (eta = min(eta, eta_errfail_again))
            k > 1 && (eta = clamp(eta, eta_min_multiple, eta_errfail_again))
            h *= eta
        end
        step_ok || return y, s.max_steps, false
        time >= dt && return y, i, true
    end
    return y, s.max_steps, false
end

"""
    ExactCooling(; max_segments = 10_000)

Integrates the net heating rate of a [`ResampledCooling`](@ref) table, plus the uniform
heating, exactly: the energy after `dt` is that of the table's interpolant to round-off,
whatever `dt` is against the cooling time, with no tolerance and no substep limit. The
default solver for a table.

At fixed density the interpolated rate is linear in the [`fast_lg`](@ref) coordinate `x`
of the specific energy inside each table cell, and `e` is linear in `x` inside each octave
(a power of two). On a piece where both hold, `dx/dt = p + q (x - x_a)` is linear, with the
solution `x - x_a = (p/q)(exp(q t) - 1)` and the time to reach the end of the piece in
closed form. The solver walks from piece to piece in the direction the rate points until
the time is used up, as Townsend (2009) does for a piecewise power law. A scalar
autonomous equation is monotone, so the walk never turns back: where the rate changes
sign inside a piece, the energy approaches the root and never crosses it, and the solver
stops there. Cooling stops at the energy of the temperature floor.

The work is the number of pieces crossed, a few per cell in most steps and at most the
nodes and octaves between the start and the end. `max_segments` (at most 2^30 - 1) bounds
it, for a gas heated without limit beyond the table.
"""
struct ExactCooling <: AbstractCoolingSolver
    max_segments::Int
end

function ExactCooling(; max_segments::Integer=10_000)
    max_segments > 0 || throw(ArgumentError("max_segments must be positive"))
    max_segments <= _COOL_NMAX ||
        throw(ArgumentError("max_segments must be at most $_COOL_NMAX (2^30 - 1, what a cell's work count holds), got $max_segments"))
    return ExactCooling(Int(max_segments))
end

Base.show(io::IO, ::ExactCooling) = print(io, "ExactCooling()")

supports_cooling(::ExactCooling, ::AbstractCoolingFunction) = false
supports_cooling(::ExactCooling, ::ResampledCooling) = true

"""
    default_cooling_solver(f::AbstractCoolingFunction)

The solver [`Cooling`](@ref) uses for `f` unless told otherwise: [`ExactCooling`](@ref)
for a [`ResampledCooling`](@ref) table, [`HeunEulerCooling`](@ref) for any other law.
"""
default_cooling_solver(::AbstractCoolingFunction) = HeunEulerCooling()
default_cooling_solver(::ResampledCooling) = ExactCooling()

# The piece of the rate row (at the density location `i1, w1`) that starts at `x` and
# extends in direction `d`: its far end in the table (a node, the table's edge, or
# +-Inf beyond it), and the rate per rho^2 at `x` with its slope in `x`. Outside the
# table the rate is clamped, so the slope is zero.
@inline function _rate_piece(g::FastLogGrid, M, i1, w1, x, d)
    c0, cN, n, dc = g.cmin[2], g.cmax[2], g.n[2], g.dc[2]
    if d > 0
        x < c0 && return c0, _row(M, i1, w1, 0), zero(x)
        x >= cN && return oftype(x, Inf), _row(M, i1, w1, n - 1), zero(x)
        # the cell with node(j) <= x < node(j + 1)
        j = clamp(unsafe_trunc(Int, floor((x - c0) / dc)), 0, n - 2)
        j < n - 2 && _node(g, 2, j + 1) <= x && (j += 1)
        j > 0 && x < _node(g, 2, j) && (j -= 1)
        xb = _node(g, 2, j + 1)
    else
        x > cN && return cN, _row(M, i1, w1, n - 1), zero(x)
        x <= c0 && return oftype(x, -Inf), _row(M, i1, w1, 0), zero(x)
        # the cell with node(j) < x <= node(j + 1)
        j = clamp(unsafe_trunc(Int, ceil((x - c0) / dc)) - 1, 0, n - 2)
        j > 0 && _node(g, 2, j) >= x && (j -= 1)
        j < n - 2 && x > _node(g, 2, j + 1) && (j += 1)
        xb = _node(g, 2, j)
    end
    rj = _row(M, i1, w1, j)
    s = (_row(M, i1, w1, j + 1) - rj) / dc
    return xb, rj + s * (x - _node(g, 2, j)), s
end

@inline function integrate_cooling(s::ExactCooling, f::ResampledCooling, eos, rho, heat, E0, dt, Efloor)
    g, M = f.grid, f.rate
    i1, w1 = _locate(g, 1, _fastlog_coord(rho))
    rho2 = rho * rho
    x = fast_lg(E0 / rho)
    xfloor = fast_lg(Efloor / rho)
    t = dt
    dir = 0
    for seg in 1:s.max_segments
        # which way the energy moves; it never turns back, so a change of sign is a root
        _, r, _ = _rate_piece(g, M, i1, w1, x, 1)
        R = rho2 * r + heat
        d = R > 0 ? 1 : (R < 0 ? -1 : 0)
        (d == 0 || (dir != 0 && d != dir)) && return rho * fast_pow2(x), seg - 1, true
        # at or below the floor and still cooling: below it the walk would go on to e = 0
        d < 0 && x <= xfloor && return Efloor, seg - 1, true
        dir = d
        xb, r, slope = _rate_piece(g, M, i1, w1, x, d)
        # the octave [m, m + 1] holding the piece, on which de/dx = 2^m
        m = d > 0 ? floor(x) : ceil(x) - 1
        xb = d > 0 ? min(xb, m + 1) : max(xb, m, xfloor)
        dedx = ldexp(1.0, unsafe_trunc(Int, m))
        p = (rho2 * r + heat) / (rho * dedx)          # dx/dt at x
        # The piece ahead evaluates the rate at x from its own cell. At a root on a node
        # the two cells can disagree in sign by round-off; then the piece ahead does not
        # point the way the walk goes, and x is the root (its time to the end would be
        # negative and carry the walk a whole cell past it).
        p * d > 0 || return rho * fast_pow2(x), seg - 1, true
        q = rho * slope / dedx                        # d(dx/dt)/dx on the piece
        ub = xb - x
        a = q * ub / p
        tb = q == 0 ? ub / p : (a <= -1 ? oftype(x, Inf) : log1p(a) / q)
        if tb >= t
            u = q == 0 ? p * t : p * expm1(q * t) / q
            x = d > 0 ? min(x + u, xb) : max(x + u, xb)
            return rho * fast_pow2(x), seg, true
        end
        x = xb
        t -= tb
        d < 0 && x == xfloor && return Efloor, seg, true
    end
    return rho * fast_pow2(x), s.max_segments, false
end
