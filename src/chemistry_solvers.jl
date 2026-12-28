# The chemistry integrators, written against `chem_rhs!` and `chem_jacobian!`.
#
#   `RosenbrockChem`     -- an adaptive stiff integrator, the default: it takes as many
#                           internal steps as the cell needs.
#   `BackwardEulerChem`  -- one backward-Euler step, Newton on the same right-hand
#                           side and Jacobian. No adaptivity and no sub-cycling; if
#                           Newton does not converge it says so.
#   `OrdinaryDiffEqChem` -- the library's integrators, one reused per workspace: the
#                           independent check of the first, and other methods. CPU only.
#
# None restates any physics, so they integrate the same problem and can be
# checked against each other. Which of them runs is the user's choice.
#
# The first two are loops that allocate nothing and run in a device kernel. There the
# scratch is on the stack (`MVec`), which holds only if every function it is passed to is
# inlined: hence the `@inline` at each call of the network's functions, which a user writes.

# --- the Rosenbrock integrator ------------------------------------------------

"""
    RosenbrockChem(; reltol = 1e-2, abstol = 1e-8)

Integrate the chemistry of each cell over the step with an adaptive, error-controlled stiff
method, on the CPU and on a device ([`on_backend`](@ref)) alike. This is the default
chemistry integrator. It takes as many internal steps as the cell needs, so a cell that
changes little costs a few and a cell on the ionization front costs more, and it needs no
Newton iteration to converge before it can take a step.

  - `reltol` : the relative tolerance. The default `1e-2` is deliberately loose,
    as for [`AdaptiveCoupling`](@ref).
  - `abstol` : the absolute tolerance, as a **fraction of [`chem_scales!`](@ref)**: unknown
    `i` gets `abstol * scale[i]`, so it means the same in any unit system and a species with
    a negligible share of the cell does not drive the step size to zero on its own
    relative error.

The method is Rosenbrock23: Shampine & Reichelt's (1997, SIAM J. Sci. Comput. 18, 1)
second-order, L-stable pair with its third-order error estimate. The first step is Hairer's,
the step size follows a PI controller, and each accepted step takes a fresh exact Jacobian.
Every constant is that of OrdinaryDiffEq's `Rosenbrock23`, which
[`OrdinaryDiffEqChem`](@ref) runs for comparison. It is written out here because one
code then serves both backends, and it allocates nothing.

The controller lets round-off choose between step sizes of about the same merit: a relative
change of 1e-15 in a cell's state can move the result by 1e-4, far below `reltol` and far
above round-off. So two backends, whose `exp` and `^` differ in the last bit, agree to the
tolerance and not to round-off. For a strict comparison lower `reltol`, or take
[`BackwardEulerChem`](@ref).
"""
struct RosenbrockChem{T<:AbstractFloat} <: AbstractChemSolver
    reltol::T
    abstol::T
end

RosenbrockChem(; reltol=1e-2, abstol=1e-8) = RosenbrockChem(promote(float(reltol), float(abstol))...)

struct RosenbrockWork{V,M,P}
    f0::V       # the right-hand side at the start of the step
    f1::V       # ... at its middle, and then at its end
    k1::V       # the stages
    k2::V
    k3::V
    ut::V       # the state a stage is evaluated at, then the end of the step
    atol::V
    J::M
    W::M        # I - gamma dt J, then its factors
    piv::P
end

function chem_workspace(::RosenbrockChem, net::AbstractNetwork, ::Type{T}) where {T<:AbstractFloat}
    n = nunknowns(net)
    v() = zeros(T, n)
    return RosenbrockWork(v(), v(), v(), v(), v(), v(), v(), zeros(T, n, n), zeros(T, n, n),
                                zeros(Int, n))
end

@inline function _kernel_workspace(::RosenbrockChem, ::Val{N}, ::Type{T}) where {N,T}
    return RosenbrockWork(MVec{N,T}(), MVec{N,T}(), MVec{N,T}(), MVec{N,T}(), MVec{N,T}(),
                                MVec{N,T}(), MVec{N,T}(), MMat{N,T}(), MMat{N,T}(), MVec{N,Int}())
end

# Whether a solver runs in a device kernel: `isbits`, with a `_kernel_workspace`.
_runs_on_device(::AbstractChemSolver) = false
_runs_on_device(::RosenbrockChem) = true

# The most steps, accepted and rejected, one cell may take: the library's cap for a stiff
# method.
const _ROS_MAX_STEPS = 100_000

# One term of `sqrt(mean((x_i / (atol_i + reltol s_i))^2))`, the norm every error is measured
# in. The sums are loops where they are needed, not a function that takes `x` and `s` as
# closures: Julia 1.10 puts the vectors a closure holds on the heap, which allocates on the
# CPU and which a device kernel cannot do.
@inline _ros_term(x, s, atol, reltol) = (x / (atol + reltol * s))^2

# The first step (Hairer, Norsett & Wanner, "Solving ODEs I", II.4), as the library takes
# it: `f0` holds the right-hand side at `u`, and `ut` and `f1` are scratch.
@inline function _ros_first_step(w::RosenbrockWork, net, cell, u, reltol::T, n) where {T}
    small = T(1e-6)
    d0 = d1 = d2 = zero(T)
    @inbounds for i in 1:n
        d0 += _ros_term(u[i], abs(u[i]), w.atol[i], reltol)
        d1 += _ros_term(w.f0[i], abs(u[i]), w.atol[i], reltol)
    end
    d0, d1 = sqrt(d0 / n), sqrt(d1 / n)
    h0 = (d0 < T(1e-5) || d1 < T(1e-5)) ? small : d0 / d1 / 100
    same = true
    @inbounds for i in 1:n
        w.ut[i] = u[i] + h0 * w.f0[i]
    end
    @inline chem_rhs!(w.f1, w.ut, net, cell)
    @inbounds for i in 1:n
        same &= w.f1[i] == w.f0[i]
    end
    same && return 100h0
    @inbounds for i in 1:n
        d2 += _ros_term(w.f1[i] - w.f0[i], abs(u[i]), w.atol[i], reltol)
    end
    d2 = sqrt(d2 / n) / h0
    d = max(d1, d2)
    h1 = d <= T(1e-15) ? max(small, h0 / 1000) : T(10)^(-(2 + log10(d)) / 2)
    return min(100h0, h1)
end

@inline function solve_chemistry!(w::RosenbrockWork, s::RosenbrockChem, net::AbstractNetwork,
                                  cell::ChemCell{T}, u::AbstractVector{T}) where {T}
    n = length(u)
    tend = cell.dt
    reltol = T(s.reltol)
    gam = 1 / (2 + sqrt(T(2)))
    c32 = 6 + sqrt(T(2))
    @inline chem_scales!(w.atol, u, net, cell)
    @inbounds for i in 1:n
        w.atol[i] *= T(s.abstol)
    end
    @inline chem_rhs!(w.f0, u, net, cell)
    dt = _ros_first_step(w, net, cell, u, reltol, n)
    t = zero(T)
    errold = T(1e-4)
    naccept = 0
    fresh = true                    # whether `u` has moved since the Jacobian was taken
    for step in 1:_ROS_MAX_STEPS
        last = !(dt < tend - t)     # also for a first step that is not a number
        h = last ? tend - t : dt
        t + h > t || return ChemStats(step - 1, false)
        fresh && @inline chem_jacobian!(w.J, u, net, cell)
        fresh = false
        @inbounds for j in 1:n
            for i in 1:n
                w.W[i, j] = -h * gam * w.J[i, j]
            end
            w.W[j, j] += one(T)
        end
        err = T(Inf)
        if _lu_factor!(w.W, w.piv)
            @inbounds for i in 1:n
                w.k1[i] = w.f0[i]
            end
            _lu_solve!(w.W, w.piv, w.k1)
            @inbounds for i in 1:n
                w.ut[i] = u[i] + h / 2 * w.k1[i]
            end
            @inline chem_rhs!(w.f1, w.ut, net, cell)
            @inbounds for i in 1:n
                w.k2[i] = w.f1[i] - w.k1[i]
            end
            _lu_solve!(w.W, w.piv, w.k2)
            @inbounds for i in 1:n
                w.k2[i] += w.k1[i]
                w.ut[i] = u[i] + h * w.k2[i]
                # the part of the third stage that reads the middle's right-hand side
                w.k3[i] = -c32 * (w.k2[i] - w.f1[i]) - 2 * (w.k1[i] - w.f0[i])
            end
            @inline chem_rhs!(w.f1, w.ut, net, cell)
            @inbounds for i in 1:n
                w.k3[i] += w.f1[i]
            end
            _lu_solve!(w.W, w.piv, w.k3)
            err = zero(T)
            @inbounds for i in 1:n
                err += _ros_term(h / 6 * (w.k1[i] - 2 * w.k2[i] + w.k3[i]), max(abs(u[i]), abs(w.ut[i])),
                                 w.atol[i], reltol)
            end
            err = sqrt(err / n)
        end
        # The controller: the step is divided by `q`, between 1/10 (1/10000 after the first
        # step) and 5.
        if err <= 1
            q11 = err^(T(7) / 20)
            q = clamp(q11 / errold^(one(T) / 5) / T(0.9), naccept == 0 ? T(1e-4) : T(0.1), T(5))
            naccept += 1
            errold = max(err, T(1e-4))
            t += h
            @inbounds for i in 1:n
                u[i] = w.ut[i]
                w.f0[i] = w.f1[i]
            end
            last && return ChemStats(step, true)
            fresh = true
            # a step within 20% of the last is not changed
            dt = one(T) <= q <= T(1.2) ? h : h / q
        else
            # rejected, by a factor of 5 where the error is not a number
            dt = isfinite(err) ? h / min(T(5), err^(T(7) / 20) / T(0.9)) : h / 5
        end
    end
    return ChemStats(_ROS_MAX_STEPS, false)
end

# --- the integrators of OrdinaryDiffEq -----------------------------------------

# What the ODE functions read through the integrator's parameter slot. Mutable so
# that the one integrator a workspace holds is pointed at a new cell by assigning
# `cell`, not by building a new problem: `ChemCell` is a bit-type, so the
# assignment allocates nothing.
mutable struct ChemParams{N,T<:AbstractFloat}
    net::N
    cell::ChemCell{T}
end

_chem_ode!(du, u, p::ChemParams, _) = (chem_rhs!(du, u, p.net, p.cell); nothing)
_chem_jac!(J, u, p::ChemParams, _) = (chem_jacobian!(J, u, p.net, p.cell); nothing)

# The network is autonomous: its rates depend on the state and the cell's
# constants, never on `t`, so `df/dt` is exactly zero. Saying so keeps the
# integrator from differentiating the right-hand side with respect to `t` by any
# other means, as `_coupling_tgrad!` does for the coupling.
function _chem_tgrad!(dT, u, p::ChemParams, _)
    fill!(dT, zero(eltype(dT)))
    return nothing
end

# One integrator, created once and re-aimed at each cell with `reinit!`. Creating
# one per cell costs about 8 kB and 19 us; reusing it costs about 1 kB and 11 us
# (design spec, section 5, measured on a three-unknown stiff cell), so the
# difference is most of the allocation and a good part of the time.
#
# `abstol` is the integrator's *own* vector, not the one handed to `init`:
# `init` copies it, so a reference kept to the original would be updated per cell
# and never read. The solve overwrites it in place instead of re-initialising,
# because a new integrator per cell is what this struct exists to avoid.
struct OrdinaryDiffEqWork{I,P,T<:AbstractFloat}
    integ::I
    p::P
    scale::Vector{T}
    abstol::Vector{T}
end

"""
    OrdinaryDiffEqChem(; alg = Rosenbrock23(linsolve = SimpleLUFactorization()),
                   reltol = 1e-2, abstol = 1e-8)

Integrate the chemistry of each cell over the step with an integrator from
OrdinaryDiffEq. Its default algorithm is the method of [`RosenbrockChem`](@ref), whose
independent check it is: the two agree to the solver's tolerance. Take it also for
another method, `Rodas5P` for a tight tolerance say. It runs on the CPU only and
allocates (about 350 bytes per cell), since the integrator is an object on the host that no
device kernel can hold.

  - `alg`    : the algorithm. Any stiff OrdinaryDiffEq algorithm works: `Rodas5P()`
    and `FBDF()` come with the package, and anything from a sub-package you load
    yourself does too. An explicit method will stall. It is handed the network's
    exact Jacobian and an exact `df/dt = 0`, so it never differentiates the
    right-hand side numerically. The default solves its linear systems with
    LinearSolve's `SimpleLUFactorization`, a dense LU written in Julia, and not with
    the integrator's own default, which calls OpenBLAS: OpenBLAS takes a global lock
    to allocate its buffers on every call, so a threaded chemistry step ran slower
    than a single-threaded one (a 24^3 step took 85 ms on one thread and 184 ms on
    four, against 74 ms and 20 ms with this one). An algorithm you pass keeps its own
    default; give it `linsolve = Honghu.SimpleLUFactorization()` to get the same, which
    needs no `using LinearSolve`.
  - `reltol` : the relative tolerance. The default `1e-2` is deliberately loose,
    as for [`AdaptiveCoupling`](@ref).
  - `abstol` : the absolute tolerance, as a **fraction of [`chem_scales!`](@ref)**: the
    integrator is given `abstol * scale[i]` for unknown `i`, so it means the same in
    any unit system and a species with a negligible share of the cell does not
    drive the step size to zero on its own relative error.

OrdinaryDiffEq's own warnings are switched off (`verbose = SciMLLogging.None()`).
A cell that fails is reported through `ChemStats.converged`, which the grid
driver counts and summarises, and a threaded run would otherwise print one long
warning for every failing cell.

It allocates, unlike [`BackwardEulerChem`](@ref): about 350 bytes per cell and call with
the default algorithm (measured on a 16^3 box; `test/test_performance.jl` bounds it at
2 kB), all inside OrdinaryDiffEq's `reinit!` and `solve!`. The workspace holds one reused
integrator, so give each thread its own and never share one.

```julia
solver = OrdinaryDiffEqChem(alg = Rodas5P(), reltol = 1e-4)
```
"""
struct OrdinaryDiffEqChem{A,T<:AbstractFloat} <: AbstractChemSolver
    alg::A
    reltol::T
    abstol::T
end

OrdinaryDiffEqChem(; alg=Rosenbrock23(linsolve=SimpleLUFactorization()), reltol=1e-2, abstol=1e-8) =
    OrdinaryDiffEqChem(alg, promote(float(reltol), float(abstol))...)

function chem_workspace(s::OrdinaryDiffEqChem, net::AbstractNetwork, ::Type{T}) where {T<:AbstractFloat}
    n = nunknowns(net)
    p = ChemParams(net, ChemCell(one(T), one(T), one(T), one(T)))
    f = ODEFunction{true}(_chem_ode!; jac=_chem_jac!, tgrad=_chem_tgrad!)
    prob = ODEProblem{true}(f, ones(T, n), (zero(T), one(T)), p)
    # The initial values are placeholders. Every solve re-aims the integrator with
    # `reinit!`, which also chooses the first step afresh for the new cell, so a
    # cell's answer does not depend on which cell came before it; the test of a
    # reused workspace pins that.
    # `dtmax` defaults to the length of the problem's `tspan`, which is the placeholder
    # (0, 1) here, and `reinit!` does not raise it: left alone, no step could exceed one
    # second whatever the cell's `dt`, and a hydrodynamic step of 1e10 s would not finish.
    integ = init(prob, s.alg; reltol=T(s.reltol), abstol=fill(T(s.abstol), n),
                 dtmax=floatmax(T), save_everystep=false, dense=false,
                 verbose=SciMLLogging.None())
    return OrdinaryDiffEqWork(integ, p, ones(T, n), integ.opts.abstol)
end

function solve_chemistry!(w::OrdinaryDiffEqWork{I,P,T}, s::OrdinaryDiffEqChem, net::AbstractNetwork,
                          cell::ChemCell{T}, u::Vector{T}) where {I,P,T}
    integ = w.integ
    w.p.cell = cell
    chem_scales!(w.scale, u, net, cell)
    atol = T(s.abstol)
    @inbounds for i in eachindex(w.abstol)
        w.abstol[i] = atol * w.scale[i]
    end
    # The integrator's statistics accumulate across `reinit!`, so what this cell
    # cost is the difference.
    n0 = integ.stats.naccept + integ.stats.nreject
    reinit!(integ, u; t0=zero(T), tf=cell.dt)
    solve!(integ)
    copyto!(u, integ.u)
    return ChemStats(integ.stats.naccept + integ.stats.nreject - n0,
                     successful_retcode(integ.sol.retcode))
end

# --- the backward-Euler integrator --------------------------------------------

# The scratch is `Vector`s and a `Matrix` for a row of cells on the CPU, `MVec`s and an
# `MMat` for one cell of a device kernel.
struct BackwardEulerWork{V,M,P}
    u0::V       # the state at the start of the step
    f::V        # the right-hand side at the current iterate
    du::V       # the right-hand side of the linear system, then the Newton update
    scale::V
    J::M        # the Jacobian, then the matrix I - dt J, then its factors
    piv::P      # the row swaps of the factorisation
    ut::V       # the trial iterate of the line search
    ft::V       # the right-hand side at the trial iterate
end

"""
    BackwardEulerChem(; tol = 1e-10, max_iterations = 50)

Integrate the chemistry of each cell with one backward-Euler step over the whole
`dt`: Newton's method on `G(u) = u - u0 - dt f(u)` with the matrix `I - dt J`,
using the network's right-hand side and exact Jacobian. There is no adaptivity
and no sub-cycling, so the step is first order in `dt` and is as accurate as one
step of that length can be. It is the comparison for [`RosenbrockChem`](@ref),
and it allocates nothing.

Species and band unknowns are clamped at zero after each Newton update, so an
iterate never carries a negative abundance into a rate. The Newton update is
damped by a backtracking line search on the scaled residual, `max_i |G_i| / scale_i`:
it tries the whole update, then a half, a quarter and so on up to 20 halvings, and
keeps the first trial, clamped as above, whose residual is smaller than the
current one, or the whole update if none is. It is still one backward-Euler step:
the line search changes how the nonlinear equation of that step is solved, never
the equation.

Newton can still fail, and it is the one-step equation and not the damping that is
at fault. Three cases are known. (a) A stiff growth term, such as collisional
ionization with `beta n_H0 dt > 1`: the backward-Euler root is positive, but the
Newton direction from the old state points into the zero clamp, which a residual
line search cannot cross. (b) Photoionization-front cells at `Gamma dt` of order
`1e2` to `1e3`, where the temperature and the clamps interact inside the step.
(c) A discontinuous rate, such as the 100 K switch of the recombination cooling,
can make the iteration cycle across it. Every such cell is reported through
`ChemStats.converged`, which the grid driver counts, and is never hidden; if Newton
does not converge in `max_iterations`, or meets a singular matrix or a non-finite
update, the result says so and `u` holds the last iterate.

  - `tol`            : stop when the largest Newton update, or the largest residual
    `G`, in units of [`chem_scales!`](@ref), is at most this. The scales are taken
    once, at the state the step starts from. The residual test is what ends a
    solve whose update is stuck a rounding error above `tol`.
  - `max_iterations` : the most Newton iterations to take.

`ChemStats.steps` is the number of Newton iterations taken, 0 if the start state
already satisfies the equation to `tol`.
"""
struct BackwardEulerChem{T<:AbstractFloat} <: AbstractChemSolver
    tol::T
    max_iterations::Int
end

BackwardEulerChem(; tol=1e-10, max_iterations=50) =
    BackwardEulerChem(float(tol), Int(max_iterations))

_runs_on_device(::BackwardEulerChem) = true

function chem_workspace(::BackwardEulerChem, net::AbstractNetwork, ::Type{T}) where {T<:AbstractFloat}
    n = nunknowns(net)
    v() = zeros(T, n)
    return BackwardEulerWork(v(), v(), v(), ones(T, n), zeros(T, n, n), zeros(Int, n), v(), v())
end

@inline function _kernel_workspace(::BackwardEulerChem, ::Val{N}, ::Type{T}) where {N,T}
    return BackwardEulerWork(MVec{N,T}(), MVec{N,T}(), MVec{N,T}(), MVec{N,T}(), MMat{N,T}(),
                             MVec{N,Int}(), MVec{N,T}(), MVec{N,T}())
end

# The LU factors of `A` in place, with partial pivoting: the multipliers below the
# diagonal, and in `piv[k]` the row swapped with row `k`. Returns `false` if a pivot is
# zero or not finite, which is a singular or broken matrix and not a state to carry on
# from. `lu!` is not used because it allocates its pivot vector and does not compile in
# a device kernel; the unknowns are a handful, so there is nothing for a blocked
# factorisation to win.
@inline function _lu_factor!(A, piv)
    n = length(piv)
    @inbounds for k in 1:n
        p = k
        pmax = abs(A[k, k])
        for i in k+1:n
            a = abs(A[i, k])
            if a > pmax
                pmax = a
                p = i
            end
        end
        (pmax > 0 && isfinite(pmax)) || return false
        piv[k] = p
        if p != k
            for j in 1:n
                Akj, Apj = A[k, j], A[p, j]
                A[k, j] = Apj
                A[p, j] = Akj
            end
        end
        pivot = A[k, k]
        for i in k+1:n
            m = A[i, k] / pivot
            A[i, k] = m
            iszero(m) && continue
            for j in k+1:n
                A[i, j] -= m * A[k, j]
            end
        end
    end
    return true
end

# Solve `A x = b` from the factors of `_lu_factor!`, `x` overwriting `b`.
@inline function _lu_solve!(A, piv, b)
    n = length(piv)
    @inbounds for k in 1:n
        p = piv[k]
        if p != k
            bk, bp = b[k], b[p]
            b[k] = bp
            b[p] = bk
        end
    end
    @inbounds for k in 1:n, i in k+1:n
        m = A[i, k]
        iszero(m) || (b[i] -= m * b[k])
    end
    @inbounds for i in n:-1:1
        x = b[i]
        for j in i+1:n
            x -= A[i, j] * b[j]
        end
        b[i] = x / A[i, i]
    end
    return nothing
end

# The largest `|G_i| / scale_i` of `G(u) = u - u0 - dt f(u)`, given `f = f(u)`. NaN-propagating
# on purpose: `max` returns NaN if either argument is, so a broken iterate is seen as one.
@inline function _be_residual(u, u0, f, scale, dt::T) where {T}
    r = zero(T)
    @inbounds for i in eachindex(u)
        r = max(r, abs(u[i] - u0[i] - dt * f[i]) / scale[i])
    end
    return r
end

# Twenty halvings reach a factor of 1e-6 of the Newton update: past that the trial is the
# current iterate to within round-off in anything a rate can see.
const _BE_MAX_HALVINGS = 20

# Put the trial `u + lambda du` in `w.ut`, clamped exactly as an iterate is (the energy may go
# negative in a bad trial and recover; a number density or a photon count may not, because the
# rates read it), its right-hand side in `w.ft`, and return its scaled residual.
@inline function _be_trial!(w::BackwardEulerWork, u, net::AbstractNetwork, cell::ChemCell{T},
                            lambda::T) where {T}
    ne = ienergy(net)
    @inbounds for i in eachindex(u)
        v = u[i] + lambda * w.du[i]
        w.ut[i] = i == ne ? v : max(v, zero(T))
    end
    @inline chem_rhs!(w.ft, w.ut, net, cell)
    return _be_residual(w.ut, w.u0, w.ft, w.scale, cell.dt)
end

@inline function solve_chemistry!(w::BackwardEulerWork, s::BackwardEulerChem,
                                  net::AbstractNetwork, cell::ChemCell{T},
                                  u::AbstractVector{T}) where {T}
    n = length(u)
    dt = cell.dt
    copyto!(w.u0, u)
    @inline chem_scales!(w.scale, u, net, cell)
    @inline chem_rhs!(w.f, u, net, cell)
    r = _be_residual(u, w.u0, w.f, w.scale, dt)
    r <= s.tol && return ChemStats(0, true)
    for iter in 1:s.max_iterations
        @inline chem_jacobian!(w.J, u, net, cell)
        # `du` is -G(u) on the way in and the Newton update on the way out; the
        # matrix is I - dt J.
        @inbounds for j in 1:n
            for i in 1:n
                w.J[i, j] = -dt * w.J[i, j]
            end
            w.J[j, j] += one(T)
            w.du[j] = w.u0[j] + dt * w.f[j] - u[j]
        end
        _lu_factor!(w.J, w.piv) || return ChemStats(iter, false)
        _lu_solve!(w.J, w.piv, w.du)
        worst = zero(T)
        @inbounds for i in 1:n
            worst = max(worst, abs(w.du[i]) / w.scale[i])
        end
        isfinite(worst) || return ChemStats(iter, false)
        # Backtrack on the residual. If no trial lowers it, take the whole Newton update, as an
        # undamped iteration would: it is often the right move through a stretch where the
        # residual rises before it falls, and stalling on a tiny step is worse. Either way the
        # iteration moves, and `max_iterations` ends it.
        lambda = one(T)
        rt = r
        found = false
        for _ in 0:_BE_MAX_HALVINGS
            rt = _be_trial!(w, u, net, cell, lambda)
            if rt < r
                found = true
                break
            end
            lambda /= 2
        end
        found || (rt = _be_trial!(w, u, net, cell, one(T)))
        copyto!(u, w.ut)
        copyto!(w.f, w.ft)
        r = rt
        isfinite(r) || return ChemStats(iter, false)
        (worst <= s.tol || r <= s.tol) && return ChemStats(iter, true)
    end
    return ChemStats(s.max_iterations, false)
end
