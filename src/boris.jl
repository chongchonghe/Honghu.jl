# The time-weighted Boris correction of MHD: the pointwise part.
# The Julia counterpart of Quokka's src/hydro/boris.hpp (branch chong/adaptive-boris).
#
# The correction adds an extra inertia rho_A to the gas. It is a coefficient frozen
# during a step: within a step the conserved variables are rho, (rho + rho_A) u,
# e + rho_A u^2/2 and B, with the fluxes of ideal MHD. This system is symmetric
# hyperbolic for every state and every rho_A >= 0; with gamma_A = 1 + rho_A/rho its
# characteristic speeds along a direction are u_n and the roots of
#   (gamma_A lambda - u_n)(lambda - u_n) = c_k^2,
# c_k the fast, Alfven and slow speeds of ideal MHD (paper Eq. tw_speeds).

"""
    AbstractBorisCorrection

Supertype of the Boris corrections a simulation can run with,
`Simulation(mhd = true, boris = ...)`: [`GlobalBoris`](@ref), [`AdaptiveBoris`](@ref)
and [`RempelBoris`](@ref). Each sets the extra inertia `rho_A` of every cell at the
start of a step, from the state and, for the adaptive one, from the step; `rho_A`
is then frozen for the whole step, and the physical state is kept when it changes
between steps. Every one has a field `c`, the reduced speed of light `c_B0`.
"""
abstract type AbstractBorisCorrection end

"""
    GlobalBoris(c_B0)

The classical global Boris correction, `rho_A = B^2 / c_B0^2` in every cell, with the
time-weighted equations. The reference the adaptive correction is compared with. With
`c_B0 = Inf` every `rho_A` is zero and the run is ideal MHD with the time step of the
correction, `C h / max(|u| + c_f)`: the ideal reference for step counts.
"""
struct GlobalBoris{T<:Real} <: AbstractBorisCorrection
    c::T
end

"""
    AdaptiveBoris(c_B0)

The adaptive Boris correction: every cell takes the smallest extra inertia whose fastest
signal speed fits the step actually taken, never more than the global one,
`gamma_A = min(gamma_floor, max(1, gamma_need))` (paper Eq. adaptive_rule). The step
comes from the floor `c_B0`, as for [`GlobalBoris`](@ref), so a cell whose ideal speed
fits the step evolves by ideal MHD, and a corrected cell runs at the Courant number `C` of
the cell that sets the step, never above it.
"""
struct AdaptiveBoris{T<:Real} <: AbstractBorisCorrection
    c::T
end

# The fraction of the step's signal-speed budget an adaptive cell may use, beta of the paper:
# S* = beta C h / dt. A hyperparameter fixed at 1, deliberately not an option of AdaptiveBoris.
# With beta = 1 a corrected cell runs at the Courant number C of the cell that sets the step,
# and the margin to the stability boundary is that of C (C <= 1/D, 0.3 in 3D). A smaller beta
# adds inertia at the same steps, further from ideal MHD, most where the flow sets the step.
const BORIS_SAFETY = 1.0

"""
    RempelBoris(c_B0)

The sharpened global form of Rempel (2017, `f_A = 1/gamma_A`), with an isotropic
inertia: `gamma_A = sqrt(1 + (v_A/c_B0)^4)` in every cell, never more than the global
`1 + (v_A/c_B0)^2`, so it corrects little where `v_A < c_B0`. Quokka's `rempel` mode;
for comparison with the adaptive correction.
"""
struct RempelBoris{T<:Real} <: AbstractBorisCorrection
    c::T
end

"""
    boris_speeds(un, ck, g) -> (lm, lp)

The left- and right-going characteristic speeds of the time-weighted system, the roots of
`(g lambda - un)(lambda - un) = ck^2`, for the normal flow speed `un`, an ideal wave speed
`ck` and `g = gamma_A`. Quokka's `CharacteristicSpeeds`.
"""
@inline function boris_speeds(un::T, ck::T, g::T) where {T<:Real}
    disc = sqrt((g - 1) * (g - 1) * un * un + 4 * g * ck * ck)
    return ((1 + g) * un - disc) / (2 * g), ((1 + g) * un + disc) / (2 * g)
end
boris_speeds(un, ck, g) = boris_speeds(promote(un, ck, g)...)

"""
    boris_signal_speed(w, cf, g)

The largest signal speed `S(g)` of paper Eq. adaptive_signal, for the flow speed `w`, the
ideal fast speed `cf` and `g = gamma_A`: `w + cf` at `g = 1`, falling toward `w` as `g`
grows. Quokka's `MaxSignalSpeed`.
"""
@inline boris_signal_speed(w, cf, g) = last(boris_speeds(w, cf, g))

"`gamma_A = 1 + v_A^2/c^2 = 1 + b2/(rho c^2)` of the global correction with floor `c`."
@inline floor_gamma(c, rho, b2) = 1 + b2 / (rho * c * c)

"`gamma_A = sqrt(1 + (v_A/c)^4)` of Rempel's sharpened form, never above [`Honghu.floor_gamma`](@ref)."
@inline function rempel_gamma(c, rho, b2)
    x = b2 / (rho * c * c)
    return sqrt(1 + x * x)
end

"The `gamma_A` a correction gives a cell before the adaptive choice, and from which the time step is set (Quokka's `BaseGamma`)."
@inline base_gamma(b::RempelBoris, rho, b2) = rempel_gamma(b.c, rho, b2)
@inline base_gamma(b::AbstractBorisCorrection, rho, b2) = floor_gamma(b.c, rho, b2)

"""
    needed_gamma(w, cf, Sstar)

The smallest `gamma_A >= 1` whose signal speed is at most `Sstar` (paper Eq. adaptive_need),
`Inf` if none exists (`Sstar <= w`). Quokka's `NeededGamma`.
"""
@inline function needed_gamma(w::T, cf::T, Sstar::T) where {T<:Real}
    Sstar <= w && return T(Inf)
    return max(one(T), (cf * cf / (Sstar - w) + w) / Sstar)
end
needed_gamma(w, cf, Sstar) = needed_gamma(promote(w, cf, Sstar)...)

"""
    boris_gamma(boris, rho, b2, w, cf, Sstar)

The `gamma_A` of one cell: [`Honghu.base_gamma`](@ref) for the global and Rempel forms, and
for the adaptive one the smaller of the floor and [`Honghu.needed_gamma`](@ref) (paper
Eq. adaptive_rule).
"""
@inline boris_gamma(b::AbstractBorisCorrection, rho, b2, w, cf, Sstar) = base_gamma(b, rho, b2)
@inline boris_gamma(b::AdaptiveBoris, rho, b2, w, cf, Sstar) =
    min(base_gamma(b, rho, b2), needed_gamma(w, cf, Sstar))

# --- fluxes between cells of different inertia ----------------------------------------------

"""
    boris_hll_flux(UL, UR, FL, FR, SL, SR, rhoAL, rhoAR) -> SVec{5}

The HLL flux between two cells of different extra inertia, `rhoAL` for `x < 0` and
`rhoAR` for `x > 0` (paper Eqs. adaptive_hll_balance to adaptive_hll_flux; Quokka's
`boris::HLLFlux`). One physical star state fills the fan `[SL, SR]` (`SL <= 0 <= SR`,
`SL < SR`); its momentum is `(rho* + rhoA) u*` with the inertia of each side of the face.
`UL`, `UR` are the Boris-conserved states `(rho, (rho + rhoA) u, e + rhoA u^2/2)`, each with
its own inertia, and `FL`, `FR` the ideal fluxes. A uniform physical state gives the
physical flux for any pair of inertias, which a single-inertia HLL applied to these two
states would not.
"""
@inline function boris_hll_flux(UL::SVec{5,T}, UR::SVec{5,T}, FL::SVec{5,T}, FR::SVec{5,T},
                                SL::T, SR::T, rhoAL::T, rhoAR::T) where {T}
    width = SR - SL
    R = SR * UR - SL * UL - (FR - FL)          # the integral over the fan, per unit time
    rho_s = R[1] / width
    inertia = SR * rhoAR - SL * rhoAL
    denom = width * rho_s + inertia
    u = R[2] / denom
    v = R[3] / denom
    w = R[4] / denom
    v2 = u * u + (v * v + w * w)
    E = (R[5] - T(0.5) * v2 * inertia) / width  # without the rhoA u^2/2 part
    m = rho_s + rhoAL                          # the star state on the left, in its variables
    Us = SVec(rho_s, m * u, m * v, m * w, E + T(0.5) * rhoAL * v2)
    return FL + SL * (Us - UL)
end

# --- the inertia a momentum source sees -------------------------------------------------------

# The extra inertia of cell (i, j, k) for a kernel that changes the gas momentum outside the
# fluxes (the matter-radiation coupling, the `chat` limiter's momentum block): the frozen rho_A
# of the step, `rhoA` being `sim.mw.rhoA`, or zero without a correction (`rhoA === nothing`).
# Dispatch, not a flag, so the kernel tests nothing at run time; and since rho + 0 is rho and
# rho / (rho + 0) is 1 to the bit, the ideal arithmetic is unchanged wherever rho_A = 0.
@inline _extra_inertia(::Nothing, i, j, k, ::Type{T}) where {T} = zero(T)
@inline _extra_inertia(rhoA::AbstractArray{T,4}, i, j, k, ::Type{T}) where {T} =
    @inbounds rhoA[1, i, j, k]

# --- the inertia of a step, and the time step -------------------------------------------------

"""
    boris_inertia!(sim, dt)

Set `sim.mw.rhoA`, the extra inertia of every cell, ghosts included, for a step of length
`dt` (paper Sect. 4.4, step 2): fills the ghosts of `B` and `U`, then takes the
`gamma_A` of [`Honghu.boris_gamma`](@ref) per cell, with `w = |u|`, `c_f` the largest
ideal fast speed over the three directions, and the budget `S* = C h / dt` (`C` the
CFL number, `h` the smallest cell width over the active directions), and stores
`rho_A = (gamma_A - 1) rho`. The array is then frozen for the whole step.
"""
function boris_inertia!(sim, dt)
    g = sim.grid
    T = eltype(g)
    be = sim.hw.backend
    fill_ghosts!(sim.B, sim.boundaries, g; backend=be)
    _fill_gas_ghosts!(sim, sim.U, sim.t)
    h = minimum(g.dx[d] for d in 1:3 if g.active[d])
    Sstar = T(BORIS_SAFETY) * sim.cfl * h / T(dt)
    # every cell, ghosts included: the sweeps read rho_A at the faces of the ghost rows
    launch!(be, (1:g.dims[1], 1:g.dims[2], 1:g.dims[3]), _boris_inertia_cell!, sim.mw.rhoA,
            sim.U, sim.B, sim.eos, sim.boris, Sstar)
    return nothing
end

# The extra inertia of one cell (`boris_inertia!`): a cell kernel, so that every backend,
# a GPU included, runs the same arithmetic.
@inline function _boris_inertia_cell!(i, j, k, rhoA::AbstractArray{T,4}, U::AbstractArray{T,4}, B,
                                      eos, boris, Sstar::T) where {T}
    @inbounds begin
        rho = U[IRHO, i, j, k]
        vx, vy, vz = U[IMX, i, j, k] / rho, U[IMY, i, j, k] / rho, U[IMZ, i, j, k] / rho
        v2 = vx * vx + vy * vy + vz * vz
        b2 = cell_centred_field(B, 1, i, j, k)^2 + cell_centred_field(B, 2, i, j, k)^2 +
             cell_centred_field(B, 3, i, j, k)^2
        p = pressure(eos, rho, U[IEGAS, i, j, k] - rho * v2 / 2 - magnetic_energy(B, i, j, k))
        c1, c2, c3 = _signal_speeds(B, eos, rho, p, i, j, k)
        gA = boris_gamma(boris, rho, b2, sqrt(v2), max(c1, c2, c3), Sstar)
        rhoA[1, i, j, k] = (gA - 1) * rho
    end
    return nothing
end

"""
    boris_timestep(prim, eos, grid, cfl, bfield, boris; backend = CPUThreads()) -> dt

The step of a run with a Boris correction, `C h / max_i S_i(gamma_base,i)` (paper
Eq. adaptive_timestep): the scalar bound with `w = |u|`, `c_f` the largest ideal fast
speed over the three directions, `h` the smallest cell width over the active directions,
and `gamma_base` the floor (global and adaptive) or Rempel's form. It replaces the
directional sum of [`Honghu.hydro_timestep`](@ref), so that every mode, and the ideal
reference `GlobalBoris(Inf)`, takes its step by the same rule. The maximum is a
[`launch_reduce`](@ref) on `backend`, the same number on every backend.
"""
function boris_timestep(prim::AbstractArray{T,4}, eos, g, cfl, bfield, boris;
                        backend::AbstractBackend=CPUThreads()) where {T}
    h = minimum(g.dx[d] for d in 1:3 if g.active[d])
    # a max, which every backend combines to the same number in whatever order
    smax = launch_reduce(max, zero(T), backend, interior_box(g), _boris_signal_cell, prim, eos,
                         bfield, boris)
    return T(cfl) * h / smax
end

# The largest signal speed of one cell at its base `gamma_A` (`boris_timestep`), as a `T`: a
# correction built with a wider `c` (`GlobalBoris(0.3)` in a Float32 run) would otherwise give
# a wider maximum on one thread than on several or on a device, which round each part to `T`.
@inline function _boris_signal_cell(i, j, k, prim::AbstractArray{T,4}, eos, bfield, boris) where {T}
    @inbounds begin
        rho = prim[IRHO, i, j, k]
        v2 = prim[IVX, i, j, k]^2 + prim[IVY, i, j, k]^2 + prim[IVZ, i, j, k]^2
        b2 = cell_centred_field(bfield, 1, i, j, k)^2 + cell_centred_field(bfield, 2, i, j, k)^2 +
             cell_centred_field(bfield, 3, i, j, k)^2
        c1, c2, c3 = _signal_speeds(bfield, eos, rho, prim[IPRE, i, j, k], i, j, k)
        return T(boris_signal_speed(sqrt(v2), max(c1, c2, c3), base_gamma(boris, rho, b2)))
    end
end
