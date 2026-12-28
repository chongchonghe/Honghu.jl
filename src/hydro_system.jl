# Hydrodynamics: variable conversion, the HLLC flux sweep, the method-of-lines
# right-hand side, and the hydrodynamic CFL condition.

"""
    Floors(; rho = 1e-30, pressure = 1e-30, erad = 1e-30)

Lower bounds enforced on the state after every stage. Cells that fall below
`rho` are reset to `(rho, v = 0, p = pressure)`; cells whose internal energy
falls below `pressure/(gamma-1)` keep their momentum and have only the thermal
part reset.
"""
struct Floors{T<:AbstractFloat}
    rho::T
    pressure::T
    erad::T
end

function Floors(; rho=1e-30, pressure=1e-30, erad=1e-30)
    Floors(promote(float(rho), float(pressure), float(erad))...)
end

"""
    enforce_floors!(U, eos, grid, floors, nscalars = 0; bfield = nothing) -> Int

Project the conserved gas state onto the admissible set, over the whole array,
ghost cells included. Cells below `floors.rho` are reset to a quiescent floor
state; cells whose internal energy is below `floors.pressure/(gamma-1)` keep
their momentum and have only the thermal part reset.

With MHD, `bfield` is the simulation's [`MagneticField`](@ref): the total energy
then holds the magnetic energy as well, which a floor keeps, and only the internal
energy is reset, to a value that [`cons2prim!`](@ref) is guaranteed to read as
above the floor. Where the magnetic energy is large the internal energy is then
known only to its round-off, which is what [`DualEnergy`](@ref) cures.

Returns the number of cells repaired, which the driver accumulates so that a
silently unphysical run is visible. Only the hydro repairs are counted: a
density reset also rescales the `nscalars` mass-scalar rows, but that is not a
repair of its own.

The density reset keeps each mass fraction `X_s = rho X_s / rho` of the cell and
writes `floors.rho * X_s`, so a scalar is not erased by the floor: a floored
cell is a state the scheme has already lost, and the one thing worth keeping is
what was in it. Quokka does the same (it scales `rho X_s` by `rho_new / rho`). A
cell whose density was not positive and finite has no mass fraction to keep and
gets `X_s = 0`.

This is deliberately a *separate* operation from [`cons2prim!`](@ref), matching
Quokka's split between `EnforceLimits` and its `const`-qualified
`ComputePrimVars`. The two used to be fused, which meant that reading a
diagnostic field silently mutated the state being diagnosed: results depended on
how often you looked, and the repairs went uncounted. Keep them apart.
"""
function enforce_floors!(U::AbstractArray{T,4}, eos::AbstractEOS, g::CartesianGrid{T},
                         floors::Floors{T}, nscalars::Integer=0; bfield=nothing,
                         backend::AbstractBackend=CPUThreads()) where {T}
    n1, n2, n3 = g.dims
    eint_min = internal_energy(eos, floors.rho, floors.pressure)
    return launch_reduce(+, 0, backend, (1:n1, 1:n2, 1:n3), _floor_cell!, U, eos, floors,
                         eint_min, Int(nscalars), bfield)
end

# One cell of `enforce_floors!`, returning the number of repairs it made (0, 1 or 2).
# Every entry is read before any is stored, and each is stored once.
@inline function _floor_cell!(i, j, k, U::AbstractArray{T,4}, eos, floors::Floors{T},
                              eint_min, nscalars::Int, bfield) where {T}
    rho, mx, my, mz, E, reset, fixed = _floored_state(U, i, j, k, eos, floors, eint_min, bfield)
    _store_floored!(U, i, j, k, rho, mx, my, mz, E, reset, fixed, nscalars)
    return Int(reset) + Int(fixed)
end

# The floored state of a cell, from `U` alone: `(rho, mx, my, mz, E)`, and whether the
# density was reset and whether the energy was.
@inline function _floored_state(U::AbstractArray{T,4}, i, j, k, eos, floors::Floors{T},
                                eint_min, bfield) where {T}
    @inbounds begin
        rho = U[IRHO, i, j, k]
        mx, my, mz = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k]
        E = U[IEGAS, i, j, k]
    end
    emag = magnetic_energy(bfield, i, j, k)
    reset = !(rho > floors.rho)
    if reset
        # near-vacuum or NaN: reset to a quiescent floor state
        rho = floors.rho
        mx = my = mz = zero(T)
        E = eint_min + emag
    end
    inv_rho = one(T) / rho
    vx = mx * inv_rho
    vy = my * inv_rho
    vz = mz * inv_rho
    ekin = rho * (vx * vx + vy * vy + vz * vz) / 2
    emin = internal_energy(eos, rho, floors.pressure)
    fixed = !(E - ekin - emag > emin)
    fixed && (E = _floored_energy(bfield, ekin, emin, emag))
    return rho, mx, my, mz, E, reset, fixed
end

# What a floor changed, stored: after a density reset the state and the scalars, each
# keeping its mass fraction, and after an energy floor the energy.
@inline function _store_floored!(U::AbstractArray{T,4}, i, j, k, rho, mx, my, mz, E,
                                 reset::Bool, fixed::Bool, nscalars::Int) where {T}
    @inbounds begin
        if reset
            rho_old = U[IRHO, i, j, k]
            for s in 1:nscalars
                idx = scalar_index(s)
                Xs = (rho_old > 0 && isfinite(rho_old)) ? U[idx, i, j, k] / rho_old : zero(T)
                U[idx, i, j, k] = Xs * rho
            end
            U[IRHO, i, j, k] = rho
            U[IMX, i, j, k] = mx
            U[IMY, i, j, k] = my
            U[IMZ, i, j, k] = mz
        end
        (reset | fixed) && (U[IEGAS, i, j, k] = E)
    end
    return nothing
end

# `enforce_floors!`, `enforce_scalar_floors!` and then `cons2prim!` in one pass: what a
# device's right-hand side runs, saving two reads of `U`. Each cell's numbers are those of
# the three passes, to the bit, since each pass reads only its own cell. Returns the
# repairs of the gas and the cells whose scalars were clipped, as the two passes count
# them; the kernel adds them in one integer, the scalar count in the high 32 bits.
function _floor_cons2prim!(prim::AbstractArray{T,4}, U::AbstractArray{T,4}, eos::AbstractEOS,
                           g::CartesianGrid{T}, floors::Floors{T}, bfield,
                           backend::AbstractBackend, nscalars::Integer=0,
                           renormalise::Bool=false) where {T}
    size(U, 1) == NHYDRO + nscalars || throw(ArgumentError(
        "_floor_cons2prim!: the state has $(size(U, 1)) rows, not $(NHYDRO + nscalars)"))
    n1, n2, n3 = g.dims
    eint_min = internal_energy(eos, floors.rho, floors.pressure)
    c = launch_reduce(+, Int64(0), backend, (1:n1, 1:n2, 1:n3), _floor_prim_cell!, prim, U, eos,
                      floors, eint_min, bfield, Val(Int(nscalars)), Val(renormalise))
    return Int(c & ((Int64(1) << 32) - 1)), Int(c >> 32)
end

@inline function _floor_prim_cell!(i, j, k, prim, U::AbstractArray{T,4}, eos,
                                   floors::Floors{T}, eint_min, bfield, ::Val{NS},
                                   ::Val{R}) where {T,NS,R}
    rho_old = @inbounds U[IRHO, i, j, k]
    x = ntuple(s -> @inbounds(U[scalar_index(s), i, j, k]), Val(NS))
    rho, mx, my, mz, E, reset, fixed = _floored_state(U, i, j, k, eos, floors, eint_min, bfield)
    _store_floored!(U, i, j, k, rho, mx, my, mz, E, reset, fixed, 0)
    _store_prim!(prim, i, j, k, rho, mx, my, mz, E, eos, bfield)
    clipped = false
    if NS > 0
        # the density reset keeps each mass fraction (`_store_floored!`) ...
        keep = rho_old > 0 && isfinite(rho_old)
        x = reset ? map(v -> (keep ? v / rho_old : zero(T)) * rho, x) : x
        # ... the scalar floors clip and renormalise (`_scalar_floor_cell!`) ...
        clipped = any(v -> !(v >= zero(T)), x)
        x = map(v -> ifelse(v >= zero(T), v, zero(T)), x)
        x, scaled = R ? _renormalised(x, rho) : (x, false)
        # ... and the conversion copies them; `U` is stored only where they changed
        @inbounds for s in 1:NS
            prim[scalar_index(s), i, j, k] = x[s]
        end
        if reset | clipped | scaled
            @inbounds for s in 1:NS
                U[scalar_index(s), i, j, k] = x[s]
            end
        end
    end
    return Int64(reset) + Int64(fixed) + (Int64(clipped) << 32)
end

# The scalars of a cell scaled to add up to `rho`, as `_scalar_floor_cell!` does, and
# whether they were.
@inline function _renormalised(x::NTuple{N,T}, rho::T) where {N,T}
    tot = zero(T)
    for v in x
        tot += v
    end
    tot > zero(T) && rho > zero(T) && tot != rho || return x, false
    f = rho / tot
    return map(v -> v * f, x), true
end

# The total energy of a cell whose internal energy is reset to `emin`. Without a field
# it is `ekin + emin`. With one, `ekin + emin + emag` minus `ekin` and `emag`, which is
# what cons2prim! computes, rounds to below `emin`, even below zero, once `emag` is
# large enough that `emin` is below its round-off; the energy is then raised an ulp at
# a time until the internal energy cons2prim! will see is above `emin`. Each ulp raises
# that internal energy by about one ulp of `E`, so the loop stops within a few. A corrupt
# cell, with a NaN or infinite `ekin` or `emag`, has a non-finite `E` that no ulp changes
# and no test passes: it is returned as it is, for `timestep` to report, rather than looped
# on forever.
@inline _floored_energy(::Nothing, ekin, emin, emag) = ekin + emin

@inline function _floored_energy(::MagneticField, ekin, emin, emag)
    E = ekin + emin + emag
    while isfinite(E) && !(E - ekin - emag > emin)
        E = nextfloat(E)
    end
    return E
end

"""
    enforce_scalar_floors!(U, grid, nscalars, renormalise = false; backend = CPUThreads()) -> Int

Set every negative or NaN mass-scalar density `rho X_s` to zero, over the whole
array, ghost cells included, and return the number of cells changed. A scalar is
a mass fraction and cannot be negative; a small negative value is what
reconstruction leaves behind at a sharp front. The count goes to
`Diagnostics.floors_scalar`, kept apart from the gas floors because a scalar
clip says nothing about the gas.

With `renormalise = false`, the default, there is nothing more: the scalars are
passive and independent, and `sum_s X_s` is not forced to one.

With `renormalise = true` the scalars of a cell are then multiplied by
`rho / sum_s rho X_s`, wherever that sum and `rho` are positive, so that the mass
fractions add up to one. A simulation with a chemistry network passes `true`,
because its scalars are the species of one gas and must add up to `rho`. Each
`rho X_s` is reconstructed and limited on its own, so the species fluxes do not
add up to the mass flux, and the sum drifts from `rho` by a few percent in ten
steps of a run with PLM or PPM (3.7% for PPM on a density wave; PCM keeps it). This
is Quokka's cure, the renormalisation in the mass-scalar part of `EnforceLimits`
(`hydro_system.hpp`, after the density floor). The conservative alternative, a
consistent multi-fluid advection (CMA, Plewa & Mueller 1999), makes the species
fluxes add up to the mass flux by construction; it is not implemented. The
renormalisation is not a repair and is not counted.

Separate from [`enforce_floors!`](@ref) so that a run without scalars never
reaches it. It runs on `backend` as a cell kernel ([`launch_reduce`](@ref)), so a
simulation on a device floors its scalars there.
"""
function enforce_scalar_floors!(U::AbstractArray{T,4}, g::CartesianGrid{T},
                                nscalars::Integer, renormalise::Bool=false;
                                backend::AbstractBackend=CPUThreads()) where {T}
    nscalars > 0 || return 0
    n1, n2, n3 = g.dims
    # `renormalise` becomes a type here, so that no kernel tests it per cell
    return launch_reduce(+, 0, backend, (1:n1, 1:n2, 1:n3), _scalar_floor_cell!, U,
                         Int(nscalars), Val(renormalise))
end

# One cell of `enforce_scalar_floors!`, returning 1 if a scalar was clipped. Each scalar
# is read before it is stored, and stored once: the first loop clips in registers and
# sums the clipped values, the second reads each again, clips it and scales it, so the
# numbers are those of clipping in place and then scaling.
@inline function _scalar_floor_cell!(i, j, k, U::AbstractArray{T,4}, nscalars::Int,
                                     ::Val{R}) where {T,R}
    changed = false
    tot = zero(T)
    @inbounds for s in 1:nscalars
        v = U[scalar_index(s), i, j, k]
        ok = v >= zero(T)
        changed |= !ok
        tot += ifelse(ok, v, zero(T))
    end
    rho = @inbounds U[IRHO, i, j, k]
    scale = R && tot > zero(T) && rho > zero(T) && tot != rho
    f = scale ? rho / tot : one(T)
    if changed | scale
        @inbounds for s in 1:nscalars
            idx = scalar_index(s)
            v = U[idx, i, j, k]
            c = ifelse(v >= zero(T), v, zero(T))
            U[idx, i, j, k] = scale ? c * f : c
        end
    end
    return Int(changed)
end

"""
    cons2prim!(prim, U, eos, grid, nscalars = 0; bfield = nothing)

Fill `prim = (rho, vx, vy, vz, p)` from the conserved state `U` over the whole
array, ghost cells included. With MHD, `bfield` is the simulation's
[`MagneticField`](@ref), and the pressure is that of `E - E_kin - E_mag`. The `nscalars` mass-scalar rows are copied
unchanged, so they hold `rho X_s` and not `X_s`: that is what is reconstructed,
as in Quokka.

`U` is **only read**. Every caller — the right-hand side, `timestep`, and every
diagnostic and plotting path — gets the same guarantee, so looking at a
simulation cannot change it. Admissibility is the caller's job, via
[`enforce_floors!`](@ref); on a state that has not been floored this returns
whatever the arithmetic gives, including negative pressures.
"""
function cons2prim!(prim::A, U::A, eos::AbstractEOS,
                    g::CartesianGrid{T}, nscalars::Integer=0;
                    bfield=nothing, backend::AbstractBackend=CPUThreads()) where {T,A<:AbstractArray{T,4}}
    n1, n2, n3 = g.dims
    launch!(backend, (1:n1, 1:n2, 1:n3), _cons2prim_cell!, prim, U, eos, Val(Int(nscalars)), bfield)
    return prim
end

@inline function _cons2prim_cell!(i, j, k, prim, U, eos, ::Val{NS}, bfield) where {NS}
    @inbounds begin
        rho = U[IRHO, i, j, k]
        mx, my, mz, E = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k], U[IEGAS, i, j, k]
        x = ntuple(s -> @inbounds(U[scalar_index(s), i, j, k]), Val(NS))
        _store_prim!(prim, i, j, k, rho, mx, my, mz, E, eos, bfield)
        for s in 1:NS
            prim[scalar_index(s), i, j, k] = x[s]
        end
    end
    return nothing
end

# The primitive state of one cell from its conserved one, and stored.
@inline function _store_prim!(prim, i, j, k, rho, mx, my, mz, E, eos, bfield)
    vx, vy, vz, p = _velocity_pressure(rho, mx, my, mz, E, eos, bfield, i, j, k)
    @inbounds begin
        prim[IRHO, i, j, k] = rho
        prim[IVX, i, j, k] = vx
        prim[IVY, i, j, k] = vy
        prim[IVZ, i, j, k] = vz
        prim[IPRE, i, j, k] = p
    end
    return nothing
end

@inline function _velocity_pressure(rho, mx, my, mz, E, eos, bfield, i, j, k)
    inv_rho = one(rho) / rho
    vx = mx * inv_rho
    vy = my * inv_rho
    vz = mz * inv_rho
    eint = E - rho * (vx * vx + vy * vy + vz * vz) / 2 - magnetic_energy(bfield, i, j, k)
    return vx, vy, vz, pressure(eos, rho, eint)
end

"""
    prim2cons!(U, prim, eos, grid)

Fill the conserved state from primitives over the whole array.
"""
function prim2cons!(U::A, prim::A, eos::AbstractEOS, g::CartesianGrid{T}) where {T,A<:AbstractArray{T,4}}
    n1, n2, n3 = g.dims
    threaded_jk(1:n2, 1:n3) do j, k
        @inbounds for i in 1:n1
            w = SVec(prim[IRHO, i, j, k], prim[IVX, i, j, k], prim[IVY, i, j, k],
                     prim[IVZ, i, j, k], prim[IPRE, i, j, k])
            setstate!(U, prim2cons(eos, w), i, j, k)
        end
    end
    return U
end

"""
    hydro_fluxes!(flux, qL, qR, prim, eos, solver, Val(D), grid, nscalars = 0)

Solve the Riemann problem at every interface normal to direction `D` with
`solver` (an [`AbstractRiemannSolver`](@ref)) and store the resulting
conservative flux.

If the reconstruction produced an inadmissible state (non-positive density or
pressure, or a NaN) the interface falls back to the piecewise-constant state of
the adjoining cell, which is guaranteed admissible because the floors have
already been applied.

The `nscalars` mass scalars are carried by the Riemann mass flux `F_rho`: the
flux of `rho X_s` is `F_rho` times the mass fraction of the upwind side, taken
from the reconstructed `rho X_s / rho` on that side (or from the cell-centred
state if that side fell back). So a uniform `X_s` is advected exactly, to
round-off, whatever the solver does, because the flux of `rho X_s` and `F_rho`
move together. The face fraction is a ratio of two separately limited
reconstructions, so `X_s` can overshoot where `rho` and `X_s` jump together;
[`enforce_scalar_floors!`](@ref) repairs a negative result.

The solvers themselves do not know about scalars. Quokka's HLLC and LLF instead
carry them as extra conserved components inside the solver (`HLLC.hpp:123-129`,
`LLF.hpp:26-33`). For HLLC that is the same thing as the mass flux times the
upwind `X_s`. For LLF it is a deliberate departure: it keeps the
[`riemann_flux`](@ref) contract of five components, and it is less diffusive
for the scalar than LLF's own dissipation term would be.

The carbuncle inputs `du` and `dw` are computed for every solver, not gated on
whether the chosen one consumes them. Quokka does the same
(`hydro_system.hpp:1484-1498`), and reuses the intermediates for its velocity
divergence; the reads are 18 per face in 3D and 2 in 1D, against a reconstruction
and a Riemann solve.
"""
function hydro_fluxes!(flux::A, qL::A, qR::A, prim::A, eos::AbstractEOS,
                       solver::AbstractRiemannSolver,
                       ::Val{D}, g::CartesianGrid{T},
                       nscalars::Integer=0) where {T,A<:AbstractArray{T,4},D}
    act1 = g.active[_tdir1(Val(D))]
    act2 = g.active[_tdir2(Val(D))]
    gam = T(adiabatic_index(eos))
    launch!(CPUThreads(), face_ranges(g, Val(D)), _hydro_flux_cell!, flux, qL, qR, prim,
            eos, solver, Val(D), gam, act1, act2)
    nscalars > 0 && launch!(CPUThreads(), face_ranges(g, Val(D)), _scalar_flux_cell!, flux,
                            qL, qR, prim, Val(D), Int(nscalars))
    return nothing
end

# The body of `hydro_fluxes!` for the face `(i, j, k)`, a kernel for
# [`launch!`](@ref) shared with the sweep driver. `qL`, `qR` and `flux` may be
# tile-local; `prim` always spans the whole grid, because the fallback and the
# carbuncle inputs read cell-centred neighbours.
@inline function _hydro_flux_cell!(i, j, k, flux, qL, qR, prim, eos::AbstractEOS,
                                   solver::AbstractRiemannSolver, ::Val{D}, gam::T,
                                   act1::Bool, act2::Bool) where {D,T}
    F, _, _, _, _ = _hydro_face_flux(i, j, k, qL, qR, prim, eos, solver, Val(D), gam, act1, act2)
    _store_face_flux!(flux, F, Val(D), i, j, k)
    return nothing
end

@inline function _store_face_flux!(flux, F, ::Val{D}, i, j, k) where {D}
    @inbounds begin
        flux[IRHO, i, j, k] = F[1]
        flux[D + 1, i, j, k] = F[2]
        flux[_tdir1(Val(D)) + 1, i, j, k] = F[3]
        flux[_tdir2(Val(D)) + 1, i, j, k] = F[4]
        flux[IEGAS, i, j, k] = F[5]
    end
    return nothing
end

# The flux of the face `(i, j, k)` in the order `(rho, normal, transverse 1, transverse
# 2, energy)`, and for each side whether its reconstructed state was taken (`okL`, `okR`)
# and its density: what the scalar fluxes need as well.
@inline function _hydro_face_flux(i, j, k, qL, qR, prim, eos::AbstractEOS,
                                  solver::AbstractRiemannSolver, ::Val{D}, gam::T,
                                  act1::Bool, act2::Bool) where {D,T}
    e1, e2, e3 = _shift(Val(D))
    s1 = _tshift1(Val(D))
    s2 = _tshift2(Val(D))
    iu = D + 1                    # normal velocity/momentum slot
    iv = _tdir1(Val(D)) + 1       # first transverse slot
    iw = _tdir2(Val(D)) + 1       # second transverse slot
    @inbounds begin
        im, jm, km = i - e1, j - e2, k - e3   # cell on the low side of the face

        # An inadmissible side falls back to its cell. A select rather than a branch,
        # both candidates loaded, so that the loop over a row is straight-line code
        # and vectorises; every index is inside the arrays whichever side is taken.
        okL = (qL[IRHO, i, j, k] > 0) & (qL[IPRE, i, j, k] > 0)
        rhoL = ifelse(okL, qL[IRHO, i, j, k], prim[IRHO, im, jm, km])
        pL = ifelse(okL, qL[IPRE, i, j, k], prim[IPRE, im, jm, km])
        uL = ifelse(okL, qL[iu, i, j, k], prim[iu, im, jm, km])
        vL = ifelse(okL, qL[iv, i, j, k], prim[iv, im, jm, km])
        wL = ifelse(okL, qL[iw, i, j, k], prim[iw, im, jm, km])

        okR = (qR[IRHO, i, j, k] > 0) & (qR[IPRE, i, j, k] > 0)
        rhoR = ifelse(okR, qR[IRHO, i, j, k], prim[IRHO, i, j, k])
        pR = ifelse(okR, qR[IPRE, i, j, k], prim[IPRE, i, j, k])
        uR = ifelse(okR, qR[iu, i, j, k], prim[iu, i, j, k])
        vR = ifelse(okR, qR[iv, i, j, k], prim[iv, i, j, k])
        wR = ifelse(okR, qR[iw, i, j, k], prim[iw, i, j, k])

        csL = soundspeed(eos, rhoL, pL)
        csR = soundspeed(eos, rhoR, pR)
        EL = internal_energy(eos, rhoL, pL) + rhoL * (uL * uL + vL * vL + wL * wL) / 2
        ER = internal_energy(eos, rhoR, pR) + rhoR * (uR * uR + vR * vR + wR * wR) / 2

        # jump in normal velocity, and the smallest transverse velocity
        # difference in the two adjoining cells (carbuncle correction)
        du = prim[iu, i, j, k] - prim[iu, im, jm, km]
        dw = _transverse_jump(prim, i, j, k, im, jm, km, iv, iw, s1, s2, act1, act2)

        sL = HydroState(rhoL, uL, vL, wL, pL, csL, EL)
        sR = HydroState(rhoR, uR, vR, wR, pR, csR, ER)
        F = riemann_flux(solver, sL, sR, gam, du, dw)
        return F, okL, okR, rhoL, rhoR
    end
end

# The hydrodynamic and the scalar fluxes of the face `(i, j, k)` in one kernel, for a
# device (`FaceStates`): the scalar fluxes of `_scalar_flux_cell!`, to the bit, with the
# mass flux and the choice of each side taken from the Riemann solve in registers rather
# than read back, and only the upwind side's mass fraction reconstructed. The CPU keeps
# the two kernels, so that the flux kernel has no inner loop and vectorises.
@inline function _hydro_scalar_flux_cell!(i, j, k, flux, qL, qR, prim, eos::AbstractEOS,
                                          solver::AbstractRiemannSolver, ::Val{D}, gam::T,
                                          act1::Bool, act2::Bool, ::Val{NS}) where {D,T,NS}
    F, okL, okR, rhoL, rhoR = _hydro_face_flux(i, j, k, qL, qR, prim, eos, solver, Val(D),
                                               gam, act1, act2)
    _store_face_flux!(flux, F, Val(D), i, j, k)
    e1, e2, e3 = _shift(Val(D))
    F1 = F[1]
    up = F1 >= zero(F1)
    @inbounds for s in 1:NS
        idx = scalar_index(s)
        X = up ? (okL ? qL[idx, i, j, k] : prim[idx, i - e1, j - e2, k - e3]) / rhoL :
            (okR ? qR[idx, i, j, k] : prim[idx, i, j, k]) / rhoR
        flux[idx, i, j, k] = F1 * X
    end
    return nothing
end

# The fluxes of the passive scalars through the face `(i, j, k)`, a kernel for
# [`launch!`](@ref): the mass flux, already in `flux`, times the upwind mass fraction,
# taken from the reconstructed state or, where that side fell back, from the
# adjoining cell, exactly as the flux kernel chose. Separate from the flux kernel so
# that the latter has no inner loop and vectorises over the row.
@inline function _scalar_flux_cell!(i, j, k, flux, qL, qR, prim, ::Val{D},
                                    nscalars::Int) where {D}
    e1, e2, e3 = _shift(Val(D))
    @inbounds begin
        im, jm, km = i - e1, j - e2, k - e3
        fallbackL = !(qL[IRHO, i, j, k] > 0) || !(qL[IPRE, i, j, k] > 0)
        fallbackR = !(qR[IRHO, i, j, k] > 0) || !(qR[IPRE, i, j, k] > 0)
        rhoL = fallbackL ? prim[IRHO, im, jm, km] : qL[IRHO, i, j, k]
        rhoR = fallbackR ? prim[IRHO, i, j, k] : qR[IRHO, i, j, k]
        F1 = flux[IRHO, i, j, k]
        for s in 1:nscalars
            idx = scalar_index(s)
            XL = (fallbackL ? prim[idx, im, jm, km] : qL[idx, i, j, k]) / rhoL
            XR = (fallbackR ? prim[idx, i, j, k] : qR[idx, i, j, k]) / rhoR
            flux[idx, i, j, k] = F1 * (F1 >= zero(F1) ? XL : XR)
        end
    end
    return nothing
end

# The carbuncle input `dw` of the face between cells `(im, jm, km)` and `(i, j, k)`: the
# smallest transverse velocity difference in the two cells, over the active transverse
# directions (steps `s1`, `s2`, velocity rows `iv`, `iw`), or zero where there is none.
# Quokka's `dw` of `ComputeFluxes`, shared by the hydrodynamic and the MHD sweep.
@inline function _transverse_jump(prim, i, j, k, im, jm, km, iv, iw, s1, s2, act1::Bool,
                                  act2::Bool)
    T = eltype(prim)
    dw = T(Inf)
    @inbounds begin
        if act1
            a = prim[iv, im+s1[1], jm+s1[2], km+s1[3]] - prim[iv, im, jm, km]
            b = prim[iv, im, jm, km] - prim[iv, im-s1[1], jm-s1[2], km-s1[3]]
            c = prim[iv, i+s1[1], j+s1[2], k+s1[3]] - prim[iv, i, j, k]
            d = prim[iv, i, j, k] - prim[iv, i-s1[1], j-s1[2], k-s1[3]]
            dw = min(dw, min(a, b), min(c, d))
        end
        if act2
            a = prim[iw, im+s2[1], jm+s2[2], km+s2[3]] - prim[iw, im, jm, km]
            b = prim[iw, im, jm, km] - prim[iw, im-s2[1], jm-s2[2], km-s2[3]]
            c = prim[iw, i+s2[1], j+s2[2], k+s2[3]] - prim[iw, i, j, k]
            d = prim[iw, i, j, k] - prim[iw, i-s2[1], j-s2[2], k-s2[3]]
            dw = min(dw, min(a, b), min(c, d))
        end
    end
    isfinite(dw) || (dw = zero(T))
    return dw
end

"""
    flux_divergence!(dU, flux, Val(D), grid, nvar, overwrite = false, update = nothing)

Subtract `(F_{i+1/2} - F_{i-1/2}) / dx` from `dU` over the interior cells, or,
with `overwrite = true`, store its negative there and ignore what `dU` held.

With `update = (a, U0, b, U, c)` the result is not stored in `dU` at all: it is
the last term of the Runge-Kutta stage `U = a U0 + b U + c dU`, which is formed
on the spot, with the same arithmetic as [`combine!`](@ref). That saves the
stage a pass over four whole arrays, and is how Quokka forms its stages too,
from the fluxes and not from a stored right-hand side. Only the last direction
of a right-hand side may do it, and only because the sweeps read `prim`, never
`U`.

The right-hand sides pass `overwrite = true` for the first active direction, in
place of zeroing `dU` first: one fewer pass over a whole array per right-hand
side. The result is the same to the bit, except that `0 - x` and `-x` differ in
the sign of an exact zero, which no comparison sees.
"""
function flux_divergence!(dU::A, flux::A, ::Val{D}, g::CartesianGrid{T},
                          nvar::Int, overwrite::Bool=false,
                          update=nothing) where {T,A<:AbstractArray{T,4},D}
    _flux_divergence!(CPUThreads(), interior_box(g), dU, flux, Val(D), one(T) / g.dx[D],
                      nvar, Val(overwrite), update)
    return nothing
end

# Past the function barrier `overwrite` is a type, so a kernel never tests it.
function _flux_divergence!(backend::AbstractBackend, box, dU, flux, ::Val{D}, invdx, nvar,
                           ow::Val, update) where {D}
    launch!(backend, box, _divergence_cell!, dU, flux, Val(D), invdx, Val(nvar), ow, update)
    return nothing
end

# The body of `flux_divergence!` for the cell `(i, j, k)`, a kernel for
# [`launch!`](@ref) shared with the sweep driver, where `flux` may be tile-local.
# `Val(true)` overwrites `dU`, `Val(false)` subtracts from it; with an `update`
# tuple the result goes into the Runge-Kutta stage instead.
#
# Each loads every row it reads before it stores any, as the reconstruction kernels
# do and for the same reason (`_reconstruct_cell!`).
@inline function _divergence_cell!(i, j, k, dU, flux, ::Val{D}, invdx, nv::Val, ::Val{OW},
                                   update::Tuple) where {D,OW}
    e1, e2, e3 = _shift(Val(D))
    a, U0, b, U, c = update
    fp = _load_rows(flux, nv, i + e1, j + e2, k + e3)
    fm = _load_rows(flux, nv, i, j, k)
    u0 = _load_rows(U0, nv, i, j, k)
    u1 = _load_rows(U, nv, i, j, k)
    d = OW ? _map_rows((p, m) -> -(invdx * (p - m)), fp, fm) :
        _map_rows((du, p, m) -> du - invdx * (p - m), _load_rows(dU, nv, i, j, k), fp, fm)
    _store_rows!(_stage_target(update), _map_rows((x0, x1, dx) -> a * x0 + b * x1 + c * dx, u0, u1, d), i, j, k)
    return nothing
end

# Where a stage `U = a U0 + b U + c d` goes: into `U`, or into the sixth entry of the update.
@inline _stage_target(update::NTuple{5,Any}) = update[4]
@inline _stage_target(update::NTuple{6,Any}) = update[6]

# The MHD sweep passes the Boris inertia as well: `nothing` without a correction, and an
# array of no use until the stage update.
@inline _divergence_cell!(i, j, k, dU, flux, v::Val, invdx, nvar, ow::Val, update, ::Nothing) =
    _divergence_cell!(i, j, k, dU, flux, v, invdx, nvar, ow, update)
@inline _divergence_cell!(i, j, k, dU, flux, v::Val, invdx, nvar, ow::Val, ::Nothing,
                          ::AbstractArray) = _divergence_cell!(i, j, k, dU, flux, v, invdx, nvar, ow, nothing)

# The stage update with a Boris correction (paper Sect. 4.4, step 3; Quokka's `PredictStep`):
# `U0` and `U` are taken to the variables `Q = (rho, (rho + rho_A) u, e + rho_A u^2/2)` with the
# frozen `rho_A` of the cell, combined as `a Q0 + b Q + c d`, and taken back with the new
# density. Written so that `rho_A = 0` gives the bits of the update above: `Q_m = m + rho_A u`,
# not `(rho + rho_A) u`, and back `m = rho u` only where `rho_A > 0`.
#
# The new state is built in registers and each entry of `U` is stored once, after it has been
# read: the kernel never loads an entry it has stored. An earlier form wrote `Q` to `U` and read
# it back to convert it, which LLVM's loop vectoriser miscompiled on CPUs with AVX-512: with the
# rows of `U` at a constant stride (`StaticRows`) it gathered the read-back loads of rho and the
# momentum into one wide load placed before the wide store of `Q`, so the conversion read the
# old state, and a uniform flow lost its velocity in one step. The scalar arithmetic, and so
# every bit on other CPUs, is that of the earlier form. `test_boris.jl` checks that
# no launched kernel reads back what it wrote.
@inline function _divergence_cell!(i, j, k, dU, flux, ::Val{D}, invdx, nvar, ::Val{OW},
                                   update::Tuple, rhoA::AbstractArray) where {D,OW}
    e = _shift(Val(D))
    a, U0, b, U, c = update
    V = _stage_target(update)
    @inbounds begin
        rA = rhoA[1, i, j, k]
        r0, r1 = U0[IRHO, i, j, k], U[IRHO, i, j, k]
        u0, v0, w0 = U0[IMX, i, j, k] / r0, U0[IMY, i, j, k] / r0, U0[IMZ, i, j, k] / r0
        u1, v1, w1 = U[IMX, i, j, k] / r1, U[IMY, i, j, k] / r1, U[IMZ, i, j, k] / r1
        rho = a * U0[IRHO, i, j, k] + b * r1 +
              c * _stage_divergence(Val(OW), dU, flux, IRHO, i, j, k, e, invdx)
        mx = a * (U0[IMX, i, j, k] + rA * u0) + b * (U[IMX, i, j, k] + rA * u1) +
             c * _stage_divergence(Val(OW), dU, flux, IMX, i, j, k, e, invdx)
        my = a * (U0[IMY, i, j, k] + rA * v0) + b * (U[IMY, i, j, k] + rA * v1) +
             c * _stage_divergence(Val(OW), dU, flux, IMY, i, j, k, e, invdx)
        mz = a * (U0[IMZ, i, j, k] + rA * w0) + b * (U[IMZ, i, j, k] + rA * w1) +
             c * _stage_divergence(Val(OW), dU, flux, IMZ, i, j, k, e, invdx)
        E = a * (U0[IEGAS, i, j, k] + rA * (u0 * u0 + v0 * v0 + w0 * w0) / 2) +
            b * (U[IEGAS, i, j, k] + rA * (u1 * u1 + v1 * v1 + w1 * w1) / 2) +
            c * _stage_divergence(Val(OW), dU, flux, IEGAS, i, j, k, e, invdx)
        # the mass scalars, rows the conversion does not touch
        for n in (IEGAS + 1):_count(nvar)
            V[n, i, j, k] = a * U0[n, i, j, k] + b * U[n, i, j, k] +
                            c * _stage_divergence(Val(OW), dU, flux, n, i, j, k, e, invdx)
        end
        # back to the physical state with the new density. With rho_A > 0 the momentum is
        # rho u, as in Quokka: m_B - rho_A u cancels when rho_A >> rho (at rho_A/rho = 1e16 it
        # loses the momentum entirely). With rho_A = 0 nothing is subtracted, so the ideal bits
        # are kept. The energy is safe: rho_A u^2/2 <= (u/c_B0)^2 B^2/2.
        m = rho + rA
        u, v, w = mx / m, my / m, mz / m
        V[IRHO, i, j, k] = rho
        V[IMX, i, j, k] = ifelse(rA > 0, rho * u, mx)
        V[IMY, i, j, k] = ifelse(rA > 0, rho * v, my)
        V[IMZ, i, j, k] = ifelse(rA > 0, rho * w, mz)
        V[IEGAS, i, j, k] = E - rA * (u * u + v * v + w * w) / 2
    end
    return nothing
end

# `d` of row `n` of a stage update: the flux divergence along the sweep, `Val(true)`, or
# added to `dU`, `Val(false)`; `e` is the unit step along the sweep direction.
@inline function _stage_divergence(::Val{OW}, dU, flux, n, i, j, k, e, invdx) where {OW}
    @inbounds return OW ? -(invdx * (flux[n, i+e[1], j+e[2], k+e[3]] - flux[n, i, j, k])) :
                     dU[n, i, j, k] - invdx * (flux[n, i+e[1], j+e[2], k+e[3]] - flux[n, i, j, k])
end

@inline function _divergence_cell!(i, j, k, dU, flux, ::Val{D}, invdx, nv::Val, ::Val{OW},
                                   ::Nothing) where {D,OW}
    e1, e2, e3 = _shift(Val(D))
    fp = _load_rows(flux, nv, i + e1, j + e2, k + e3)
    fm = _load_rows(flux, nv, i, j, k)
    d = OW ? _map_rows((p, m) -> -(invdx * (p - m)), fp, fm) :
        _map_rows((du, p, m) -> du - invdx * (p - m), _load_rows(dU, nv, i, j, k), fp, fm)
    _store_rows!(dU, d, i, j, k)
    return nothing
end

"""
    hydro_timestep(prim, eos, grid, cfl; bfield = nothing)

Largest stable step of the unsplit method-of-lines scheme,

    dt = cfl / max_cells Σ_d (|v_d| + c_s) / dx_d

summed over the active directions. Reduces to `cfl dx / (|v| + c_s)` in 1D.
With MHD (`bfield` a [`MagneticField`](@ref)) the sound speed is replaced by the
fast magnetosonic speed for propagation along each direction `d`, Quokka's
`FastMagnetoSonicSpeed` of the cell-centred field.
"""
function hydro_timestep(prim::AbstractArray{T,4}, eos::AbstractEOS, g::CartesianGrid{T},
                        cfl::Real; bfield=nothing, backend::AbstractBackend=CPUThreads()) where {T}
    inv_dx = ntuple(d -> g.active[d] ? one(T) / g.dx[d] : zero(T), 3)
    smax = launch_reduce(max, zero(T), backend, interior_box(g), _signal_rate_cell, prim, eos,
                         inv_dx, bfield)
    smax > 0 || return T(Inf)
    return T(cfl) / smax
end

# The time step of `hydro_timestep` from the conserved state `U` itself, each cell
# converted in registers as `cons2prim!` would convert it: the same number, without
# the pass that writes the primitives of the whole array and the one that reads them.
function _hydro_timestep_cons(U::AbstractArray{T,4}, eos::AbstractEOS, g::CartesianGrid{T},
                              cfl::Real; bfield=nothing,
                              backend::AbstractBackend=CPUThreads()) where {T}
    inv_dx = ntuple(d -> g.active[d] ? one(T) / g.dx[d] : zero(T), 3)
    smax = launch_reduce(max, zero(T), backend, interior_box(g), _cons_signal_rate_cell, U,
                         eos, inv_dx, bfield)
    smax > 0 || return T(Inf)
    return T(cfl) / smax
end

@inline function _cons_signal_rate_cell(i, j, k, U, eos, inv_dx, bfield)
    @inbounds rho, mx, my, mz, E = U[IRHO, i, j, k], U[IMX, i, j, k], U[IMY, i, j, k],
                                   U[IMZ, i, j, k], U[IEGAS, i, j, k]
    vx, vy, vz, p = _velocity_pressure(rho, mx, my, mz, E, eos, bfield, i, j, k)
    c1, c2, c3 = _signal_speeds(bfield, eos, rho, p, i, j, k)
    return (abs(vx) + c1) * inv_dx[1] + (abs(vy) + c2) * inv_dx[2] + (abs(vz) + c3) * inv_dx[3]
end

# The sum over directions of a cell's fastest signal speed over the cell width.
@inline function _signal_rate_cell(i, j, k, prim, eos, inv_dx, bfield)
    @inbounds begin
        rho = prim[IRHO, i, j, k]
        c1, c2, c3 = _signal_speeds(bfield, eos, rho, prim[IPRE, i, j, k], i, j, k)
        return (abs(prim[IVX, i, j, k]) + c1) * inv_dx[1] +
               (abs(prim[IVY, i, j, k]) + c2) * inv_dx[2] +
               (abs(prim[IVZ, i, j, k]) + c3) * inv_dx[3]
    end
end

# The signal speed along each direction of the time step: the sound speed, or with
# MHD the fast magnetosonic speed along that direction.
@inline function _signal_speeds(::Nothing, eos::AbstractEOS, rho, p, i, j, k)
    cs = soundspeed(eos, rho, p)
    return cs, cs, cs
end

@inline function _signal_speeds(B::MagneticField, eos::AbstractEOS, rho::T, p::T, i, j,
                                k) where {T}
    gam = T(adiabatic_index(eos))
    b1 = cell_centred_field(B, 1, i, j, k)
    b2 = cell_centred_field(B, 2, i, j, k)
    b3 = cell_centred_field(B, 3, i, j, k)
    return (fast_magnetosonic_speed(gam, rho, p, b1, b2, b3),
            fast_magnetosonic_speed(gam, rho, p, b2, b3, b1),
            fast_magnetosonic_speed(gam, rho, p, b3, b1, b2))
end
