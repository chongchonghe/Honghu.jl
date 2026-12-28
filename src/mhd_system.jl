# Constrained-transport MHD: the sweep that solves the MHD Riemann problems and
# keeps what constrained transport needs at every face, the edge EMFs, and the
# induction update of the face-centred field. The Julia counterpart of the MHD
# path of Quokka's `computeHydroFluxes` and of `src/hydro/mhd_system.hpp`, with
# one EMF scheme, Quokka2026 (Q26), and one averaging, Londrillo & Del Zanna
# (2004) (LD04). The scheme is described by Kriel et al. (2026, arXiv:2609.10816).
#
# Sign convention, Quokka's (mhd_system.hpp:34-36): the EMF here is
# eps = u x b, the opposite of Ohm's law eps = -u x b in the papers, and every
# formula is transcribed with the flip, so that the induction update is
# d b / dt = curl eps and a line here matches a line of Quokka.
#
# One stage, in the order of Quokka's `advanceHydroAtLevel`:
#
#   1. ghost cells of U, ghost faces of B;
#   2. floors and cons2prim!, both with the magnetic energy; the cell-centred field;
#   3. for each active direction D, the sweep (`_mhd_sweep!`): reconstruct the
#      primitives and the cell-centred field, solve the Riemann problem on the
#      faces of the interior *and* `mhd_riemann_ghosts` rows into the ghosts across
#      D, keeping the flux, the bounding speeds alpha^-, alpha^+ and the face
#      velocity u* of every face, and take the flux divergence over the interior;
#   4. the EMF on every edge that bounds an interior face (`_emf_cell!`);
#   5. the induction update `B = a B0 + b B + c dt curl eps` (`_induction_face!`).
#
# The sweep is untiled: its faces reach into the ghost rows across D, which the
# boxes of `tile_boxes` do not cover. A direction that is inactive has no sweep:
# its faces carry the cell's velocity as u* (the Riemann problem there has L = R)
# and speeds of one, which cancel out of LD04 exactly (see `MHDWorkspace`).

"""
    mhd_riemann_ghosts(reconstruction) -> Int

How many rows of faces beyond the interior, across the sweep direction, the MHD
sweep solves Riemann problems on: the Q26 EMF reconstructs the face velocity
`u*` along each transverse direction to the edges, and a reconstruction of the
edges of the interior reads that many faces past them (Kriel et al. 2026, Sec. 2.3.1: 1 for
PCM, 2 for PLM, 3 for PPM). It is Quokka's `MinimumHydroRiemannGhost`, which
takes 3 for Q26 whatever the order. The simulation's ghost width is one more,
for the carbuncle input of the outermost of those faces.
"""
mhd_riemann_ghosts(::PCM) = 1
mhd_riemann_ghosts(::PLM) = 2
mhd_riemann_ghosts(::PPM) = 3

"""
    MHDWorkspace{T}

Scratch arrays of the MHD step, built with the simulation:

  - `bcc`: the cell-centred field, `(3, i, j, k)`, every cell, ghosts included;
  - `bL`, `bR`: its interface states along the current sweep;
  - `fspd[d]`: `(2, faces of d)`, the bounding speeds `alpha^-`, `alpha^+` the
    Riemann solver returned on each face normal to `d` (Quokka's
    `fast_mhd_wavespeeds`);
  - `ustar[d]`: `(1, faces of d)`, the Q26 face velocity of each face,
    `(alpha^+ u_L + alpha^- u_R) / (alpha^+ + alpha^-)` (Quokka's `facevel`);
  - `emf[w]`: `(1, edges along w)`, the EMF on each edge along `w`, with one more
    edge than cells along each active direction across `w`;
  - `B0[d]`: the field at the start of the step, for the Runge-Kutta stages;
  - `eint`: whether the sweep reconstructs the specific internal energy instead of the
    pressure (`Simulation(reconstruct_eint = true)`);
  - `rhoA`: with a Boris correction, `(1, i, j, k)`, the extra inertia of every cell,
    ghosts included, frozen for the step ([`Honghu.boris_inertia!`](@ref)); `nothing` without.

The face arrays are whole-grid and kept between the sweeps, because the EMF of an
edge reads the faces of two directions. Along an inactive direction `d`,
`fspd[d]` holds ones and is never written: LD04 weights the corner EMFs by these
speeds, and when the two sides of every face along `d` are equal the corners pair
up and the speeds along `d` cancel, exactly for one.
"""
struct MHDWorkspace{T<:AbstractFloat,A<:AbstractArray{T,4},RA}
    bcc::A
    bL::A
    bR::A
    fspd::NTuple{3,A}
    ustar::NTuple{3,A}
    emf::NTuple{3,A}
    B0::NTuple{3,A}
    eint::Bool
    rhoA::RA
end
MHDWorkspace(bcc::A, bL::A, bR::A, fspd::NTuple{3,A}, ustar::NTuple{3,A}, emf::NTuple{3,A},
             B0::NTuple{3,A}, eint::Bool, rhoA::RA) where {T,A<:AbstractArray{T,4},RA} =
    MHDWorkspace{T,A,RA}(bcc, bL, bR, fspd, ustar, emf, B0, eint, rhoA)

function MHDWorkspace(g::CartesianGrid{T}, B::MagneticField{T}, boris=nothing; eint::Bool=false) where {T}
    faces(d, n) = (n, size(B.b[d])[2:4]...)
    fspd = ntuple(d -> g.active[d] ? zeros(T, faces(d, 2)...) : ones(T, faces(d, 2)...), 3)
    ustar = ntuple(d -> zeros(T, faces(d, 1)...), 3)
    emf = ntuple(w -> zeros(T, 1, ntuple(e -> g.dims[e] + (e != w && g.active[e]), 3)...), 3)
    B0 = ntuple(d -> zero(B.b[d]), 3)
    rhoA = boris === nothing ? nothing : allocate(g, 1)
    return MHDWorkspace(allocate(g, 3), allocate(g, 3), allocate(g, 3), fspd, ustar, emf, B0, eint, rhoA)
end

# The workspace with its arrays where `backend` runs (`on_backend`). A backend that
# reconstructs inside the Riemann kernel (`FaceStates`) never reads `bL` and `bR`, and
# gets them empty; the CPU, coming back from one, gets them anew.
function _workspace_to(backend::AbstractBackend, mw::MHDWorkspace{T}) where {T}
    mv(A) = to_backend(backend, A)
    face(A) = _fuses_faces(backend) ? Array{T,4}(undef, 0, 0, 0, 0) :
              size(A) == size(mw.bcc) ? A : zeros(T, size(mw.bcc))
    return MHDWorkspace(mv(mw.bcc), mv(face(mw.bL)), mv(face(mw.bR)),
                        map(mv, mw.fspd), map(mv, mw.ustar), map(mv, mw.emf), map(mv, mw.B0),
                        mw.eint, mw.rhoA === nothing ? nothing : mv(mw.rhoA))
end

# --- cell-centred quantities ------------------------------------------------------

@inline function _bcc_cell!(i, j, k, bcc, B::MagneticField)
    @inbounds for d in 1:3
        bcc[d, i, j, k] = cell_centred_field(B, d, i, j, k)
    end
    return nothing
end

# The face velocity along an inactive direction `d`: the cell's own velocity,
# what the Riemann problem with equal sides gives.
@inline function _inactive_ustar_cell!(i, j, k, ustar, prim, d)
    @inbounds ustar[1, i, j, k] = prim[d+1, i, j, k]
    return nothing
end

# --- the sweep ------------------------------------------------------------------------

# The body of the MHD sweep for the face `(i, j, k)` along `D`, a kernel for
# `launch!`: the counterpart of `_hydro_flux_cell!`, and of the MHD branch of
# Quokka's `ComputeFluxes`. The normal field comes from the face, `Bn = B[D]`,
# never from a reconstruction; the transverse field is the cell-centred field
# reconstructed with the gas. An inadmissible reconstructed state falls back to
# the adjoining cell, field included.
# The pressure of an interface state: the reconstructed pressure, or, when the sweep reconstructs
# the specific internal energy (`eint`), `(gamma - 1) rho eps` from the reconstructed density and
# specific internal energy, as Quokka does with `reconstruct_eint` (hydro_system.hpp).
@inline _face_pressure(::Val{false}, rho, p, gam) = p
@inline _face_pressure(::Val{true}, rho, eps, gam) = (gam - 1) * rho * eps

"""
    pressure_to_eint!(prim, eos, grid; backend = CPUThreads())

Replace the pressure row of the primitive array by the specific internal energy
`p / ((gamma - 1) rho)`, in every cell, for a sweep that reconstructs it
(`Simulation(mhd = true, reconstruct_eint = true)`). Quokka reconstructs this quantity by default
(`reconstruct_eint`); at a strong contact it adds pressure errors that damp the grid-scale
checkerboard the pressure reconstruction leaves alone, and it does not keep a perturbed contact
at rest.
"""
function pressure_to_eint!(prim::AbstractArray{T,4}, eos::AbstractEOS, g::CartesianGrid{T};
                           backend::AbstractBackend=CPUThreads()) where {T}
    gm1 = T(adiabatic_index(eos)) - 1
    launch!(backend, (1:g.dims[1], 1:g.dims[2], 1:g.dims[3]), _pressure_to_eint_cell!, prim, gm1)
    return nothing
end

@inline function _pressure_to_eint_cell!(i, j, k, prim, gm1)
    @inbounds begin
        p = prim[IPRE, i, j, k]
        rho = prim[IRHO, i, j, k]
        prim[IPRE, i, j, k] = p / (gm1 * rho)
    end
    return nothing
end

# The interface flux of an MHD face: the ideal solver without a Boris correction, and with
# one the two-inertia solver with the frozen inertia of the cell on each side of the face.
@inline _cell_mhd_flux(solver, sL, sR, gam, bx, dw, ::Nothing, im, jm, km, i, j, k) =
    mhd_flux(solver, sL, sR, gam, bx, dw)
@inline _cell_mhd_flux(solver, sL, sR, gam, bx, dw, rhoA::AbstractArray, im, jm, km, i, j, k) =
    @inbounds mhd_flux(solver, sL, sR, gam, bx, dw, rhoA[1, im, jm, km], rhoA[1, i, j, k])

@inline function _mhd_flux_cell!(i, j, k, flux, fspd, ustar, qL, qR, bL, bR, prim, bcc, Bn,
                                 eos::AbstractEOS, solver::AbstractMHDRiemannSolver, ::Val{D},
                                 gam::T, act1::Bool, act2::Bool, rhoA,
                                 ::Val{EINT}) where {D,T,EINT}
    e1, e2, e3 = _shift(Val(D))
    iu = D + 1
    iv = _tdir1(Val(D)) + 1
    iw = _tdir2(Val(D)) + 1
    kv = _tdir1(Val(D))           # rows of the transverse field in bcc, bL, bR
    kw = _tdir2(Val(D))
    @inbounds begin
        im, jm, km = i - e1, j - e2, k - e3
        bx = Bn[1, i, j, k]

        # The fallback is a select, not a branch: both candidates are loaded, so the
        # loop over a row is straight-line code that LLVM can vectorise. Every index
        # read is inside the arrays whichever side is taken. With `EINT` the reconstructed
        # row `IPRE` holds the specific internal energy, and `_face_pressure` turns it into
        # a pressure; its sign is the pressure's, so the test is the same.
        okL = (qL[IRHO, i, j, k] > 0) & (qL[IPRE, i, j, k] > 0)
        rhoL = ifelse(okL, qL[IRHO, i, j, k], prim[IRHO, im, jm, km])
        pL = ifelse(okL, _face_pressure(Val(EINT), qL[IRHO, i, j, k], qL[IPRE, i, j, k], gam),
                    _face_pressure(Val(EINT), prim[IRHO, im, jm, km], prim[IPRE, im, jm, km], gam))
        uL = ifelse(okL, qL[iu, i, j, k], prim[iu, im, jm, km])
        vL = ifelse(okL, qL[iv, i, j, k], prim[iv, im, jm, km])
        wL = ifelse(okL, qL[iw, i, j, k], prim[iw, im, jm, km])
        byL = ifelse(okL, bL[kv, i, j, k], bcc[kv, im, jm, km])
        bzL = ifelse(okL, bL[kw, i, j, k], bcc[kw, im, jm, km])

        okR = (qR[IRHO, i, j, k] > 0) & (qR[IPRE, i, j, k] > 0)
        rhoR = ifelse(okR, qR[IRHO, i, j, k], prim[IRHO, i, j, k])
        pR = ifelse(okR, _face_pressure(Val(EINT), qR[IRHO, i, j, k], qR[IPRE, i, j, k], gam),
                    _face_pressure(Val(EINT), prim[IRHO, i, j, k], prim[IPRE, i, j, k], gam))
        uR = ifelse(okR, qR[iu, i, j, k], prim[iu, i, j, k])
        vR = ifelse(okR, qR[iv, i, j, k], prim[iv, i, j, k])
        wR = ifelse(okR, qR[iw, i, j, k], prim[iw, i, j, k])
        byR = ifelse(okR, bR[kv, i, j, k], bcc[kv, i, j, k])
        bzR = ifelse(okR, bR[kw, i, j, k], bcc[kw, i, j, k])

        csL = soundspeed(eos, rhoL, pL)
        csR = soundspeed(eos, rhoR, pR)
        EL = internal_energy(eos, rhoL, pL) + rhoL * (uL * uL + vL * vL + wL * wL) / 2 +
             (bx * bx + byL * byL + bzL * bzL) / 2
        ER = internal_energy(eos, rhoR, pR) + rhoR * (uR * uR + vR * vR + wR * wR) / 2 +
             (bx * bx + byR * byR + bzR * bzR) / 2

        dw = _transverse_jump(prim, i, j, k, im, jm, km, iv, iw, _tshift1(Val(D)),
                              _tshift2(Val(D)), act1, act2)

        sL = HydroState(rhoL, uL, vL, wL, pL, csL, EL, byL, bzL)
        sR = HydroState(rhoR, uR, vR, wR, pR, csR, ER, byR, bzR)
        F, am, ap = _cell_mhd_flux(solver, sL, sR, gam, bx, dw, rhoA, im, jm, km, i, j, k)

        flux[IRHO, i, j, k] = F[1]
        flux[iu, i, j, k] = F[2]
        flux[iv, i, j, k] = F[3]
        flux[iw, i, j, k] = F[4]
        flux[IEGAS, i, j, k] = F[5]

        # the bounding speeds, and the Q26 face velocity from them (Quokka
        # hydro_system.hpp, the face velocity of the MHD branch; paper eq. for u*)
        fspd[1, i, j, k] = am
        fspd[2, i, j, k] = ap
        ustar[1, i, j, k] = ifelse(ap + am > zero(T), (ap * uL + am * uR) / (ap + am),
                                   (uL + uR) / 2)
    end
    return nothing
end

# The sweep along `D`: the Riemann problems on the interior faces along `D` and
# `G` rows of ghost faces across it, and the flux divergence over the interior.
function _mhd_sweep!(dU, sim, ::Val{D}, ow::Val, update, ent=nothing) where {D}
    g = sim.grid
    T = eltype(g)
    hw, mw = sim.hw, sim.mw
    recon = sim.reconstruction
    nvar = nhydrovars(sim)
    cells, faces = _mhd_ranges(sim, Val(D))
    be = hw.backend
    if _fuses_mhd_faces(sim)
        # a device: the Riemann kernel reconstructs, and flattens the gas, as it reads
        # (`FaceStates`), as the hydrodynamic sweep does there (`_fused_sweep_box!`)
        qL, qR = FaceStates{:L}(hw.prim, recon, Val(D), hw.chi), FaceStates{:R}(hw.prim, recon, Val(D), hw.chi)
        bL, bR = FaceStates{:L}(mw.bcc, recon, Val(D)), FaceStates{:R}(mw.bcc, recon, Val(D))
    else
        qL, qR, bL, bR = hw.qL, hw.qR, mw.bL, mw.bR
        launch!(be, cells, _reconstruct_cell!, qL, qR, hw.prim, recon, Val(D), Val(nvar))
        _flatten!(be, cells, qL, qR, hw.prim, hw.chi, Val(D), nvar)   # the gas only, as Quokka
        launch!(be, cells, _reconstruct_cell!, bL, bR, mw.bcc, recon, Val(D), Val(3))
    end
    _mhd_fluxes!(_sweep_backend(be, Val(D)), faces, hw.flux, qL, qR, bL, bR, sim, Val(D))
    # The passive scalars in a kernel of their own: an inner loop over them would
    # keep LLVM from vectorising the Riemann solver's loop over the row.
    sim.nscalars > 0 &&
        launch!(be, faces, _scalar_flux_cell!, hw.flux, qL, qR, hw.prim, Val(D),
                sim.nscalars)
    _entropy_sweep!(be, interior_box(g), hw.flux, ent, Val(D), one(T) / g.dx[D], ow)
    launch!(be, interior_box(g), _divergence_cell!, dU, hw.flux, Val(D), one(T) / g.dx[D], Val(nvar),
            ow, update, mw.rhoA)
    return nothing
end

# The right-hand side of a device step with MHD, as `_fused_hydro_rhs!` is without: the
# Riemann solves of every active direction first, each into its own flux array (`fluxes`,
# the workspace's `flux`, `qL` and `qR`, which the fused sweep does not otherwise use) and
# its own face arrays, then one update that takes the divergence along all three and the
# Runge-Kutta stage. The arithmetic of every cell, in its order, is that of three sweeps.
function _fused_mhd_rhs!(dU, sim, fluxes::NTuple{3,Any}, update)
    g, hw = sim.grid, sim.hw
    T = eltype(g)
    _fused_mhd_fluxes!(fluxes, sim)
    invdx = ntuple(d -> one(T) / g.dx[d], Val(3))
    launch!(hw.backend, interior_box(g), _divergence3_cell!, dU, fluxes[1], fluxes[2],
            fluxes[3], invdx, Val(g.active[1]), Val(g.active[2]), Val(g.active[3]),
            Val(nhydrovars(sim)), update, sim.mw.rhoA)
    return nothing
end

function _fused_mhd_fluxes!(fluxes::NTuple{3,Any}, sim)
    g = sim.grid
    g.active[1] && _fused_mhd_fluxes!(fluxes[1], sim, Val(1))
    g.active[2] && _fused_mhd_fluxes!(fluxes[2], sim, Val(2))
    g.active[3] && _fused_mhd_fluxes!(fluxes[3], sim, Val(3))
    return nothing
end

function _fused_mhd_fluxes!(fl, sim, ::Val{D}) where {D}
    hw, mw, recon = sim.hw, sim.mw, sim.reconstruction
    qL, qR = FaceStates{:L}(hw.prim, recon, Val(D), hw.chi), FaceStates{:R}(hw.prim, recon, Val(D), hw.chi)
    bL, bR = FaceStates{:L}(mw.bcc, recon, Val(D)), FaceStates{:R}(mw.bcc, recon, Val(D))
    _mhd_fluxes!(_sweep_backend(hw.backend, Val(D)), last(_mhd_ranges(sim, Val(D))), fl, qL,
                 qR, bL, bR, sim, Val(D))
    return nothing
end

# The cells the sweep along `D` reconstructs and the faces it solves Riemann problems on:
# along `D` the interior and one more (cells) or the interior faces, and across it
# `mhd_riemann_ghosts` rows into the ghosts along each active direction.
function _mhd_ranges(sim, ::Val{D}) where {D}
    g = sim.grid
    G = mhd_riemann_ghosts(sim.reconstruction)
    across = ntuple(d -> d != D && g.active[d] ? ((g.lo[d] - G):(g.hi[d] + G)) : (g.lo[d]:g.hi[d]),
                    Val(3))
    cells = ntuple(d -> d == D ? ((g.lo[d] - 1):(g.hi[d] + 1)) : across[d], Val(3))
    faces = ntuple(d -> d == D ? (g.lo[d]:(g.hi[d] + 1)) : across[d], Val(3))
    return cells, faces
end

# Whether the MHD right-hand side takes the device form, `_fused_mhd_rhs!`: with the
# sweeps fused and no mass scalars, for two reasons: `_fused_mhd_fluxes!` computes no
# scalar fluxes (so even ideal MHD cannot fuse with scalars), and the Boris form of its
# stage (`_stage_state` with `rhoA`) does not carry the scalar rows. Lift the guard only
# when both carry them.
_fuses_mhd_rhs(sim) = _fuses_mhd_faces(sim) && sim.nscalars == 0

# The Riemann solves of the sweep along `D` on `faces`, into `flux` and the face arrays
# `fspd[D]` and `ustar[D]` of the workspace.
function _mhd_fluxes!(be::AbstractBackend, faces, flux, qL, qR, bL, bR, sim, ::Val{D}) where {D}
    g, mw = sim.grid, sim.mw
    T = eltype(g)
    launch!(be, faces, _mhd_flux_cell!, flux, mw.fspd[D], mw.ustar[D], qL, qR, bL, bR,
            sim.hw.prim, mw.bcc, sim.B.b[D], sim.eos, sim.riemann, Val(D),
            T(adiabatic_index(sim.eos)), g.active[_tdir1(Val(D))], g.active[_tdir2(Val(D))],
            mw.rhoA, Val(mw.eint))
    return nothing
end

# Whether the MHD sweep reconstructs (and flattens) inside its Riemann kernel: off the
# CPU's own backends.
_fuses_mhd_faces(sim) = _fuses_faces(sim.hw.backend)

# --- the EMF ---------------------------------------------------------------------------

# The two values a reconstruction gives at the low and the high side of "cell"
# `(i, j, k)` of the one-row array `A`, along the step `o`: the arithmetic of
# `_reconstruct_cell!`, applied to faces, as Quokka's `ReconstructTo`. With
# `o = 0`, an inactive direction, every method returns the value itself.
@inline function _recon_pair(::PCM, A, i, j, k, o)
    @inbounds q = A[1, i, j, k]
    return q, q
end

@inline function _recon_pair(m::PLM, A, i, j, k, o)
    @inbounds begin
        qc = A[1, i, j, k]
        qm = A[1, i-o[1], j-o[2], k-o[3]]
        qp = A[1, i+o[1], j+o[2], k+o[3]]
    end
    s = limit(m.limiter, qc - qm, qp - qc) / 2
    return qc - s, qc + s
end

@inline function _recon_pair(::PPM, A, i, j, k, o)
    @inbounds return ppm_edges(A[1, i-2o[1], j-2o[2], k-2o[3]], A[1, i-o[1], j-o[2], k-o[3]],
                               A[1, i, j, k], A[1, i+o[1], j+o[2], k+o[3]],
                               A[1, i+2o[1], j+2o[2], k+2o[3]])
end

# The EMF on the edge `(i, j, k)` along `w`, a kernel for `launch!`; `(w, d0, d1)` is
# cyclic, and the edge is the low corner of cell `(i, j, k)` across `d0` and `d1`.
# Quokka's `ComputeEMF_Quokka2026` and `EMFAverage_LondrilloDelZanna2004`, fused:
#
#   - Q26 (Kriel et al. 2026, Sec. 2.3.1): `b0` and `u*0` of the faces normal to `d0`
#     (`Ba`, `ua`) are reconstructed along `d1` to the edge, from below (B) and
#     above (T); `b1` and `u*1` of the faces normal to `d1` (`Bb`, `ub`) along `d0`,
#     from the left (L) and the right (R); the four corner EMFs are
#     `eps = u*0 b1 - u*1 b0`.
#   - LD04 (paper eq. for LD04, FelkerStone2018 eq. 41): the corners weighted by
#     the bounding speeds at the edge, each the larger of the two faces that meet
#     there, plus the dissipative terms in the jumps of `b0` and `b1`.
#
# `oa` and `ob` are the steps along `d0` and `d1`, zero where they are inactive.
@inline function _emf_cell!(i, j, k, E, Ba, Bb, ua, ub, fa, fb, recon, oa::NTuple{3,Int},
                            ob::NTuple{3,Int})
    @inbounds begin
        i0, j0, k0 = i - ob[1], j - ob[2], k - ob[3]     # the d0-face below the edge
        i1, j1, k1 = i - oa[1], j - oa[2], k - oa[3]     # the d1-face left of the edge

        b0_B = last(_recon_pair(recon, Ba, i0, j0, k0, ob))
        b0_T = first(_recon_pair(recon, Ba, i, j, k, ob))
        u0_B = last(_recon_pair(recon, ua, i0, j0, k0, ob))
        u0_T = first(_recon_pair(recon, ua, i, j, k, ob))
        b1_L = last(_recon_pair(recon, Bb, i1, j1, k1, oa))
        b1_R = first(_recon_pair(recon, Bb, i, j, k, oa))
        u1_L = last(_recon_pair(recon, ub, i1, j1, k1, oa))
        u1_R = first(_recon_pair(recon, ub, i, j, k, oa))

        # the corners, Quokka's quadrants 0 (BL), 1 (TL), 2 (TR), 3 (BR)
        e0 = u0_B * b1_L - u1_L * b0_B
        e1 = u0_T * b1_L - u1_L * b0_T
        e2 = u0_T * b1_R - u1_R * b0_T
        e3 = u0_B * b1_R - u1_R * b0_B

        # the bounding speeds at the edge
        a0m = max(fa[1, i, j, k], fa[1, i0, j0, k0])
        a0p = max(fa[2, i, j, k], fa[2, i0, j0, k0])
        a1m = max(fb[1, i, j, k], fb[1, i1, j1, k1])
        a1p = max(fb[2, i, j, k], fb[2, i1, j1, k1])
    end

    # LD04 eq. 56: two orderings of the same sum, averaged for exact symmetry
    num1 = ((a0p * a1p) * e0 + (a0m * a1p) * e3) + ((a0p * a1m) * e1 + (a0m * a1m) * e2)
    num2 = ((a0p * a1p) * e0 + (a0p * a1m) * e1) + ((a0m * a1p) * e3 + (a0m * a1m) * e2)
    numerator = (num1 + num2) / 2
    denominator = (a0m + a0p) * (a1m + a1p)
    # the dissipative terms, with the opposite sign to the paper's, as eps = u x b
    term2 = ((a1m * a1p) / (a1m + a1p)) * (b0_T - b0_B) +
            ((a0m * a0p) / (a0m + a0p)) * (b1_L - b1_R)
    @inbounds E[1, i, j, k] = numerator / denominator + term2
    return nothing
end

# --- the induction update ----------------------------------------------------------------

# The Runge-Kutta stage `B = a B0 + b B + c curl(eps)` of the face `(i, j, k)` normal to
# `d`, a kernel for `launch!`; `(d, d1, d2)` is cyclic, `E1`, `E2` are the EMFs along
# `d1` and `d2`, and `o1`, `o2` the steps along them. Quokka's `SolveInductionEqn`,
# with `c = c_RK dt`. Along an inactive direction the step is zero and the
# difference vanishes.
@inline function _induction_face!(i, j, k, Bd, B0d, E1, E2, o1::NTuple{3,Int}, o2::NTuple{3,Int},
                                  dx1, dx2, a, b, c)
    @inbounds begin
        m1 = E1[1, i, j, k]
        p1 = E1[1, i+o2[1], j+o2[2], k+o2[3]]
        m2 = E2[1, i, j, k]
        p2 = E2[1, i+o1[1], j+o1[2], k+o1[3]]
        dbdt = (dx1 * (m1 - p1) + dx2 * (p2 - m2)) / (dx1 * dx2)
        Bd[1, i, j, k] = a * B0d[1, i, j, k] + b * Bd[1, i, j, k] + c * dbdt
    end
    return nothing
end

"""
    constrained_transport!(sim, update)

The EMF on every edge that bounds an interior face ([`MHDWorkspace`](@ref)), from
the face arrays the sweeps left, and then, with `update = (a, B0, b, c dt)`, the
Runge-Kutta stage of the face-centred field, `B = a B0 + b B + c dt curl(eps)` on
every interior face. Any linear combination of divergence-free fields is
divergence-free and `curl` is a discrete curl, so every stage of every tableau
keeps `div b` where it was.
"""
function constrained_transport!(sim, update)
    g = sim.grid
    T = eltype(g)
    mw, B = sim.mw, sim.B
    recon = sim.reconstruction
    be = sim.hw.backend
    for w in 1:3
        d0, d1 = mod1(w + 1, 3), mod1(w + 2, 3)
        edges = ntuple(e -> e == w ? (g.lo[e]:g.hi[e]) : (g.lo[e]:(g.hi[e] + B.o[e][e])), Val(3))
        launch!(be, edges, _emf_cell!, mw.emf[w], B.b[d0], B.b[d1], mw.ustar[d0], mw.ustar[d1],
                mw.fspd[d0], mw.fspd[d1], recon, B.o[d0], B.o[d1])
    end
    update === nothing && return nothing
    a, _, b, c = update
    for d in 1:3
        d1, d2 = mod1(d + 1, 3), mod1(d + 2, 3)
        faces = ntuple(e -> g.lo[e]:(g.hi[e] + B.o[d][e]), Val(3))
        launch!(be, faces, _induction_face!, B.b[d], mw.B0[d], mw.emf[d1], mw.emf[d2], B.o[d1],
                B.o[d2], g.dx[d1], g.dx[d2], T(a), T(b), T(c))
    end
    return nothing
end

"""
    mhd_prepare!(sim)

What the MHD stage needs before its sweeps, after `cons2prim!`: the cell-centred
field of every cell, and the face velocity of every face normal to an inactive
direction, the cell's own velocity.
"""
function mhd_prepare!(sim)
    g = sim.grid
    mw = sim.mw
    whole = (1:g.dims[1], 1:g.dims[2], 1:g.dims[3])
    be = sim.hw.backend
    launch!(be, whole, _bcc_cell!, mw.bcc, sim.B)
    for d in 1:3
        g.active[d] || launch!(be, whole, _inactive_ustar_cell!, mw.ustar[d], sim.hw.prim, d)
    end
    return nothing
end
