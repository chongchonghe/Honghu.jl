# HLLD solver for the time-weighted Boris system, between two cells of different extra
# inertia. The Julia counterpart of Quokka's src/hydro/HLLD_boris.hpp (branch
# chong/adaptive-boris), line for line, without the internal-energy and passive-scalar
# components, which this code does not carry through the solver, and with the Alfven speeds
# written so that they bracket S_M exactly (`_hlldb_star`).
#
# The conserved variables are rho, (rho + rhoA) u, e + rhoA u^2/2 and B; the fluxes are
# those of ideal MHD. The derivation follows Miyoshi & Kusano (2005), MK5, with these
# changes, each wave with the rhoA of its own side (paper Appendix C):
#  - the outer speeds are the exact fast speeds of the modified system (`boris_speeds`);
#  - in the jump conditions rho (S - u) becomes C = rho (S - u) + rhoA S;
#  - the Alfven speeds S* are the roots of (rho* + rhoA) S^2 - (2 rho* + rhoA) S_M S
#    + rho* S_M^2 - Bx^2 = 0 (paper Eq. tw_hlld_inner);
#  - the double-star states use K = rho* (S* - S_M) + rhoA S* in place of -/+ sqrt(rho*) |Bx|.
# For a uniform primitive state it returns the physical flux for any pair of inertias. The
# Alfven speeds are limited to [S_L, S_R]; if S_M is not between them, the two-inertia HLL
# flux is returned. As HLLD.hpp, it carries the MM21 low-Mach pressure and blends toward HLL
# with the MM21 shock sensor.

# One side's Boris-conserved state.
@inline _hlldb_cons(rho, u, v, w, EB, rhoA) =
    SVec(rho, (rho + rhoA) * u, (rho + rhoA) * v, (rho + rhoA) * w, EB)

# One side's ideal flux, with its physical total energy `E`.
@inline _hlldb_flux(s::HydroState, bx, bx_sq, E, ptot) =
    SVec(s.rho * s.u, s.rho * s.u * s.u + ptot - bx_sq, s.rho * s.u * s.v - bx * s.by,
         s.rho * s.u * s.w - bx * s.bz, s.u * (E + ptot - bx_sq) - bx * (s.v * s.by + s.w * s.bz))

# The star state of one side (Quokka's `star` lambda): density, transverse velocity and
# field, Boris energy, the Alfven speed of the Boris system limited to the fan, and K.
@inline function _hlldb_star(s::HydroState{T}, S::T, C::T, ptot::T, E::T, EB::T, rhoA::T,
                             sign::T, S_M::T, ptot_star::T, bx::T, bx_sq::T) where {T}
    rho = s.rho * ((S - s.u) / (S - S_M))
    den = C * (S - S_M) - bx_sq
    if abs(den) < T(HLLD_DELTA) * ptot_star      # degenerate case
        v, w, by, bz = s.v, s.w, s.by, s.bz
    else
        fv = bx * (S_M - s.u) / den
        fb = (C * (S - s.u) - bx_sq) / den
        v, w = s.v - s.by * fv, s.w - s.bz * fv
        by, bz = s.by * fb, s.bz * fb
    end
    vb = s.u * bx + (s.v * s.by + s.w * s.bz)
    vb_star = S_M * bx + (v * by + w * bz)
    v_sq_star = S_M * S_M + (v * v + w * w)
    EB_star = (S * EB - s.u * (E + ptot) + ptot_star * S_M + bx * (vb - vb_star) -
               T(0.5) * rhoA * S_M * v_sq_star) / (S - S_M)
    # the Alfven speed of the Boris system; kept inside the fan, where it meets the fast
    # speed when B is along the normal and v_A > c_s. With S_M outside the fan rho* < 0 and the
    # radicand can be negative: Quokka's sqrt then gives NaN, and the caller falls back to HLL
    # because rho* < 0, which the clamp at zero leaves unchanged.
    # Written as S_M plus an offset whose sign is that of `sign` by construction, not as
    # Quokka's ((2 rho + rhoA) S_M + sign q) / (2 (rho + rhoA)): with Bx = 0 one root is S_M
    # itself, which that form can round to an ulp outside [S_alf_L, S_alf_R], and the
    # `ordered` test then drops the face from HLLD to HLL, an O(1) jump of the flux for an
    # ulp of input (a 2e-2 change of the state after one step of a self-gravitating blast).
    # Each branch takes the form of q -/+ a without cancellation.
    a = rhoA * S_M
    m2 = 2 * (rho + rhoA)
    q = sqrt(max(zero(T), a * a + 2 * m2 * bx_sq))
    dS = sign > 0 ? (a > 0 ? 2 * bx_sq / (q + a) : (q - a) / m2) :
         (a < 0 ? -2 * bx_sq / (q - a) : -(q + a) / m2)
    S_alf = S_M + dS
    S_alf = sign < 0 ? max(S_alf, S) : min(S_alf, S)
    K = rho * (S_alf - S_M) + rhoA * S_alf
    return (; rho, v, w, by, bz, EB=EB_star, S_alf, K)
end

# The energy of a double-star state from the jump condition across its Alfven wave.
@inline function _hlldb_energy_d(r, rhoA::T, S_M::T, bx::T, v_sq_d::T, vb_d::T) where {T}
    dS = r.S_alf - S_M
    dS == 0 && return r.EB
    v_sq_star = S_M * S_M + (r.v * r.v + r.w * r.w)
    return r.EB + (-T(0.5) * rhoA * S_M * (v_sq_d - v_sq_star) - bx * (vb_d - (r.v * r.by + r.w * r.bz))) / dS
end

# The two-inertia HLLD flux; with no inertia on either side, the ideal HLLD of hlld.jl.
@inline function mhd_flux(s::HLLD, sL::HydroState{T}, sR::HydroState{T}, gamma::T, bx::T,
                          perp_v_jump::T, rhoA_L::T, rhoA_R::T) where {T<:AbstractFloat}
    (rhoA_L > 0 || rhoA_R > 0) || return mhd_flux(s, sL, sR, gamma, bx, perp_v_jump)
    z = zero(T)
    half = T(0.5)
    bx_sq = bx * bx

    v_sq_L = sL.u * sL.u + (sL.v * sL.v + sL.w * sL.w)
    v_sq_R = sR.u * sR.u + (sR.v * sR.v + sR.w * sR.w)
    b_sq_L = bx_sq + (sL.by * sL.by + sL.bz * sL.bz)
    b_sq_R = bx_sq + (sR.by * sR.by + sR.bz * sR.bz)
    ptot_L = sL.P + half * b_sq_L
    ptot_R = sR.P + half * b_sq_R
    E_L = half * sL.rho * v_sq_L + half * b_sq_L + sL.P / (gamma - 1)
    E_R = half * sR.rho * v_sq_R + half * b_sq_R + sR.P / (gamma - 1)
    EB_L = E_L + half * rhoA_L * v_sq_L
    EB_R = E_R + half * rhoA_R * v_sq_R

    U_L = _hlldb_cons(sL.rho, sL.u, sL.v, sL.w, EB_L, rhoA_L)
    U_R = _hlldb_cons(sR.rho, sR.u, sR.v, sR.w, EB_R, rhoA_R)
    F_L = _hlldb_flux(sL, bx, bx_sq, E_L, ptot_L)
    F_R = _hlldb_flux(sR, bx, bx_sq, E_R, ptot_R)

    #--- outer wave speeds: exact fast speeds of the Boris system
    cf_L = fast_magnetosonic_speed(gamma, sL.rho, sL.P, bx, sL.by, sL.bz)
    cf_R = fast_magnetosonic_speed(gamma, sR.rho, sR.P, bx, sR.by, sR.bz)
    cf_max = max(cf_L, cf_R)
    lm_L, lp_L = boris_speeds(sL.u, cf_L, 1 + rhoA_L / sL.rho)
    lm_R, lp_R = boris_speeds(sR.u, cf_R, 1 + rhoA_R / sR.rho)
    S_L = min(z, min(lm_L, lm_R))
    S_R = max(z, max(lp_L, lp_R))
    fspd_m, fspd_p = -S_L, S_R

    # one-sided fan: the flux is F_L or F_R
    S_L >= z && return F_L, fspd_m, fspd_p
    S_R <= z && return F_R, fspd_m, fspd_p
    # two-wave HLL flux (fallback, and the shock blending as in hlld.jl)
    F_HLL = boris_hll_flux(U_L, U_R, F_L, F_R, S_L, S_R, rhoA_L, rhoA_R)

    #--- middle speed and total pressure
    C_L = sL.rho * (S_L - sL.u) + rhoA_L * S_L     # < 0
    C_R = sR.rho * (S_R - sR.u) + rhoA_R * S_R     # > 0
    S_M = (C_R * sR.u - C_L * sL.u + (ptot_L - ptot_R)) / (C_R - C_L)

    # MM21 low-Mach correction of the total pressure (eqs. 14-16), as in hlld.jl
    ca_sq_L = b_sq_L / sL.rho
    ca_sq_R = b_sq_R / sR.rho
    cu_sq_L = half * ((ca_sq_L + v_sq_L) + sqrt(max(z, (ca_sq_L + v_sq_L)^2 - 4 * v_sq_L * bx_sq / sL.rho)))
    cu_sq_R = half * ((ca_sq_R + v_sq_R) + sqrt(max(z, (ca_sq_R + v_sq_R)^2 - 4 * v_sq_R * bx_sq / sR.rho)))
    cu_max = sqrt(max(z, max(cu_sq_L, cu_sq_R)))
    chi = min(one(T), cu_max / max(T(1e-14), cf_max))
    phi = chi * (2 - chi)
    ptot_star = (C_R * ptot_L - C_L * ptot_R + phi * C_L * C_R * (sR.u - sL.u)) / (C_R - C_L)

    #--- star states of each side
    sl = _hlldb_star(sL, S_L, C_L, ptot_L, E_L, EB_L, rhoA_L, -one(T), S_M, ptot_star, bx, bx_sq)
    sr = _hlldb_star(sR, S_R, C_R, ptot_R, E_R, EB_R, rhoA_R, one(T), S_M, ptot_star, bx, bx_sq)

    # S_M must lie between the Alfven speeds; fall back to HLL if it does not
    ordered = (sl.S_alf <= S_M) && (S_M <= sr.S_alf) && (sl.rho > z) && (sr.rho > z)
    ordered || return F_HLL, fspd_m, fspd_p

    U_sl = _hlldb_cons(sl.rho, S_M, sl.v, sl.w, sl.EB, rhoA_L)
    U_sr = _hlldb_cons(sr.rho, S_M, sr.v, sr.w, sr.EB, rhoA_R)

    # double-star states: v, w, by, bz are the same on both sides
    U_dl, U_dr = U_sl, U_sr
    dK = sr.K - sl.K
    if bx_sq > z && dK > z
        v_d = (sr.K * sr.v - sl.K * sl.v + bx * (sr.by - sl.by)) / dK
        w_d = (sr.K * sr.w - sl.K * sl.w + bx * (sr.bz - sl.bz)) / dK
        # by_d from the left and from the right jump conditions agree; average for symmetry
        by_d = half * ((sl.by - sl.K * (v_d - sl.v) / bx) + (sr.by - sr.K * (v_d - sr.v) / bx))
        bz_d = half * ((sl.bz - sl.K * (w_d - sl.w) / bx) + (sr.bz - sr.K * (w_d - sr.w) / bx))
        v_sq_d = S_M * S_M + (v_d * v_d + w_d * w_d)
        vb_d = v_d * by_d + w_d * bz_d
        U_dl = _hlldb_cons(sl.rho, S_M, v_d, w_d, _hlldb_energy_d(sl, rhoA_L, S_M, bx, v_sq_d, vb_d), rhoA_L)
        U_dr = _hlldb_cons(sr.rho, S_M, v_d, w_d, _hlldb_energy_d(sr, rhoA_R, S_M, bx, v_sq_d, vb_d), rhoA_R)
    end

    #--- flux
    F = if sl.S_alf >= z
        F_L + S_L * (U_sl - U_L)
    elseif S_M >= z
        F_L + S_L * (U_sl - U_L) + sl.S_alf * (U_dl - U_sl)
    elseif sr.S_alf > z
        F_R + S_R * (U_sr - U_R) + sr.S_alf * (U_dr - U_sr)
    else
        F_R + S_R * (U_sr - U_R)
    end

    # shock sensor of MM21 eq. 10: blend toward HLL, as in hlld.jl
    para_v_jump = sR.u - sL.u                      # negative: compression
    tp = clamp((cf_max - min(para_v_jump, z)) / max(T(1e-14), cf_max - min(perp_v_jump, z)), z, one(T))
    theta = (tp * tp) * (tp * tp)
    if theta < one(T)
        F = theta * F + (one(T) - theta) * F_HLL
    end
    return F, fspd_m, fspd_p
end
