# Quokka's HLLC as it stands in quokka-local 743a92241 (src/hydro/HLLC.hpp, the
# gamma-law branch), for comparing with Quokka only: `test_gravity.jl` and the
# figures of docs/gravity.md. Honghu's `HLLC` differs from it in two places, and
# with it the spherical collapse departs from Quokka at 2e-3 in the density:
#
#   * the Minoshima & Miyoshi (2021) sensor `theta` here blends the whole flux toward
#     HLL inside the fan (Quokka #2318), where Honghu's scales the pressure jump in
#     the contact speed;
#   * the Roe-averaged sound speed is Kershaw et al. (1998)'s form with Quokka's
#     gamma-law derivatives, which reduces to c^2 = (gamma - 1) P / (2 rho) for a
#     uniform state, where Honghu's is (gamma - 1)(H - v^2/2) = gamma P / rho.
#
# It is not in src/: which HLLC Honghu should have is a separate decision.

using Honghu: HydroState, SVec

struct QuokkaHLLC <: Honghu.AbstractRiemannSolver end

function Honghu.riemann_flux(::QuokkaHLLC, sL::HydroState{T}, sR::HydroState{T}, gamma::T,
                             du::T, dw::T) where {T}
    wl, wr = sqrt(sL.rho), sqrt(sR.rho)
    nrm = 1 / (wl + wr)
    ut = (wl * sL.u + wr * sR.u) * nrm
    vt = (wl * sL.v + wr * sR.v) * nrm
    wt = (wl * sL.w + wr * sR.w) * nrm
    vsq = ut * ut + vt * vt + wt * wt
    Ht = (wl * (sL.E + sL.P) / sL.rho + wr * (sR.E + sR.P) / sR.rho) * nrm
    dU = sL.u - sR.u
    # ComputeOtherDerivatives of the gamma law: de/drho = 0, de/dP = e/P, drho/dP = rho/P
    eL = sL.P / ((gamma - 1) * sL.rho)
    eR = sR.P / ((gamma - 1) * sR.rho)
    C_rho = (eL + eR) / 2
    C_P = (eL * (sL.rho / sL.P) + eR * (sR.rho / sR.P) + sL.rho * (eL / sL.P) + sR.rho * (eR / sR.P)) / 2
    cs_exp = Ht - vsq / 2 - C_rho
    cst = cs_exp <= 0 ? (sL.cs + sR.cs) / 2 : sqrt(cs_exp / C_P)
    sN = (1 + gamma) / 2 * max(dU, zero(T)) / 2
    S_L = min(sL.u - (sL.cs + sN), ut - (cst + sN))
    S_R = max(sR.u + (sR.cs + sN), ut + (cst + sN))
    cs_max = max(sL.cs, sR.cs)
    tp = min(one(T), (cs_max - min(du, zero(T))) / (cs_max - min(dw, zero(T))))
    theta = tp^4
    S_star = ((sR.P - sL.P) + (sL.rho * sL.u * (S_L - sL.u) - sR.rho * sR.u * (S_R - sR.u))) /
             (sL.rho * (S_L - sL.u) - sR.rho * (S_R - sR.u))
    chi = min(one(T), max(sqrt(sL.u^2 + sL.v^2 + sL.w^2), sqrt(sR.u^2 + sR.v^2 + sR.w^2)) / cs_max)
    phi = chi * (2 - chi)
    P_LR = (sL.P + sR.P) / 2 + phi * (sL.rho * (S_L - sL.u) * (S_star - sL.u) +
                                     sR.rho * (S_R - sR.u) * (S_star - sR.u)) / 2
    z, o = zero(T), one(T)
    D_L, D_R, D_S = SVec(z, o, z, z, sL.u), SVec(z, o, z, z, sR.u), SVec(z, o, z, z, S_star)
    U_L = SVec(sL.rho, sL.rho * sL.u, sL.rho * sL.v, sL.rho * sL.w, sL.E)
    U_R = SVec(sR.rho, sR.rho * sR.u, sR.rho * sR.v, sR.rho * sR.w, sR.E)
    F_L = sL.u * U_L + sL.P * D_L
    F_R = sR.u * U_R + sR.P * D_R
    F = if S_L > 0
        F_L
    elseif S_star > 0 && S_L <= 0
        (S_star * (S_L * U_L - F_L) + S_L * P_LR * D_S) / (S_L - S_star)
    elseif S_star <= 0 && S_R >= 0
        (S_star * (S_R * U_R - F_R) + S_R * P_LR * D_S) / (S_R - S_star)
    else
        F_R
    end
    if theta < 1 && S_L < 0 && S_R > 0
        F_HLL = (S_R * F_L - S_L * F_R + S_L * S_R * (U_R - U_L)) / (S_R - S_L)
        F = theta * F + (1 - theta) * F_HLL
    end
    return F
end
