# The linear-wave convergence test of Athena (Stone et al. 2008, Sec. 8; Gardiner & Stone 2008),
# as AthenaK sets it up: src/pgen/tests/linear_wave.cpp and inputs/tests/linear_wave_{hydro,mhd}
# .athinput of IAS-Astrophysics/athenak (commit c5a0d7f, 2026-09-11). AthenaK's Table 1 (Stone
# et al. 2024, arXiv:2409.16053) measures its speed on this problem.

# Right eigenvectors of the primitive system W_t + A W_x = 0 of ideal-gas hydrodynamics, W =
# (rho, v1, v2, v3, p), as the columns of R, with the eigenvalues `ev` in ascending order: (0) the
# left sound wave, (1) the entropy wave, (2, 3) the two shear waves, (4) the right sound wave.
# AthenaK's HydroEigensystemPrim (Stone et al. 2008, eqs. B2-B3).
function _hydro_eigensystem(d, v1, p, gamma)
    a = sqrt(gamma * p / d)
    ev = (v1 - a, v1, v1, v1, v1 + a)
    R = [1.0     1.0 0.0 0.0 1.0
         -a / d  0.0 0.0 0.0 a / d
         0.0     0.0 1.0 0.0 0.0
         0.0     0.0 0.0 1.0 0.0
         a * a   0.0 0.0 0.0 a * a]
    return ev, R
end

# The same for ideal MHD, W = (rho, v1, v2, v3, p, b2, b3) with b1 the normal field: (0) left
# fast, (1) left Alfven, (2) left slow, (3) entropy, (4) right slow, (5) right Alfven, (6) right
# fast. AthenaK's MHDEigensystemPrim for an ideal gas (Stone et al. 2008, eqs. A9-A17).
function _mhd_eigensystem(d, v1, p, b1, b2, b3, gamma)
    btsq = b2^2 + b3^2
    bt = sqrt(btsq)
    asq = gamma * p / d
    bet2, bet3 = bt == 0 ? (1.0, 0.0) : (b2 / bt, b3 / bt)
    vaxsq = b1^2 / d
    ct2 = btsq / d
    tsum, tdif = vaxsq + ct2 + asq, vaxsq + ct2 - asq
    cfsq = (tsum + sqrt(tdif^2 + 4asq * ct2)) / 2
    cf = sqrt(cfsq)
    cssq = asq * vaxsq / cfsq
    cs = sqrt(cssq)
    alpha_f, alpha_s = if cfsq - cssq == 0
        (1.0, 0.0)
    elseif asq - cssq <= 0
        (0.0, 1.0)
    elseif cfsq - asq <= 0
        (1.0, 0.0)
    else
        (sqrt((asq - cssq) / (cfsq - cssq)), sqrt((cfsq - asq) / (cfsq - cssq)))
    end
    sqrtd = sqrt(d)
    s = sign(b1)
    a = sqrt(asq)
    qf, qs = cf * alpha_f * s, cs * alpha_s * s
    af, as = a * alpha_f * sqrtd, a * alpha_s * sqrtd
    vax = sqrt(vaxsq)
    ev = (v1 - cf, v1 - vax, v1 - cs, v1, v1 + cs, v1 + vax, v1 + cf)
    R = [d*alpha_f      0.0              d*alpha_s      1.0 d*alpha_s      0.0              d*alpha_f
         -cf*alpha_f    0.0              -cs*alpha_s    0.0 cs*alpha_s     0.0              cf*alpha_f
         qs*bet2        -bet3            -qf*bet2       0.0 qf*bet2        bet3             -qs*bet2
         qs*bet3        bet2             -qf*bet3       0.0 qf*bet3        -bet2            -qs*bet3
         d*asq*alpha_f  0.0              d*asq*alpha_s  0.0 d*asq*alpha_s  0.0              d*asq*alpha_f
         as*bet2        -bet3*s*sqrtd    -af*bet2       0.0 -af*bet2       -bet3*s*sqrtd    as*bet2
         as*bet3        bet2*s*sqrtd     -af*bet3       0.0 -af*bet3       bet2*s*sqrtd     as*bet3]
    return ev, R
end

"""
    linear_wave(; n = 16, nx = 2n, ny = n, nz = n, mhd = false, wave_flag = 0, amplitude = 1e-3,
                rho = 1.0, p = 0.6, vx0 = 0.0, b0 = (1.0, 1.4142136, 0.5), gamma = 5/3,
                periods = 1, kwargs...) -> (sim, tmax)

A linear wave of one family, an exact eigenmode of the equations linearised about a uniform
state, travelling obliquely across the periodic box `[0, 3] x [0, 1.5] x [0, 1.5]` of
`(nx, ny, nz)` cells, to `tmax = periods` wave periods. After a whole number of periods the
exact solution is the initial condition, so [`linear_wave_errors`](@ref) against the initial
state measures the order of accuracy of the scheme. This is the test of Athena (Stone et al.
2008, Sec. 8; Gardiner & Stone 2008) as AthenaK sets it up (`src/pgen/tests/linear_wave.cpp`,
`inputs/tests/linear_wave_{hydro,mhd}.athinput`), and the problem of the performance table of
Stone et al. (2024).

The background is `rho`, `p` and the velocity `vx0` along the wave vector; with `mhd = true`
the field `b0` is given in the frame of the wave, `b0[1]` along `k` and `b0[2]`, `b0[3]`
across it. The perturbation is `amplitude * sin(k x_par) * R[:, wave_flag]`, with `R` the
right eigenvectors of the primitive system in AthenaK's normalisation and numbering:
hydrodynamics (0) left sound wave, (1) entropy, (2, 3) shear, (4) right sound; MHD (0) left
fast, (1) left Alfven, (2) left slow, (3) entropy, (4) right slow, (5) right Alfven, (6) right
fast. A family whose speed is zero (the entropy and shear waves with `vx0 = 0`) has no
period and is refused.

The wave vector is AthenaK's choice along the grid diagonal: `k = (2 pi / lambda) (cos a2 cos
a3, cos a2 sin a3, sin a2)` with `tan a3 = Lx/Ly` and `tan a2 = (Lx cos a3 + Ly sin a3)/(2
Lz)`, `lambda` the smallest positive projection of the box sides on `k`. For the default box
this is `k = 2 pi (1, 2, 2)/3` with `lambda = 1`, one wavelength across each side. In 2D
(`nz = 1`) the wave lies in the `x`-`y` plane and in 1D (`ny = nz = 1`) along `x`. The
velocity of the cell centres is set point-wise. The face-centred field is the discrete curl of
AthenaK's vector potential (uniform part included), so `div b` starts at round-off.

The defaults are AthenaK's input files: `amplitude = 1e-3`, `rho = 1`, `p = 0.6` (sound speed
1), `gamma = 5/3`, `b0 = (1, 1.4142136, 0.5)` (fast speed 2, Alfven speed 1, slow speed 1/2),
`wave_flag = 0`, a box of 64 x 32 x 32 cells at `n = 32`; AthenaK runs PLM, LLF and RK2 at
a Courant number of 0.3, for five periods.
"""
function linear_wave(; n::Integer=16, nx::Integer=2n, ny::Integer=n, nz::Integer=n, mhd::Bool=false,
                     wave_flag::Integer=0, amplitude=1e-3, rho=1.0, p=0.6, vx0=0.0,
                     b0=(1.0, 1.4142136, 0.5), gamma=5 / 3, periods=1, kwargs...)
    Lx, Ly, Lz = 3.0, 1.5, 1.5
    nfam = mhd ? 7 : 5
    0 <= wave_flag < nfam ||
        throw(ArgumentError("wave_flag must be in 0:$(nfam - 1) for $(mhd ? "MHD" : "hydrodynamics"), got $wave_flag"))
    ny == 1 && nz > 1 && throw(ArgumentError("a 2D box is x-y: give nz = 1, not ny = 1"))
    # the direction of k, as AthenaK: along x in 1D, the diagonal of the box otherwise. Each
    # is assigned once: the closures below capture them, and a captured variable that is
    # assigned again is boxed, which makes every call of the closure allocate.
    sa3, ca3 = ny > 1 ? sincos(atan(Lx / Ly)) : (0.0, 1.0)
    sa2, ca2 = nz > 1 ? sincos(atan(0.5 * (Lx * ca3 + Ly * sa3) / Lz)) : (0.0, 1.0)
    lam = Inf
    ca2 * ca3 > 0 && (lam = min(lam, Lx * ca2 * ca3))
    ca2 * sa3 > 0 && (lam = min(lam, Ly * ca2 * sa3))
    sa2 > 0 && (lam = min(lam, Lz * sa2))
    kpar = 2pi / lam
    bx0, by0, bz0 = mhd ? Float64.(b0) : (0.0, 0.0, 0.0)
    ev, R = mhd ? _mhd_eigensystem(rho, vx0, p, bx0, by0, bz0, gamma) :
            _hydro_eigensystem(rho, vx0, p, gamma)
    speed = ev[wave_flag+1]
    speed == 0 && throw(ArgumentError("wave family $wave_flag does not move with vx0 = $vx0: it has no period"))
    r = R[:, wave_flag+1]
    dby, dbz = mhd ? (amplitude * r[6], amplitude * r[7]) : (0.0, 0.0)

    sim = Simulation(; n=(nx, ny, nz), xlo=(0.0, 0.0, 0.0), xhi=(Lx, Ly, Lz), mhd,
                     eos=IdealGas(; gamma), boundaries=Boundaries(Periodic()), kwargs...)
    xpar(x, y, z) = ca2 * (x * ca3 + y * sa3) + z * sa2
    # AthenaK's A1, A2, A3: in the frame of the wave A = (0, Ay, Az) with
    # Ay = bz0 x - (dbz/k) cos(k x), Az = -by0 x + (dby/k) cos(k x) + bx0 y, rotated to the grid
    function potential(x, y, z)
        xp = xpar(x, y, z)
        yp = -x * sa3 + y * ca3
        c = cos(kpar * xp)
        Ay = bz0 * xp - dbz / kpar * c
        Az = -by0 * xp + dby / kpar * c + bx0 * yp
        return (-Ay * sa3 - Az * sa2 * ca3, Ay * ca3 - Az * sa2 * sa3, Az * ca2)
    end
    init = function (x, y, z)
        sn = amplitude * sin(kpar * xpar(x, y, z))
        v1, v2, v3 = vx0 + sn * r[2], sn * r[3], sn * r[4]
        (rho=rho + sn * r[1], p=p + sn * r[5],
         vx=v1 * ca2 * ca3 - v2 * sa3 - v3 * sa2 * ca3,
         vy=v1 * ca2 * sa3 + v2 * ca3 - v3 * sa2 * sa3,
         vz=v1 * sa2 + v3 * ca2)
    end
    if mhd
        set_initial_conditions!(init, sim; vector_potential=potential)
    else
        set_initial_conditions!(init, sim)
    end
    return sim, periods * lam / abs(speed)
end

"""
    linear_wave_errors(sim, U0, B0 = nothing) -> NamedTuple

The errors of a [`linear_wave`](@ref) run after a whole number of periods, as AthenaK reports
them: the `L1` norm, `sum |q - q0| dV / V` over the interior cells, of each conserved variable
(`rho`, `m1`, `m2`, `m3`, `E`) and, with MHD, of each component of the cell-centred field
(`b1`, `b2`, `b3`, the average of the two faces), against the initial state `U0` (a copy of
`sim.U`) and `B0` (a `deepcopy(sim.B)`) taken before the run; and `rms`, the square root of
the sum of their squares, AthenaK's "RMS-L1" error.

```julia
using Honghu
sim, tmax = Honghu.Problems.linear_wave(n = 16, mhd = true)
U0, B0 = copy(sim.U), deepcopy(sim.B)
run!(sim; tmax, verbose = false)
Honghu.Problems.linear_wave_errors(sim, U0, B0).rms
```
"""
function linear_wave_errors(sim, U0, B0=nothing)
    g = sim.grid
    rr = (g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3])
    ncell = prod(length, rr)
    U, V = Honghu._host_array(sim.U), Honghu._host_array(U0)     # either may be on a device
    l1(q) = sum(abs(U[q, i, j, k] - V[q, i, j, k]) for k in rr[3], j in rr[2], i in rr[1]) / ncell
    e = (rho=l1(Honghu.IRHO), m1=l1(Honghu.IMX), m2=l1(Honghu.IMY), m3=l1(Honghu.IMZ), E=l1(Honghu.IEGAS))
    if B0 !== nothing
        cc = Honghu.cell_centred_field
        b, b0 = Honghu._host_field(sim.B), Honghu._host_field(B0)
        lb(d) = sum(abs(cc(b, d, i, j, k) - cc(b0, d, i, j, k))
                    for k in rr[3], j in rr[2], i in rr[1]) / ncell
        e = merge(e, (b1=lb(1), b2=lb(2), b3=lb(3)))
    end
    return merge((rms=sqrt(sum(abs2, values(e))),), e)
end
