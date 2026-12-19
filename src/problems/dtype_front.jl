# Quokka's DTypeFront_JAFF test (src/problems/DTypeFront_JAFF/ and inputs/DTypeFront_JAFF.toml
# in Quokka): an HII region expanding as a D-type front into dense, cold, neutral hydrogen,
# with the network that test uses (`HydrogenDType`, networks/hydrogen_dtype).
#
# Everything is in CGS, which the chemistry requires.

const _DTYPE_L = 1.596e19        # cm, the side of Quokka's box (5.17 pc)
const _DTYPE_NH = 139.9          # cm^-3, neutral hydrogen
const _DTYPE_NE = 1.0e-10        # cm^-3, electrons and protons at the start
const _DTYPE_T0 = 37.11          # K, the KI equilibrium of the neutral gas at this density
const _DTYPE_Q = 4.0e46          # ionizing photons per second, the whole sphere
const _DTYPE_TMAX = 1.93e13      # s, Quokka's stop_time (about 20 sound-crossing times)
const _M_P = 1.67262192e-24      # g, Quokka's C::m_p, for the sound speed of its reference
# The mean photon energy of the band 13.6-26 eV with the photon-number spectrum E^-2 of
# `profile_index = 0`: Quokka's Eavg0 and GetChemBandQuanta.
const _DTYPE_EPS = 13.6 * 26.0 * log(26.0 / 13.6) / (26.0 - 13.6)   # eV

"""
    dtype_front(; n = 64, centered = false, chat_factor = 1e-3, solver = RosenbrockChem(),
                kernel = wendland_kernel(), kwargs...) -> (sim, tmax)

Quokka's `DTypeFront_JAFF` test: an ionizing source switched on in uniform, cold, neutral
hydrogen with hydrodynamics on, which drives an ionization front and a shock into the gas
and, once the front has slowed below about twice the sound speed of the ionized gas, a
D-type expansion. It runs the network of that test, [`HydrogenDType`](@ref), and is the
regime of the Spitzer solution: at this density the gas heats and cools within a few
hundred years, so the ionized gas sits at its equilibrium of about 7800 K and the neutral gas
at about 37 K. `n` is the number of cells along each side; `chat_factor` is `chat / c`; the
other keywords go to [`Simulation`](@ref). `tmax` is Quokka's stop time, `1.93e13` s.

From Quokka (`inputs/DTypeFront_JAFF.toml`, `testDTypeFront_JAFF.cpp`):

  - neutral hydrogen at `n_H = 139.9` cm^-3 and `37.11` K (the equilibrium of the KI heating
    and cooling at this density), with `1e-10` cm^-3 of electrons and protons;
  - `Q = 4e46` ionizing photons per second in one band, 13.6-26 eV, whose mean photon
    energy is 18.48 eV and whose photoheating is 4.88 eV per ionization;
  - the source in the corner of the box, a Wendland C2 kernel with a support of 2 cells,
    so the box is an octant and receives `Q / 8`;
  - a box of side `L = 1.596e19` cm, reflecting walls on every face, `n = 64`,
    `chat = c / 1000`.

Choices that differ from Quokka:

  - **No radiation pressure.** Quokka runs with `beta_order = 1`; Honghu's photochemistry
    needs `beta_order = 0`. The Spitzer solution, which has no radiation pressure, applies
    when `r_ch < r_s` ([`dtype_front_reference`](@ref)), as here.
  - **`centered = true`** puts the source at the centre of a box `[-L, L]^3` and emits `Q`,
    the whole sphere, for measuring the shape of the region; Quokka has only the octant.
  - **`kernel`** is any deposition kernel of [`stromgren_iliev`](@ref); the default is
    Quokka's.
  - The hydrodynamics and the radiation use Honghu's defaults.

```julia
sim, tmax = Honghu.Problems.dtype_front(n = 32)
run!(sim; tmax)
dtype_front_reference(tmax).r_spitzer, ionized_radius(sim)
```
"""
function dtype_front(; n::Integer=64, centered::Bool=false, chat_factor=1e-3,
                     solver=RosenbrockChem(), kernel=wendland_kernel(), kwargs...)
    CGS = Honghu.CGS
    net = HydrogenDType(photon_energy=_DTYPE_EPS * CGS.eV)
    L = _DTYPE_L
    xlo, side = centered ? (-L, 2L) : (0.0, L)
    dx = side / n
    emission = _kernel_source(kernel, xlo, dx, n, centered ? _DTYPE_Q : _DTYPE_Q / 8)
    rad = RadiationPhysics(c=CGS.c_light, chat=chat_factor * CGS.c_light, a_rad=CGS.a_rad,
                           k_B=CGS.k_B, opacity=ConstantOpacity(0.0), beta_order=0)
    bc = Boundaries(Reflecting())
    sim = Simulation(; n=(n, n, n), xlo=(xlo, xlo, xlo), xhi=(xlo + side, xlo + side, xlo + side),
                     radiation=rad, eos=IdealGas(gamma=5 / 3, cv=cv_from_mu(1.0, 5 / 3)),
                     boundaries=bc, radiation_boundaries=bc,
                     chemistry=Photochemistry(net; solver, emission), kwargs...)
    m = Honghu.species_masses(net)
    rho = _DTYPE_NH * m[1] + _DTYPE_NE * (m[2] + m[3])
    X = (_DTYPE_NH * m[1] / rho, _DTYPE_NE * m[2] / rho, _DTYPE_NE * m[3] / rho)
    set_initial_conditions!(sim) do x, y, z
        (rho=rho, T=_DTYPE_T0, X=X, Erad=0.0)
    end
    return sim, _DTYPE_TMAX
end

# The heating and cooling of `HydrogenDType` (Quokka's photoionization_H_caseB_config), as
# testDTypeFront_JAFF.cpp writes them for its equilibrium temperatures.
_dtype_alphaB(T) = 2.63e-13 * (T / 1e4)^(-0.7)
_dtype_lrec(T) = T < 100 ? 0.0 : 6.1e-10 * Honghu.CGS.k_B * T * T^(-0.89)
function _dtype_cle(T)
    T < 1e2 && return 3.47e-29 * T^1.915
    T < 10^2.8 && return 2.34e-26 * T^0.5
    T < 10^3.6 && return 1.11e-24 * T^(-0.099)
    T < 1e4 && return 1.08e-32 * T^2.127
    T < 10^4.5 && return 2.67e-30 * T^1.529
    T < 1e5 && return 1.74e-24 * T^0.237
    T < 1e6 && return 1.10e-21 * T^(-0.323)
    return 7.49e-21 * T^(-0.462)
end
_dtype_lff(T) = 1.3 * 1.427e-27 * sqrt(T) + _dtype_cle(T)
_dtype_lKI(T) = 2.0e-26 * (1.0e7 * exp(-118400.0 / (T + 1.0e3)) + 1.4e-2 * sqrt(T) * exp(-92.0 / T))

# Bisection to a bracket width `tol`, as Quokka's compute_equilibrium_temperature_*.
function _dtype_bisect(f, lo, hi, tol)
    for _ in 1:10000
        mid = (lo + hi) / 2
        f(mid) > 0 ? (lo = mid) : (hi = mid)
        hi - lo < tol && break
    end
    return (lo + hi) / 2
end

"""
    dtype_equilibrium_temperatures(; n_H = 139.9) -> (ionized, neutral)

The equilibrium temperatures of the ionized and the neutral gas of [`dtype_front`](@ref): the
equilibrium of fully ionized hydrogen with `n_e = n_H+ = n_H`, where photoheating (4.88 eV
per recombination, since photoionizations balance recombinations) equals recombination,
free-free and collisionally excited line cooling; and the equilibrium of neutral hydrogen
at `n_H`, where KI heating equals KI cooling. Both are computed as Quokka computes them, by
bisection on `[1e3, 1e5]` K and `[1, 1e3]` K. In kelvin.
"""
function dtype_equilibrium_temperatures(; n_H=_DTYPE_NH)
    dE = (_DTYPE_EPS - 13.6) * Honghu.CGS.eV
    ion(T) = _dtype_alphaB(T) * n_H^2 * dE - n_H^2 * (_dtype_lrec(T) + _dtype_lff(T))
    neu(T) = 2e-26 * n_H - n_H^2 * _dtype_lKI(T)
    return (ionized=_dtype_bisect(ion, 1e3, 1e5, 1.0), neutral=_dtype_bisect(neu, 1.0, 1e3, 1e-2))
end

"""
    dtype_front_reference(t; Q = 4e46, n_H = 139.9)

The Spitzer radius of [`dtype_front`](@ref) at time `t` (s), in cm, with the quantities it
is built from. With the ionized gas at its equilibrium temperature `T_eq`
([`dtype_equilibrium_temperatures`](@ref)), `alpha_B = 2.63e-13 (T_eq / 1e4)^-0.7`, the
sound speed `c_i = sqrt(k_B T_eq / (0.5 m_p))`, the Stromgren radius `r_s` and
`t_s = r_s / c_i`, the Spitzer radius is `r_s (1 + 7 t / 4 t_s)^(4/7)`. Quokka also computes
`r_ch`, the radius inside which radiation pressure dominates the expansion (Krumholz &
Matzner 2009), and uses their solution instead when `zeta = r_ch / r_s > 1`; this returns
`zeta` so a caller can see which applies, and `r_spitzer` either way (Honghu has no radiation pressure).

Neither radius is exact. The Spitzer solution neglects the inertia of the swept-up shell;
Hosokawa & Inutsuka (2006) include it and find `r_s (1 + sqrt(4/3) 7 t / 4 t_s)^(4/7)`,
returned as `r_hi`, which is 7.2% larger at `t = 3 t_s` and approaches
`(4/3)^(2/7) - 1 = 8.6%` larger at late times (8.3% at the end of the run).
"""
function dtype_front_reference(t; Q=_DTYPE_Q, n_H=_DTYPE_NH)
    CGS = Honghu.CGS
    T = dtype_equilibrium_temperatures(; n_H).ionized
    aB = _dtype_alphaB(T)
    c_i = sqrt(CGS.k_B * T / (0.5 * _M_P))
    r_s = cbrt(3Q / (4pi * aB * n_H^2))
    t_s = r_s / c_i
    eps = _DTYPE_EPS * CGS.eV
    r_ch = Q * eps^2 * aB / (12pi * CGS.k_B^2 * T^2 * CGS.c_light^2)
    return (r_spitzer=r_s * (1 + 7t / (4t_s))^(4 / 7), r_hi=r_s * (1 + sqrt(4 / 3) * 7t / (4t_s))^(4 / 7),
            r_s=r_s, t_s=t_s, c_i=c_i, T_eq=T, zeta=r_ch / r_s)
end
