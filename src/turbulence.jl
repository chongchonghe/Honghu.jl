# Turbulence driving: a stochastic acceleration field, the sum of a few hundred Fourier
# modes whose complex amplitudes follow an Ornstein-Uhlenbeck (OU) process, split into
# solenoidal and compressive parts by a projection in k-space. The method of Federrath et
# al. (2010, A&A 512, A81, Sec. 2.1), as TurbGen implements it (Federrath et al. 2022,
# ASCL 2204.001), which Quokka (`src/turbulence/`), FLASH and AREPO run; AthenaK's
# `TurbulenceDriver` sums OU-driven modes the same way.
#
# Why this method: a mode sum is exactly periodic, needs no FFT (and so no FFTW, and no
# global transpose on a device), and its OU process gives a forcing correlated over a
# turnover time, which white-noise forcing (Alvelius 1999; Athena++'s default) is not.
# Porting TurbGen digit for digit, its random number generators included, lets a Honghu
# run use the forcing pattern of a Quokka run with the same seed, to round-off
# (`test/test_turbulence.jl`).
#
# Where Honghu differs from Quokka, on purpose:
# - The acceleration field is evaluated once per pattern (every `t_turb /
#   updates_per_turnover`) and kept in an array of three values per cell; Quokka
#   evaluates the mode sum, ~3000 flops per cell with ~100 modes, in every source call,
#   twice a step. Between pattern updates a source call is two cheap passes.
# - The mean momentum the density-weighted forcing would inject is removed every call
#   by default (`remove_mean_flow = true`); Quokka's default leaves it and warns.
# - The time step counts the speed the driving adds within it (`_turbulence_timestep`).
# - A mode exactly on the shell's edge is always in; TurbGen drops some at some box lengths
#   (`_turb_modes`).
# - The box length is the grid's: a pattern that is not periodic on the box would put a
#   jump in the forcing at the periodic faces.

"""
    TurbulentDriving(; velocity_dispersion, driving_wavenumber = 2, wavenumbers = (1, 3),
                     spectrum = :paraboloid, power_law_exponent = -2, angles_exponent = 1,
                     solenoidal_weight = 0.5, amplitude = 1, auto_amplitude = true,
                     dispersion_weighting = :volume, updates_per_turnover = 10,
                     seed = 140281, remove_mean_flow = true, stop_time = Inf)

Drive turbulence in a [`Simulation`](@ref) (its `turbulence` keyword): a stochastic
acceleration field that stirs the gas towards a velocity dispersion
`velocity_dispersion`, by the method of Federrath et al. (2010) that Quokka runs through
TurbGen. The field is a sum of Fourier modes whose amplitudes follow an
Ornstein-Uhlenbeck process with the turnover time `t_turb = L / driving_wavenumber /
velocity_dispersion` as its correlation time, `L` the box's length along `x`. It is a
Strang-split source, applied for half a step either side of the advance.

  - `wavenumbers = (k_min, k_max)`: the shell of modes driven, in units of `2pi/L`, with
    `0 < k_min <= k_max` (`k_min < k_max` for `:paraboloid`, which is zero at both).
  - `spectrum`: the amplitude of a mode against `|k|`: `:band` (flat), `:paraboloid`
    (peaked between `k_min` and `k_max`, zero at both) or `:power_law`
    (`|k|^power_law_exponent`, with modes sampled on `ceil(k^angles_exponent)` random
    directions per shell rather than every lattice point; for a wide shell).
  - `solenoidal_weight`: 1 drives a divergence-free field, 0 a curl-free one, 0.5 the
    natural mixture (Federrath et al. 2010, eq. 6). The rms of the field does not depend
    on it (their eq. 9). The two limits are exact while the three amplitudes are equal:
    `auto_amplitude` adjusts each direction to its own dispersion, as TurbGen does, and
    unequal amplitudes mix the other part in. Pass `auto_amplitude = false` for a field
    that is exactly one or the other. In 1D every mode is compressive, so 1 is refused there.
  - `amplitude`: one per direction or one for all, TurbGen's `ampl_factor`: the field
    scales as `amplitude^1.5`, as in TurbGen, so that 2 drives 2.83 times as hard. With
    `auto_amplitude` it is where the adjustment starts.
  - `auto_amplitude`: from `0.1 t_turb` on, adjust the amplitude at each pattern
    update so that the gas's velocity dispersion approaches `velocity_dispersion`
    (TurbGen's `ampl_auto_adjust`).
  - `dispersion_weighting`: `:volume` or `:mass`, the dispersion that adjustment
    measures. The volume-weighted one is TurbGen's and the density-PDF literature's;
    the mass-weighted one is low in supersonic turbulence, where dense post-shock gas is
    slow, so driving it to the target overdrives the flow.
  - `updates_per_turnover`: patterns per `t_turb`; the pattern is constant between them.
  - `seed`: the seed of the random sequence. The same seed and parameters give Quokka's
    pattern.
  - `remove_mean_flow`: remove, every call, the uniform acceleration whose impulse is
    the forcing's net momentum, so that the forcing injects none on a periodic box.
    With `false` the net momentum accumulates; it is kept in `bias`
    ([`TurbulenceDriver`](@ref)) and a warning is printed when it exceeds 10% of the
    dispersion.
  - `stop_time`: drive only while `t < stop_time`.

```julia
sim = Simulation(n = (64, 64, 64), boundaries = Boundaries(Periodic()),
                 eos = IdealGas(gamma = 1.0001),
                 turbulence = TurbulentDriving(velocity_dispersion = 0.2))
```
"""
struct TurbulentDriving
    velocity_dispersion::Float64
    driving_wavenumber::Float64
    wavenumbers::NTuple{2,Float64}
    spectrum::Symbol
    power_law_exponent::Float64
    angles_exponent::Float64
    solenoidal_weight::Float64
    amplitude::NTuple{3,Float64}
    auto_amplitude::Bool
    dispersion_weighting::Symbol
    updates_per_turnover::Int
    seed::Int
    remove_mean_flow::Bool
    stop_time::Float64
end

function TurbulentDriving(; velocity_dispersion::Real, driving_wavenumber::Real=2,
                          wavenumbers=(1, 3), spectrum::Symbol=:paraboloid,
                          power_law_exponent::Real=-2, angles_exponent::Real=1,
                          solenoidal_weight::Real=0.5, amplitude=1, auto_amplitude::Bool=true,
                          dispersion_weighting::Symbol=:volume,
                          updates_per_turnover::Integer=10, seed::Integer=140281,
                          remove_mean_flow::Bool=true, stop_time::Real=Inf)
    velocity_dispersion > 0 ||
        throw(ArgumentError("velocity_dispersion must be positive, got $velocity_dispersion"))
    driving_wavenumber > 0 ||
        throw(ArgumentError("driving_wavenumber must be positive, got $driving_wavenumber"))
    # k = 0 is a uniform acceleration, not a mode: its spectral weight is infinite, and
    # its projection divides by |k| = 0
    length(wavenumbers) == 2 && 0 < wavenumbers[1] <= wavenumbers[2] ||
        throw(ArgumentError("wavenumbers must be (k_min, k_max) with 0 < k_min <= k_max, got $wavenumbers"))
    spectrum in (:band, :paraboloid, :power_law) ||
        throw(ArgumentError("spectrum must be :band, :paraboloid or :power_law, got :$spectrum"))
    # the parabola is zero at both edges, so a shell of no width drives nothing (0/0)
    spectrum === :paraboloid && wavenumbers[1] == wavenumbers[2] &&
        throw(ArgumentError("spectrum = :paraboloid needs k_min < k_max, got $wavenumbers; use :band for a single shell"))
    0 <= solenoidal_weight <= 1 ||
        throw(ArgumentError("solenoidal_weight must lie in [0, 1], got $solenoidal_weight"))
    amp = amplitude isa Real ? (amplitude, amplitude, amplitude) : Tuple(amplitude)
    length(amp) == 3 && all(a -> a > 0, amp) ||
        throw(ArgumentError("amplitude must be one positive number or three, got $amplitude"))
    dispersion_weighting in (:volume, :mass) ||
        throw(ArgumentError("dispersion_weighting must be :volume or :mass, got :$dispersion_weighting"))
    updates_per_turnover >= 1 ||
        throw(ArgumentError("updates_per_turnover must be at least 1, got $updates_per_turnover"))
    # TurbGen's generators take a positive 32-bit seed
    1 <= seed < 2^31 - 1 || throw(ArgumentError("seed must lie in [1, 2^31 - 2], got $seed"))
    return TurbulentDriving(Float64(velocity_dispersion), Float64(driving_wavenumber),
                            (Float64(wavenumbers[1]), Float64(wavenumbers[2])), spectrum,
                            Float64(power_law_exponent), Float64(angles_exponent),
                            Float64(solenoidal_weight), map(Float64, amp), auto_amplitude,
                            dispersion_weighting, Int(updates_per_turnover), Int(seed),
                            remove_mean_flow, Float64(stop_time))
end

# --- TurbGen's random numbers (Numerical Recipes) ------------------------------------

# `ran1s`, the minimal standard generator of Park & Miller with Schrage's method, which
# draws the OU noise. The state is a positive 31-bit integer; Int64 holds every
# intermediate that TurbGen's `int` does, so the sequence is TurbGen's.
function _ran1s(seed::Int)
    IA, IM, IQ, IR = 16807, 2147483647, 127773, 2836
    idum = seed <= 0 ? max(-seed, 1) : seed
    k = idum ÷ IQ
    idum = IA * (idum - k * IQ) - IR * k
    idum < 0 && (idum += IM)
    return min(idum / IM, 1.0 - 1.2e-7), idum
end

# A Gaussian deviate of unit variance from two `ran1s` draws (Box-Muller, the cosine
# branch only, as TurbGen's `get_random_number`).
function _gaussian(seed::Int)
    r1, seed = _ran1s(seed)
    r2, seed = _ran1s(seed)
    return sqrt(2.0 * log(1.0 / r1)) * cos(2pi * r2), seed
end

# `ran2`, L'Ecuyer's generator with a Bays-Durham shuffle, which samples the directions
# of a `:power_law` spectrum. TurbGen keeps its shuffle table in `static` variables, set
# by one call with a negative seed; here they are this struct.
mutable struct _Ran2
    idum2::Int
    iy::Int
    iv::Vector{Int}
end

function _ran2_init(seed::Int)
    IM1, IA1, IQ1, IR1, NTAB = 2147483563, 40014, 53668, 12211, 32
    idum = max(seed, 1)
    st = _Ran2(idum, 0, zeros(Int, NTAB))
    for j in (NTAB+7):-1:0
        k = idum ÷ IQ1
        idum = IA1 * (idum - k * IQ1) - k * IR1
        idum < 0 && (idum += IM1)
        j < NTAB && (st.iv[j+1] = idum)
    end
    st.iy = st.iv[1]
    # the initialising call goes on to draw a number, as every call does
    _, idum = _ran2!(st, idum)
    return st, idum
end

function _ran2!(st::_Ran2, idum::Int)
    IM1, IM2, IA1, IA2 = 2147483563, 2147483399, 40014, 40692
    IQ1, IQ2, IR1, IR2, NTAB = 53668, 52774, 12211, 3791, 32
    IMM1 = IM1 - 1
    NDIV = 1 + IMM1 ÷ NTAB
    k = idum ÷ IQ1
    idum = IA1 * (idum - k * IQ1) - k * IR1
    idum < 0 && (idum += IM1)
    k = st.idum2 ÷ IQ2
    st.idum2 = IA2 * (st.idum2 - k * IQ2) - k * IR2
    st.idum2 < 0 && (st.idum2 += IM2)
    j = st.iy ÷ NDIV
    st.iy = st.iv[j+1] - st.idum2
    st.iv[j+1] = idum
    st.iy < 1 && (st.iy += IMM1)
    return min(st.iy / IM1, 1.0 - 1.2e-7), idum
end

# --- the modes ------------------------------------------------------------------------

# TurbGen's `init_modes`: the wavevectors (3 x nmodes, zero along inactive directions)
# and the amplitude of each, and the seed after any draws. Band and paraboloid take every
# lattice point in the shell, in TurbGen's order (x outermost, each from -max to +max);
# the lattice is cut at the shell's edge rather than at TurbGen's +-256, which skips only
# points outside it. The power law samples directions with `ran2`, and rounds ties away
# from zero, as C++ does.
#
# A mode exactly on the edge (|k| = k_min or k_max) is in. TurbGen's margin, `+-eps(1.0)`,
# rounds away for k >= 2, so that round-off in 2pi/L drops some of them at some box
# lengths (at L = 0.3, 24 of the 30 modes of the shell k = 3).
function _turb_modes(p::TurbulentDriving, ndim::Int, L::NTuple{3,Float64}, seed::Int)
    kmin = (p.wavenumbers[1] - eps(Float64)) * 2pi / L[1]
    kmax = (p.wavenumbers[2] + eps(Float64)) * 2pi / L[1]
    kc = p.spectrum === :paraboloid ? 0.5 * (kmin + kmax) : kmin
    lo, hi = kmin * (1 - 1e-12), kmax * (1 + 1e-12)
    modes = NTuple{3,Float64}[]
    ampl = Float64[]
    if p.spectrum !== :power_law
        parab = -4.0 / (kmax - kmin)^2
        ikmax = ntuple(d -> d <= ndim ? min(256, ceil(Int, kmax * L[d] / 2pi) + 1) : 0, 3)
        for ix in -ikmax[1]:ikmax[1], iy in -ikmax[2]:ikmax[2], iz in -ikmax[3]:ikmax[3]
            k = (2pi * ix / L[1], 2pi * iy / L[2], 2pi * iz / L[3])
            ka = sqrt(k[1] * k[1] + k[2] * k[2] + k[3] * k[3])
            lo <= ka <= hi || continue
            a = p.spectrum === :paraboloid ? abs(parab * (ka - kc)^2 + 1.0) : 1.0
            # power spectrum ~ a^2 k^(ndim-1): the factor makes the shell's power a^2
            push!(ampl, sqrt(a) * (kc / ka)^((ndim - 1) / 2.0))
            push!(modes, k)
        end
    else
        st, _ = _ran2_init(seed)
        # TurbGen's margin decides a tie where it does not round away, at k_min = 1.5: the
        # shell k = 1 is sampled, which moves the random sequence of all the others
        ik0 = max(1, round(Int, p.wavenumbers[1] - eps(Float64), RoundNearestTiesAway))
        ik1 = round(Int, p.wavenumbers[2], RoundNearestTiesAway)
        for ik in ik0:ik1
            nang = Int(2.0^ndim * ceil(Float64(ik)^p.angles_exponent))
            for _ in 1:nang
                r, seed = _ran2!(st, seed)
                phi = 2pi * r
                ndim == 1 && (phi = phi < pi ? 0.0 : Float64(pi))
                theta = pi / 2.0
                if ndim > 2
                    r, seed = _ran2!(st, seed)
                    theta = acos(1.0 - 2.0 * r)
                end
                r, seed = _ran2!(st, seed)
                rr = ik + r - 0.5
                k = (2pi * round(rr * sin(theta) * cos(phi), RoundNearestTiesAway) / L[1],
                     ndim > 1 ? 2pi * round(rr * sin(theta) * sin(phi), RoundNearestTiesAway) / L[2] : 0.0,
                     ndim > 2 ? 2pi * round(rr * cos(theta), RoundNearestTiesAway) / L[3] : 0.0)
                ka = sqrt(k[1] * k[1] + k[2] * k[2] + k[3] * k[3])
                lo <= ka <= hi || continue
                a = (ka / kc)^p.power_law_exponent
                # corrected for the directions sampled against the full lattice
                push!(ampl, sqrt(a * Float64(ik)^(ndim - 1) / nang * 4.0 * sqrt(3.0)) *
                            (kc / ka)^((ndim - 1) / 2.0))
                push!(modes, k)
            end
        end
    end
    isempty(modes) && throw(ArgumentError("no Fourier mode lies in wavenumbers = $(p.wavenumbers)"))
    return modes, ampl, seed
end

# --- the driver -----------------------------------------------------------------------

"""
    TurbulenceDriver

The state of a simulation's turbulence driving, `sim.turbulence`, built from a
[`TurbulentDriving`](@ref): its parameters (`params`), the modes, the OU process (its
phases `ou`, the random sequence's `seed`, the pattern number `step`), the amplitude
factor (`amplitude`, which `auto_amplitude` adjusts; TurbGen's `ampl_factor^1.5`), and
the acceleration field of the current pattern (`acc`, three components per cell).
`bias` is the mean velocity the forcing has given the gas, kept without
`remove_mean_flow` (zero with it, which removes that momentum in every call). `t_turb` is the turnover time, the OU process's
correlation time.
"""
mutable struct TurbulenceDriver{T,A4<:AbstractArray{T,4},A3<:AbstractArray{T,3},A2<:AbstractArray{T,2},V5,V14}
    const params::TurbulentDriving
    const ndim::Int
    const t_turb::Float64
    const dt_pattern::Float64
    const ou_var::Float64
    const sol_norm::Float64
    const modes::Vector{NTuple{3,Float64}}
    const ampl::Vector{Float64}
    const ou::Vector{Float64}
    seed::Int
    step::Int
    amplitude::NTuple{3,Float64}
    bias::NTuple{3,Float64}
    valid::Bool                # `acc` holds the pattern of `step`
    amax::T                    # the largest sum of |a_d| / dx_d in `acc`; NaN until asked for
    # on the simulation's backend
    const acc::A4              # the acceleration field, (3, grid.dims...)
    const tx::A3               # (cos, sin) of k_x x for each mode and x: (2, nmodes, dims[1])
    const ty::A3
    const tz::A3
    const coef::A2             # per mode: amplitude, aka (x, y, z), akb (x, y, z): (7, nmodes)
    const coef_host::Matrix{T}
    # the host's per-row partial sums (empty on a device)
    const rows5::V5
    const rows14::V14
end

function TurbulenceDriver(p::TurbulentDriving, g::CartesianGrid{T}) where {T}
    ndim = count(g.active)
    g.active == ntuple(d -> d <= ndim, 3) ||
        throw(ArgumentError("turbulence driving needs the active directions to be the leading " *
                            "ones (x; x and y; or all three), got $(g.active)"))
    ndim == 1 && p.solenoidal_weight == 1 &&
        throw(ArgumentError("a 1D field has no solenoidal part: solenoidal_weight = 1 drives nothing in 1D"))
    L = ntuple(d -> Float64(g.xhi[d] - g.xlo[d]), 3)
    t_turb = L[1] / p.driving_wavenumber / p.velocity_dispersion
    # TurbGen's energy input rate ~ (0.15 v)^3 / L, and its `OUvar` = sqrt(energy / t_turb),
    # the standard deviation of the phases, not their variance
    ou_var = sqrt((0.15 * p.velocity_dispersion)^3 / L[1] / t_turb)
    ncmp = ndim
    w = p.solenoidal_weight
    sol_norm = sqrt(3.0 / ncmp) * sqrt(3.0) / sqrt(1.0 - 2.0 * w + ncmp * w^2)
    modes, ampl, seed = _turb_modes(p, ndim, L, p.seed)
    nm = length(modes)
    ou = Vector{Float64}(undef, 2ncmp * nm)
    for i in eachindex(ou)
        r, seed = _gaussian(seed)
        ou[i] = ou_var * r
    end
    tabs = ntuple(3) do d
        t = zeros(T, 2, nm, g.dims[d])
        for c in 1:g.dims[d], m in 1:nm
            if d <= ndim
                x = Float64(g.xlo[d]) + (c - g.lo[d] + 0.5) * Float64(g.dx[d])
                t[1, m, c], t[2, m, c] = cos(modes[m][d] * x), sin(modes[m][d] * x)
            else
                t[1, m, c], t[2, m, c] = one(T), zero(T)
            end
        end
        t
    end
    nrow = g.n[2] * g.n[3]
    d = TurbulenceDriver(p, ndim, t_turb, t_turb / p.updates_per_turnover, ou_var, sol_norm,
                         modes, ampl, ou, seed, -1, map(a -> a^1.5, p.amplitude),
                         (0.0, 0.0, 0.0), false, T(NaN), allocate(g, 3), tabs[1], tabs[2], tabs[3],
                         zeros(T, 7, nm), zeros(T, 7, nm), Vector{NTuple{5,T}}(undef, nrow),
                         Vector{NTuple{14,T}}(undef, nrow))
    _decompose!(d)
    return d
end

nmodes(d::TurbulenceDriver) = length(d.modes)

# TurbGen's `get_decomposition_coeffs`, Federrath et al. (2010) eq. 6: the projection of
# the OU phases onto the parts parallel (compressive) and normal (solenoidal) to k, mixed
# by the solenoidal weight; with the mode's amplitude, into `coef_host`.
function _decompose!(d::TurbulenceDriver{T}) where {T}
    ncmp, w, ou = d.ndim, d.params.solenoidal_weight, d.ou
    c = d.coef_host
    fill!(c, zero(T))
    for m in 1:nmodes(d)
        k = d.modes[m]
        o = 2ncmp * (m - 1)
        kk = ka = kb = 0.0
        for a in 1:ncmp
            kk += k[a] * k[a]
            ka += k[a] * ou[o+2a]
            kb += k[a] * ou[o+2a-1]
        end
        c[1, m] = 2.0 * d.sol_norm * d.ampl[m]
        for a in 1:ncmp
            diva, divb = k[a] * ka / kk, k[a] * kb / kk
            curla, curlb = ou[o+2a-1] - divb, ou[o+2a] - diva
            c[1+a, m] = w * curla + (1.0 - w) * divb
            c[4+a, m] = w * curlb + (1.0 - w) * diva
        end
    end
    return d
end

# Whether any mode accelerates the gas along direction `a`: whether row `a` of the
# projection of `_decompose!`, w e_a + (1 - 2w) k_a k / k^2, is not zero for all of them.
function _drives(d::TurbulenceDriver, a)
    w = d.params.solenoidal_weight
    return any(d.modes) do k
        q = k[a]^2 / sum(abs2, k)
        w^2 + (1 - 2w) * q > 1e-12      # the row's norm squared
    end
end

# TurbGen's `check_for_update`: is the pattern of time `t` a later one than `step`?
_pattern_due(d::TurbulenceDriver, t) = floor(Int, t / d.dt_pattern) > d.step

# Advance the OU process to the pattern of time `t`, first adjusting the amplitude
# towards the target from the measured dispersion `vdisp` (TurbGen's `check_for_update`).
function _advance_pattern!(d::TurbulenceDriver{T}, t, vdisp::NTuple{3,Float64}) where {T}
    p, ncmp = d.params, d.ndim
    if p.auto_amplitude && t > 0.1 * d.t_turb
        # A direction the pattern does not push (compressive driving of a thin slab, whose
        # modes all lie in its plane) has a dispersion of zero or round-off, which no
        # amplitude brings to the target: it keeps its amplitude, where TurbGen, which
        # tests x alone, divides by it. The dispersion alone does not tell: with a bulk flow
        # along the direction its round-off is that of the bulk flow, hence `_drives`.
        vmin = sqrt(eps(T)) * sqrt(sum(abs2, vdisp))
        d.amplitude = ntuple(3) do a
            f = d.amplitude[a]
            (a <= ncmp && vdisp[a] > vmin && _drives(d, a)) || return f
            fnew = f * (p.velocity_dispersion / vdisp[a] / sqrt(ncmp))^1.5
            # approach it over a time ~ t_turb, so as not to over- and undershoot
            relax = exp(-d.dt_pattern / (sqrt(fnew / f) * d.t_turb))
            f * relax + (1.0 - relax) * fnew
        end
    end
    damp = exp(-d.dt_pattern / d.t_turb)
    kick = sqrt(1.0 - damp * damp) * d.ou_var
    seed = d.seed
    for _ in d.step:(floor(Int, t / d.dt_pattern) - 1)
        # x_{n+1} = f x_n + sigma sqrt(1 - f^2) z_n (Federrath et al. 2010, eq. 4)
        for i in eachindex(d.ou)
            r, seed = _gaussian(seed)
            d.ou[i] = d.ou[i] * damp + kick * r
        end
        d.step += 1
    end
    d.seed = seed
    _decompose!(d)
    d.valid = false
    return d
end

# The acceleration of the pattern at one cell: the sum over the modes of
# amp (aka cos(k.x) - akb sin(k.x)), cos and sin of k.x built from the tables of each
# direction in TurbGen's order of operations, times the amplitude factor.
@inline function _turb_pattern_cell!(i, j, k, acc::AbstractArray{T,4}, tx, ty, tz, coef,
                                     nm::Int, fx::T, fy::T, fz::T) where {T}
    vx = vy = vz = zero(T)
    @inbounds for m in 1:nm
        cx, sx = tx[1, m, i], tx[2, m, i]
        cy, sy = ty[1, m, j], ty[2, m, j]
        cz, sz = tz[1, m, k], tz[2, m, k]
        re = (cx * cy - sx * sy) * cz - (sx * cy + cx * sy) * sz
        im = (cy * sz + sy * cz) * cx + (cy * cz - sy * sz) * sx
        a = coef[1, m]
        vx += a * (coef[2, m] * re - coef[5, m] * im)
        vy += a * (coef[3, m] * re - coef[6, m] * im)
        vz += a * (coef[4, m] * re - coef[7, m] * im)
    end
    @inbounds begin
        acc[1, i, j, k] = vx * fx
        acc[2, i, j, k] = vy * fy
        acc[3, i, j, k] = vz * fz
    end
    return nothing
end

# Evaluate the current pattern into `acc`, over the interior, on the backend.
function _evaluate_pattern!(d::TurbulenceDriver{T}, backend, box) where {T}
    copyto!(d.coef, d.coef_host)
    ncmp = d.ndim
    f = ntuple(a -> a <= ncmp ? T(d.amplitude[a]) : zero(T), 3)
    launch!(backend, box, _turb_pattern_cell!, d.acc, d.tx, d.ty, d.tz, d.coef, nmodes(d),
            f...)
    d.valid = true
    d.amax = T(NaN)
    return d
end

# --- reductions -----------------------------------------------------------------------

@inline _tadd(a::Tuple{T,Vararg{T,N}}, b::Tuple{T,Vararg{T,N}}) where {N,T} = map(+, a, b)

# The sum of the tuples `f(i, j, k, args...)` over `box`. On the host each row is summed
# in order into its own slot of `buf` and the rows are then added in order, so the sum
# does not depend on the number of threads; a device adds in an order of its own.
function _turb_sum(backend::_HostBackend, buf::Vector{V}, box, f::F, args::Vararg{Any,N}) where {V,F,N}
    ir, jr, kr = box
    nj, j0, k0 = length(jr), first(jr), first(kr)
    length(buf) >= nj * length(kr) ||
        throw(DimensionMismatch("row buffer of $(length(buf)) for $(nj * length(kr)) rows"))
    if backend isa CPUSerial
        # on the calling task, as `CPUSerial` promises
        for k in kr, j in jr
            @inbounds buf[(k-k0)*nj+(j-j0)+1] = _turb_row(ir, j, k, f, args...)
        end
    else
        threaded_jk(jr, kr) do j, k
            s = _turb_row(ir, j, k, f, args...)
            @inbounds buf[(k-k0)*nj+(j-j0)+1] = s
        end
    end
    acc = @inbounds buf[1]
    @inbounds for m in 2:(nj*length(kr))
        acc = _tadd(acc, buf[m])
    end
    return acc
end

function _turb_row(ir, j, k, f::F, args::Vararg{Any,N}) where {F,N}
    s = f(first(ir), j, k, args...)
    for i in (first(ir)+1):last(ir)
        s = _tadd(s, f(i, j, k, args...))
    end
    return s
end

_turb_sum(b::AbstractBackend, buf::Vector{V}, box, f::F, args::Vararg{Any,N}) where {V,F,N} =
    launch_reduce(_tadd, _tzero(V), b, box, f, args...)

_tzero(::Type{Tuple{T,Vararg{T,N}}}) where {N,T} = ntuple(_ -> zero(T), Val(N + 1))

# Per cell: rho, the weight w of the impulse the gas gets (rho, or rho^2 / (rho + rho_A)
# with a Boris correction, `_kick_cell!`), and w a.
@inline function _turb_force_sums(i, j, k, U::AbstractArray{T,4}, acc, rhoA) where {T}
    @inbounds begin
        rho = U[IRHO, i, j, k]
        # not rho * rho, which underflows in single precision at the densities of the ISM in g/cm^3
        w = rhoA === nothing ? rho : rho * (rho / (rho + rhoA[1, i, j, k]))
        return (rho, w, w * acc[1, i, j, k], w * acc[2, i, j, k], w * acc[3, i, j, k])
    end
end

# Per cell: the sums of the mass- and volume-weighted moments of the velocity
# (Quokka's `calculate_dispersion`).
@inline function _turb_velocity_sums(i, j, k, U::AbstractArray{T,4}) where {T}
    @inbounds begin
        rho = U[IRHO, i, j, k]
        px, py, pz = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k]
    end
    vx, vy, vz = px / rho, py / rho, pz / rho
    return (rho, px, py, pz, px * vx, py * vy, pz * vz, one(T), vx, vy, vz, vx * vx, vy * vy,
            vz * vz)
end

"""
    velocity_dispersion(sim; weighting = :volume) -> NTuple{3,Float64}

The velocity dispersion of the gas in each direction, about its mean: weighted by volume
(`sqrt(<v^2> - <v>^2)` over the cells) or, with `weighting = :mass`, by mass. The total
is `sqrt(sum(abs2, velocity_dispersion(sim)))`. It is what [`TurbulentDriving`](@ref)'s
`auto_amplitude` measures; cells of equal volume are assumed.
"""
function velocity_dispersion(sim; weighting::Symbol=:volume)
    weighting in (:volume, :mass) ||
        throw(ArgumentError("weighting must be :volume or :mass, got :$weighting"))
    buf = sim.turbulence === nothing ? Vector{NTuple{14,eltype(sim.U)}}(undef, sim.grid.n[2] * sim.grid.n[3]) :
          sim.turbulence.rows14
    s = map(Float64, _turb_sum(sim.hw.backend, buf, interior_box(sim.grid), _turb_velocity_sums, sim.U))
    return _dispersion(s, weighting)
end

function _dispersion(s::NTuple{14,Float64}, weighting::Symbol)
    return ntuple(3) do a
        if weighting === :mass
            m, m2 = s[1+a] / s[1], s[4+a] / s[1]
        else
            m, m2 = s[8+a] / s[8], s[11+a] / s[8]
        end
        sqrt(max(0.0, m2 - m * m))
    end
end

# --- the source -----------------------------------------------------------------------

# The kick of one cell: the pattern's acceleration less the uniform `g0` that removes the
# mean, through `_kick_cell!`, so that a Boris correction gives the impulse to
# (rho + rho_A) u and only the kinetic energy changes.
@inline function _turb_kick_cell!(i, j, k, U::AbstractArray{T,4}, acc, dt::T, g0x::T, g0y::T,
                                  g0z::T, rhoA) where {T}
    @inbounds gx, gy, gz = acc[1, i, j, k] - g0x, acc[2, i, j, k] - g0y, acc[3, i, j, k] - g0z
    _kick_cell!(U, i, j, k, dt, gx, gy, gz, rhoA)
    return nothing
end

"""
    turbulence_step!(sim, t, dt) -> sim

Apply `sim.turbulence` ([`TurbulentDriving`](@ref)) over `dt` at time `t`: advance the
pattern if `t` has reached the next one (measuring the dispersion and adjusting the
amplitude first), then kick every interior cell with the pattern's acceleration, less
the mean that `remove_mean_flow` removes. [`step!`](@ref) calls it for half the step
before the advance, at the step's start, and half after it, at its end. Throws an
`ArgumentError` for a simulation built without `turbulence`.
"""
function turbulence_step!(sim, t, dt)
    T = eltype(sim.U)
    d = sim.turbulence
    d === nothing && throw(ArgumentError("turbulence_step! needs a Simulation built with `turbulence`"))
    t < d.params.stop_time || return sim
    backend = sim.hw.backend
    box = interior_box(sim.grid)
    if _pattern_due(d, t)
        s = map(Float64, _turb_sum(backend, d.rows14, box, _turb_velocity_sums, sim.U))
        vdisp = _dispersion(s, d.params.dispersion_weighting)
        _check_bias(d, t, vdisp)
        _advance_pattern!(d, t, vdisp)
    end
    d.valid || _evaluate_pattern!(d, backend, box)
    rhoA = _kick_inertia(sim)
    rho, w, wx, wy, wz = map(Float64, _turb_sum(backend, d.rows5, box, _turb_force_sums, sim.U,
                                                d.acc, rhoA))
    if d.params.remove_mean_flow
        g0 = (wx / w, wy / w, wz / w)
    else
        g0 = (0.0, 0.0, 0.0)
        # the mean velocity this call gives the gas: (sum of w a) dt / its mass
        d.bias = (d.bias[1] + dt * wx / rho, d.bias[2] + dt * wy / rho, d.bias[3] + dt * wz / rho)
    end
    launch!(backend, box, _turb_kick_cell!, sim.U, d.acc, T(dt), T(g0[1]), T(g0[2]), T(g0[3]),
            rhoA)
    return sim
end

@inline _turb_rate_cell(i, j, k, acc, inv_dx) =
    @inbounds abs(acc[1, i, j, k]) * inv_dx[1] + abs(acc[2, i, j, k]) * inv_dx[2] +
              abs(acc[3, i, j, k]) * inv_dx[3]

# The largest sum over directions of |a_d| / dx_d in the pattern of the step that starts
# at `t`, reduced once per pattern. The call that ends a step has already moved on to the
# pattern due at its end, so one is due here only where a run starts. `timestep` must not
# change what the run does, and the amplitude is adjusted from the state the source call
# sees, after the gravity kick and the cooling: that pattern is evaluated ahead, and the
# driver put back as it was.
function _turb_max_rate(sim, t)
    d, g, backend = sim.turbulence, sim.grid, sim.hw.backend
    T = eltype(sim.U)
    box = interior_box(g)
    old = nothing
    if _pattern_due(d, t)
        old = (copy(d.ou), d.seed, d.step, d.amplitude)
        _advance_pattern!(d, t, velocity_dispersion(sim; weighting=d.params.dispersion_weighting))
    end
    d.valid || _evaluate_pattern!(d, backend, box)
    if isnan(d.amax)
        inv_dx = ntuple(a -> g.active[a] ? one(T) / g.dx[a] : zero(T), 3)
        d.amax = launch_reduce(max, zero(T), backend, box, _turb_rate_cell, d.acc, inv_dx)
    end
    rate = d.amax
    if old !== nothing
        copyto!(d.ou, old[1])
        d.seed, d.step, d.amplitude = old[2], old[3], old[4]
        _decompose!(d)
        d.valid = false
    end
    return rate
end

# The Courant step `dt = C / S`, S the largest sum over directions of the signal speeds
# over dx, shortened for the speed that the driving adds within the step: the root of
# (S + A dt) dt = C, A the driving's largest acceleration over dx (`_turb_max_rate`).
# Without it, gas at rest under strong driving would take its first steps far above C.
# It is C / S where A C << S^2, and sqrt(C / A) for gas with no speed of its own.
_turbulence_timestep(::Nothing, sim, dt) = dt
function _turbulence_timestep(d::TurbulenceDriver, sim, dt)
    sim.t < d.params.stop_time || return dt
    A = _turb_max_rate(sim, sim.t)
    A == 0 && return dt
    S = sim.cfl / dt
    return 2 * sim.cfl / (S + sqrt(S * S + 4 * A * sim.cfl))
end

# Quokka's check: without `remove_mean_flow`, a net flow that the forcing has given the
# gas past 10% of the dispersion is worth a warning.
function _check_bias(d::TurbulenceDriver, t, vdisp)
    b, v = sqrt(sum(abs2, d.bias)), sqrt(sum(abs2, vdisp))
    b > 0.1 * v || return nothing
    @warn "turbulence driving: the forcing has given the gas a mean velocity $b, more than " *
          "10% of its velocity dispersion $v, at t = $t; remove_mean_flow = true removes it" maxlog = 1
    return nothing
end

# The driver on another backend: its own copy of the host state (as `on_backend`'s
# particles are the copy's own), its arrays moved, and on the host the row buffers of
# the grid `g` (a device's driver has none, so one coming back needs them anew).
function _turbulence_to(backend, d::TurbulenceDriver, g::CartesianGrid)
    mv(A) = to_backend(backend, A)
    host = backend isa _HostBackend
    T = eltype(d.acc)
    nrow = host ? g.n[2] * g.n[3] : 0
    return TurbulenceDriver(d.params, d.ndim, d.t_turb, d.dt_pattern, d.ou_var, d.sol_norm,
                            copy(d.modes), copy(d.ampl), copy(d.ou), d.seed, d.step,
                            d.amplitude, d.bias, false, T(NaN), mv(d.acc), mv(d.tx), mv(d.ty), mv(d.tz),
                            mv(d.coef), copy(d.coef_host), Vector{NTuple{5,T}}(undef, nrow),
                            Vector{NTuple{14,T}}(undef, nrow))
end
_turbulence_to(backend, ::Nothing, g) = nothing
