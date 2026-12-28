# Hydrostatic equilibria: an isothermal atmosphere in a uniform field and a
# Bonnor-Ebert sphere. A Godunov scheme does not hold either exactly; these problems
# measure how far it drifts, and both hold the ghost cells at the equilibrium state
# (a `FunctionBC` of the initial profile), because an outflow boundary would drain
# the gas that the pressure gradient there was holding up.

# The conserved state of a gas at rest, as a `FunctionBC` returns it.
_rest_state(rho, p, gamma) = (rho, 0.0, 0.0, 0.0, p / (gamma - 1))

# The unit vector along the diagonal of the active directions of `n`, the direction
# the atmosphere is stratified along, as `jeans_wave` runs its wave.
function _diagonal(nn)
    act = nn .> 1
    return act ./ sqrt(count(act))
end

"""
    isothermal_atmosphere(; n = 64, L = 4.0, H = 1.0, g = 1.0, rho0 = 1.0, gamma = 5/3,
                          crossings = 3, reconstruction = PLM(), kwargs...) -> (sim, tmax)

An isothermal atmosphere at rest in a uniform gravitational field,
`rho = rho0 exp(-h/H)` and `p = rho g H`, `h` the height. It is stratified along the
diagonal of the active directions of `n`, with gravity `-g` along it, in the box
`[0, L]` along each active direction: `n = 64` is the 1D atmosphere along `x`,
`n = (1, 64, 1)` the same along `y`, and `n = (64, 64, 1)` an oblique one. The
ghost cells of every face hold the equilibrium state ([`FunctionBC`](@ref)). The
isothermal sound speed is `sqrt(g H)` and `tmax` is `crossings` times the time sound
takes to cross the box along the stratification, at the adiabatic sound speed. Use
[`atmosphere_errors`](@ref) for the measures.

The reconstruction is [`PLM`](@ref) unless chosen: with [`PPM`](@ref), [`HLLC`](@ref)
and [`SSPRK2`](@ref) together, the default scheme of [`Simulation`](@ref), the
atmosphere grows a spurious flow, of Mach numbers up to 0.01, that does not converge
with resolution, which [`SSPRK3`](@ref), [`LLF`](@ref) or a Courant number of 0.1 each
remove.
"""
function isothermal_atmosphere(; n=64, L::Real=4.0, H::Real=1.0, g::Real=1.0, rho0::Real=1.0,
                               gamma::Real=5 / 3, crossings::Real=3,
                               reconstruction=PLM(), kwargs...)
    nn = n isa Integer ? (Int(n), 1, 1) : Honghu._tuple3(n)
    e = _diagonal(nn)
    state(x, y, z) = (h = e[1] * x + e[2] * y + e[3] * z; rho = rho0 * exp(-h / H);
                      (rho, rho * g * H))
    bc = FunctionBC((x, y, z, t) -> _rest_state(state(x, y, z)..., gamma))
    xhi = ntuple(d -> nn[d] > 1 ? Float64(L) : 1.0, 3)
    sim = Simulation(; n=nn, xhi, eos=IdealGas(; gamma), boundaries=Boundaries(bc),
                     external_gravity=Tuple(-g .* e), reconstruction, kwargs...)
    set_initial_conditions!(sim) do x, y, z
        rho, p = state(x, y, z)
        (rho=rho, p=p)
    end
    height = L * sqrt(count(nn .> 1))
    tmax = crossings * height / sqrt(gamma * g * H)
    return sim, tmax
end

"""
    atmosphere_errors(sim; H = 1.0, rho0 = 1.0) -> (mach, mean_mach, density)

How far an [`isothermal_atmosphere`](@ref) has left its equilibrium: the largest
and the mean Mach number of the spurious flow, and the L1 error of the density relative to the
equilibrium profile, `sum |rho - rho_eq| / sum rho_eq`. `H` and `rho0` must be those
of the setup.
"""
function atmosphere_errors(sim; H::Real=1.0, rho0::Real=1.0)
    g = sim.grid
    e = _diagonal(g.n)
    rho, _ = field(sim, :density)
    mach, _ = field(sim, :mach)
    num = den = 0.0
    for k in 1:g.n[3], j in 1:g.n[2], i in 1:g.n[1]
        x = Honghu.cellcenter(g, i + g.ng[1], j + g.ng[2], k + g.ng[3])
        req = rho0 * exp(-(e[1] * x[1] + e[2] * x[2] + e[3] * x[3]) / H)
        num += abs(rho[i, j, k] - req)
        den += req
    end
    return (mach=maximum(mach), mean_mach=sum(mach) / length(mach), density=num / den)
end

# The isothermal Lane-Emden equation, psi'' + 2 psi'/xi = rho/rho_c, rho/rho_c = exp(-psi)
# inside xi_max and, outside, an isothermal medium `contrast` times hotter and less dense
# at the same pressure, in hydrostatic equilibrium in the potential of both:
# rho/rho_c = exp(-psi_R) / contrast * exp(-(psi - psi_R) / contrast). RK4 in xi from the
# series at the centre, out to `xi_end`, on a uniform grid of step `h` that has xi_max as
# a point, so the jump in density there falls between two steps and RK4 keeps its order
# on both sides. Returns the grid step, psi on the grid, and psi_R = psi(xi_max).
function _bonnor_ebert_table(xi_max, contrast, xi_end; h=1e-3)
    nin = ceil(Int, xi_max / h)
    h = xi_max / nin
    nall = max(nin, ceil(Int, xi_end / h)) + 1
    psi = zeros(nall + 1)
    psiR = NaN
    # psi = xi^2/6 - xi^4/120 near the centre, so start one step out
    y = (h^2 / 6 - h^4 / 120, h / 3 - h^3 / 30)
    psi[2] = y[1]
    for s in 2:nall                       # the step from xi = (s-1) h to s h
        inside = s <= nin
        inside || isnan(psiR) && (psiR = psi[s])
        f(x, y, psiR) = (y[2], _be_density(y[1], inside, psiR, contrast) - 2y[2] / x)
        x = (s - 1) * h
        k1 = f(x, y, psiR)
        k2 = f(x + h / 2, y .+ h / 2 .* k1, psiR)
        k3 = f(x + h / 2, y .+ h / 2 .* k2, psiR)
        k4 = f(x + h, y .+ h .* k3, psiR)
        y = y .+ h / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        psi[s+1] = y[1]
    end
    return h, psi, psi[nin+1]
end

# rho / rho_c from psi, inside the sphere or in the hot medium
_be_density(psi, inside, psiR, contrast) =
    inside ? exp(-psi) : exp(-psiR) / contrast * exp(-(psi - psiR) / contrast)

# rho / rho_c at the dimensionless radius xi, by linear interpolation of psi
function _be_density_at(xi, xi_max, table, contrast)
    h, psi, psiR = table
    # truncation, the floor of a number that is not negative: `floor(Int, x)` can throw,
    # which a device kernel cannot
    s = clamp(unsafe_trunc(Int, xi / h) + 1, 1, length(psi) - 1)
    w = xi / h - (s - 1)
    return @inbounds _be_density((1 - w) * psi[s] + w * psi[s+1], xi < xi_max, psiR, contrast)
end

# The equilibrium of `bonnor_ebert` at a point, `(rho, p)`, and as the boundary's function
# the conserved state there. A struct and not a closure, so that its table moves to a device
# with the simulation (`_map_tables`, `src/tables.jl`).
struct _BonnorEbert{V<:AbstractVector{Float64}}
    h::Float64        # the table of `_bonnor_ebert_table`
    psi::V
    psiR::Float64
    a::Float64        # the unit of length of xi
    xi_max::Float64
    contrast::Float64
    gamma::Float64
end
@inline function _be_state(s::_BonnorEbert, x, y, z)
    xi = sqrt(x^2 + y^2 + z^2) / s.a
    rho = _be_density_at(xi, s.xi_max, (s.h, s.psi, s.psiR), s.contrast)
    return rho, rho * (xi < s.xi_max ? 1.0 : s.contrast)
end
@inline (s::_BonnorEbert)(x, y, z, t) = _rest_state(_be_state(s, x, y, z)..., s.gamma)
Honghu._map_tables(f, s::_BonnorEbert) =
    _BonnorEbert(s.h, f(s.psi), s.psiR, s.a, s.xi_max, s.contrast, s.gamma)

"""
    bonnor_ebert(; n = 32, xi_max = 5.0, contrast = 10.0, box = 1.25, gamma = 1.001,
                 crossings = 2, reconstruction = PLM(), kwargs...) -> (sim, tmax)

A stable Bonnor-Ebert sphere: an isothermal, self-gravitating sphere in hydrostatic
equilibrium, cut at the dimensionless radius `xi_max < 6.45` and confined by a medium
`contrast` times hotter and less dense at the same pressure. Units `G = 1`, isothermal
sound speed `c_s = 1` and central density `rho_c = 1`, so the radius is
`R = xi_max / sqrt(4 pi)`; the density is `exp(-psi(xi))` with `psi` the solution of the
isothermal Lane-Emden equation, integrated at setup. The hot medium is in hydrostatic
equilibrium in the potential of the sphere and itself, as if the box were a sphere,
and fills the cube `[-box R, box R]^3`. The gas is an ideal gas with `gamma` close to 1,
isothermal to first order; the boundaries are isolated for gravity, and their ghost
cells hold the equilibrium state. `n` must be a multiple of 8 with `solver = :multigrid`. `tmax`
is `crossings` sound-crossing times `R / c_s` of the sphere. Use
[`bonnor_ebert_measures`](@ref) for the measures. The reconstruction is [`PLM`](@ref)
unless chosen, as in [`isothermal_atmosphere`](@ref).
"""
function bonnor_ebert(; n::Integer=32, xi_max::Real=5.0, contrast::Real=10.0, box::Real=1.25,
                      gamma::Real=1.001, crossings::Real=2, reconstruction=PLM(), kwargs...)
    xi_max < 6.451 || throw(ArgumentError("xi_max = $xi_max is past the critical 6.451: " *
                                          "the sphere is unstable"))
    xi_max, contrast = Float64(xi_max), Float64(contrast)     # the table's precision
    a = 1 / sqrt(4pi)
    R = xi_max * a
    half = box * R
    # out to the corner of the ghost cells, which reach a few cells past the box
    table = _bonnor_ebert_table(xi_max, contrast, sqrt(3) * (half + 10half / n) / a)
    state = _BonnorEbert(table..., a, xi_max, contrast, Float64(gamma))
    bc = FunctionBC(state)
    sim = Simulation(; n=(n, n, n), xlo=(-half, -half, -half), xhi=(half, half, half),
                     eos=IdealGas(; gamma), boundaries=Boundaries(bc),
                     gravity=SelfGravity(G=1.0), reconstruction, kwargs...)
    set_initial_conditions!(sim) do x, y, z
        rho, p = _be_state(state, x, y, z)
        (rho=rho, p=p)
    end
    return sim, crossings * R
end

"""
    bonnor_ebert_measures(sim; xi_max = 5.0, contrast = 10.0) -> (rho_c, radius, mach, mean_mach)

The state of a [`bonnor_ebert`](@ref) sphere: the largest density, the radius of the
sphere of the same volume as the cells denser than the geometric mean of the two
densities at the edge, and the largest and the mean Mach number inside the initial
radius. The largest is set at the surface, a density jump on a staircase of cells.
`xi_max` and `contrast` must be those of the setup.
"""
function bonnor_ebert_measures(sim; xi_max::Real=5.0, contrast::Real=10.0)
    g = sim.grid
    a = 1 / sqrt(4pi)
    R = xi_max * a
    _, _, psiR = _bonnor_ebert_table(xi_max, contrast, xi_max)
    threshold = exp(-psiR) / sqrt(contrast)
    rho, _ = field(sim, :density)
    mach, _ = field(sim, :mach)
    vol = 0.0
    mmax = msum = 0.0
    nin = 0
    for k in 1:g.n[3], j in 1:g.n[2], i in 1:g.n[1]
        rho[i, j, k] > threshold && (vol += 1)
        x = Honghu.cellcenter(g, i + g.ng[1], j + g.ng[2], k + g.ng[3])
        if sum(abs2, x) < R^2
            mmax = max(mmax, mach[i, j, k])
            msum += mach[i, j, k]
            nin += 1
        end
    end
    vol *= prod(g.dx)
    return (rho_c=maximum(rho), radius=cbrt(3vol / 4pi), mach=mmax, mean_mach=msum / nin)
end
