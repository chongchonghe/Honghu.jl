# Self-gravity problems.

"""
    jeans_wave(; n = 64, kJ_over_k = 0.5, amplitude = 1e-4, gamma = 5/3, kwargs...) -> (sim, tmax)

A small adiabatic density wave in a uniform, self-gravitating, periodic box:
`rho = 1 + A cos(k . x)`, `p = rho^gamma / gamma`, at rest, sound speed 1. Linear
theory gives `omega^2 = c_s^2 k^2 - 4 pi G rho_0`: with `kJ_over_k < 1` the wave
oscillates at `omega = k c_s sqrt(1 - (kJ/k)^2)` and `tmax` is half a period, where the amplitude is `-A`; with
`kJ_over_k > 1` it grows as `cosh(gamma t)`, `gamma = k c_s sqrt((kJ/k)^2 - 1)`,
and `tmax = 2 / gamma`. `G` is set from `kJ_over_k`. The wave runs along the
diagonal of the active directions of `n`, one wavelength across the unit box, so
`n = (64, 64, 1)` is the oblique 2D wave. Use [`jeans_amplitude`](@ref) for the
measured and the linear amplitude.
"""
function jeans_wave(; n=64, kJ_over_k::Real=0.5, amplitude::Real=1e-4, gamma::Real=5 / 3,
                    kwargs...)
    nn = n isa Integer ? (Int(n), 1, 1) : Honghu._tuple3(n)
    act = nn .> 1
    kvec = 2pi .* act
    k = sqrt(sum(abs2, kvec))
    G = (kJ_over_k * k)^2 / (4pi)               # c_s = rho_0 = 1
    sim = Simulation(; n=nn, eos=IdealGas(; gamma), boundaries=Boundaries(Periodic()),
                     gravity=SelfGravity(; G), kwargs...)
    set_initial_conditions!(sim) do x, y, z
        rho = 1 + amplitude * cos(kvec[1] * x + kvec[2] * y + kvec[3] * z)
        (rho=rho, p=rho^gamma / gamma)
    end
    s = 1 - kJ_over_k^2
    tmax = s > 0 ? pi / (k * sqrt(s)) : 2 / (k * sqrt(-s))
    return sim, tmax
end

"""
    jeans_amplitude(sim; kJ_over_k, amplitude = 1e-4) -> (measured, linear)

The amplitude of the [`jeans_wave`](@ref) density mode now, `2/N sum (rho - 1)
cos(k . x)` over the cells, and that of linear theory at `sim.t`.
"""
function jeans_amplitude(sim; kJ_over_k::Real, amplitude::Real=1e-4)
    g = sim.grid
    act = g.n .> 1
    kvec = 2pi .* act
    k = sqrt(sum(abs2, kvec))
    rho, _ = field(sim, :density)
    m = 0.0
    for kk in 1:g.n[3], j in 1:g.n[2], i in 1:g.n[1]
        x = Honghu.cellcenter(g, i + g.ng[1], j + g.ng[2], kk + g.ng[3])
        m += (rho[i, j, kk] - 1) * cos(kvec[1] * x[1] + kvec[2] * x[2] + kvec[3] * x[3])
    end
    s = 1 - kJ_over_k^2
    lin = s > 0 ? amplitude * cos(k * sqrt(s) * sim.t) : amplitude * cosh(k * sqrt(-s) * sim.t)
    return 2m / prod(g.n), lin
end

"""
    spherical_collapse(; n = 64, kwargs...) -> (sim, tmax)

Quokka's `SphericalCollapse`, without its particles: a sphere of radius 0.5 and
density 10 in a box `[-0.6, 0.6]^3`, its edge smoothed by `tanh((0.5 - r) / 0.025)`,
the density floored at `1e-5` outside, pressure 0.1, `gamma = 5/3`, `G = 1`,
reflecting boundaries (so the gravity is isolated), CFL 0.25, to `tmax = 0.05`.
The pressure is negligible (`c_s^2 / (G M / R) ~ 2e-3`), so the sphere falls in
almost freely: its free-fall time `sqrt(3 pi / (32 G rho))` is 0.172, and by
`tmax` the central density has risen by about a quarter.
"""
function spherical_collapse(; n::Integer=64, kwargs...)
    sim = Simulation(; n=(n, n, n), xlo=(-0.6, -0.6, -0.6), xhi=(0.6, 0.6, 0.6),
                     eos=IdealGas(gamma=5 / 3), boundaries=Boundaries(Reflecting()),
                     gravity=SelfGravity(G=1.0), cfl=0.25, kwargs...)
    set_initial_conditions!(sim) do x, y, z
        r = sqrt(x^2 + y^2 + z^2)
        (rho=max(1e-5, 10 * (tanh((0.5 - r) / 0.025) + 1) / 2), p=0.1)
    end
    return sim, 0.05
end
