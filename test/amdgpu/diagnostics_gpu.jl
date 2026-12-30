#!/usr/bin/env julia
#
# Output, diagnostics and initial conditions of a simulation on a GPU, or on the CPU:
# everything that reads or sets the state besides a step. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/diagnostics_gpu.jl [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, whose arrays are the
# host's, so that only a GPU shows an array indexed element by element.
#
# Each simulation is stepped a few times on the host and then copied to the device, so that
# both hold the same state to the bit, and is read on both:
#   - every `field`, `primitives` and `conserved_totals`, over the scale of each;
#   - the files of `write_vtk`, `write_line`, `write_particles` and `save_checkpoint`, byte
#     for byte;
#   - the state after `set_initial_conditions!`, `load_checkpoint!` and `load_quokka!` on the
#     device;
#   - the files of `run!` with `outdir`;
#   - the measures of the built-in problems that read the state themselves.
# The cases are a gas with a table (`TabulatedEOS`), an MHD box with everything a file can
# hold (a Boris correction, scalars, gravity, particles, driving), three groups of
# radiation, the D-type front with its chemistry, the Bonnor-Ebert sphere,
# whose boundary reads a table on the device, a single cell, and gas at the pressure floor in
# three precisions. The last three are stepped too. There is no throughput run: no case here measures the speed of a step.

include(joinpath(@__DIR__, "common.jl"))

# A sum in the device's order, and the device's own `exp` and `log`, differ from the host's
# in the last bits; everything else is the same arithmetic. 1e-10 is the project's margin.
const TOL = 1e-10
const TEST = "diagnostics"
const P = Honghu.Problems
disallow_scalar()

init_all(x, y, z) = (rho=1 + 0.3sinpi(2x), vx=0.2, vy=-0.1sinpi(2z), p=1 + 0.2sinpi(2y),
                     bx=1.0, by=0.3, X=(x, 1 - x))
function everything(; outdir=nothing)
    sim = Simulation(; n=(16, 16, 16), mhd=true, boris=AdaptiveBoris(1.0), nscalars=2,
                     boundaries=Boundaries(Periodic()), gravity=SelfGravity(G=1.0),
                     particles=(Gravitating(),), flush_subnormals=false,
                     turbulence=TurbulentDriving(velocity_dispersion=0.3))
    set_initial_conditions!(init_all, sim)
    add_particles!(sim, :gravitating; x=[0.3, 0.7], y=[0.4, 0.2], z=[0.5, 0.6], mass=0.1, vx=0.1)
    return sim
end
const TABLE = read_cooling_table()
function table_gas()
    pc = Honghu.CGS.parsec
    sim = Simulation(; n=(16, 12, 8), xhi=(pc, pc, pc), eos=TabulatedEOS(TABLE), flush_subnormals=false)
    set_initial_conditions!((x, y, z) -> (rho=1e-24 * (1 + x / pc), T=1e3 * (1 + y / pc)), sim)
    return sim
end

# Three groups of radiation, for every field and file they add; and the D-type front, whose
# temperature goes through its chemical network.
init_groups(x, y, z) = (rho=1 + 0.3sinpi(2x), vx=0.2, p=1 + 0.2sinpi(2y), Erad=1 + 0.5sinpi(2z), Fx=0.3)
function groups()
    rad = RadiationPhysics(; c=20.0, chat=5.0, a_rad=1.0, groups=RadiationGroups(0.1, 20.0, 3),
                           opacity=ConstantOpacity(3.0), chat_limiter=StabilityBound(), beta_order=1)
    sim = Simulation(; n=(16, 12, 8), radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.5),
                     boundaries=Boundaries(Periodic()), flush_subnormals=false)
    set_initial_conditions!(init_groups, sim)
    return sim
end
dtype() = P.dtype_front(; n=8, flush_subnormals=false)[1]

# --- the reads ---------------------------------------------------------------
flat(x) = Float64.(vec(collect(Iterators.flatten(x))))
# a momentum that is round-off has no scale of its own: the totals share the largest one
totals(s) = (c = conserved_totals(s); vcat(c.mass, flat(c.momentum), c.energy_gas, c.energy_rad, flat(c.scalars)))

function files(sim, dir)
    write_vtk(sim, joinpath(dir, "s"))
    write_line(sim, joinpath(dir, "line.txt"))
    write_particles(sim, joinpath(dir, "p"))
    save_checkpoint(sim, joinpath(dir, "c"))
    return Dict(f => read(joinpath(dir, f)) for f in readdir(dir))
end

function reads(name, mk; exact_files=true)
    host = mk()
    foreach(_ -> step!(host), 1:3)
    dev = Honghu.on_backend(host, DEVICE)
    U0 = copy(host.U)
    w, same = reldiff(totals(dev), totals(host)), true
    for (what, f) in ((v => (s -> field(s, v)[1]) for v in available_fields(host))...,
                      :primitives => primitives)
        a, b = f(dev), f(host)
        a isa Array || error("$name: $what of a device simulation is a $(typeof(a)), not a host Array")
        w = max(w, reldiff(a, b))
        same &= a == b
    end
    fa, fb = mktempdir(d -> files(dev, d)), mktempdir(d -> files(host, d))
    keys(fa) == keys(fb) || error("$name: the files differ: $(keys(fa)) and $(keys(fb))")
    differ = [k for k in keys(fb) if fa[k] != fb[k]]
    # a table's `exp` is the device's in the derived fields, never in the state of a checkpoint
    allowed = exact_files ? String[] : ["s.vti", "line.txt"]
    issubset(differ, allowed) || (w = Inf)
    host_sim(dev).U == U0 || (w = Inf)               # a read changes nothing
    @printf("%s: fields, totals and %d files: max diff / scale %.2e, files that differ: %s\n",
            name, length(fb), w, isempty(differ) ? "none" : join(differ, ", "))
    return record_agreement!(TEST, name, "reads and files", 3, same && isempty(differ), w, TOL)
end

# --- the writes --------------------------------------------------------------
function particle_diff(a, b)
    w = 0.0
    for k in keys(b.particles), c in Honghu.components(b.particles[k])
        w = max(w, reldiff(getproperty(a.particles[k], c), getproperty(b.particles[k], c)))
    end
    return w
end

function sets(name, mk, init)
    a, b = mk(), mk()
    foreach(_ -> step!(a), 1:3)
    dev = Honghu.on_backend(mk(), DEVICE)
    # a checkpoint of the stepped host simulation, loaded on the device
    mktempdir() do dir
        load_checkpoint!(dev, save_checkpoint(a, joinpath(dir, "c")))
    end
    h = host_sim(dev)
    w, same = state_diff(h, a)
    w = max(w, particle_diff(h, a))
    dev.t == a.t && dev.step == a.step || (w = Inf)
    # The run goes on as the one that wrote the file, which also checks what the state does
    # not show: the driver's sequence, and its pattern on the device.
    foreach(_ -> (step!(a); step!(dev)), 1:3)
    h = host_sim(dev)
    w1, same1 = state_diff(h, a)
    w1 = max(w1, particle_diff(h, a))
    a.turbulence === nothing || h.turbulence.step == a.turbulence.step || (w1 = Inf)
    # the initial state again, over the loaded one
    set_initial_conditions!(init, dev)
    w2, same2 = state_diff(host_sim(dev), b)
    @printf("%s: load_checkpoint! %.2e, after 3 more steps %.2e, set_initial_conditions! %.2e\n",
            name, w, w1, w2)
    return record_agreement!(TEST, name, "checkpoint and initial conditions", 6,
                             same && same1 && same2, max(w, w1, w2), TOL)
end

# A Quokka plotfile, loaded on the device and on the host, with a density floor that some of its
# cells are below, so that the floors on the device show too.
function quokka()
    s = read_quokka(joinpath(@__DIR__, "..", "data", "quokka", "mini", "plt0000002"))
    rho = sum(extrema(s.U[1, :, :, :])) / 2
    mk() = Simulation(; n=s.n, xlo=s.xlo, xhi=s.xhi, nscalars=s.nscalars, eos=IdealGas(gamma=s.gamma),
                      floors=Floors(; rho),
                      boundaries=Boundaries(Periodic()), flush_subnormals=false)
    a, dev = load_quokka!(mk(), s), load_quokka!(Honghu.on_backend(mk(), DEVICE), s)
    w, same = state_diff(host_sim(dev), a)
    dev.t == a.t == s.t && dev.step == a.step == s.step && nrepaired(dev) == nrepaired(a) > 0 || (w = Inf)
    foreach(_ -> (step!(a); step!(dev)), 1:3)
    w1, same1 = state_diff(host_sim(dev), a)
    # the entropy of `DualEnergy`, for gas whose energy is nearly all kinetic
    s.U[2, :, :, :] .= 1e7 .* s.U[1, :, :, :]
    s.U[3:4, :, :, :] .= 0
    s.U[5, :, :, :] .= s.U[1, :, :, :] .* 5e13 .+ s.eint
    cold() = Simulation(; n=s.n, xlo=s.xlo, xhi=s.xhi, nscalars=s.nscalars, dual_energy=DualEnergy(),
                        eos=IdealGas(gamma=s.gamma),
                        boundaries=Boundaries(Periodic()), flush_subnormals=false)
    ca, cdev = load_quokka!(cold(), s), load_quokka!(Honghu.on_backend(cold(), DEVICE), s)
    w2, same2 = state_diff(host_sim(cdev), ca)
    # `TOL` of an energy that is nearly all kinetic is far above the internal energy, so the total
    # energy must be equal: the host computes it, no cell is at a floor, and the device has a copy.
    box = Honghu.interior_box(ca.grid)
    exact = any(>(0), ca.hw.dual.K) && Array(cdev.U)[5, box...] == ca.U[5, box...]
    w, same = exact ? max(w, w2) : Inf, same && same2
    @printf("load_quokka! %.2e, after 3 more steps %.2e\n", w, w1)
    return record_agreement!(TEST, "8x4x4", "load_quokka!", 3, same && same1, max(w, w1), TOL)
end

# `run!` writes the same number of snapshots, and the last holds the device's own state.
function run_output()
    ok = mktempdir() do dir
        dev = Honghu.on_backend(everything(), DEVICE)
        run!(dev; tmax=0.02, dtout=0.01, outdir=dir, verbose=false)
        # but for the count of snapshots written, which `run!` has raised since
        last = write_vtk(host_sim(dev), joinpath(dir, "again"))
        length(filter(endswith(".vti"), readdir(dir))) == 4 &&
            length(filter(endswith(".txt"), readdir(dir))) == 3 &&
            Honghu._same_snapshot(joinpath(dir, "data_00002.vti"), last)
    end
    println("run! with outdir: ", ok ? "the files of the host copy" : "WRONG FILES")
    return record_agreement!(TEST, "16^3", "run! with outdir", 0, ok, ok ? 0.0 : Inf, TOL)
end

# --- the steps no other script takes -------------------------------------------
function single_cell(; kw...)
    sim = Simulation(; n=(1, 1, 1), boundaries=Boundaries(Periodic()), flush_subnormals=false, kw...)
    field = haskey(kw, :mhd) ? (bx=0.1, by=0.2, bz=0.3) : (;)
    set_initial_conditions!((x, y, z) -> (; rho=1.0, vx=0.3, p=1.0, field...), sim)
    return sim
end
function single_cell_steps(name; kw...)
    a, dev = single_cell(; kw...), Honghu.on_backend(single_cell(; kw...), DEVICE)
    foreach(_ -> (step!(a, 0.1); step!(dev, 0.1)), 1:3)      # no direction bounds its step
    w, same = state_diff(host_sim(dev), a)
    @printf("1^3 %s: identical %s, max diff / scale %.2e\n", name, same, w)
    return record_agreement!(TEST, "1^3", name, 3, same, w, TOL)
end
heat = CellSource((u, x, y, z, t, dt, order) -> (u[1], u[2], u[3], u[4], u[5] + 0.1dt))

# Gas at the pressure floor in fast motion, whose internal energy is below the round-off of its
# kinetic energy: moved either way it reads no pressure below zero, and has a time step. An
# NVIDIA GPU rounds the kinetic energy otherwise than the CPU that floored it, where it fuses
# multiply-adds: so it does here, as in a user's run.
function floored(name; kw...)
    FUSE[] = ON_CUDA
    try
        return _floored(name; kw...)
    finally
        FUSE[] = FUSED
    end
end
function _floored(name; kw...)
    s = Simulation(; n=(4096, 1, 1), boundaries=Boundaries(Periodic()), flush_subnormals=false, kw...)
    set_initial_conditions!((x, y, z) -> (rho=1 + 0.3x, vx=1 + x, vy=0.3, p=1e-20), s)
    admissible(q) = minimum(primitives(q)[5, :, 1, 1]) >= 0
    dev = Honghu.on_backend(s, DEVICE)
    ok = admissible(dev)
    ok && step!(dev)                # throws where there is no time step
    ok = ok && admissible(dev) && admissible(host_sim(dev)) && isfinite(timestep(host_sim(dev)))
    println("4096 $name: gas at the floor ", ok ? "stays admissible" : "READS A NEGATIVE PRESSURE")
    return record_agreement!(TEST, "4096", name, 1, ok, ok ? 0.0 : Inf, TOL)
end

# --- the measures and the driver of the built-in problems ------------------------
# An equation of state that reads a table for its pressure, as a user's may: the fields
# computed on the host need its table there.
struct TableGas{V} <: Honghu.AbstractEOS
    gamma::V
end
Honghu._map_tables(f, e::TableGas) = TableGas(f(e.gamma))
@inline Honghu.adiabatic_index(e::TableGas) = @inbounds e.gamma[1]
@inline Honghu.pressure(e::TableGas, rho, eint) = (Honghu.adiabatic_index(e) - 1) * eint
@inline Honghu.internal_energy(e::TableGas, rho, p) = p / (Honghu.adiabatic_index(e) - 1)
@inline Honghu.soundspeed(e::TableGas, rho, p) = sqrt(Honghu.adiabatic_index(e) * p / rho)
@inline Honghu.temperature(e::TableGas, rho, eint) = eint / rho
@inline Honghu.eint_from_temperature(e::TableGas, rho, T) = rho * T

function measures()
    kw = (; flush_subnormals=false)
    gas = Simulation(; n=(16, 8, 1), eos=TableGas([1.4]), kw...)
    set_initial_conditions!((x, y, z) -> (rho=1 + x, vx=0.3, p=1 + y), gas)
    wave = P.linear_wave(; n=8, mhd=true, kw...)[1]
    U0, B0 = copy(wave.U), deepcopy(wave.B)
    cool, tcool = P.power_law_cooling(; kw...)
    w = 0.0
    for (sim, f) in ((gas, s -> field(s, :mach)[1]), (gas, s -> field(s, :internal_energy)[1]),
                     (wave, s -> P.linear_wave_errors(s, U0, B0)),
                     # at t = 0 the exact temperature would not depend on the density read
                     (cool, s -> P.power_law_cooling_exact(s, tcool / 2)),
                     (P.binary_orbit(; n=16, kw...)[1], P.binary_state),
                     (dtype(), P.ionized_radius), (groups(), radiation_temperature),
                     (P.radhydro_pulse_dyn(; n=32, kw...)[1], P.total_erad))
        step!(sim)
        w = max(w, reldiff(flat(f(Honghu.on_backend(sim, DEVICE))), flat(f(sim))))
    end
    # The driver and the sponge of `stratified_layer` write the state after each step. The
    # wave does not reach the sponge in so few: gas moving there gives it something to damp.
    a, _, after! = P.stratified_layer(; n=120, boris=AdaptiveBoris(2.0), kw...)
    top = (a.grid.hi[1]-11):a.grid.hi[1]
    rho = a.U[1, top, 1, 1]
    a.U[2, top, 1, 1] .= 0.05 .* rho
    a.U[3, top, 1, 1] .= 0.07 .* rho
    a.U[4, top, 1, 1] .= 0.1 .* rho
    a.U[5, top, 1, 1] .+= (0.05^2 + 0.07^2 + 0.1^2) / 2 .* rho
    dev = Honghu.on_backend(a, DEVICE)
    for s in (a, dev), _ in 1:10
        step!(s)
        after!(s)
    end
    w = max(w, state_diff(host_sim(dev), a)[1])
    all(q -> any(!iszero, view(a.U, q, :, :, :)), 2:4) && any(!iszero, a.B[2]) && any(!iszero, a.B[3]) ||
        error("the layer has a component at rest, which would compare zero with zero")
    @printf("measures and driver of the built-in problems: max diff / scale %.2e\n", w)
    return record_agreement!(TEST, "problems", "measures and driver", 10, w == 0, w, TOL)
end

sphere() = P.bonnor_ebert(; n=16, gravity=SelfGravity(G=1.0, reltol=1e-12, abstol=0.0, solver=:multigrid), flush_subnormals=false)[1]

agrees = all((reads("16x12x8 table", table_gas; exact_files=false),
              reads("16^3 everything", everything),
              reads("16x12x8 3 groups", groups),
              reads("8^3 D-type front", dtype),
              sets("16^3 everything", everything, init_all),
              sets("16x12x8 3 groups", groups, init_groups),
              quokka(),
              run_output(),
              measures(),
              single_cell_steps("hydro, heated"; strang_sources=heat),
              single_cell_steps("MHD"; mhd=true),
              floored("floored gas"),
              floored("floored gas, Float32"; T=Float32),
              floored("floored gas, Float32 sweeps"; flux_precision=Float32),
              agreement(TEST, "16^3", "PLM HLLC SSPRK2 Bonnor-Ebert", sphere; tol=TOL,
                        nsteps=agreement_steps(100))))
finish(agrees, true, 0)     # no throughput run, so no state of one to be finite
