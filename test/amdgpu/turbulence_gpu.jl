#!/usr/bin/env julia
#
# Turbulence driving on an AMD GPU, or on the CPU: Quokka's driven box, whole steps on the
# device path against `CPUThreads`, then the throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/turbulence_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu] [--json=PATH]
#
# On a GPU, ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# The box is `turbulent_box`: gas of density 1 and sound speed 1 at rest in a periodic unit
# box, stirred by `TurbulentDriving` with Quokka's parameters (a paraboloid spectrum
# between k = 2 and 3, the natural mix, the amplitude adjusted towards a dispersion of
# 0.2); PPM, HLLC, SSP-RK2. `on_backend` moves the cached acceleration field, the mode
# tables and the coefficients to the device; the OU process runs on the host, and its
# coefficients are copied over at each new pattern. The pattern and the kick are cell
# kernels, and the dispersion and the mean the kick removes are device reductions, summed
# in the device's order. Three cases run NAGREE steps (500 on the GPU, 100 on the CPU) on
# `CPUThreads` and on the device, each taking its own time step, with 100 patterns per
# turnover so that the run sees several: the box at 32^3; at 32^3 compressive driving at
# Mach 2, its amplitude adjusted from the mass-weighted dispersion, at a Courant number of
# 0.4, with which the run ends before its flow grows round-off past any tolerance; and at 32x24x16 with a
# magnetic field (PLM, HLLD) and the adaptive Boris correction. The states (and the face
# field) are compared variable by variable, the largest difference over the largest
# `|value|` of that variable, and the patterns and amplitudes must be the same; the script
# exits non-zero past `TOL`. Then the box at `n^3` (default 256 on the GPU, 64 on the CPU)
# is stepped `steps` times (default 500 on the GPU, 100 on the CPU) after two warm-up
# steps, the throughput printed in million cell updates per second (the state must still
# be finite), and a source call and a pattern evaluation timed alone; then the same box
# without driving, so that the two throughput records give the driving's share of a step.

include(joinpath(@__DIR__, "common.jl"))

n = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=256, cpu=64)
nsteps = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : throughput_steps()
# The agreement asked of the device: the pattern and the kick are the CPU's arithmetic per
# cell, but the dispersion and the mean acceleration the kick removes are sums in the
# device's order, which differ from the CPU's in the last bits, and the flow is turbulent,
# which grows a difference. 1e-10 of each variable's scale is the project's margin.
const TOL = 1e-10
const TEST = "turbulence"

const P = Honghu.Problems
# no flush of subnormals: a GPU does not flush them, and the CPU reference must not either
box(nn; kw...) = P.turbulent_box(; n=nn, flush_subnormals=false, kw...)[1]
function box_mhd()
    sim = Simulation(; n=(32, 24, 16), xhi=(1.0, 0.75, 0.5), eos=IdealGas(gamma=1.001), mhd=true,
                     boris=AdaptiveBoris(2.0), reconstruction=PLM(), riemann=HLLD(),
                     boundaries=Boundaries(Periodic()), flush_subnormals=false,
                     turbulence=TurbulentDriving(velocity_dispersion=0.5, wavenumbers=(2, 3),
                                                 updates_per_turnover=100))
    set_initial_conditions!((x, y, z) -> (rho=1.0, p=1 / 1.001, bx=0.5), sim)
    return sim
end

schemename(s) = join((nameof(typeof(x)) for x in (s.reconstruction, s.riemann, s.integrator)), " ") *
                (Honghu.has_mhd(s) ? " MHD" : "") *
                (s.turbulence === nothing ? " no driving" :
                 @sprintf(" driven, Mach %g, weight %g, %s", s.turbulence.params.velocity_dispersion,
                          s.turbulence.params.solenoidal_weight, s.turbulence.params.dispersion_weighting))

# --- agreement ---------------------------------------------------------------
function turb_agreement(grid, mk)
    cpu, dev, _, _ = run_pair(mk)
    host = host_sim(dev)
    w, same = state_diff(host, cpu)
    patterns = dev.turbulence.step == cpu.turbulence.step
    da = maximum(abs.(dev.turbulence.amplitude ./ cpu.turbulence.amplitude .- 1))
    scheme = schemename(cpu)
    @printf("%s %s, %d steps: identical %s, max diff / scale %.2e, %d patterns (equal %s), amplitude rel diff %.1e, t = %.6e vs %.6e\n",
            grid, scheme, NAGREE, same, w, cpu.turbulence.step, patterns, da,
            dev.t, cpu.t)
    return record_agreement!(TEST, grid, scheme, NAGREE, same, w, TOL; patterns_equal=patterns,
                             amplitude_rel_diff=da) && patterns
end

# Supersonic turbulence is chaotic, and grows round-off whatever runs it. At the default
# Courant number of 0.9, 500 steps of the Mach 2 box reach t = 1.13, where a CPU run whose
# energy was changed by one unit of round-off after its first step differs from the
# unchanged run by 4e-5: no device could agree to 1e-10. At 0.4 they end at t = 0.62, where
# that same change has grown to 4.0e-13, and the difference of an MI210 from the CPU is 5.3e-13.
agrees = all((turb_agreement("32^3", () -> box(32; updates_per_turnover=100)),
               turb_agreement("32^3", () -> box(32; velocity_dispersion=2.0, solenoidal_weight=0.0,
                                                 dispersion_weighting=:mass, updates_per_turnover=100,
                                                 cfl=0.4)),
               turb_agreement("32x24x16", box_mhd)))

# --- throughput --------------------------------------------------------------
# The box at n^3 with its driving, then the same gas without it. Each run takes its own
# time steps; the throughput is per cell update, so the two need not step alike.
function turb_throughput(; driven)
    mk = if driven
        () -> box(n; BUILD_KW...)
    else
        function ()
            s = Simulation(; n=(n, n, n), eos=IdealGas(gamma=1.001), boundaries=Boundaries(Periodic()),
                           flush_subnormals=false, BUILD_KW...)
            # a smooth flow of the driven box's speed keeps the sweep's work the same
            set_initial_conditions!((x, y, z) -> (rho=1.0, vx=0.2sinpi(2y), vy=0.2sinpi(2z),
                                                  vz=0.2sinpi(2x), p=1 / 1.001), s)
            s
        end
    end
    dev = device_sim(mk)
    scheme = schemename(dev)
    t = timed_steps!(dev, nsteps)
    finite = finite_state(dev)
    mzcps = n^3 * nsteps / t / 1e6
    @printf("%d^3 %s, %d steps: %.4f s per step, %.1f Mzcps, floors %d, finite %s, t = %.6e\n",
            n, scheme, nsteps, t / nsteps, mzcps, nrepaired(dev), finite, dev.t)
    ts = tp = nothing
    if driven
        d = dev.turbulence
        @printf("  %d modes, %d patterns, dispersion %.4f\n", length(d.modes), d.step,
                sqrt(sum(abs2, velocity_dispersion(dev))))
        ncall = 100
        call() = turbulence_step!(dev, dev.t, dev.dt / 2)
        pattern() = (d.valid = false; turbulence_step!(dev, dev.t, 0.0))
        call()
        pattern()
        synchronize()
        ts = @elapsed (for _ in 1:ncall; call(); end; synchronize())
        tp = @elapsed (for _ in 1:10; pattern(); end; synchronize())
        ts /= ncall
        tp = tp / 10 - ts
        finite &= finite_state(dev)
        @printf("  a source call: %.5f s (%.1f Mcell/s); a pattern evaluation: %.5f s (%.1f Mcell/s)\n",
                ts, n^3 / ts / 1e6, tp, n^3 / tp / 1e6)
    end
    record!(; test=TEST, kind="throughput", grid="$(n)^3", scheme, steps=nsteps, mzcps,
            s_per_step=t / nsteps, floors=nrepaired(dev), finite, source_s_per_call=ts,
            pattern_s=tp)
    dev = nothing
    GC.gc()
    return (; mzcps, finite)
end

with = turb_throughput(; driven=true)
without = turb_throughput(; driven=false)
@printf("driving costs %.1f%% of a step at %d^3: %.1f Mzcps with it, %.1f without\n",
        100 * (1 - with.mzcps / without.mzcps), n, with.mzcps, without.mzcps)
finish(agrees, with.finite && without.finite, nsteps)
