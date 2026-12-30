# The supernova remnant at 64^3 against the Courant number, at six densities. On the GPU:
#   julia --project=test/amdgpu -t 8 notes/cfl-sweep/remnant.jl [--backend=auto|cpu|amdgpu|cuda]
include(joinpath(@__DIR__, "..", "..", "test", "amdgpu", "common.jl"))
const P = Honghu.Problems
const TABLE = read_cooling_table()
for nH in (0.1, 1.0, 2.5, 6.3, 10.0, 100.0), cfl in (0.3, 0.4, 0.6, 0.8, 0.9)
    try
        host, tmax = P.sn_remnant(; n=64, n_H=nH, table=TABLE, cfl, BUILD_KW...)
        c = P.sn_center(host)
        s = device_sim(() -> host)
        pmax = radial_momentum(s, c)
        while s.t < tmax
            step!(s, min(timestep(s), tmax - s.t))
            pmax = max(pmax, radial_momentum(s, c))
        end
        @printf("SN nH=%5.1f cfl=%.1f steps %4d p/P %.4f floors %6d (%.1e of updates) finite %s\n", nH, cfl,
                s.step, pmax / P.sn_terminal_momentum(nH), nrepaired(s), nrepaired(s) / (64^3 * s.step),
                finite_state(s))
    catch e
        println("SN nH=$nH cfl=$cfl FAILED ", first(sprint(showerror, e), 150))
    end
    flush(stdout)
end
