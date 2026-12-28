# Honghu's remnant at 64^3 stepped with Quokka's time-step rule (CPU):
#   julia --project=test/amdgpu -t 16 notes/cfl-sweep/quokka_rule.jl
using Honghu, Printf
const H = Honghu; P = H.Problems; const TABLE = read_cooling_table()
# Quokka: max(|v| + c), Honghu: max sum_d(|v_d| + c), both over dx, no growth cap
function rates(s)
    g = s.grid; q = 0.0; h = 0.0; cq = 0.0; vq = 0.0
    for I in CartesianIndices(H.interior_box(g))
        i, j, k = Tuple(I); U = s.U
        vx, vy, vz, p = H._velocity_pressure(U[1,i,j,k], U[2,i,j,k], U[3,i,j,k], U[4,i,j,k], U[5,i,j,k], s.eos, nothing, i, j, k)
        c = H.soundspeed(s.eos, U[1,i,j,k], p); v = sqrt(vx^2+vy^2+vz^2)
        if v + c > q; q = v + c; cq = c; vq = v; end
        h = max(h, abs(vx)+abs(vy)+abs(vz)+3c)
    end
    q, h, vq, cq
end
function run(rule, cfl; cap=false, dt0=Inf)
    s, tmax = P.sn_remnant(; n=64, table=TABLE); c = P.sn_center(s); dx = s.grid.dx[1]
    pm = 0.0; last = Inf; rs = Float64[]
    while s.t < tmax
        q, h, v, cs = rates(s); push!(rs, h/q)
        dt = cfl*dx/(rule === :quokka ? q : h)
        s.step == 0 && @printf("  first Courant step %.3e s, v/c at limiting cell %.2f\n", dt, v/cs)
        cap && (dt = min(dt, s.step == 0 ? dt0 : 1.1last)); last = dt
        step!(s, min(dt, tmax - s.t)); pm = max(pm, radial_momentum(s, c))
    end
    @printf("%s cfl=%.2f cap=%s: steps %d, pmax/P %.4f, rate ratio min/mean/max %.2f %.2f %.2f, floors %d finite %s\n", rule, cfl, cap, s.step, pm/P.sn_terminal_momentum(1.0), minimum(rs), sum(rs)/length(rs), maximum(rs), nrepaired(s), all(isfinite, s.U))
end
run(:honghu, 0.3); run(:quokka, 0.3); run(:quokka, 0.3; cap=true, dt0=1e10)
