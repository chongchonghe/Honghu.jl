using Honghu
bad = 0
for trial in 1:parse(Int, get(ARGS, 1, "5"))
    for integ in (ForwardEuler(), SSPRK2())
        s = Simulation(n=(8, 1, 1), mhd=true, boris=GlobalBoris(0.01), reconstruction=PCM(), riemann=HLLMHD(),
                       integrator=integ, boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=1e-12, p=0.001, bx=1.0, vx=0.001), s)
        step!(s)
        ok = all(isapprox.(field(s, :vx)[1], 0.001; rtol=1e-12)) && nrepaired(s) == 0
        ok || (global bad += 1; println("uniform FAIL trial $trial $integ: ", field(s, :vx)[1][1:3], " nrep=", nrepaired(s)))
    end
    for riemann in (HLLD(), HLLMHD(), LLFMHD())
        sim = Simulation(n=(64, 1, 1), mhd=true, boris=AdaptiveBoris(3.0), riemann=riemann,
                         boundaries=Boundaries(Periodic()))
        set_initial_conditions!((x, y, z) -> (rho=0.25 < x < 0.75 ? 1e-4 : 1.0, p=0.1, vx=0.7, vy=0.2,
                                              bx=0.8, by=0.6), sim)
        for _ in 1:50; step!(sim); end
        e = maximum(abs, field(sim, :vx)[1] .- 0.7)
        e < 1e-11 || (global bad += 1; println("contact FAIL trial $trial $riemann: ", e))
    end
end
println("Julia $VERSION threads=$(Threads.nthreads()) failures=$bad")
