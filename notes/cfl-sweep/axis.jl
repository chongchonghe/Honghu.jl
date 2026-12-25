# Whether a small wave with noise grows over 1000 steps in gas moving along x, in 1D and 3D (CPU):
#   julia --project=. -t 8 notes/cfl-sweep/axis.jl a|b|c
using Honghu, Printf, Random
part=ARGS[1]
# sound wave along x (amplitude 1e-6) + transverse-uniform noise, gas moving along x at Mach M
for M in (part=="a" ? (0.0,3.0) : part=="b" ? (10.0,) : (30.0,100.0)), (nm,kw) in (("PPM RK2",(;)),("PLM RK2",(;reconstruction=PLM())),("PPM RK3",(;integrator=SSPRK3()))), c in (0.3,0.6,0.9), dims in (1,3)
  rng=Xoshiro(1); n=dims==1 ? (64,1,1) : (64,8,8)
  s=Simulation(;n,xhi=(1.0,n[2]/64,n[3]/64),cfl=c,eos=IdealGas(;gamma=5/3),boundaries=Boundaries(Periodic()),kw...)
  set_initial_conditions!((x,y,z)->(rho=1+1e-6*(sinpi(2x)+0.1randn(rng)),p=0.6*(1+1e-6*sinpi(2x)*5/3),vx=M+1e-6*sinpi(2x)),s)
  q()=(ir=Honghu.interior_box(s.grid); r=s.U[1,ir...]; sqrt(sum(abs2,r.-sum(r)/length(r))/length(r))/1e-6)
  a=q(); m=a; for i in 1:1000; step!(s); i%50==0 && (m=max(m,q())); end
  @printf("%dD M=%4.1f %s cfl %.1f: start %.2f max %.3e end %.3e %s\n",dims,M,nm,c,a,m,q(),m>3a ? "GROWS" : ""); flush(stdout)
end
