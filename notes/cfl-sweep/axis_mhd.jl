# As axis.jl, for the fast wave of MHD with a field oblique to the flow, by Mach number (CPU):
#   julia --project=. -t 4 notes/cfl-sweep/axis_mhd.jl
using Honghu, Printf, Random
for M in (0.0,10.0,30.0,100.0), c in (0.4,0.9)
  rng=Xoshiro(1)
  s=Simulation(;n=(64,8,8),xhi=(1.0,0.125,0.125),cfl=c,mhd=true,eos=IdealGas(gamma=5/3),boundaries=Boundaries(Periodic()))
  set_initial_conditions!(s) do x,y,z; a=1e-6*(sinpi(2x)+0.1*(2rand(rng)-1)); (rho=1+a,vx=M+a,p=0.6*(1+5/3*a),bx=0.5,by=0.7,bz=0.2); end
  d()=maximum(abs,view(s.U,1,Honghu.interior_box(s.grid)...).-1)/1e-6; a=d(); m=a
  for i in 1:1000; step!(s); i%50==0 && (m=max(m,d())); end
  @printf("MHD M=%5.1f cfl %.1f start %.2f max %.3e end %.3e\n",M,c,a,m,d()); flush(stdout)
end
