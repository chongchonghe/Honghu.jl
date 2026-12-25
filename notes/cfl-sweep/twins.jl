# Whether a perturbation of 1e-12 grows in shocked 3D flow, by scheme and Courant number (CPU):
# two runs of one blast at 32^3, one with that noise in its density, compared at fixed times.
#   julia --project=. -t 4 notes/cfl-sweep/twins.jl sedov|cooling
# `sedov` is the blast in cold gas without cooling; `cooling` the remnant with a power-law
# cooling of test/amdgpu/cooling_gpu.jl. asym is the largest difference of the density from
# its mirror image x <-> y in the unperturbed run, over the largest density.
using Honghu, Printf; const P=Honghu.Problems; const C=Honghu.CGS
cool=ARGS[1]=="cooling"
function mk(c,noise;kw...)
  if cool
    h=128C.parsec; rho=C.m_u/Honghu._SN_X_H; p=rho*C.k_B*P.sn_ambient_temperature(1.0)/C.m_u
    s=Simulation(;n=32,xlo=-h,xhi=h,eos=IdealGas(;gamma=5/3,cv=cv_from_mu(1.0,5/3)),cooling=Cooling(PowerLawCooling(;Lambda0=1e-22,T0=1e6,alpha=0.5)),
      boundaries=Boundaries(Periodic()),floors=Floors(rho=1e-30,pressure=1e-20),cfl=c,kw...)
    r0=3s.grid.dx[1]; q=(2/3)*1e51/(4pi/3*r0^3)
    set_initial_conditions!((x,y,z)->(rho=rho,p=x^2+y^2+z^2<r0^2 ? q : p),s); T=(1e14,2e14,4e14,8e14)
  else
    s=Simulation(;n=32,xlo=-0.5,xhi=0.5,eos=IdealGas(gamma=5/3),boundaries=Boundaries(Periodic()),cfl=c,kw...)
    r0=3s.grid.dx[1]; q=(2/3)/(4pi/3*r0^3)
    set_initial_conditions!((x,y,z)->(rho=1.0,p=x^2+y^2+z^2<r0^2 ? q : 1e-5),s); T=(0.02,0.05,0.1,0.3)
  end
  b=Honghu.interior_box(s.grid); r=view(s.U,1,b...)
  for (i,I) in enumerate(CartesianIndices(r)); r[I]*=1+noise*sin(12.9898i); end
  s,T
end
for (nm,kw) in (("PPM RK2",(;)),("PPM RK3",(;integrator=SSPRK3())),("PLM RK2",(;reconstruction=PLM()))), c in (0.4,0.6,0.7,0.8,0.9)
  a,T=mk(c,0.0;kw...); b,_=mk(c,1e-12;kw...); o=String[]
  for t in T
    for s in (a,b); while s.t<t*(1-1e-12); step!(s,min(timestep(s),t-s.t)); end; end
    ra=view(a.U,1,Honghu.interior_box(a.grid)...); rb=view(b.U,1,Honghu.interior_box(b.grid)...); m=maximum(ra)
    push!(o,@sprintf("%.0e",maximum(abs,ra.-rb)/m)*"/"*@sprintf("%.0e",maximum(abs,ra.-permutedims(ra,(2,1,3)))/m))
  end
  @printf("%s %s cfl %.1f twin/asym: %s steps %d repairs %d\n",ARGS[1],nm,c,join(o,"  "),a.step,nrepaired(a)); flush(stdout)
end
