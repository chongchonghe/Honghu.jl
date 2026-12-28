# Sod, Sedov, Orszag-Tang, Kelvin-Helmholtz and the isothermal atmosphere against the Courant number (CPU):
#   julia --project=test/amdgpu -t 16 notes/cfl-sweep/problems.jl
using Honghu, Printf; const P=Honghu.Problems; const CF=(0.3,0.4,0.6,0.8,0.9)
adv!(s,tm)=(while s.t<tm; step!(s,min(timestep(s),tm-s.t)); end; s)
function go(f,tag); try; f(); catch e; println(tag," FAILED ",first(sprint(showerror,e),150)); end; flush(stdout); end
for c in CF; go("sod $c") do
  s,tm=P.sod_shock_tube(;n=256,cfl=c); adv!(s,tm); g=s.grid; e=0.0; os=0.0
  for (m,i) in enumerate(g.lo[1]:g.hi[1]); x=g.xlo[1]+(m-.5)*g.dx[1]; r=s.U[1,i,g.lo[2],g.lo[3]]
    e+=abs(r-P.sod_exact(x,s.t)[1])/256; os=max(os,r-1); end
  @printf("sod cfl=%.1f steps %d L1rho %.4e overshoot %.2e floors %d\n",c,s.step,e,os,nrepaired(s)) end; end
for (nm,f) in (("sedov64",P.sedov_blast),("OT128",P.orszag_tang),("KH128",P.kelvin_helmholtz)), c in CF
 go("$nm $c") do; n=nm=="sedov64" ? 64 : 128
  s,tm=f(;n,cfl=c); adv!(s,tm); r=s.U[1,Honghu.interior_box(s.grid)...]
  @printf("%s cfl=%.1f steps %d rhomax %.4f rhomin %.4e floors %d finite %s\n",nm,c,s.step,maximum(r),minimum(r),nrepaired(s),all(isfinite,r)) end; end
for c in CF, k in (:PPM,:PLM); go("atm $k $c") do; s,tm=P.isothermal_atmosphere(;n=64,cfl=c,reconstruction=k==:PPM ? PPM() : PLM()); adv!(s,tm)
  println("atm $k cfl=$c steps $(s.step) ",P.atmosphere_errors(s)) end; end
