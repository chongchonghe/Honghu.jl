# Convergence of the linear waves, and whether grid noise grows, against the Courant number (CPU):
#   julia --project=test/amdgpu -t 16 notes/cfl-sweep/stability.jl
using Honghu, Printf, Random; const P=Honghu.Problems
CF=(0.3,0.4,0.6,0.8,0.9)
adv!(s,tm)=(while s.t<tm; step!(s,min(timestep(s),tm-s.t)); end; s)
function go(f,tag); try; f(); catch e; println(tag," FAILED ",first(sprint(showerror,e),150)); end; flush(stdout); end
for mhd in (false,true), amp in (1e-6,), cfl in CF
  tag="wave mhd=$mhd cfl=$cfl"
  go(tag) do
    e=map((16,32)) do n
      s,tm=P.linear_wave(;n,mhd,amplitude=amp,cfl); U0=copy(s.U); B0=mhd ? deepcopy(s.B) : nothing
      adv!(s,tm); P.linear_wave_errors(s,U0,B0).rms/amp end
    @printf("%s err16 %.3e err32 %.3e order %.2f\n",tag,e...,log2(e[1]/e[2])) end
end
# grid noise 1e-6 on uniform flow: does it decay?
for mhd in (false,true), rec in (PPM(),PLM()), M in (0.0,2.0), cfl in CF
  tag="noise mhd=$mhd $(nameof(typeof(rec))) M=$M cfl=$cfl"
  go(tag) do
    rng=Xoshiro(1); s=Simulation(;n=(24,24,24),mhd,cfl,reconstruction=rec,eos=IdealGas(;gamma=5/3),boundaries=Boundaries(Periodic()))
    v=M/sqrt(3); f=(x,y,z)->(rho=1+1e-6*randn(rng),p=0.6*(1+1e-6*randn(rng)),vx=v+1e-6*randn(rng),vy=v,vz=v)
    mhd ? set_initial_conditions!(f,s;vector_potential=(x,y,z)->(0.5z,0.7x,0.6y)) : set_initial_conditions!(f,s)
    q()=(r=[s.U[1,I] for I in CartesianIndices(Honghu.interior_box(s.grid))]; sqrt(sum(abs2,r.-1)/length(r))/1e-6)
    a=q(); for _ in 1:400; step!(s); end; b=q(); for _ in 1:400; step!(s); end
    @printf("%s rms/1e-6: %.2f -> %.3e (400) -> %.3e (800)\n",tag,a,b,q()) end
end
