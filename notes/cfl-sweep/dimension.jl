# Error of the sound wave against the Courant number in 1D, 2D or 3D, by scheme (CPU):
#   julia --project=. -t 4 notes/cfl-sweep/dimension.jl 1|2|3
# The fast1D rows are not a test: that wave does not come back after its period at any Courant number.
using Honghu, Printf; const P=Honghu.Problems
const CF=(0.3,0.4,0.5,0.6,0.7,0.8,0.9); d=ARGS[1]
schemes=(("PPM RK2",(;)),("PLM RK2",(;reconstruction=PLM())),("PPM RK3",(;integrator=SSPRK3())))
cases = d=="1" ? (("sound1D",(32,64,128),(n;k...)->P.linear_wave(;nx=n,ny=1,nz=1,amplitude=1e-6,k...),false),
                  ("fast1D",(32,64,128),(n;k...)->P.linear_wave(;nx=n,ny=1,nz=1,mhd=true,amplitude=1e-6,k...),true)) :
       d=="2" ? (("sound2D",(32,64),(n;k...)->P.linear_wave(;nx=2n,ny=n,nz=1,amplitude=1e-6,k...),false),
                 ("fast2D",(32,64),(n;k...)->P.linear_wave(;nx=2n,ny=n,nz=1,mhd=true,amplitude=1e-6,k...),true)) :
                (("sound3D",(16,32),(n;k...)->P.linear_wave(;n,amplitude=1e-6,k...),false),)
for (nm,ns,f,m) in cases, (sn,kw) in schemes, c in CF
 try
  e=map(ns) do n; s,t=f(n;cfl=c,kw...); U=copy(s.U); B=m ? deepcopy(s.B) : nothing; run!(s;tmax=t,verbose=false); P.linear_wave_errors(s,U,B).rms/1e-6; end
  @printf("%s %s cfl %.1f: %s last order %.2f\n",nm,sn,c,join((@sprintf("%.2e",x) for x in e)," "),log2(e[end-1]/e[end]))
 catch e; println("$nm $sn $c FAILED ",first(sprint(showerror,e),120)); end; flush(stdout)
end
