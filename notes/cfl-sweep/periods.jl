# Whether the default scheme's error on AthenaK's 3D wave stays bounded over many periods at a
# given Courant number, and the largest deviation of a cell, over the amplitude (CPU):
#   julia --project=. -t 4 notes/cfl-sweep/periods.jl hydro|mhd n periods [amplitude]
using Honghu, Printf; const P=Honghu.Problems
m=ARGS[1]=="mhd"; n=parse(Int,ARGS[2]); np=parse(Int,ARGS[3]); A=length(ARGS)>3 ? parse(Float64,ARGS[4]) : 1e-6
for (nm,kw) in (("PPM RK2",(;)),("PPM RK3",(;integrator=SSPRK3())),("PLM RK2",(;reconstruction=PLM()))), c in (nm=="PPM RK2" ? (0.4,0.6,0.9) : (0.9,))
 s,T=P.linear_wave(;n,mhd=m,amplitude=A,cfl=c,kw...); U=copy(s.U); B=m ? deepcopy(s.B) : nothing
 e=Float64[]; d=Float64[]
 for i in 1:np; run!(s;tmax=i*T,verbose=false); push!(e,P.linear_wave_errors(s,U,B).rms/A); push!(d,maximum(abs,view(s.U,1,Honghu.interior_box(s.grid)...).-1)/A); end
 @printf("%s n=%d %s cfl %.1f: error %s | max|drho|/A %s repairs %d\n",ARGS[1],n,nm,c,join((@sprintf("%.2e",x) for x in e)," "),join((@sprintf("%.2f",x) for x in d)," "),nrepaired(s)); flush(stdout)
end
