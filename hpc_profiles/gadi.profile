# Honghu on the GPUs of NCI Gadi (queues dgxa100: A100, gpuhopper: H200). Source it from bash,
# on a login node or in a job:
#
#   source hpc_profiles/gadi.profile
#   julia --project=test/gpu -t 8 test/amdgpu/physics_cost.jl
#
# No module is needed: CUDA.jl brings its own toolkit and takes only NVIDIA's driver from the
# node, and Gadi's newest Julia module (1.11) is older than Honghu supports. A cuda module puts
# another toolkit's libraries on LD_LIBRARY_PATH, so load one only for `nsys` and `ncu`.
#
# Once, on a login node, since compute nodes have no internet:
#
#   source hpc_profiles/gadi.profile
#   mkdir -p "$HONGHU_JULIA"
#   curl -fsSL https://install.julialang.org | sh -s -- --yes --path "$HONGHU_JULIA/juliaup" \
#       --add-to-path=no --default-channel=1.13
#   export JULIA_PKG_OFFLINE=false
#   JULIA_PKG_PRECOMPILE_AUTO=0 julia --project=test/gpu -e 'using Pkg; Pkg.instantiate()'
#   julia --project=test/gpu -e 'Base.require(Base.PkgId(Base.UUID("856f044c-d86e-5d09-b602-aeab76dc8ba7"), "MKL_jll"))'
#
# (the last because MKL, a dependency of LinearSolve, is downloaded when it is first loaded),
# and then compile everything in a CPU job, not on the login node, where that takes over an hour:
#
#   qsub -P $PROJECT -q express -l ncpus=24,mem=96GB,walltime=00:40:00,jobfs=20GB,wd \
#        -l storage=gdata/$PROJECT+scratch/$PROJECT -j oe -- /bin/bash -c \
#        'source hpc_profiles/gadi.profile; julia --project=test/gpu -e "using Pkg; Pkg.precompile()"'

type module >/dev/null 2>&1 && module purge

# Julia, its packages and the CUDA toolkit take several GB, too much for the quota of $HOME.
export HONGHU_JULIA="${HONGHU_JULIA:-/g/data/$PROJECT/$USER/local/julia-honghu}"
export JULIAUP_DEPOT_PATH="$HONGHU_JULIA/juliaup-depot"
# The colon at the end keeps the depot of Julia's own standard library; without it nothing precompiles.
export JULIA_DEPOT_PATH="$HONGHU_JULIA/depot:"
case ":$PATH:" in *":$HONGHU_JULIA/juliaup/bin:"*) ;; *) export PATH="$HONGHU_JULIA/juliaup/bin:$PATH" ;; esac

# Compiled code for every x86 CPU, so that one precompilation serves the login nodes, the EPYC
# of the A100 nodes and the Xeon of the H200 nodes. It is the target of Julia's own binaries.
export JULIA_CPU_TARGET='generic;sandybridge,-xsaveopt,-pclmul,clone_all;haswell,-rdrnd,-pclmul,-fsgsbase,base(1);x86-64-v4,-rdrnd,base(1)'
export JULIA_PKG_OFFLINE=true

# CUDA 12.9, the toolkit of Gadi's newest cuda module, and not the newest there is, which CUDA.jl
# may choose on a node without a GPU. Julia reads the preference only from an environment that
# names the package, so it lives in one of its own, behind the active project.
if [ ! -e "$HONGHU_JULIA/cuda-pin/LocalPreferences.toml" ]; then
    mkdir -p "$HONGHU_JULIA/cuda-pin"
    printf '[extras]\nCUDA_Runtime_jll = "76a88914-d11a-5bdc-97e0-2f5a05c973a2"\n' >"$HONGHU_JULIA/cuda-pin/Project.toml"
    printf '[CUDA_Runtime_jll]\nversion = "12.9"\n' >"$HONGHU_JULIA/cuda-pin/LocalPreferences.toml"
fi
export JULIA_LOAD_PATH="@:$HONGHU_JULIA/cuda-pin:@stdlib"
