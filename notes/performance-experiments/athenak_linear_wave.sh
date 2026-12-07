#!/usr/bin/env bash
# AthenaK on the problem of its own performance table (Stone et al. 2024, arXiv:2409.16053,
# Table 1), built and run as test/benchmarks_athenak.jl runs Honghu, so that both codes are
# timed on the same CPU. Prints AthenaK's speed in Mzcps (million cell updates per second).

set -euo pipefail

N=128             # cells per direction of the mesh and of its one MeshBlock
NRUNS=3           # runs per case; the best is kept, as in test/benchmarks_athenak.jl
CXX=${CXX:-/usr/bin/clang++}
CC=${CC:-/usr/bin/clang}
LIBOMP=${LIBOMP:-/opt/homebrew/opt/libomp}

usage() {
    cat <<EOF
Usage: $(basename "$0") [-h] [--build] ATHENAK_DIR [THREADS] [NLIM]

Build AthenaK with the Kokkos OpenMP backend and time it on the 3D linear wave at ${N}^3,
hydrodynamics and MHD, as Honghu's test/benchmarks_athenak.jl does.

  1. If ATHENAK_DIR/build-omp/src/athena is missing (or with --build), configure and build
     AthenaK there: Release, \$CXX (default /usr/bin/clang++), OpenMP from \$LIBOMP
     (default Homebrew's libomp), Kokkos_ARCH_NATIVE (-mcpu=native). The source is not
     modified; the kokkos submodule must be initialised (git submodule update --init).
  2. Copy inputs/tests/linear_wave_{hydro,mhd}.athinput without their <output> blocks into a
     temporary run directory, and run each with the mesh and the MeshBlock at ${N}^3, PLM,
     LLF, rk2, a Courant number of 0.3, NLIM cycles (default 100), at each thread count of
     THREADS (comma-separated, default 1,4; set by OMP_NUM_THREADS), ${NRUNS} times.
  3. Print the best of the ${NRUNS} runs per case as a markdown table, from AthenaK's own
     "zone-cycles/cpu_second" (the wall time of the cycle loop, without the setup).

Options:
  -h, --help    Show this message and exit
  --build       Configure and build even if the binary exists
EOF
}

force_build=false
args=()
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --build) force_build=true ;;
        -*) echo "error: unknown option '$arg'" >&2; usage >&2; exit 1 ;;
        *) args+=("$arg") ;;
    esac
done
if [[ ${#args[@]} -lt 1 ]]; then
    usage >&2; exit 1
fi
ATHENAK_DIR=$(cd "${args[0]}" && pwd)
THREADS=${args[1]:-1,4}
NLIM=${args[2]:-100}
BUILD_DIR=$ATHENAK_DIR/build-omp
ATHENA=$BUILD_DIR/src/athena

if $force_build || [[ ! -x $ATHENA ]]; then
    cmake -S "$ATHENAK_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_C_COMPILER="$CC" \
        -DAthena_ENABLE_OPENMP=ON -DKokkos_ARCH_NATIVE=ON \
        -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$LIBOMP/include" \
        -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY="$LIBOMP/lib/libomp.dylib"
    cmake --build "$BUILD_DIR" -j 8
fi

RUN_DIR=$(mktemp -d)
trap 'rm -rf "$RUN_DIR"' EXIT

# speed of one run in Mzcps: physics (hydro|mhd), threads
run_once() {
    local phys=$1 nt=$2 block=$1
    local input=$RUN_DIR/linear_wave_$phys.athinput
    # the input file without its <outputN> blocks: no output during or after the run
    awk '/^<output/ {skip=1; next} /^</ {skip=0} !skip' \
        "$ATHENAK_DIR/inputs/tests/linear_wave_$phys.athinput" > "$input"
    OMP_NUM_THREADS=$nt OMP_PROC_BIND=spread OMP_PLACES=threads \
        "$ATHENA" -i "$input" -d "$RUN_DIR/$phys-$nt" \
        mesh/nx1=$N mesh/nx2=$N mesh/nx3=$N \
        meshblock/nx1=$N meshblock/nx2=$N meshblock/nx3=$N \
        time/integrator=rk2 time/cfl_number=0.3 time/nlim="$NLIM" time/ndiag="$NLIM" \
        "$block/reconstruct=plm" "$block/rsolver=llf" \
        | awk '/zone-cycles\/cpu_second/ {printf "%.2f\n", $NF / 1e6}'
}

best_of_runs() {
    local best=0 z
    for _ in $(seq "$NRUNS"); do
        z=$(run_once "$1" "$2")
        echo "  AthenaK $1, $2 thread(s): $z Mzcps" >&2
        best=$(awk -v a="$best" -v b="$z" 'BEGIN {print (b > a) ? b : a}')
    done
    echo "$best"
}

cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)
echo "AthenaK $(git -C "$ATHENAK_DIR" rev-parse --short HEAD), Kokkos" \
     "$(git -C "$ATHENAK_DIR/kokkos" describe --tags 2>/dev/null || echo '?'), $("$CXX" --version | head -1)," \
     "$cpu, $NLIM cycles per run" >&2
rows=()
IFS=, read -ra nts <<< "$THREADS"
for nt in "${nts[@]}"; do
    hydro=$(best_of_runs hydro "$nt")
    mhd=$(best_of_runs mhd "$nt")
    rows+=("| AthenaK | $cpu | $nt | $hydro | $mhd |")
done
echo
echo "| Code | CPU | Cores used | Hydro (Mzcps) | MHD (Mzcps) |"
echo "|:---|:---|:---|---:|---:|"
printf '%s\n' "${rows[@]}"
