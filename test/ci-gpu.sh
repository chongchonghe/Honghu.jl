#!/usr/bin/env bash
# Run the GPU checks that GitHub CI cannot, on a machine with an AMD or an NVIDIA GPU: every
# test/amdgpu/*_gpu.jl, one after the other, each of which steps the device against the
# CPU and then measures the device's throughput (but for diagnostics_gpu.jl, whose
# cases say nothing about speed). The counterpart of test/ci.sh.
#
# As there, the scripts run in a copy of the working tree (tracked and untracked files,
# not the ignored ones), with the environment resolved afresh in a depot of its own that
# is kept between runs, so only the first run downloads and precompiles everything.
# Checkouts and worktrees can start it at the same time, with a copy, logs and records
# each: they take turns on the GPU, by the lock that common.jl takes for a script run by
# hand.
#
#   test/ci-gpu.sh                  # every script
#   test/ci-gpu.sh sedov gravity    # sedov_gpu.jl and gravity_gpu.jl
#   test/ci-gpu.sh --fast           # a smoke test of every script, for use while developing
#   test/ci-gpu.sh --list           # the names
#   test/ci-gpu.sh --backend=cuda   # on the NVIDIA GPU of a machine that has both vendors'
#
# --fast takes 10 steps, and throughput grids of at most 128^3, so most of its time is
# compilation. It misses a slow drift and the branches rarely taken, its sinks form but
# hardly grow, and its throughput is not the full run's: the full run is the one for a pull
# request.
#
# Needs juliaup, python3 and, for an AMD GPU, ROCm, in $ROCM_PATH (default /opt/rocm);
# CUDA.jl brings its own toolkit, and needs only NVIDIA's driver. It exits non-zero
# when a script fails, runs out of time, or leaves a record that fails: an agreement
# outside its tolerance, or a state that is not finite. Throughput is reported, not judged.
#
# Besides the report it writes comment.md, the same results as Markdown to paste into a pull
# request. It names the scripts that did not run, also after an interrupted run.
set -euo pipefail

usage() {
    sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'
    cat <<'EOF'
Options:
  -v, --version V   the Julia version, a juliaup channel (default 1.13, the lowest
                    that Honghu supports)
  -t, --threads N   threads of the CPU reference (default 8)
  --backend=NAME    amdgpu or cuda (default: the GPU this machine has, AMD's first)
  --fast            the smoke test above, with logs and records in a -fast/ folder
  --timeout MIN     the longest one script may take (default 30)
  --fresh-depot     empty the depot first (a first install: slow)
  --list            print the names of the scripts
  -h, --help        this text
Scratch space: $HONGHU_CI_DIR, default ~/.cache/honghu-ci; logs and JSON records in
trees/<this checkout>/gpu/ (gpu-cuda/ on an NVIDIA GPU). The copy of the tree is removed when the run passes.
EOF
}

root=$(cd "$(dirname "$0")/.." && pwd)
version=1.13
threads=8
minutes=30
fresh=0
fast=0
backend=auto
names=()
all=()
for f in "$root"/test/amdgpu/*_gpu.jl; do all+=("$(basename "$f" _gpu.jl)"); done
need_value() { (($# >= 2)) || { echo "option $1 needs a value (see --help)" >&2; exit 2; }; }
while (($#)); do
    case $1 in
        -v|--version) need_value "$@"; version=$2; shift 2 ;;
        -t|--threads) need_value "$@"; threads=$2; shift 2 ;;
        --timeout) need_value "$@"; minutes=$2; shift 2 ;;
        --fresh-depot) fresh=1; shift ;;
        --fast) fast=1; shift ;;
        --backend=*) backend=${1#--backend=}; shift ;;
        --list) printf '%s\n' "${all[@]}"; exit 0 ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
        *) [[ -e $root/test/amdgpu/$1_gpu.jl ]] || { echo "no script test/amdgpu/$1_gpu.jl (see --list)" >&2; exit 2; }
           names+=("$1"); shift ;;
    esac
done
((${#names[@]})) || names=("${all[@]}")
for n in "$threads" "$minutes"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "--threads and --timeout take a positive integer, not '$n'" >&2; exit 2; }
done
[[ ! $version =~ ^1\.(1[0-2]|[0-9])(\.|$) ]] || { echo "--version $version: Honghu needs Julia 1.13 or newer" >&2; exit 2; }

for c in juliaup python3; do
    command -v "$c" >/dev/null || { echo "test/ci-gpu.sh needs $c" >&2; exit 1; }
done
# Without the driver the scripts would choose the CPU and pass: not a GPU check.
if [[ $backend == auto ]]; then
    if [[ -e /dev/kfd ]]; then backend=amdgpu
    elif [[ -e /dev/nvidiactl ]]; then backend=cuda
    else echo "no GPU on this machine (neither /dev/kfd nor /dev/nvidiactl is there)" >&2; exit 1; fi
fi
# The environment of the vendor's package, and what keeps its logs and depot from the other's.
case $backend in
    amdgpu)
        project=test/amdgpu suffix=
        [[ -e /dev/kfd ]] || { echo "no AMD GPU on this machine (/dev/kfd is missing)" >&2; exit 1; }
        export ROCM_PATH=${ROCM_PATH:-/opt/rocm}
        [[ -e $ROCM_PATH/lib/libamdhip64.so ]] ||
            { echo "no ROCm in $ROCM_PATH (lib/libamdhip64.so is missing): set ROCM_PATH, or pass --backend=cuda for an NVIDIA GPU" >&2; exit 1; } ;;
    cuda)
        project=test/gpu suffix=-cuda
        [[ -e /dev/nvidiactl ]] || { echo "no NVIDIA GPU on this machine (/dev/nvidiactl is missing)" >&2; exit 1; } ;;
    *) echo "--backend=$backend: the backends are amdgpu and cuda" >&2; exit 2 ;;
esac

base=${HONGHU_CI_DIR:-$HOME/.cache/honghu-ci}
mkdir -p "$base"
base=$(cd "$base" && pwd)   # absolute: the script changes directory
tree="$base/trees/$(basename "$root")-$(printf %s "$root" | cksum | cut -d' ' -f1)"
work="$tree/work-gpu"
depot="$base/depot-$version-gpu$suffix"
out="$tree/gpu$suffix"
flags=()
if ((fast)); then out="$tree/gpu$suffix-fast" flags=(--fast); fi
mkdir -p "$out"

# One run at a time in this checkout: two would share the copy below.
exec 9>"$tree/gpu.lock"
flock -n 9 || { echo "test/ci-gpu.sh is already running in this checkout (lock: $tree/gpu.lock)" >&2; exit 1; }
# No results of an earlier run may be taken for this one's.
rm -f "$out/comment.md"
: >"$out/status.tsv"

juliaup status | awk -v c="$version" 'NR > 2 && ($1 == "*" ? $2 : $1) == (c "") {f = 1} END {exit !f}' ||
    { echo "installing Julia $version with juliaup"; juliaup add "$version"; }

# The commit goes in the report; the copy has no .git.
commit=$(git -C "$root" rev-parse HEAD)
[[ -z $(git -C "$root" status --porcelain) ]] || commit+=" with uncommitted changes"

# Every run holds the depot in shared mode to its end, so that --fresh-depot never empties
# one that another checkout is using, as in test/ci.sh.
exec 6<>"$depot.use.lock"
if ((fresh)); then
    flock -n 6 || { echo "--fresh-depot: another run is using $depot; try again when it has ended" >&2; exit 1; }
    rm -rf "$depot"
fi
flock -s 6
# One install into the depot at a time: the checkouts share it.
exec 8>"$depot.lock"
flock -n 8 || { echo "waiting for another run to install into this depot (lock: $depot.lock)"; flock 8; }
rm -rf "$work"
mkdir -p "$work" "$depot"
(cd "$root" && git ls-files -z --cached --others --exclude-standard |
    while IFS= read -r -d '' f; do if [[ -e $f ]]; then printf '%s\0' "$f"; fi; done |
    tar --null -T - -cf -) | tar -xf - -C "$work"
cd "$work"

share=$(julia +"$version" --startup-file=no -e 'print(normpath(Sys.BINDIR, "..", "share", "julia"))')
export JULIA_DEPOT_PATH="$depot:$share"
# Pkg's garbage collection would remove what only the copy of another checkout uses.
export JULIA_PKG_GC_AUTO=false
jl=(julia +"$version" --startup-file=no --project="$project")

echo "== install (log: $out/install.log)"
# AMDGPU.jl reads its choice of ROCm when it loads, so each step is a process of its own.
choose_rocm() {
    [[ $backend == cuda ]] || "${jl[@]}" -e 'using AMDGPU; AMDGPU.set_rocm_version!(local_rocm=true)'
}
check='using AMDGPU; AMDGPU.versioninfo()
       AMDGPU.functional() && !isempty(AMDGPU.devices()) || error("AMDGPU finds no usable GPU")'
if [[ $backend == cuda ]]; then
    check='using CUDA; CUDA.versioninfo(); CUDA.functional() || error("CUDA finds no usable GPU")'
fi
if ! { "${jl[@]}" -e 'using Pkg; Pkg.Registry.add(); Pkg.Registry.update(); Pkg.resolve(); Pkg.instantiate()' &&
       choose_rocm && "${jl[@]}" -e "$check"
     } >"$out/install.log" 2>&1; then
    tail -n 30 "$out/install.log" >&2
    echo "FAIL: the installation" >&2
    exit 1
fi
exec 8>&-

# What names the device in the lock's path (common.jl's `gpu_id`), and its PCI address.
if [[ $backend == cuda ]]; then
    id=$("${jl[@]}" -e 'using CUDA; print(CUDA.uuid(CUDA.device()))' 2>/dev/null) || id=
    # nvidia-smi writes the domain with eight digits, /sys with four
    pci=$(nvidia-smi --id="GPU-$id" --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null) || pci=
    pci=${pci,,} pci=${pci#0000}
else
    id=$("${jl[@]}" -e 'using AMDGPU
        id = zeros(UInt8, 32)
        AMDGPU.HIP.hipDeviceGetPCIBusId(pointer(id), length(id), AMDGPU.device().device)
        print(lowercase(unsafe_string(pointer(id))))' 2>/dev/null) || id=
    pci=$id
fi

# One Honghu program on a GPU at a time: two would slow each other's throughput. The lock is
# common.jl's `lock_gpu`, which does not take it again in the scripts started below. It is in
# /tmp and not in $HONGHU_CI_DIR, which can differ between runs, or be shared by machines.
gpulock="/tmp/honghu-gpu-$(id -u)-${id:-unknown}.lock"
exec 7>"$gpulock"
flock -n 7 || { echo "waiting for another Honghu program to leave the GPU (lock: $gpulock)"; flock 7; }
export HONGHU_GPU_LOCKED=1

report="$out/report.txt"
{
    echo "commit  $commit"
    if ((fast)); then echo "mode    --fast: a smoke test, not the check for a pull request"; fi
    echo "date    $(date -u +%Y-%m-%dT%H:%MZ)   host  $(hostname -s)"
    if [[ $backend == cuda ]]; then
        "${jl[@]}" -e 'using CUDA
            println("device  ", CUDA.name(CUDA.device()), "   CUDA  ", CUDA.runtime_version(),
                    "   CUDA.jl  ", pkgversion(CUDA), "   Julia  ", VERSION)' 2>/dev/null
    else
        "${jl[@]}" -e 'using AMDGPU
            println("device  ", AMDGPU.device(), "   HIP  ", AMDGPU.HIP.runtime_version(),
                    "   AMDGPU.jl  ", pkgversion(AMDGPU), "   Julia  ", VERSION)' 2>/dev/null
    fi
} | tee "$report"

# The device, found in /sys by its PCI address: whether something else is on
# it, and the CPUs beside it, for the CPU reference. A caller or a job that limits this
# script to some of the CPUs has made its own choice: it is then left as it is.
pin=()
dev=/sys/bus/pci/devices/$pci
if [[ -n $pci && -r $dev/numa_node ]]; then
    node=$(<"$dev/numa_node")
    mine=$(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)
    if ((node >= 0)) && [[ $mine == "$(</sys/devices/system/cpu/online)" ]]; then
        cpus=$(<"/sys/devices/system/node/node$node/cpulist")
        n=$(taskset -c "$cpus" env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null) || n=0
        if ((n >= threads)); then pin=(taskset -c "$cpus"); fi
    fi
    used=0
    if [[ $backend == cuda ]]; then
        used=$(nvidia-smi --id="GPU-$id" --query-gpu=memory.used --format=csv,noheader,nounits) || used=0
        [[ $used =~ ^[0-9]+$ ]] || used=0   # "[N/A]" where the GPU shares the host's memory
    elif [[ -r $dev/mem_info_vram_used ]]; then
        used=$(($(<"$dev/mem_info_vram_used") >> 20))
    fi
    ((used < 1024)) ||
        echo "warning: $used MiB of GPU memory are in use: another program may slow this run" >&2
fi

# One line per record of a script, and exit status 1 if one fails or there is none.
judge() {
    python3 -I - "$1" "$backend" <<'EOF'
import json, sys
try:
    records = json.load(open(sys.argv[1]))
except (OSError, ValueError) as e:
    sys.exit(f"    no records: {e}")
bad = not records
for r in records:
    if r["kind"] == "agreement":
        w, tol = r["max_rel_diff"], r["tolerance"]
        # a script may judge a second measure (cooling_gpu.jl: each cell's internal energy)
        more = {k[13:]: v for k, v in r.items() if k.startswith("max_rel_diff_")}
        ok = all(v is not None and v <= tol for v in (w, *more.values()))
        what = ("differs, not finite" if w is None else "identical" if r.get("bit_identical")
                else f"max diff {w:.1e}")
        what += "".join(f", {k} " + ("not finite" if v is None else f"{v:.1e}") for k, v in more.items())
        what += f" (tolerance {tol:.0e})"
    else:
        ok = r.get("finite") is True
        v = r.get("mzcps")
        what = ("-" if v is None else f"{v:.1f} Mzcps") + ("" if ok else ", NOT FINITE")
    if r.get("backend") != sys.argv[2]:
        ok, what = False, what + ", NOT ON THE GPU"
    bad |= not ok
    print(f"    {'ok  ' if ok else 'FAIL'} {r['kind']:<10} {r['grid']}  {r['scheme']}: {what}")
sys.exit(bad)
EOF
}

# The results as a comment for a pull request, in $out/comment.md: a summary from the records
# and the statuses, the scripts of test/amdgpu that did not run, and the report, without the
# name of this machine.
comment() {
    python3 -I - "$out" "$commit" "$fast" "${all[@]}" <<'EOF'
import json, os, re, sys
out, commit, fast, names = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4:]
ran = [line.rstrip("\n").split("\t") for line in open(f"{out}/status.tsv", encoding="utf-8")]
passed = sum(status == "pass" for _, _, status in ran)
missing = [n for n in names if n not in {name for name, _, _ in ran}]
report = open(f"{out}/report.txt", encoding="utf-8").read().strip()
report = re.sub(r"   host  .*", "", report).replace(out, "...").replace(os.path.expanduser("~"), "~")
what = "`test/ci-gpu.sh --fast`, a smoke test and not the check for a pull request" if fast else "`test/ci-gpu.sh`"
lines = [f"🤖 **{what}** at {commit}: {passed} of the {len(ran)} scripts that ran pass.", "",
         "**No result:** " + (", ".join(f"`{n}`" for n in missing) if missing else "none, every script of `test/amdgpu/` has its row below") + ".", "",
         "| Script | Time | Status | Comparisons with the CPU | Identical | Largest difference |",
         "|:---|---:|:---|---:|---:|---:|"]
for name, seconds, status in ran:
    try:
        with open(f"{out}/{name}.json", encoding="utf-8") as f:
            records = [r for r in json.load(f) if r["kind"] == "agreement"]
        largest = lambda d: "-" if not d else "not finite" if None in d else f"{max(d):.1e}"
        worst = largest([r["max_rel_diff"] for r in records])
        # a second measure has a scale of its own, and its name says which it is
        for k in sorted({k for r in records for k in r if k.startswith("max_rel_diff_")}):
            worst += f" ({k[13:]} {largest([r[k] for r in records if k in r])})"
    except FileNotFoundError:
        records, worst = [], "no records"
    except (OSError, ValueError, KeyError, TypeError):
        records, worst = [], "unreadable records"
    lines.append(f"| `{name}` | {int(seconds) // 60} min {int(seconds) % 60:02d} s | {status} | {len(records)} "
                 f"| {sum(bool(r.get('bit_identical')) for r in records)} | {worst} |")
lines += ["", "<details><summary>Report</summary>", "", "```", report, "```", "", "</details>"]
with open(f"{out}/comment.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
EOF
}
# `timeout` puts Julia in a process group of its own, which neither a Ctrl-C
# nor a closed terminal reaches: each script runs in the background, without the locks, and
# either signal stops it and the run.
child=
# shellcheck disable=SC2329  # the trap calls it
stop() {
    trap - INT TERM HUP
    echo "stopped" >&2 || true   # after a hangup there is no terminal to write to
    if [[ -n $child ]]; then kill "$child" 2>/dev/null || true; wait "$child" || true; fi
    echo "stopped before the end" >>"$report"
    comment || true
    exit 130
}
trap stop INT TERM HUP

fail=0
for name in "${names[@]}"; do
    log="$out/$name.log" json="$out/$name.json"
    rm -f "$json"
    start=$SECONDS
    rc=0
    # --backend, so that a machine with both vendors' GPUs runs on the one this run chose.
    ${pin[@]+"${pin[@]}"} timeout --kill-after=30 "${minutes}m" \
        "${jl[@]}" -t "$threads" "test/amdgpu/${name}_gpu.jl" --backend="$backend" --json="$json" ${flags[@]+"${flags[@]}"} >"$log" 2>&1 7>&- 9>&- &
    child=$!
    wait "$child" || rc=$?
    child=
    s=$((SECONDS - start))
    lines=$(judge "$json" 2>&1) || ((rc)) || rc=record
    case $rc in
        0) status=pass ;;
        124|137) status="FAIL (stopped: over $minutes min, or killed)" ;;
        record) status="FAIL (a record)" ;;
        *) status="FAIL (exit $rc)" ;;
    esac
    [[ $status == pass ]] || fail=1
    printf '%s\t%s\t%s\n' "$name" "$s" "$status" >>"$out/status.tsv"
    printf '%-18s %3d min %02d s  %s\n%s\n' "$name" $((s / 60)) $((s % 60)) "$status" "$lines" | tee -a "$report"
    [[ $status == pass ]] || { echo "    the end of $log:"; tail -n 15 "$log" | sed 's/^/    | /'; }
done

echo
what="GPU checks"
if ((fast)); then what="GPU smoke test (--fast)"; fi
if ((fail)); then echo "$what FAILED"; else echo "$what passed"; fi | tee -a "$report"
echo "report: $report"
# The checks decide the exit status, not the writing of their summary.
if comment; then echo "for a pull request: $out/comment.md"; else echo "warning: no comment.md written" >&2; fi
if ((!fail)); then cd "$tree"; rm -rf "$work"; fi
exit $fail
