#!/bin/bash
#
# Nightly GPU CI of Honghu on an AMD GPU (Setonix's MI250X, one GCD): test the latest
# origin/main on the GPU against the CPU and measure its throughput, append the run to
# results.jsonl and post a comment on the tracking issue. Run it as a Slurm job, by
# sbatch or a scrontab entry that ends in `exec bash .../nightly.sh` (so this script is
# the batch shell and gets the B:USR1 warning).
#
# What depends on the machine and the user lives outside the repository, in the file
# NIGHTLY_CONFIG names: a bash file that may set OUTDIR, CLONE, GH and GH_TOKEN_FILE
# (a file holding the token `gh` posts with, read only for that call) and define
# `nightly_environment`, which loads ROCm and Julia and exports ROCM_PATH and
# ROCM_VERSION. Without it the defaults below apply and julia and ROCm must already be
# on the path. Slurm's account, partition and output file go on the command line.
#
# Environment overrides, above the config: FORCE=1 runs the GPU tests even if
# origin/main has not moved; NO_COMMENT=1 writes the comment to the output folder
# instead of posting it; SOURCE (a URL or a local repository) and BRANCH test another
# branch, CLONE and OUTDIR move the clone and the results (to try a branch before it is
# merged, without touching them).
#
#SBATCH --job-name=honghu-nightly
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@180

# --- configuration -----------------------------------------------------------
REPO=chongchonghe/Honghu.jl
ISSUE=20                                           # "Nightly GPU CI (Setonix MI250X)"
OVERRIDES=(SOURCE BRANCH CLONE OUTDIR)
for v in "${OVERRIDES[@]}"; do eval "ENV_$v=\${$v-}"; done
if [ -n "${NIGHTLY_CONFIG:-}" ]; then
    # shellcheck source=/dev/null
    source "$NIGHTLY_CONFIG" || { echo "cannot read $NIGHTLY_CONFIG"; exit 1; }
fi
for v in "${OVERRIDES[@]}"; do eval "[ -n \"\$ENV_$v\" ] && $v=\$ENV_$v"; done
SOURCE=${SOURCE:-https://github.com/$REPO.git}
BRANCH=${BRANCH:-main}
CLONE=${CLONE:-${MYSOFTWARE:-$HOME}/honghu-nightly/Honghu.jl}
OUTDIR=${OUTDIR:-${MYSCRATCH:-$HOME}/honghu-nightly}
GH=${GH:-gh}
# Absolute, since main changes into the clone before it writes the results.
CLONE=$(realpath -m "$CLONE")
OUTDIR=$(realpath -m "$OUTDIR")
[ -d "$SOURCE" ] && SOURCE=$(realpath "$SOURCE")
BUDGET=$((50 * 60))     # seconds for the whole run, well inside the Slurm limit
WARN_DROP=0.10          # warn when a throughput falls by more than this from the last run
THREADS=8               # the cores of one GCD
LW_ARGS=(20 "128,128,128" "512,256,256")    # linear_wave_gpu.jl: steps, grids
SEDOV_ARGS=(256 20 PLM)                 # sedov_gpu.jl: n, steps, reconstruction

# The run is in a function, so bash has parsed all of it before `git reset` rewrites
# this file in the clone the schedule runs it from.
main() {
    START=${NIGHTLY_START:-$(date +%s)}
    DATE=$(date +%F)
    WORK=$OUTDIR/work-${SLURM_JOB_ID:-$$}
    LOG=""; SHA=""; CHILD=""; TIMED_OUT=0; DONE=0; REASON=""
    mkdir -p "$OUTDIR" "$WORK"
    trap on_signal USR1 TERM INT
    trap on_exit EXIT

    # --- the code to test --------------------------------------------------------
    if [ ! -d "$CLONE/.git" ]; then
        mkdir -p "$(dirname "$CLONE")"
        step clone git clone -q "$SOURCE" "$CLONE" || exit 1
    fi
    cd "$CLONE" || exit 1
    step fetch git fetch -q "$SOURCE" "$BRANCH" || exit 1
    if ! git reset -q --hard FETCH_HEAD || ! git clean -qfdx; then
        REASON="git reset failed"
        exit 1
    fi
    # Slurm started the runner the clone held before this fetch: hand over, once, to the
    # one of the commit under test, on the same clock, so a change to it applies tonight.
    if [ -z "${NIGHTLY_REEXEC:-}" ] && [ -f "$CLONE/test/amdgpu/nightly.sh" ]; then
        export NIGHTLY_REEXEC=1 NIGHTLY_START=$START SOURCE BRANCH CLONE OUTDIR
        trap - EXIT
        exec bash "$CLONE/test/amdgpu/nightly.sh" "$@"
    fi
    SHA=$(git rev-parse HEAD)
    SHORT=$(git rev-parse --short=7 HEAD)

    # --- unchanged since the last tested commit: no GPU run ----------------------
    # A commit whose only run failed is run once more, in case the cause was the machine.
    eval "$(py last)"       # LAST_SHA, LAST_DATE, LAST_STATUS, LAST_RETRY
    RETRY=0
    [ "$SHA" = "$LAST_SHA" ] && [ "$LAST_RETRY" = 1 ] && RETRY=1
    if [ "$SHA" = "$LAST_SHA" ] && [ "${FORCE:-0}" != 1 ] && [ "$RETRY" != 1 ]; then
        py unchanged > "$WORK/comment.md"
        post "$WORK/comment.md"
        DONE=1
        exit 0
    fi

    LOG=$OUTDIR/$DATE-$SHORT.log
    exec > >(tee -a "$LOG") 2>&1
    echo "== Honghu nightly GPU CI, $(date), $SHA, job ${SLURM_JOB_ID:-none} on $(hostname)"
    { if [ -n "$LAST_SHA" ] && git cat-file -e "$LAST_SHA^{commit}" 2>/dev/null; then
          git log --format='%H %s' "$LAST_SHA..$SHA"
      else
          git log -1 --format='%H %s' "$SHA"
      fi; } > "$WORK/commits.txt"

    # --- environment ---------------------------------------------------------------
    if declare -F nightly_environment > /dev/null; then
        nightly_environment || { REASON="nightly_environment of $NIGHTLY_CONFIG failed. "; exit 1; }
    fi
    type module > /dev/null 2>&1 && module list 2>&1
    JULIA_VERSION=$(timeout 300 julia --startup-file=no -e 'print(VERSION)')
    export ROCM_VERSION JULIA_VERSION

    # --- the tests ---------------------------------------------------------------
    local J=(julia --startup-file=no --project=test/amdgpu)
    # What `AMDGPU.set_rocm_version!(local_rocm=true)` writes, but before instantiating:
    # without it Pkg downloads a ROCm of ROCm_Runtime's own, gigabytes, into the depot.
    printf '[ROCm_Runtime]\n__clear__ = ["version", "arch"]\nlocal = "true"\n' \
        > test/amdgpu/LocalPreferences.toml
    step instantiate "${J[@]}" -e 'using Pkg; Pkg.instantiate(); Pkg.status()' || exit 1
    step device "${J[@]}" -e 'using AMDGPU; AMDGPU.versioninfo(); AMDGPU.functional() || exit(1)' || exit 1
    step linear_wave "${J[@]}" -t "$THREADS" test/amdgpu/linear_wave_gpu.jl "${LW_ARGS[@]}" \
        --json="$WORK/linear_wave.json"
    STEP_LW=$?
    [ "$TIMED_OUT" = 1 ] && exit 1
    step sedov "${J[@]}" -t "$THREADS" test/amdgpu/sedov_gpu.jl "${SEDOV_ARGS[@]}" \
        --json="$WORK/sedov.json"
    STEP_SEDOV=$?
    [ "$TIMED_OUT" = 1 ] && exit 1
    [ "$STEP_LW" = 0 ] || REASON+="linear_wave_gpu.jl exited with $STEP_LW. "
    [ "$STEP_SEDOV" = 0 ] || REASON+="sedov_gpu.jl exited with $STEP_SEDOV. "
    finish
    exit 0
}

# Run a command in the background, so a signal reaches the trap at once, within what is
# left of the budget.
step() {
    local name=$1; shift
    local left=$((BUDGET - ($(date +%s) - START)))
    echo "== step $name ($left s left): $*"
    if [ "$left" -le 0 ]; then TIMED_OUT=1; return 124; fi
    timeout --kill-after=30 "$left" "$@" &
    CHILD=$!
    wait "$CHILD"; local rc=$?
    while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; rc=$?; done
    CHILD=""
    [ "$rc" = 124 ] && TIMED_OUT=1
    [ "$rc" = 0 ] || { echo "== step $name failed with exit code $rc"; REASON+="step $name failed ($rc). "; }
    return "$rc"
}

# shellcheck disable=SC2329  # on_signal and on_exit run as traps
on_signal() {
    TIMED_OUT=1
    echo "== signal received at $(date): stopping"
    [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null
}

# Record the run and post its comment; on any exit that did not get there, as a failure.
finish() {
    [ "$DONE" = 1 ] && return
    DONE=1
    [ "$TIMED_OUT" = 1 ] && REASON+="Timed out ($BUDGET s budget or Slurm limit). "
    echo "== finished at $(date), $(( $(date +%s) - START )) s"
    export SHA DATE LOG WORK REASON START RETRY
    NODE=$(hostname)
    export NODE
    if ! py report > "$WORK/comment.md"; then
        echo "== report failed"
        printf "### ❌ %s · nightly GPU CI failed\n\n%s The report could not be written; see \`%s\`.\n" \
            "$DATE" "$REASON" "${LOG:-$OUTDIR/slurm-${SLURM_JOB_ID:-}.out}" > "$WORK/comment.md"
    fi
    post "$WORK/comment.md"
    rm -rf "$WORK"
}

# shellcheck disable=SC2329
on_exit() {
    local rc=$?
    if [ "$DONE" != 1 ]; then
        [ -n "$REASON" ] || REASON="The job stopped unexpectedly (exit code $rc). "
        finish
    fi
    rm -rf "$WORK"
}

post() {
    if [ "${NO_COMMENT:-0}" = 1 ]; then
        cp "$1" "$OUTDIR/comment-$DATE-${SLURM_JOB_ID:-$$}.md"
        echo "== comment written to $OUTDIR/comment-$DATE-${SLURM_JOB_ID:-$$}.md"
    elif ! post_with_token "$1"; then
        # Keep it: finish deletes the work folder, and a later night only says "no change".
        cp "$1" "$OUTDIR/unposted-$DATE-${SLURM_JOB_ID:-$$}.md"
        echo "== posting the comment failed; kept as $OUTDIR/unposted-$DATE-${SLURM_JOB_ID:-$$}.md"
    fi
}

# The token goes to gh alone, not into the environment of the tests.
post_with_token() {
    if [ -n "${GH_TOKEN_FILE:-}" ]; then
        GH_TOKEN=$(< "$GH_TOKEN_FILE") "$GH" issue comment "$ISSUE" -R "$REPO" --body-file "$1"
    else
        "$GH" issue comment "$ISSUE" -R "$REPO" --body-file "$1"
    fi
}

# The bookkeeping: results.jsonl and the comment, in Python.
py() {
    OUTDIR=$OUTDIR REPO=$REPO SHA=$SHA DATE=$DATE WARN_DROP=$WARN_DROP \
        python3 -c "$PY" "$@"
}

read -r -d '' PY <<'EOF'
import json, os, sys, time

mode = sys.argv[1]
env = os.environ
results = os.path.join(env["OUTDIR"], "results.jsonl")
url = f"https://github.com/{env['REPO']}"
EMOJI = {"passed": "✅", "failed": "❌", "slower": "⚠️"}

def runs():
    out = []
    if os.path.exists(results):
        for line in open(results):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out

def tested():
    return [r for r in runs() if r.get("status") in EMOJI]

def diff(x, spec):
    """A max diff / scale, null in the JSON when it is not finite."""
    return "non-finite" if x is None else format(x, spec)

def link(sha):
    return f"[`{sha[:7]}`]({url}/commit/{sha})"

def append(rec):
    with open(results, "a") as f:
        f.write(json.dumps(rec) + "\n")

if mode == "last":
    t = tested()
    r = t[-1] if t else {}
    for k in ("commit", "date", "status"):
        print(f"LAST_{k.upper() if k != 'commit' else 'SHA'}='{r.get(k, '')}'")
    # Retry a failed commit once: when no other run of it is recorded as tested.
    runs_of_last = [x for x in t if x.get("commit") == r.get("commit")]
    print(f"LAST_RETRY={int(r.get('status') == 'failed' and len(runs_of_last) == 1)}")

elif mode == "unchanged":
    r = tested()[-1]
    append({"date": env["DATE"], "time": time.strftime("%H:%M:%S"), "commit": env["SHA"],
            "status": "unchanged", "commits_since_last": [], "job_id": env.get("SLURM_JOB_ID")})
    print(f"**{env['DATE']}** · 💤 No code change since {link(r['commit'])} "
          f"(last tested {r['date']}, {EMOJI[r['status']]} {r['status']}).")

elif mode == "report":
    work = env["WORK"]
    t = tested()
    prev = next((r for r in reversed(t) if any(x.get("mzcps") for x in r.get("tests", []))), None)
    prevnum = {}
    if prev:
        for x in prev["tests"]:
            if x.get("mzcps"):
                prevnum[(x["test"], x["grid"], x.get("scheme"))] = x["mzcps"]
    tests = []
    for name in ("linear_wave", "sedov"):
        p = os.path.join(work, name + ".json")
        if os.path.exists(p):
            try:
                tests += json.load(open(p))
            except ValueError:
                pass
    commits = []
    p = os.path.join(work, "commits.txt")
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                sha, _, subject = line.strip().partition(" ")
                commits.append({"sha": sha, "subject": subject})
    reason = env.get("REASON", "").strip()
    agree = [x for x in tests if x.get("kind") == "agreement"]
    if len(agree) < 2 and not reason:
        reason = "An agreement check did not run."
    for x in agree:
        if not x.get("bit_identical"):
            reason += f" {x['test']} {x['grid']}: the GPU differs from the CPU (max diff / scale {diff(x.get('max_rel_diff'), '.2e')})."
    drop = float(env["WARN_DROP"])
    slower = []
    for x in tests:
        old = prevnum.get((x["test"], x["grid"], x.get("scheme")))
        if x.get("mzcps") and old:
            x["change"] = x["mzcps"] / old - 1
            if x["change"] < -drop:
                slower.append(x)
    status = "failed" if reason.strip() else ("slower" if slower else "passed")
    duration = int(time.time()) - int(env["START"])
    rec = {"date": env["DATE"], "time": time.strftime("%H:%M:%S"), "commit": env["SHA"],
           "previous_commit": t[-1]["commit"] if t else None,
           "n_commits": len(commits), "commits_since_last": commits, "status": status,
           "reason": reason.strip() or None, "node": env.get("NODE"),
           "job_id": env.get("SLURM_JOB_ID"), "rocm": env.get("ROCM_VERSION"),
           "julia": env.get("JULIA_VERSION"), "duration_s": duration,
           "log": env.get("LOG") or None, "tests": tests}
    append(rec)

    sha = env["SHA"]
    o = []
    word = {"passed": "passed", "failed": "failed", "slower": "passed, slower"}[status]
    o.append(f"### {EMOJI[status]} {env['DATE']} · {link(sha) if sha else '(no commit)'} · {word}\n")
    if reason.strip():
        o.append(f"**{reason.strip()}**\n")
    if slower:
        o.append("Throughput fell by more than " + f"{drop:.0%}" + " from the last run: " +
                 ", ".join(f"{x['test']} {x['grid']} ({x['change']:+.1%})" for x in slower) + ".\n")
    if commits:
        since = f"since {link(t[-1]['commit'])}" if t and t[-1].get("commit") else "(first run)"
        o.append(f"{len(commits)} commit{'s' if len(commits) != 1 else ''} {since}:\n")
        for c in commits[:20]:
            o.append(f"- {link(c['sha'])} {c['subject']}")
        if len(commits) > 20:
            o.append(f"- … and {len(commits) - 20} more")
        o.append("")
    elif t and env.get("RETRY") == "1":
        o.append(f"No new commit since {link(t[-1]['commit'])}: run again once after its failure.\n")
    elif t:
        o.append(f"No new commit since {link(t[-1]['commit'])} (forced run).\n")
    if tests:
        o.append("| test | grid | Mzcps | change vs last | matches CPU |")
        o.append("|:--|:--|--:|--:|:--:|")
        for x in tests:
            mz = f"{x['mzcps']:.1f}" if x.get("mzcps") else "—"
            ch = f"{x['change']:+.1%}" if "change" in x else "—"
            if x.get("change") is not None and x["change"] < -drop:
                ch += " ⚠️"
            if x.get("kind") == "agreement":
                m = "✅ bit-identical" if x.get("bit_identical") else f"❌ {diff(x.get('max_rel_diff'), '.1e')}"
            else:
                m = "—"
            o.append(f"| {x['test']} ({x.get('scheme', '')}) | {x['grid']} | {mz} | {ch} | {m} |")
        o.append("")
    m, s = divmod(duration, 60)
    o.append(f"Node `{env.get('NODE')}` · ROCm {env.get('ROCM_VERSION') or '?'} · "
             f"Julia {env.get('JULIA_VERSION') or '?'} · {m} min {s} s · "
             f"Slurm job {env.get('SLURM_JOB_ID', '—')}")
    log = env.get("LOG")
    if status == "failed" and log and os.path.exists(log):
        tail = open(log, errors="replace").read().splitlines()[-50:]
        o.append(f"\n<details><summary>Last 50 lines of <code>{log}</code></summary>\n\n````text")
        o += tail
        o.append("````\n\n</details>")
    print("\n".join(o))
EOF

# The last line, and main always ends in `exit`: bash reads nothing more of this file.
main "$@"
