#!/usr/bin/env bash
# Run what GitHub CI runs, here or on GitHub: the test suite on every Julia version of
# the matrix in .github/workflows/test.yml, and the documentation build of
# .github/workflows/docs.yml. Both workflows call this script with --in-place, so the
# commands below are the only copy of what CI does. CI also runs the suite with bounds
# checking on (--bounds here); test/pre-pr.sh runs all of them and the lint.
#
# Locally, each version runs as CI runs it: in a copy of the working tree (tracked and
# untracked files, not the ignored ones, so no Manifest.toml), with the environment
# resolved afresh by that Julia version, in a depot of its own. A [compat] entry, or a
# package release, that the version cannot use therefore fails here as it fails on
# GitHub. The depots are kept between runs, as CI's cache keeps its own, so only the
# first run of a version downloads and precompiles everything.
#
# Checkouts and worktrees can run at the same time: each has its own copies and logs, in
# trees/<name>-<checksum of its path>, and they share the depots, into which one run
# installs at a time.
#
#   test/ci.sh                    # the suite on every CI version, one after the other
#   test/ci.sh -v 1.13            # one version
#   test/ci.sh -j                 # all versions at the same time (a log file each)
#   test/ci.sh -v 1.13 mhd boris  # some test files (see `TESTFILES` in runtests.jl)
#   test/ci.sh --bounds           # and the suite with bounds checks, deprecations as errors
#   test/ci.sh --bounds-only      # ... that run only
#   test/ci.sh --docs             # the documentation build as well
#   test/ci.sh --docs-only        # the documentation build only
#
# Unlike CI, the local run tests the working tree, uncommitted changes included, and
# runs on this machine's CPU: a failure that depends on the runner's hardware may not
# show here.
set -euo pipefail

usage() {
    sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'
    cat <<'EOF'
Options:
  -v, --version V   a Julia version of the matrix (repeatable); default: all of them
  -t, --threads N   threads of the suite (default 4, as on GitHub's runners)
  -j, --parallel    run the versions at the same time, each into a log file
  --bounds          also run the suite with --check-bounds=yes --depwarn=error, on the
                    newest of the versions, without test_performance.jl
  --bounds-only     run only that
  --docs            also build the documentation site, as docs.yml does
  --docs-only       build only the documentation site
  --fresh-depot     empty the depot of each version first (a first install: slow)
  --in-place        run in this checkout with the `julia` on PATH and its depot (CI)
  -h, --help        this text
Arguments after the options are test files to run, as runtests.jl takes them.
Scratch space: $HONGHU_CI_DIR, default ~/.cache/honghu-ci, with the logs of this checkout
in trees/; for the documentation build a folder in $TMPDIR, default /tmp. A copy of the
tree is removed when its run passes.
EOF
}

root=$(cd "$(dirname "$0")/.." && pwd)
versions=()
threads=4
parallel=0
suiteflags=()
bounds=0
docs=0
tests=1
fresh=0
inplace=0
testfiles=()
need_value() { (($# >= 2)) || { echo "option $1 needs a value (see --help)" >&2; exit 2; }; }
while (($#)); do
    case $1 in
        -v|--version) need_value "$@"; versions+=("$2"); shift 2 ;;
        -t|--threads) need_value "$@"; threads=$2; shift 2 ;;
        -j|--parallel) parallel=1; shift ;;
        --bounds) bounds=1; shift ;;
        --bounds-only) bounds=1; tests=0; shift ;;
        --docs) docs=1; shift ;;
        --docs-only) docs=1; tests=0; shift ;;
        --fresh-depot) fresh=1; shift ;;
        --in-place) inplace=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
        *) testfiles+=("$1"); shift ;;
    esac
done

# The versions are read from the workflows, so the matrix stays the one place they are set.
matrix_versions() {
    sed -n "s/^ *julia: *\[\(.*\)\].*/\1/p" "$root/.github/workflows/test.yml" | tr -d "' " | tr ',' ' '
}
docs_version() {
    grep -A3 'julia-actions/setup-julia' "$root/.github/workflows/docs.yml" |
        sed -n "s/.*version: *['\"]\{0,1\}\([^'\" ]*\).*/\1/p" | head -n1
}

# A group in the GitHub log, a heading here.
group() { if [[ -n ${GITHUB_ACTIONS:-} ]]; then echo "::group::$*"; else echo "== $*"; fi; }
endgroup() { if [[ -n ${GITHUB_ACTIONS:-} ]]; then echo "::endgroup::"; fi; }

# One install into a depot at a time: the depots are shared between the checkouts, and
# not every Julia version locks a package's folder as it unpacks it (1.10 did not).
# `depotlock` is set by the local run; CI has a depot of its own. A Mac has no `flock`, and
# goes without.
depotlock=
lock_depot() {
    [[ -n $depotlock ]] && command -v flock >/dev/null || return 0
    exec 8>"$depotlock"
    flock -n 8 || { echo "waiting for another run to install into this depot (lock: $depotlock)"; flock 8; }
}
unlock_depot() { exec 8>&-; }

# --- the CI steps: the commands both workflows run --------------------------------------

# The test suite, in the current directory, with the Julia command "$@". `Pkg.resolve()`
# first: on CI and in a fresh copy there is no manifest and it changes nothing, but with
# --in-place in a checkout an old manifest would leave out a package newly added to a
# Project.toml, and instantiate alone stops on it. `Pkg.Registry.add()` before it: unlike
# instantiate, resolve does not install the General registry into an empty depot (CI's,
# when its cache misses) and stops with "no registries have been installed"; with the
# registry present the call does nothing. `Pkg.Registry.update()` after it: resolve never
# updates a registry, so a depot kept between runs (CI's cache, the local depots below)
# would resolve against the registry of its first run and miss every later release.
suite_steps() {
    # The suite's flags go to the installs too: package images are compiled for the
    # flags of the process that asks, so a bounds-checked run that installed without
    # them would compile the whole tree a second time, serially, as it loads.
    lock_depot
    group "Install package dependencies"
    "$@" ${suiteflags[@]+"${suiteflags[@]}"} --project=. \
        -e 'using Pkg; Pkg.Registry.add(); Pkg.Registry.update(); Pkg.resolve(); Pkg.instantiate()'
    endgroup
    group "Install KernelAbstractions and FFTW for the suite"
    "$@" ${suiteflags[@]+"${suiteflags[@]}"} --project=test/ka \
        -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
    endgroup
    unlock_depot
    # Not `Pkg.test`: it forces bounds checking on, which disables every `@inbounds`
    # and so changes what test_performance.jl measures. --bounds asks for exactly that,
    # to find an index out of range that `@inbounds` hides; runtests.jl then leaves
    # test_performance.jl out.
    "$@" --project=. -t "$threads" ${suiteflags[@]+"${suiteflags[@]}"} test/runtests.jl \
        ${testfiles[@]+"${testfiles[@]}"}
}

# The documentation build, in the current directory, with the Julia command "$@".
docs_steps() {
    lock_depot
    group "Install package dependencies"
    "$@" --project=. \
        -e 'using Pkg; Pkg.Registry.add(); Pkg.Registry.update(); Pkg.resolve(); Pkg.instantiate()'
    endgroup
    unlock_depot
    "$@" --project=. docs/make.jl
}

# What --bounds adds to the suite's command line.
BOUNDS_FLAGS=(--check-bounds=yes --depwarn=error)

if ((inplace)); then
    if ((${#versions[@]} || parallel || fresh)); then
        echo "--in-place runs the julia on PATH in its own depot: -v, -j and --fresh-depot do not apply" >&2
        exit 2
    fi
    cd "$root"
    ((tests)) && suite_steps julia
    ((bounds)) && { suiteflags=("${BOUNDS_FLAGS[@]}"); suite_steps julia; suiteflags=(); }
    ((docs)) && docs_steps julia
    exit 0
fi

# --- locally: a copy of the tree, a juliaup channel and a depot per version --------------

command -v juliaup >/dev/null || { echo "juliaup is needed to run several Julia versions" >&2; exit 1; }
((${#versions[@]})) || read -r -a versions <<<"$(matrix_versions)"
dv=
if ((docs)); then
    dv=$(docs_version || true)
    [[ -n $dv ]] || { echo "no Julia version under setup-julia in .github/workflows/docs.yml" >&2; exit 1; }
fi
base=${HONGHU_CI_DIR:-$HOME/.cache/honghu-ci}
mkdir -p "$base"
base=$(cd "$base" && pwd)   # absolute: a task changes directory
tree="$base/trees/$(basename "$root")-$(printf %s "$root" | cksum | cut -d' ' -f1)"
mkdir -p "$tree"

# awk matches the channel itself and reads `juliaup status` to the end: a `grep -q` at the
# end of the pipe would exit at the first match, and juliaup, killed by SIGPIPE as it wrote
# the rest, would fail the pipeline under pipefail (ShellCheck SC2337). `(c "")` makes the
# comparison one of strings: two numeric strings compare as numbers, and 1.10 == 1.1.
ensure_channel() {
    juliaup status | awk -v c="$1" 'NR > 2 && ($1 == "*" ? $2 : $1) == (c "") {f = 1} END {exit !f}' ||
        { echo "installing Julia $1 with juliaup"; juliaup add "$1"; }
}

# The tracked and untracked files of the working tree, without the ignored ones. An `if`,
# not `&&`: when the last file is one deleted in the working tree, the status of `&&`
# would be the loop's, and stop the script without a message.
copy_tree() {
    rm -rf "$2"
    mkdir -p "$2"
    (cd "$1" && git ls-files -z --cached --others --exclude-standard |
        while IFS= read -r -d '' f; do if [[ -e $f ]]; then printf '%s\0' "$f"; fi; done |
        tar --null -T - -cf -) | tar -xf - -C "$2"
}

# One task (`suite`, `bounds` or `docs`) on one version: a fresh copy, an isolated depot
# (the version's bundled stdlib caches only, never ~/.julia), then the CI steps. The
# bounds-checked suite has a depot of its own, since it runs beside the ordinary suite of
# the same version, and two installs into one depot at once could collide.
#
# The docs task has its copy, and Quarto's cache, in a temporary folder of the local disk,
# removed when the task ends: on a network file system, where a home folder and $base often
# are, Quarto fails to open its cache (a database) or hangs as it renders.
run_task() {
    local task=$1 v=$2 work="$tree/work-$1-$2" depot="$base/depot-$2"
    if [[ $task == docs ]]; then
        scratch=$(mktemp -d "${TMPDIR:-/tmp}/honghu-docs.XXXXXX")
        trap 'rm -rf "$scratch"' EXIT   # of the task's own subshell
        work="$scratch/tree"
        export XDG_CACHE_HOME="$scratch/cache"
        mkdir "$XDG_CACHE_HOME"
    fi
    [[ $task == bounds ]] && depot="$base/depot-$2-bounds" && suiteflags=("${BOUNDS_FLAGS[@]}")
    ensure_channel "$v"
    depotlock="$depot.lock"
    # Every run holds its depot in shared mode to its end, so that --fresh-depot never
    # empties one that another checkout is using. (`<>`: on NFS a shared lock needs a file
    # open for reading, an exclusive one a file open for writing.)
    if command -v flock >/dev/null; then
        exec 6<>"$depot.use.lock"
        if ((fresh)); then
            flock -n 6 || { echo "--fresh-depot: another run is using $depot; try again when it has ended" >&2; exit 1; }
            rm -rf "$depot"
        fi
        flock -s 6
    elif ((fresh)); then
        rm -rf "$depot"
    fi
    mkdir -p "$depot"
    # Pkg's garbage collection would remove what only the copy of another checkout uses
    export JULIA_PKG_GC_AUTO=false
    local share
    share=$(julia +"$v" --startup-file=no -e 'print(normpath(Sys.BINDIR, "..", "share", "julia"))')
    copy_tree "$root" "$work"
    cd "$work"
    echo "Julia $(julia +"$v" --startup-file=no -e 'print(VERSION)'), depot $depot, tree $work"
    export JULIA_DEPOT_PATH="$depot:$share"
    # docs/make.jl stamps the reference pages with the commit; the copy has no .git
    GIT_DIR=$(git -C "$root" rev-parse --absolute-git-dir)
    # ... and `git status` from the copy must not write its stat data into the real
    # index, or hold index.lock while you commit
    export GIT_DIR GIT_OPTIONAL_LOCKS=0
    if [[ $task == docs ]]; then docs_steps julia +"$v"; else suite_steps julia +"$v"; fi
    cd "$tree"
    rm -rf "$work"
}

jobs=()
((tests)) && for v in "${versions[@]}"; do jobs+=("suite $v"); done
# A task of its own, with its own copy, depot, log and status file, so that it never
# reports the result of an ordinary run of the same version, or the reverse.
((bounds)) && jobs+=("bounds ${versions[${#versions[@]}-1]}")
((docs)) && jobs+=("docs $dv")

# A second run of a task in this checkout would remove the copy and the log of the first.
# The runs hold the locks open, so they last until every process of this run has ended.
if command -v flock >/dev/null; then
    for job in "${jobs[@]}"; do
        exec {fd}>"$tree/${job/ /-}.lock"
        flock -n "$fd" || { echo "test/ci.sh is already running '$job' in this checkout (lock: $tree/${job/ /-}.lock)" >&2; exit 1; }
    done
fi

for n in "${!jobs[@]}"; do
    read -r task v <<<"${jobs[$n]}"
    log="$tree/$task-$v.log"
    rm -f "$log.status"
    # `set +e` to collect the status, `set -e` again inside the job, so that it stops at
    # its first failed step
    if ((parallel)); then
        # the docs job, last, may share a depot with a suite job: it starts after them
        [[ $task == docs ]] && wait
        ( start=$SECONDS; set +e; (set -e; run_task "$task" "$v") >"$log" 2>&1; rc=$?
          echo "$rc $((SECONDS - start))" >"$log.status" ) &
    else
        group "$task on Julia $v (log: $log)"
        start=$SECONDS
        set +e; (set -e; run_task "$task" "$v") 2>&1 | tee "$log"; rc=${PIPESTATUS[0]}; set -e
        echo "$rc $((SECONDS - start))" >"$log.status"
    fi
done
((parallel)) && { echo "running ${jobs[*]/%/;} logs in $tree"; wait; }

fail=0
echo
for job in "${jobs[@]}"; do
    read -r task v <<<"$job"
    read -r rc s <"$tree/$task-$v.log.status"
    ((rc)) && fail=1
    printf '%-6s Julia %-6s %-5s %3d min %02d s   %s\n' "$task" "$v" \
        "$( ((rc)) && echo FAIL || echo pass)" $((s / 60)) $((s % 60)) "$tree/$task-$v.log"
done
exit $fail
