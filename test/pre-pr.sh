#!/usr/bin/env bash
# Run on this machine every check that GitHub CI runs on a pull request. Optional: CI is
# the check that counts, and this finds a failure before the push.
#
#   1. the lint of .github/workflows/lint.yml: zizmor, actionlint, ShellCheck (seconds)
#   2. test/ci.sh -j --bounds --docs, at the same time where they can be:
#        the suite on every Julia version of the CI matrix (1.10, 1.13),
#        the suite with bounds checking on and deprecations as errors (newest version),
#        then the documentation build, as docs.yml does it
#
# CI runs them on x86 Linux, and only some of its runners have AVX-512. Julia compiles the
# kernels for the CPU it runs on, so this machine may run other vectorised loops than CI,
# and an ARM one skips `StaticRows`.
#
# A pass on a clean checkout is recorded on the pull request of the branch, on the commit it
# tested (`test/pr.py passed`): the maintainer may merge on it without waiting for CI
# (CONTRIBUTING.md, "What CI checks"). Before the commit is pushed, the script prints the
# command to run after the push.
#
#   test/pre-pr.sh               # everything, about as long as the slowest suite plus the docs
#   test/pre-pr.sh --docs-only   # a change to documentation alone: the lint and the docs build
#   test/pre-pr.sh --no-docs     # all but the docs build, on a machine without Quarto
#
# Needs juliaup, uv (for the lint tools) and Quarto (not with --no-docs). Logs:
# $HONGHU_CI_DIR, default ~/.cache/honghu-ci.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }

root=$(cd "$(dirname "$0")/.." && pwd)
docsonly=0
nodocs=0
while (($#)); do
    case $1 in
        --docs-only) docsonly=1; shift ;;
        --no-docs) nodocs=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument $1 (see --help)" >&2; exit 2 ;;
    esac
done
if ((docsonly && nodocs)); then
    echo "--docs-only and --no-docs leave nothing but the lint to run" >&2
    exit 2
fi

missing=()
command -v juliaup >/dev/null || missing+=("juliaup (https://github.com/JuliaLang/juliaup)")
command -v uvx >/dev/null || missing+=("uv (https://docs.astral.sh/uv/)")
((nodocs)) || command -v quarto >/dev/null || missing+=("Quarto 1.9 or newer (https://quarto.org/)")
if ((${#missing[@]})); then
    printf 'test/pre-pr.sh needs:\n' >&2
    printf '  %s\n' "${missing[@]}" >&2
    exit 1
fi

cd "$root"
start=$SECONDS
commit=$(git rev-parse HEAD)
# What the run tests is the commit only if nothing is uncommitted or untracked, now and at the
# end: test/ci.sh copies the tree when a task starts, and the docs task starts last.
clean=1
[[ -z $(git status --porcelain) ]] || clean=0

echo "== lint"
uvx zizmor@1.33.1 --offline --quiet .
# The versions lint.yml runs, so that a new release cannot fail here and not on CI.
uvx --with shellcheck-py==0.12.0.1 --from actionlint-py==1.7.12.25 actionlint
git ls-files -z '*.sh' | xargs -0 uvx --from shellcheck-py==0.12.0.1 shellcheck
python3 test/test_pr.py
echo "lint passed"
echo

out=$(mktemp)
trap 'rm -f "$out"' EXIT
if ((docsonly)); then
    flags=(--docs-only)
elif ((nodocs)); then
    flags=(-j --bounds)
else
    flags=(-j --bounds --docs)
fi
test/ci.sh "${flags[@]}" | tee "$out"

# What passed, from the table that test/ci.sh ends with ("suite  Julia 1.13  pass  4 min 02 s
# <log>") and the logs it names: the exact Julia version, and the number of tests.
ran=
while read -r task _ _ _ _ _ _ _ log; do
    version=$(sed -n 's/^Julia \([0-9][^,]*\), depot.*/\1/p' "$log" | head -n1)
    count=$(sed -n 's/^Honghu  *| *\([0-9][0-9]*\) .*/\1/p' "$log" | tail -n1)
    [[ $task == docs || -n $count ]] || { echo "no number of tests in $log" >&2; exit 1; }
    ran+="$task $version${count:+ $count tests}, "
done < <(grep -E '^(suite|bounds|docs) +Julia [^ ]+ +pass ' "$out")
ran+=lint
((docsonly)) && ran="NO SUITE: $ran"
((nodocs)) && ran="NO DOCS BUILD: $ran"

echo
echo "test/pre-pr.sh passed in $(((SECONDS - start) / 60)) min, at $(git rev-parse --short HEAD)."
if ((nodocs)); then
    echo "The docs build was skipped (--no-docs): run test/pre-pr.sh --docs-only where Quarto is installed."
fi
if [[ -n $(git status --porcelain) ]]; then
    echo "The working tree has uncommitted changes, and they were tested: commit them as they are."
fi
if ((!clean)) || [[ -n $(git status --porcelain) || $(git rev-parse HEAD) != "$commit" ]]; then
    echo "Not recorded on the pull request: the checkout was not clean, or changed during the run."
elif ! python3 test/pr.py passed "$commit" "$ran"; then
    printf 'Not recorded. Once the commit is on an open pull request, run:\n  test/pr.py passed %s "%s"\n' "${commit:0:7}" "$ran"
fi
