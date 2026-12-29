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

echo "== lint"
uvx zizmor@1.33.1 --offline --quiet .
# The versions lint.yml runs, so that a new release cannot fail here and not on CI.
uvx --with shellcheck-py==0.12.0.1 --from actionlint-py==1.7.12.25 actionlint
git ls-files -z '*.sh' | xargs -0 uvx --from shellcheck-py==0.12.0.1 shellcheck
python3 test/test_pr.py
echo "lint passed"
echo

if ((docsonly)); then
    test/ci.sh --docs-only
elif ((nodocs)); then
    test/ci.sh -j --bounds
else
    test/ci.sh -j --bounds --docs
fi

echo
echo "test/pre-pr.sh passed in $(((SECONDS - start) / 60)) min, at $(git rev-parse --short HEAD)."
if ((nodocs)); then
    echo "The docs build was skipped (--no-docs): run test/pre-pr.sh --docs-only where Quarto is installed."
fi
if [[ -n $(git status --porcelain) ]]; then
    echo "The working tree has uncommitted changes, and they were tested: commit them as they are."
fi
