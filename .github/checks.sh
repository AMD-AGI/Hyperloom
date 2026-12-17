#!/bin/bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# The checks every commit of Hyperloom 2.0 is held to, one function a check. The `checks` workflow runs each in a
# job of its own, and anyone may run them from a clone, before a push:
#
#   bash .github/checks.sh tree secrets lint imports tests       # or: all, which also builds the wheel
#
# Each check takes its tool from the PATH, or from the variable named here. The names are the checks' own: the
# tests run under them, and a plain name such as PYTHON is one the commands themselves read.
#
#   tree      CHECKS_REUSE     reuse 6.3.0
#   secrets   CHECKS_GITLEAKS  gitleaks 8.28.0
#   lint      CHECKS_RUFF      ruff 0.16.2 (the lint rules, and the format: `ruff format .` before a commit)
#   imports   CHECKS_PYTHON    a Python with import-linter 2.15
#   tests     CHECKS_PYTHON    a Python with the tree and its development extras: pip install -e ".[dev]"
#   package   CHECKS_PYTHON    a Python with build 1.2.2.post1; the build fetches its own tools over the network
#   docs      CHECKS_PYTHON    a Python with docs/sphinx/requirements.txt; a clone, and the network (not in `all`)
#
# The engine (`arbor/`) is a submodule of another repository. Without it the tests that need an engine skip;
# HYPERLOOM_TEST_ENGINE_ROOT names a checkout of it.
set -euo pipefail
cd "$(dirname "$0")/.."

# Held under names no environment has: a variable that is exported stays exported when it is set here, and the
# tests would run under it.
py=${CHECKS_PYTHON:-python}
reuse=${CHECKS_REUSE:-reuse}
ruff=${CHECKS_RUFF:-ruff}
gitleaks=${CHECKS_GITLEAKS:-gitleaks}

# The files as they are committed: no carriage return in a source file, the scripts that are run by their path
# are executable (those a host runs, and a release leg's runner), and every file has its copyright and licence. It
# reads the checkout as it is, so it runs before anything is installed into the tree.
check_tree() {
  local found bad=0 f
  found=$(grep -rlI $'\r' --include='*.py' --include='*.sh' --include='*.md' --include='*.toml' --include='*.yml' \
            hyperloom tests .github setup.py pyproject.toml || true)
  if [ -n "$found" ]; then
    echo "These files hold a carriage return. Commit them with LF line ends:"
    echo "$found"
    bad=1
  fi
  for f in inference_suite/install.sh inference_suite/load/scripts/xdit.sh \
           hyperloom/host_setup/assets/install_baremetal.sh .github/pre-release/run-leg.sh; do
    if [ ! -x "$f" ]; then
      echo "$f is not executable: git update-index --chmod=+x $f"
      bad=1
    fi
  done
  "$reuse" lint || bad=1
  return "$bad"
}

# Nothing that looks like a credential: in the tree, and in the commits that are on their way to the branch. A
# secret that one commit adds and a later one takes out is not in the tree. A finding is named by its rule, file
# and line; --redact keeps its value out of the output.
#
# The commits are given in one of two ways:
#   CHECKS_COMMITS            a file with them, as `git log -p` writes them (before a push, from another clone)
#   CHECKS_BASE, CHECKS_HEAD  a range of this repository's own (CHECKS_HEAD defaults to HEAD)
check_secrets() {
  local head held
  "$gitleaks" dir --config=.gitleaks.toml --redact --no-banner --verbose .
  if [ -s "${CHECKS_COMMITS:-}" ]; then
    held=$(mktemp -d)
    cp "$CHECKS_COMMITS" "$held/commits.patch"
    "$gitleaks" dir --config="$PWD/.gitleaks.toml" --redact --no-banner --verbose "$held"
  elif [ -n "${CHECKS_BASE:-}" ] && git cat-file -e "$CHECKS_BASE^{commit}" 2>/dev/null; then
    head=${CHECKS_HEAD:-HEAD}
    git cat-file -e "$head^{commit}" 2>/dev/null || head=HEAD
    "$gitleaks" git --config=.gitleaks.toml --log-opts="$CHECKS_BASE..$head" --redact --no-banner --verbose .
  else
    echo "No commits were given to read (a new branch, or none named): the tree was scanned."
  fi
}

# Hyperloom 1.x's lint rules and its format, on the tree's own code. The rules are in pyproject.toml, and so is what
# the format leaves alone. Both are run, so that one run says all there is to mend.
check_lint() {
  local bad=0
  "$ruff" check --no-cache . || bad=1
  if ! "$ruff" format --check --no-cache .; then
    echo "A file is off the format (above). \`ruff format .\` from the root of the tree puts it on,"
    echo "with the ruff this script's head names."
    bad=1
  fi
  return "$bad"
}

# The architecture contracts in .importlinter, read from the source tree: nothing of the project is installed.
check_imports() {
  "$py" -c "from importlinter.cli import lint_imports_command; lint_imports_command()" --no-cache
}

# The tree's own tests, the carried installer's and the carried quantizer's, the contract tests of the carried
# suite, the test of where a checkout keeps its packages, and every test of the carried knowledge base: its
# three commands are part of what a user installs, and its tests need no network.
check_tests() {
  "$py" -B -m pytest tests hyperloom/host_setup hyperloom/quantization \
    inference_suite/tests/test_import_contracts.py inference_suite/tests/test_staging.py hyperloom_kb/tests \
    hyperloom_common/tests/test_checkout.py \
    -n "${CHECKS_WORKERS:-4}" -q -p no:cacheprovider
}

# The wheel, built without the engine whatever the environment asks: what it holds, and its commands started in an
# environment that has the wheel and nothing else. The package requires nothing at install, and each `hyperloom`
# command must start there. The build writes build/ and an .egg-info folder into the tree.
check_package() {
  local out
  out=$(mktemp -d)
  HYPERLOOM_WHEEL_ENGINE="" "$py" -m build --wheel --outdir "$out/dist"
  "$py" tests/wheel_contents.py "$out"/dist/*.whl
  "$py" -m venv "$out/empty"
  "$out/empty/bin/python" -m pip install --quiet "$out"/dist/*.whl
  "$py" tests/wheel_contents.py --installed "$out/empty"
}

# The documentation site builds, and nothing that Sphinx only warns of names a page of this tree: a reference
# that leads nowhere, a page outside the table of contents. Built into a scratch folder and never published.
# The theme asks git which repository and branch the pages come from, so the tree must be a clone, and it
# fetches a few small files as it starts, so the build needs the network: it is tried twice. The theme's own
# warnings (a project list, other sites' inventories) name no file of ours and are let through.
check_docs() {
  local out log tries=0
  out=$(mktemp -d)
  log=$out/sphinx.log
  until "$py" -m sphinx -b html docs "$out/html" > "$log" 2>&1; do
    tries=$((tries + 1))
    if [ "$tries" -ge 2 ]; then
      tail -25 "$log"
      return 1
    fi
    echo "the build failed; once more in 20 seconds (the theme fetches files as it starts)"
    sleep 20
  done
  grep -E "^build succeeded" "$log" | tail -1 || true
  if grep -E '/docs/[^ :]+:[0-9]*: (WARNING|ERROR|CRITICAL)' "$log" | sort -u | grep .; then
    echo "Sphinx warns of a page of this tree (above): mend the page"
    return 1
  fi
}

main() {
  local name
  if [ $# -eq 0 ]; then
    echo "usage: bash .github/checks.sh <check>...   (tree, secrets, lint, imports, tests, package, docs; or all)" >&2
    exit 2
  fi
  [ "$1" != all ] || set -- tree secrets lint imports tests package
  for name in "$@"; do
    case "$name" in
      tree | secrets | lint | imports | tests | package | docs) ;;
      *)
        echo "no such check: $name (tree, secrets, lint, imports, tests, package, docs; or all)" >&2
        exit 2
        ;;
    esac
  done
  for name in "$@"; do
    echo "== $name"
    "check_$name"
  done
}

main "$@"
