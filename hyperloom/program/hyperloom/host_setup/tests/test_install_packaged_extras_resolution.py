# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Guards that the packaged install resolves extras off the installed wheel.

The packaged branch of ensure_inference_optimizer() names the runtime deps by
EXTRA (`hyperloom-inference_optimizer[llm,forge]`) so pyproject.toml stays the
single source of truth. That only holds if pip can SEE the wheel it is naming.

The wheel lands via `pip install --target`, in REPO_ROOT or in a folder of the
project REPO_ROOT names, and such a dir is not on the default sys.path. pip
discovers installed distributions from sys.path and does NOT scan the cwd, so
with that dir absent from PYTHONPATH the name misses the local wheel and resolves from the package index instead -- installing the
last PUBLISHED release's metadata. An extra introduced in the version under
development is then invisible, so a packaged install never gets it.

The failure is silent in both directions: the neighbouring
`import hyperloom.host_setup` guard runs as `python -c` (cwd on
sys.path), so it passes from the wheel's dir even when pip cannot see the wheel.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from hyperloom_common.checkout import checkout_of, package_dir


REPO_ROOT = checkout_of(Path(__file__).resolve().parents[2])
INSTALL_SH = package_dir(REPO_ROOT, "hyperloom") / "host_setup" / "assets" / "install.sh"

DIST = "hyperloom-inference_optimizer"


def _extract_func(name: str) -> str:
    text = INSTALL_SH.read_text(encoding="utf-8")
    m = re.search(rf"^{re.escape(name)}\(\) \{{.*?^\}}", text, re.S | re.M)
    assert m, f"could not locate {name}() in install.sh"
    return m.group(0)


# Records the PYTHONPATH each pip invocation actually carried. The real interpreter answers where the package is
# imported from; every other import probe succeeds, so the run reaches the pip call the way a healthy install does.
_FAKE_PYTHON = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import os, sys

    args = sys.argv[1:]
    if args[:2] == ["-m", "pip"] and "install" in args:
        with open(os.environ["PIPLOG"], "a") as f:
            f.write(os.environ.get("PYTHONPATH", "") + "\\t" + " ".join(args) + "\\n")
    elif "hyperloom.host_setup" in args[-1]:
        os.execv(sys.executable, [sys.executable, "-S", *args])
    sys.exit(0)
    """
)


def _harness(repo_root: Path) -> str:
    parts = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'log()  { echo "[log] $*"; }',
        'warn() { echo "[warn] $*" >&2; }',
        'die()  { echo "[die] $*" >&2; exit 1; }',
        "CHECK_ONLY=0",
        "DRY_RUN=0",
        "PIP_EXTRA=()",
        "HYPERLOOM_PACKAGED_INSTALL=1",
        f'REPO_ROOT="{repo_root}"',
        'PYTHON="$FAKE_PYTHON"',
        _extract_func("_check_kernelforge_ready"),
        _extract_func("ensure_inference_optimizer"),
        "ensure_inference_optimizer",
    ]
    return "\n\n".join(parts) + "\n"


def _run(tmp_path: Path, *, pythonpath: str | None = None, repo_root: Path | None = None):
    """Run the packaged branch from a `pip install --target` dir, which ``REPO_ROOT`` is when ``repo_root`` is not
    given."""
    target_root = tmp_path / "target-root"
    (target_root / "hyperloom" / "host_setup").mkdir(parents=True)
    for package in ("hyperloom", "hyperloom/host_setup"):
        (target_root / package / "__init__.py").touch()
    fake_py = tmp_path / "fakepy"
    fake_py.write_text(_FAKE_PYTHON, encoding="utf-8")
    fake_py.chmod(0o755)
    piplog = tmp_path / "pip.log"
    piplog.write_text("", encoding="utf-8")
    script = tmp_path / "harness.sh"
    script.write_text(_harness(repo_root or target_root), encoding="utf-8")

    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "FAKE_PYTHON": str(fake_py),
        "PIPLOG": str(piplog),
    }
    # Default: no PYTHONPATH, which is the state after the .env scrub unsets it.
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath

    proc = subprocess.run(
        ["bash", str(script)],
        cwd=target_root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        env=env,
    )
    return proc, target_root, piplog.read_text(encoding="utf-8")


def _extras_call(piplog: str) -> tuple[str, str]:
    lines = [ln for ln in piplog.splitlines() if f"{DIST}[" in ln]
    assert len(lines) == 1, f"expected exactly one extras install, got:\n{piplog}"
    seen_pythonpath, argv = lines[0].split("\t", 1)
    return seen_pythonpath, argv


@pytest.mark.parametrize("above", [False, True], ids=["in-repo-root", "below-repo-root"])
def test_extras_install_can_see_the_target_dir(tmp_path: Path, above: bool) -> None:
    # Without its dir on PYTHONPATH pip cannot see the --target wheel and
    # silently resolves the distribution from the index instead.
    proc, target_root, piplog = _run(tmp_path, repo_root=tmp_path if above else None)
    assert proc.returncode == 0, proc.stdout
    seen_pythonpath, argv = _extras_call(piplog)
    assert str(target_root) in seen_pythonpath.split(":"), (
        f"the extras install ran with PYTHONPATH={seen_pythonpath!r}, which does not "
        f"contain the --target dir {target_root}; pip will resolve {DIST} from the "
        f"index and read the last published release's extras.\nargv: {argv}"
    )


def test_a_preexisting_pythonpath_is_preserved(tmp_path: Path) -> None:
    # An isolated framework venv puts its own entries here; dropping them would
    # shadow that venv's torch, so the folders are prepended rather than replacing.
    proc, target_root, piplog = _run(tmp_path, pythonpath="/opt/pre-existing")
    assert proc.returncode == 0, proc.stdout
    seen_pythonpath, _ = _extras_call(piplog)
    assert list(dict.fromkeys(seen_pythonpath.split(":"))) == [str(target_root), "/opt/pre-existing"]


def test_source_checkout_branch_still_installs_from_the_local_path() -> None:
    # The editable branch already names a path, so it resolves in-tree with no
    # PYTHONPATH help; it must stay a local install and never become a name.
    body = _extract_func("ensure_inference_optimizer")
    assert '-e "${REPO_ROOT}[test]"' in body, "the source-checkout branch must install the local project"
    code = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("#"))
    assert code.count(f'"{DIST}[') == 1, f"only the packaged branch may name {DIST} by distribution:\n{code}"


def test_both_branches_probe_a_module_the_wheel_ships_without_third_party_deps() -> None:
    probes = re.findall(r"\bimport (hyperloom\.[\w.]+)", _extract_func("ensure_inference_optimizer"))
    assert len(probes) == 2, probes
    for module in probes:
        subprocess.run(
            [sys.executable, "-S", "-c", f"import {module}"],
            check=True,
            env={"PYTHONPATH": str(package_dir(REPO_ROOT, "hyperloom").parent)},
        )


#: Where the package is below the root in a ``pip install --target`` workspace, and in a checkout.
_WORKSPACE, _CHECKOUT = "hyperloom", "hyperloom/program/hyperloom"


@pytest.mark.parametrize(
    ("places", "pyproject", "script", "packaged"),
    [
        ([_WORKSPACE], False, _WORKSPACE, "1"),
        ([_WORKSPACE], True, _WORKSPACE, "1"),
        ([], True, "site-packages/hyperloom", "1"),
        ([_CHECKOUT], True, _CHECKOUT, "0"),
        ([_CHECKOUT], True, "site-packages/hyperloom", "0"),
        ([_CHECKOUT, _WORKSPACE], True, _CHECKOUT, "0"),
        (["hyperloom/workspace/hyperloom"], True, "hyperloom/workspace/hyperloom", "1"),
    ],
    ids=[
        "workspace",
        "workspace-that-is-a-project",
        "project-named-to-an-installed-copy",
        "checkout",
        "checkout-named-to-an-installed-copy",
        "checkout-a-wheel-was-put-in",
        "project-with-a-workspace-in-its-folder-hyperloom",
    ],
)
def test_what_is_taken_for_a_packaged_install(
    tmp_path: Path, places: list[str], pyproject: bool, script: str, packaged: str
) -> None:
    """``places``: where the root has the package; ``script``: the package folder install.sh runs from."""
    text = INSTALL_SH.read_text(encoding="utf-8")
    detection = re.search(r"^HYPERLOOM_PACKAGED_INSTALL=.*?^fi$", text, re.S | re.M)
    assert detection, "install.sh no longer derives HYPERLOOM_PACKAGED_INSTALL"
    for package in (*places, script):
        (tmp_path / package / "host_setup" / "assets").mkdir(parents=True, exist_ok=True)
        (tmp_path / package / "__init__.py").touch()
        if package != _CHECKOUT:  # An installed copy has the shared helpers beside the package.
            (tmp_path / package).with_name("hyperloom_common").mkdir(exist_ok=True)
            (tmp_path / package).with_name("hyperloom_common").joinpath("__init__.py").touch()
    if pyproject:
        (tmp_path / "pyproject.toml").touch()
    runtime_env = tmp_path / script / "host_setup" / "assets" / "runtime_env.sh"
    shutil.copy(INSTALL_SH.with_name("runtime_env.sh"), runtime_env)
    shell = f'. "{runtime_env}"\nREPO_ROOT="{tmp_path}"\n{detection.group(0)}\necho "$HYPERLOOM_PACKAGED_INSTALL"\n'

    assert subprocess.run(["bash", "-c", shell], check=True, capture_output=True, text=True).stdout.strip() == packaged
