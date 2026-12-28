# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Install a built wheel into an empty folder and ask the installed copy for the engine.

``check_wheel_contents.py`` reads the wheel; this installs it as ``pip install --target`` does and runs what it
installed. With ``HYPERLOOM_ENGINE_ROOT`` unset, and asked from a folder that is in no checkout, the installed
package must find the engine its own wheel carries (``hyperloom.common.engine_location``), and that engine must
start from where it is installed: ``--autonomous-agent engine`` rests on both.

Nothing is fetched: the wheel is installed without its requirements. The lookup needs none of them. The engine
imports them when it starts (``dependencies`` in ``pyproject.toml``), so its start is asked of an interpreter that
has them, and one that lacks any is told so apart from a wheel that is wrong.

Exit code 0: both hold. 1: the wheel is wrong. 3: the copy finds its engine, and this interpreter lacks a
requirement of the wheel, so the engine's start was not asked.

Usage: python scripts/check_wheel_install.py dist/*.whl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess  # nosec B404 - runs pip and the copy it installed, both with this interpreter
import sys
import tempfile
from importlib import metadata
from pathlib import Path

_ENGINE_ROOT = "HYPERLOOM_ENGINE_ROOT"
_ASK = "from hyperloom.common.engine_location import engine_root; print(engine_root())"
_WRONG, _NOT_STARTED = 1, 3


class Lacking(Exception):
    """This interpreter has no distribution for the requirements named, which the installed copy declares."""


def _python(argv: list[str], cwd: Path, site: Path) -> subprocess.CompletedProcess[str]:
    """Run this interpreter in ``cwd``, importing from ``site`` first, with the engine's variable unset.

    What the caller's ``PYTHONPATH`` names stays importable behind ``site``: an interpreter may get its packages
    that way, and ``lacking`` asks this process, which has them.
    """
    env = {name: value for name, value in os.environ.items() if name != _ENGINE_ROOT}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(site), os.environ.get("PYTHONPATH")]))
    return subprocess.run([sys.executable, *argv], cwd=cwd, env=env, capture_output=True, text=True, check=False)  # nosec B603


def _last_line(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[-1] if lines else "it said nothing"


def _has(requirement: str) -> bool:
    name = re.split(r"[^A-Za-z0-9._-]", requirement, maxsplit=1)[0]
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def lacking(site: Path) -> list[str]:
    """The requirements of the copy installed in ``site`` that this interpreter has no distribution for.

    Only what every install of the copy requires: a requirement with a marker is for an extra, or for some
    interpreters, and is not asked.
    """
    declared = [line for copy in metadata.distributions(path=[str(site)]) for line in copy.requires or []]
    return [line for line in declared if ";" not in line and not _has(line)]


def engine_errors(site: Path, elsewhere: Path) -> list[str]:
    """What is wrong with the engine of the copy installed in ``site``, asked from the folder ``elsewhere``.

    Raises ``Lacking`` once the copy has found its engine, when this interpreter lacks a requirement of the copy:
    the engine's start would then fail for the interpreter's sake and say nothing of the wheel.
    """
    asked = _python(["-c", _ASK], elsewhere, site)
    if asked.returncode != 0:
        return [f"the installed copy finds no engine: {_last_line(asked.stderr)}"]
    engine = Path(asked.stdout.strip())
    if site.resolve() not in engine.resolve().parents:
        return [f"the installed copy takes its engine from {engine}, which is not what the wheel installed"]
    if missing := lacking(site):
        raise Lacking(", ".join(missing))
    started = _python(["-m", "arbor", "version", "--json"], engine, site)
    if started.returncode != 0:
        return [f"the engine in {engine} does not start (exit code {started.returncode}): {_last_line(started.stderr)}"]
    try:
        json.loads(started.stdout)
    except ValueError:
        return [f"the engine in {engine} gave no JSON for its version: {_last_line(started.stdout)}"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, help="path to the built .whl")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as scratch:
        site, elsewhere = Path(scratch, "site"), Path(scratch, "elsewhere")
        elsewhere.mkdir()
        pip = [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(site), str(args.wheel)]
        try:
            if subprocess.run(pip, check=False).returncode != 0:  # nosec B603
                errors = ["pip could not install the wheel into an empty folder"]
            else:
                errors = engine_errors(site, elsewhere)
        except Lacking as missing:
            print(
                f"NOT STARTED {args.wheel.name}: the copy finds the engine it carries. This interpreter lacks what "
                f"the wheel requires ({missing}), which the engine imports, so the engine's start was not asked",
                file=sys.stderr,
            )
            return _NOT_STARTED

    if errors:
        print(f"FAIL {args.wheel.name}: {len(errors)} problem(s)", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return _WRONG

    print(f"OK {args.wheel.name}: installed, the copy finds the engine it carries, and that engine starts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
