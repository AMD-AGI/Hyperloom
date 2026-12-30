# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Install a built wheel into an empty folder and ask the installed copy for the engine.

``check_wheel_contents.py`` reads the wheel; this installs it as ``pip install --target`` does and runs what it
installed. With ``HYPERLOOM_ENGINE_ROOT`` unset, and asked from a folder that is in no checkout, the installed
package must find the engine its own wheel carries (``hyperloom.common.engine_location``), and that engine must
start from where it is installed: ``--autonomous-agent engine`` rests on both.

pip installs the wheel with what it requires (``dependencies`` in ``pyproject.toml``), as a plain ``pip install``
does for a user. The engine imports one of them, PyYAML, when it starts, and the copy in the empty folder holds
them whatever the interpreter that runs the check has. So pip fetches them from wherever the caller's pip is set
to look (the package index, a mirror, a folder of wheels), and where it cannot, the check fails.

Exit code 0: both hold. 1: the wheel is wrong, or pip could not install it with what it requires.

Usage: python scripts/check_wheel_install.py dist/*.whl
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess  # nosec B404 - runs pip and the copy it installed, both with this interpreter
import sys
import tempfile
from pathlib import Path

_ENGINE_ROOT = "HYPERLOOM_ENGINE_ROOT"
_ASK = "from hyperloom.common.engine_location import engine_root; print(engine_root())"


def _python(argv: list[str], cwd: Path, site: Path) -> subprocess.CompletedProcess[str]:
    """Run this interpreter in ``cwd``, importing from ``site`` first, with the engine's variable unset.

    What the caller's ``PYTHONPATH`` names stays importable behind ``site``: an interpreter may get its packages
    that way.
    """
    env = {name: value for name, value in os.environ.items() if name != _ENGINE_ROOT}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(site), os.environ.get("PYTHONPATH")]))
    return subprocess.run([sys.executable, *argv], cwd=cwd, env=env, capture_output=True, text=True, check=False)  # nosec B603


def _last_line(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[-1] if lines else "it said nothing"


def engine_errors(site: Path, elsewhere: Path) -> list[str]:
    """What is wrong with the engine of the copy installed in ``site``, asked from the folder ``elsewhere``."""
    asked = _python(["-c", _ASK], elsewhere, site)
    if asked.returncode != 0:
        return [f"the installed copy finds no engine: {_last_line(asked.stderr)}"]
    engine = Path(asked.stdout.strip())
    if site.resolve() not in engine.resolve().parents:
        return [f"the installed copy takes its engine from {engine}, which is not what the wheel installed"]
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
        # No ``--no-deps``: the copy gets what the wheel requires, as a user's install does. pip says why where
        # it cannot get one, on this process's own output.
        pip = [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(site), str(args.wheel)]
        if subprocess.run(pip, check=False).returncode != 0:  # nosec B603
            errors = ["pip could not install the wheel, with what it requires, into an empty folder"]
        else:
            errors = engine_errors(site, elsewhere)

    if errors:
        print(f"FAIL {args.wheel.name}: {len(errors)} problem(s)", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print(f"OK {args.wheel.name}: installed, the copy finds the engine it carries, and that engine starts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
