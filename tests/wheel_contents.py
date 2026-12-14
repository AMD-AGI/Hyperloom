# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a built wheel of this tree must hold and must not, and whether its commands start where nothing else is
installed. No test: a script the ``checks`` workflow runs on the wheel it builds, and anyone may run by hand.

    python -m build --wheel --outdir dist                       # without HYPERLOOM_WHEEL_ENGINE
    python tests/wheel_contents.py dist/*.whl                   # what it holds
    python -m venv /tmp/empty && /tmp/empty/bin/pip install dist/*.whl
    python tests/wheel_contents.py --installed /tmp/empty       # its commands, started

A wheel anyone may have carries no engine: the engine is a repository of its own. ``--carries-engine`` is for a
wheel that was built to carry one, and holds it to that.

Each function returns what is wrong, one line a problem; an empty list is a pass. ``tests/test_wheel_contents.py``
holds them to wheels made by hand.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the same parser, under the name it had before 3.11
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
#: The packages a wheel is built from (``[tool.setuptools.packages.find]``).
PACKAGES = ("hyperloom", "hyperloom_common", "inference_suite", "kernelforge", "hyperloom_kb")
#: Where a build carries the engine when asked (``setup.py``).
ENGINE = "hyperloom/_engine/"
#: Folders of a package that are not part of the distribution.
NOT_SHIPPED = ("tests", "testing")


# What the tree declares is read once for each tree: a check asks for it many times.


@functools.lru_cache(maxsize=None)
def project(tree: Path = ROOT) -> dict:
    return tomllib.loads((tree / "pyproject.toml").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def modules(tree: Path = ROOT) -> tuple[str, ...]:
    """The modules of the tree's packages that a wheel must hold: every ``.py`` outside a test folder."""
    found = []
    for package in PACKAGES:
        for path in sorted((tree / package).rglob("*.py")):
            name = path.relative_to(tree).as_posix()
            if not set(name.split("/")) & set(NOT_SHIPPED) and not name.startswith(ENGINE):
                found.append(name)
    return tuple(found)


@functools.lru_cache(maxsize=None)
def package_data(tree: Path = ROOT) -> tuple[str, ...]:
    """The files the packaging file declares as a package's data, as the tree has them."""
    found = []
    for package, patterns in project(tree)["tool"]["setuptools"]["package-data"].items():
        folder = tree / package.replace(".", "/")
        for pattern in patterns:
            found += [path.relative_to(tree).as_posix() for path in sorted(folder.glob(pattern)) if path.is_file()]
    return tuple(name for name in found if "__pycache__" not in name and not name.endswith(".pyc"))


def data_files(tree: Path = ROOT) -> tuple[str, ...]:
    """The files the packaging file installs outside the packages, as a wheel names them below its data folder."""
    declared = project(tree)["tool"]["setuptools"]["data-files"]
    return tuple(f"{place}/{Path(source).name}" for place, sources in declared.items() for source in sources)


def problems(wheel: Path, tree: Path = ROOT, carries_engine: bool = False) -> list[str]:
    """What is wrong with what ``wheel`` holds, against the tree it was built from."""
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        held = set(names)
        info = sorted({name.split("/")[0] for name in names if name.split("/")[0].endswith(".dist-info")})
        if len(info) != 1:
            return [f"the wheel has {len(info)} .dist-info folders, not one"]
        dist = info[0][: -len(".dist-info")]
        metadata = (
            archive.read(f"{dist}.dist-info/METADATA").decode("utf-8") if f"{dist}.dist-info/METADATA" in held else ""
        )
        entry_points = (
            archive.read(f"{dist}.dist-info/entry_points.txt").decode("utf-8")
            if f"{dist}.dist-info/entry_points.txt" in held
            else ""
        )
    wrong = []
    declared = project(tree)["project"]

    # The engine: never in a wheel anyone may have, and whole in one that was built to carry it.
    engine = [name for name in names if name.startswith(ENGINE)]
    if engine and not carries_engine:
        wrong.append(
            f"the wheel carries the engine ({len(engine)} files under {ENGINE}): build it without HYPERLOOM_WHEEL_ENGINE"
        )
    if carries_engine and f"{ENGINE}arbor/__main__.py" not in held:
        wrong.append(f"the wheel was to carry the engine and has no {ENGINE}arbor/__main__.py")

    # Nothing but the packages, their metadata and their data files.
    allowed = {*PACKAGES, f"{dist}.dist-info", f"{dist}.data"}
    for top in sorted({name.split("/")[0] for name in names} - allowed):
        wrong.append(f"the wheel holds {top}/, which is no package of the distribution")
    own = [name for name in names if not name.startswith(ENGINE)]
    for name in own:
        parts = name.split("/")
        if set(parts[:-1]) & set(NOT_SHIPPED) and parts[0] in PACKAGES:
            wrong.append(f"the wheel holds a test folder's file: {name}")
        if name.endswith(".pyc") or "__pycache__" in parts:
            wrong.append(f"the wheel holds a compiled file: {name}")

    # Every module and every declared data file of the tree.
    for name in modules(tree):
        if name not in held:
            wrong.append(f"the wheel lacks the module {name} (a folder without __init__.py is not found as a package)")
    for name in package_data(tree):
        if name not in held:
            wrong.append(f"the wheel lacks the data file {name}, which the packaging file declares")
    for name in data_files(tree):
        if f"{dist}.data/data/{name}" not in held:
            wrong.append(f"the wheel lacks the data file {name}, which the packaging file installs beside the packages")

    # The metadata a user's installer reads.
    fields = [line for line in metadata.split("\n\n", 1)[0].split("\n") if line]
    for field in (
        f"Name: {declared['name']}",
        f"Version: {declared['version']}",
        f"Requires-Python: {declared['requires-python']}",
        f"License-Expression: {declared['license']}",
    ):
        if field not in fields:
            wrong.append(f"the wheel's metadata lacks the line `{field}`")
    if f"{dist}.dist-info/licenses/LICENSE" not in held:
        wrong.append("the wheel has no licence file in its metadata")
    # The package installs with nothing else: `hyperloom` starts in an environment that has only it.
    for line in fields:
        if line.startswith("Requires-Dist: ") and "extra ==" not in line:
            wrong.append(f"the wheel requires a package at install, outside an extra: `{line}`")

    scripts = {
        key.strip(): value.strip()
        for key, _, value in (line.partition("=") for line in entry_points.split("[console_scripts]")[-1].split("\n"))
        if value and not key.startswith("[")
    }
    if scripts != declared["scripts"]:
        wrong.append(
            f"the wheel's commands are {sorted(scripts)}, and the packaging file declares {sorted(declared['scripts'])}"
        )
    return wrong


def _run(command: list[str], cwd: str, environ: dict[str, str]) -> tuple[int, str, str]:
    done = subprocess.run(command, cwd=cwd, env=environ, capture_output=True, text=True, check=False)
    return done.returncode, done.stdout, done.stderr


def started(environment: Path, tree: Path = ROOT) -> list[str]:
    """What is wrong with the commands of the wheel installed in the virtual environment ``environment``, started
    from an empty folder so that what runs is the installed package and not the tree."""
    bin_ = environment / ("Scripts" if os.name == "nt" else "bin")
    python, hyperloom = str(bin_ / "python"), str(bin_ / "hyperloom")
    environ = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "HYPERLOOM_ENGINE_ROOT")}
    wrong = []
    with tempfile.TemporaryDirectory() as empty:
        code, out, err = _run(
            [python, "-c", "import json, hyperloom, hyperloom.cli as c; "
             "print(json.dumps([hyperloom.__file__, list(c._COMMANDS), list(c._SESSION_COMMANDS), list(c._NOT_CARRIED)]))"],
            empty, environ,
        )  # fmt: skip
        if code != 0:
            return [f"the installed package does not import: {err.strip().splitlines()[-1] if err.strip() else code}"]
        where, commands, session_commands, left_out = json.loads(out)
        if Path(where).resolve().is_relative_to(tree.resolve()):
            return [f"what was started is the tree's own package ({where}), not an installed one"]
        installed = Path(where).parent
        if (installed / "_engine").exists():
            wrong.append("the installed package carries the engine")

        version = project(tree)["project"]["version"]
        for command in (["--version"], ["--help"], *([name, "--help"] for name in commands),
                        *(["session", name, "--help"] for name in session_commands)):  # fmt: skip
            code, out, err = _run([hyperloom, *command], empty, environ)
            said = f"`hyperloom {' '.join(command)}`"
            if code != 0:
                wrong.append(f"{said} exits {code}: {(err.strip().splitlines() or ['no word'])[-1]}")
            elif command == ["--version"] and out.strip() != f"hyperloom {version}":
                wrong.append(f"{said} says {out.strip()!r}, and the packaging file says {version}")
            elif command != ["--version"] and not out.startswith("usage: hyperloom"):
                wrong.append(f"{said} prints no usage")

        # A command 2.0 leaves out, and a run with no engine: each one line and exit code 2, never a traceback.
        for command, word in (
            (left_out[:1], "does not have"),
            (["optimize", "--model", "/models/m", "--framework", "vllm"], "engine"),
        ):
            code, out, err = _run([hyperloom, *command], empty, {**environ, "ANTHROPIC_API_KEY": "not-a-real-key"})
            if code != 2 or word not in err or "Traceback" in err or out.strip():
                wrong.append(
                    f"`hyperloom {' '.join(command)}` exits {code} and says: {err.strip()[:200] or out.strip()[:200]}"
                )
    return wrong


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="wheel_contents.py", description="Check a built wheel of this tree.")
    parser.add_argument("wheel", nargs="?", help="The wheel: what it holds is checked against the tree.")
    parser.add_argument("--carries-engine", action="store_true", help="The wheel was built to carry the engine.")
    parser.add_argument("--installed", metavar="VENV", help="A virtual environment the wheel is installed in.")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if not args.wheel and not args.installed:
        parser.error("give a wheel, or --installed VENV")
    wrong = []
    if args.wheel:
        wrong += problems(Path(args.wheel), carries_engine=args.carries_engine)
        print(f"{args.wheel}: {'holds what it should' if not wrong else f'{len(wrong)} problem(s)'}")
    if args.installed:
        found = started(Path(args.installed))
        print(f"{args.installed}: {'its commands start' if not found else f'{len(found)} problem(s)'}")
        wrong += found
    for line in wrong:
        print(f"  {line}", file=sys.stderr)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
