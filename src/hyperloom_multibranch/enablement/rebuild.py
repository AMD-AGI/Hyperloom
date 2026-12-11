# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Write what rebuilds, on the image an enablement ran on, the environment it left there.

Everything an enabled run left in its environment that its base launch does not carry is lost when the container
restarts. The handover therefore holds ``rebuild.sh``, which makes those changes again in the order the run made them:
its setup commands, its installs (the wheels it built, from ``installs/NN/``, and every other distribution an install
changed, at the version it left, or as the requirement that named its own URL), then the whole files and the patched
files it wrote, from ``files/``. The script ends by checking the environment against ``environment.json``
(:mod:`~hyperloom_multibranch.enablement.environment`), and exits non-zero when it is not the recorded one. The
record holds the versions as they are when the handover is written: a setup command of a later round may have moved
a distribution an install left.

A setup command that held a credential is not written: the script names it without the credential and says so when
it runs.
"""

from __future__ import annotations

import shlex
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from packaging.utils import canonicalize_name, parse_wheel_filename

from hyperloom.bringup.credentials import classify_credential_class, sanitize_command_text
from hyperloom_common.io import atomic_write_json
from hyperloom_multibranch.enablement.driver import Left
from hyperloom_multibranch.enablement.environment import ENVIRONMENT_FILE, EnvironmentRecord, installed_version
from hyperloom_multibranch.enablement.installs import Installed

REBUILD_FILE = "rebuild.sh"
INSTALLS_DIR = "installs"
FILES_DIR = "files"
_SCRIPT_MODE = 0o755
_HEADER = """#!/usr/bin/env bash
# Rebuilds the environment base_launch.json was measured in, on the image the enablement ran on.
# Run it after the container restarts, before a session is started from base_launch.json.
set -euo pipefail
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
PYTHON="${{PYTHON:-{python}}}"
export DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
"""
_CHECK = 'exec "$PYTHON" -m hyperloom_multibranch.enablement.environment "$HERE/{record}"\n'
_PIP = '"$PYTHON" -m pip install'


def _setup_lines(command: str) -> list[str]:
    if classify_credential_class(command) is None:
        return [command]
    shown = sanitize_command_text(command)
    said = f"rebuild.sh: a setup command held a credential and is not in this script; run it by hand: {shown}"
    return [f"# not written, it held a credential: {shown}", f"echo {shlex.quote(said)} >&2"]


def _install_lines(directory: Path, number: int, made: Installed) -> list[str]:
    """The commands that make ``made`` again, its wheels copied below ``directory``."""
    tried, lines = made.tried, []
    built = {canonicalize_name(parse_wheel_filename(wheel.name)[0]) for wheel in tried.wheels}
    if tried.wheels:
        place = directory / INSTALLS_DIR / f"{number:02d}"
        place.mkdir(parents=True)
        for wheel in tried.wheels:
            shutil.copy2(wheel, place / wheel.name)
        found = f'--no-index --no-deps --force-reinstall --find-links "$HERE/{INSTALLS_DIR}/{place.name}"'
        lines.append(f"{_PIP} {found} {shlex.join(tried.built)}")
    pins = [
        tried.direct.get(canonicalize_name(name), f"{name}=={version}")
        for name, version in made.changed.items()
        if canonicalize_name(name) not in built
    ]
    if pins:
        index = ["--extra-index-url", tried.index_url] if tried.index_url else []
        lines.append(f"{_PIP} --no-deps {shlex.join([*index, *pins])}")
    return lines


def _file_lines(directory: Path, files: Sequence[Path]) -> list[str]:
    """The commands that leave each of ``files`` as it is now, the ones that exist copied below ``directory``."""
    lines = []
    for index, target in enumerate(dict.fromkeys(files), start=1):
        if not target.exists():
            lines.append(f"rm -f {shlex.quote(str(target))}")
            continue
        copy = directory / FILES_DIR / f"{index:04d}-{target.name}"
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, copy)
        mode = target.stat().st_mode & 0o777
        lines.append(f'install -D -m {mode:o} "$HERE/{FILES_DIR}/{copy.name}" {shlex.quote(str(target))}')
    return lines


def write_rebuild(directory: Path, left: Left, framework: str, stack: Mapping[str, str]) -> None:
    """Write into the handover ``directory`` the record of the environment ``left`` describes, the script that
    rebuilds it and the files the script installs; ``stack`` holds the stack's facts as they are now.

    Raises:
        OSError: A wheel or a file cannot be copied, or the directory cannot be written.
    """
    lines: list[str] = []
    installs: list[Installed] = []
    for step in left.steps:
        if isinstance(step, str):
            lines += _setup_lines(step)
        else:
            installs.append(step)
            lines += _install_lines(directory, len(installs), step)
    lines += _file_lines(directory, left.files)
    record = EnvironmentRecord(
        framework,
        sys.executable,
        tuple({**made.tried.request.named(), "resolved": dict(made.tried.resolved)} for made in installs),
        {name: installed_version(name) or version for made in installs for name, version in made.changed.items()},
        stack,
    )
    atomic_write_json(directory / ENVIRONMENT_FILE, record.to_document())
    script = directory / REBUILD_FILE
    body = "\n".join(lines) + "\n" if lines else ""
    script.write_text(
        _HEADER.format(python=sys.executable) + body + _CHECK.format(record=ENVIRONMENT_FILE), encoding="utf-8"
    )
    script.chmod(_SCRIPT_MODE)


__all__ = ["FILES_DIR", "INSTALLS_DIR", "REBUILD_FILE", "write_rebuild"]
