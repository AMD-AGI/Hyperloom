# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The host file: what setup found and chose on this host, kept in the workspace.

The carried installer keeps its memory as ``NAME=value`` lines in ``$REPO_ROOT/.env``. For 2.0 its ``REPO_ROOT`` is a
directory of setup's own under the workspace, ``<workspace>/runtime/host-setup/``, so the file is
``<workspace>/runtime/host-setup/.env``: in the workspace, written by setup alone, and never a place for a
credential. A run takes a few of its settings as defaults of its environment (``hyperloom.frontdoor.hostenv``).

``migrate`` brings a Hyperloom 1.x workspace's ``.env`` over: the installer's own settings move into the host file,
and everything else is named and left where it is. A credential's value is never read into a variable that is
written or printed.
"""

from __future__ import annotations

import os
import re
import stat
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom_common.credential_names import is_credential_env_name

#: The directory under ``<workspace>/runtime`` that is the carried installer's ``REPO_ROOT``.
DIR = "host-setup"
NAME = ".env"
#: What the installer reads back or writes as its own memory, and so what a migration moves. Nothing here names a
#: credential, the workspace itself, or a setting of 1.x that 2.0 has no use for.
SETTINGS = (
    "FRAMEWORK",
    "HYPERLOOM_FRAMEWORK_ENV",
    "VLLM_VENV_ROOT",
    "VLLM_PYTHON",
    "VLLM_ROOT",
    "FRAMEWORK_REPO_PATH",
    "VLLM_TARGET_DEVICE",
    "PYTHON",
    "INFERENCE_OPTIMIZER_FORCE_PYTHON",
    "VIRTUAL_ENV",
    "ROCM_PATH",
    "HIP_PATH",
    "SGLANG_ROCM_EXTRA",
    "SGLANG_ROCM_PYPI_VERSION",
    "SGLANG_USE_AITER",
    "VLLM_ROCM_USE_AITER",
    "AITER_REF",
    "KERNEL_OPT_BACKEND_ORDER",
)
WORKSPACE = "USER_DATA_PATH"
#: Names that hold or point at a credential without one of the usual words in them.
_ALSO_CREDENTIALS = ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS", "OPENAI_CUSTOM_HEADERS")
_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def place(workspace: Path) -> Path:
    """The directory the installer is given as its root: its settings file and what it clones go there."""
    return workspace / "runtime" / DIR


def path(workspace: Path) -> Path:
    return place(workspace) / NAME


def is_credential(name: str) -> bool:
    """Whether ``name`` holds a credential, or says where one is sent."""
    return name in _ALSO_CREDENTIALS or is_credential_env_name(name)


def names(file: Path) -> list[str]:
    """The names a ``NAME=value`` file assigns, in order, each once. No value is kept."""
    found: list[str] = []
    try:
        lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return found
    for line in lines:
        match = _LINE.match(line)
        if match and match.group(1) not in found:
            found.append(match.group(1))
    return found


def read(file: Path, only: tuple[str, ...] | None = None) -> dict[str, str]:
    """The settings of a ``NAME=value`` file: the last assignment of each name, quotes around a value removed. With
    ``only``, no other name's value is read at all; a credential's is never read."""
    settings: dict[str, str] = {}
    try:
        lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return settings
    for line in lines:
        match = _LINE.match(line)
        if not match:
            continue
        name = match.group(1)
        if is_credential(name) or (only is not None and name not in only):
            continue
        value = match.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        settings[name] = value
    return settings


def _why_not_private(entry: Path, kind: str, also: int | None) -> str:
    """Why ``entry``, which should be a ``kind`` ("directory" or "regular file"), is not this account's alone; ""
    when it is. ``also`` is one more account it may belong to."""
    try:
        status = os.lstat(entry)
    except OSError:
        return "cannot be inspected"
    if stat.S_ISLNK(status.st_mode):
        return "is a symbolic link"
    if not (stat.S_ISDIR if kind == "directory" else stat.S_ISREG)(status.st_mode):
        return f"is not a {kind}"
    uid = os.getuid()
    if status.st_uid != uid and status.st_uid != also:
        return f"belongs to uid {status.st_uid}, not to this account (uid {uid})"
    if status.st_mode & 0o022:
        return f"can be written by its group or others (mode {stat.S_IMODE(status.st_mode):o})"
    return ""


def not_private(workspace: Path) -> str:
    """Why the host file of ``workspace`` lends nothing: "" when this account alone can write it, or when there is
    no file.

    The file names the source tree a campaign commits in and the Python setup hands over to, so one another account
    can write is not followed. Hyperloom 1.x's rule for a file it read settings from is held here, for the file and
    for the directory setup made for it (not for the workspace above them, which is often writable by everyone so
    that a container can write it): each is no link, this account's, and not writable by its group or by others.
    Root accepts the account that owns the directory as its own: a container's root on a user's workspace."""
    if not hasattr(os, "getuid"):
        return ""
    directory, file = place(workspace), path(workspace)
    if not os.path.lexists(file):
        return ""
    also = None
    if os.getuid() == 0:
        try:
            also = os.lstat(directory).st_uid
        except OSError:
            also = None
    for entry, kind in ((directory, "directory"), (file, "regular file")):
        why = _why_not_private(entry, kind, also)
        if why:
            return f"{entry} {why}"
    return ""


def lent(workspace: Path, only: tuple[str, ...]) -> dict[str, str]:
    """What the host file of ``workspace`` lends of ``only``: its settings when the file is this account's alone
    (``not_private``), nothing otherwise."""
    return {} if not_private(workspace) else read(path(workspace), only=only)


def keep_private(workspace: Path) -> None:
    """Make the directory setup keeps the host file in, and the file, this account's alone, whatever the account's
    mask or the script that wrote the file gave them. An entry that is not this account's is left as it is, and
    ``not_private`` says so."""
    for entry, mode in ((place(workspace), 0o700), (path(workspace), 0o600)):
        try:
            if os.path.exists(entry) and not os.path.islink(entry):
                os.chmod(entry, mode)
        except OSError:
            pass


def serving_python(workspace: Path) -> str:
    """The Python the host file says serves the model when it is not the one setup was run with: the isolated
    environment's, after a vLLM install into one. "" when the file names none that can be run, which means the
    Python that ran setup; and "" for a file that lends nothing (``not_private``)."""
    found = lent(workspace, only=("FRAMEWORK", "HYPERLOOM_FRAMEWORK_ENV", "VLLM_PYTHON"))
    python = found.get("VLLM_PYTHON", "")
    if found.get("FRAMEWORK") != "vllm" or found.get("HYPERLOOM_FRAMEWORK_ENV") != "isolated":
        return ""
    return python if python and os.path.isfile(python) and os.access(python, os.X_OK) else ""


def credentials_in(file: Path) -> list[str]:
    """The credential names a file assigns. The host file must hold none."""
    return [name for name in names(file) if is_credential(name)]


def write(file: Path, settings: Mapping[str, str]) -> None:
    """Write ``settings`` into ``file`` as the installer reads them, keeping what the file holds for other names.
    The file is this account's alone (0600). A credential is refused."""
    held = read(file)
    for name, value in settings.items():
        if is_credential(name):
            raise ValueError(f"{name} names a credential: the host file holds none")
        if "\n" in value:
            raise ValueError(f"{name}'s value spans lines")
        held[name] = value
    _replace(file, held)


def forget(file: Path, names: Sequence[str]) -> None:
    """Take ``names`` out of ``file``, keeping what it holds for other names. Nothing is done to a file that holds
    none of them."""
    held = read(file)
    if any(name in held for name in names):
        _replace(file, {name: value for name, value in held.items() if name not in names})


def _replace(file: Path, held: Mapping[str, str]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.parent.name == DIR:  # the directory setup keeps the host file in is this account's alone
        try:
            os.chmod(file.parent, 0o700)
        except OSError:
            pass
    handle, scratch = tempfile.mkstemp(dir=file.parent, prefix=".host-", suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        out.writelines(f"{name}={value}\n" for name, value in held.items())
    os.chmod(scratch, 0o600)
    os.replace(scratch, file)


@dataclass(frozen=True)
class Migration:
    """What a migration found in a 1.x ``.env``, by name."""

    source: Path
    #: The installer's settings, with their values: what the host file takes.
    moved: dict[str, str] = field(default_factory=dict)
    #: The workspace the file names, or "".
    workspace: str = ""
    #: The credentials it holds. They stay where they are: the user exports them.
    credentials: tuple[str, ...] = ()
    #: Everything else. 2.0 has no use for it.
    left: tuple[str, ...] = ()


def survey(source: Path) -> Migration:
    """Read a 1.x ``.env`` for a migration, and change nothing."""
    assigned = names(source)
    return Migration(
        source=source,
        moved=read(source, only=SETTINGS),
        workspace=read(source, only=(WORKSPACE,)).get(WORKSPACE, ""),
        credentials=tuple(name for name in assigned if is_credential(name)),
        left=tuple(name for name in assigned if not is_credential(name) and name not in (*SETTINGS, WORKSPACE)),
    )


def load_line(migration: Migration) -> str:
    """A shell line that exports the credentials straight from the old file, for the shell that runs it. Nothing is
    copied: the values stay in the file they are in."""
    import shlex

    pattern = "|".join(migration.credentials)
    return f"set -a; . <(grep -E '^[[:space:]]*(export[[:space:]]+)?({pattern})=' {shlex.quote(str(migration.source))}); set +a"


__all__ = [
    "DIR",
    "NAME",
    "SETTINGS",
    "Migration",
    "credentials_in",
    "forget",
    "is_credential",
    "keep_private",
    "lent",
    "load_line",
    "names",
    "not_private",
    "path",
    "place",
    "read",
    "serving_python",
    "survey",
    "write",
]
