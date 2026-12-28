# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The client environments: for the AgentX client and for lm-eval, a pinned relocatable CPython with exactly the
distributions that client's lock pins, apart from the interpreter that serves.

Each client and its whole dependency tree are pinned in a lock shipped beside this module (``agentx-client.lock``,
``lm-eval.lock``), one file and its sha256 per distribution. :func:`fetch_inputs` downloads the interpreter build
(:data:`~inference_suite.pins.AGENTX_PYTHON_BUILD`, refused unless its sha256 is the pin's) and those files by their
hashes; :func:`install` unpacks the build into ``<root>/agentx-python`` and ``<root>/lm-eval-python`` and installs each
lock with ``--no-deps --require-hashes`` from those inputs alone, so two hosts that install from one lock hold the same
distributions, then patches the harness's aiperf to export ``error_osl`` (:mod:`inference_suite.aiperf_patch`).
:func:`pinned_python` unpacks the build alone, the interpreter a base resolution runs InferenceX's own code under. The
build is relocatable and a client runs as ``<environment>/bin/python3 ...``, never through a script's shebang,
so an environment can be built in one directory and renamed into another.

:func:`client_identity` is the normalised identity of both: each distribution of the AgentX client, by name and version,
with the sha256 the lock pins for its wheel, the interpreter by version and build sha256, and lm-eval. The distributions
the build ships itself (pip) are part of the build and named by its sha256.

``python -m inference_suite.client_env lock --requirements <file>`` writes the AgentX lock for the requirements
InferenceX pins, and ``lock --lm-eval`` the lock of the lm-eval release :mod:`inference_suite.pins` pins; a lock's
header says how it was made.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from hyperloom_common.fs_utils import file_sha256
from inference_suite import aiperf_patch
from inference_suite.contracts.normalised import NormalisedManifest, PackageIdentity, canonical_name
from inference_suite.pins import (
    AGENTX_PYTHON_BUILD,
    INFERENCEX_CLIENT_COMMIT,
    LM_EVAL_DISTRIBUTION,
    LM_EVAL_REQUIREMENT,
    LM_EVAL_VERSION,
    PinnedArchive,
)

_SITE_PACKAGES = f"lib/python{'.'.join(AGENTX_PYTHON_BUILD.version.split('.')[:2])}/site-packages"


@dataclass(frozen=True)
class ClientEnvironment:
    """One client's environment: its directory below a staged root, the lock of what it holds, what messages call it,
    and the distributions its lock pins as a source archive because PyPI serves no wheel of them."""

    directory: str
    lock: Path
    name: str
    sdists: tuple[str, ...] = ()

    @property
    def python(self) -> str:
        return f"{self.directory}/bin/python3"

    @property
    def build_file(self) -> str:
        return f"{self.directory}/BUILD.json"

    @property
    def staged_lock(self) -> str:
        return f"{self.directory}/{self.lock.name}"

    @property
    def site_packages(self) -> str:
        return f"{self.directory}/{_SITE_PACKAGES}"

    @property
    def binary_only(self) -> tuple[str, ...]:
        """pip's options for a wheel of every distribution but :attr:`sdists`."""
        return (_BINARY_ONLY, f"--no-binary={','.join(self.sdists)}") if self.sdists else (_BINARY_ONLY,)

    @property
    def locked(self) -> tuple[str, ...]:
        """pip's options for exactly the lock's files: no dependency beyond it, each checked against its sha256."""
        return ("--no-deps", "--require-hashes", *self.binary_only)


AGENTX_CLIENT = ClientEnvironment("agentx-python", Path(__file__).with_name("agentx-client.lock"), "AgentX client")
LM_EVAL_CLIENT = ClientEnvironment(
    "lm-eval-python",
    Path(__file__).with_name("lm-eval.lock"),
    "lm-eval client",
    ("rouge-score", "sqlitedict", "word2number"),
)
#: The AgentX environment below a staged root: the unpacked build, the interpreter the load runs, what was installed.
CLIENT_DIR = AGENTX_CLIENT.directory
CLIENT_PYTHON = AGENTX_CLIENT.python
BUILD_FILE = AGENTX_CLIENT.build_file
STAGED_LOCK = AGENTX_CLIENT.staged_lock
#: The client environment's site-packages, below a staged root.
CLIENT_SITE_PACKAGES = AGENTX_CLIENT.site_packages
#: The interpreter an eval runs under, below a staged root, and the ``RECORD`` of the pinned lm-eval installed for it.
LM_EVAL_PYTHON = LM_EVAL_CLIENT.python
LM_EVAL_RECORD = f"{LM_EVAL_CLIENT.site_packages}/{LM_EVAL_DISTRIBUTION}-{LM_EVAL_VERSION}.dist-info/RECORD"
#: The client's files staging patches, below a staged root.
PATCHED_FILES = tuple(f"{CLIENT_SITE_PACKAGES}/{relative}" for relative in aiperf_patch.PATCHED_FILES)
#: Inside an inputs directory: the interpreter build and the files the locks pin.
INPUT_ARCHIVE = "python-build.tar.gz"
INPUT_WHEELS = "wheels"
#: The platforms the locks' wheels are chosen for: glibc 2.17 to 2.28 on x86_64, what the measurement images run.
LOCK_PLATFORMS = (*(f"manylinux_2_{minor}_x86_64" for minor in range(28, 16, -1)), "manylinux2014_x86_64")
#: The directory the build's archive unpacks to.
_ARCHIVE_ROOT = "python"
_ENCODING = "utf-8"
_LOCK_LINE = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>\S+) --hash=sha256:(?P<sha256>[0-9a-f]{64})"
)
_DIST_INFO = re.compile(r"(?P<name>.+)-(?P<version>[^-]+)\.dist-info")
_PIP = ("-I", "-m", "pip")
_PIP_QUIET = ("--disable-pip-version-check", "--no-input", "--isolated", "--quiet")
_BINARY_ONLY = "--only-binary=:all:"
_CHUNK = 1 << 20
_TAIL = 2000
_LOCK_HEADER = """\
# The {client}'s full dependency tree: one file per distribution, by sha256. Staging installs it with --no-deps.
# Made for CPython {version} (build sha256 {build}), glibc 2.28 x86_64, from {source}.
# To regenerate, with network, after either pin moves:
#   python -m inference_suite.client_env lock {arguments} \\
#       > hyperloom/tools/bench-config-mgr/inference_suite/{lock}
"""


class ClientEnvError(ValueError):
    """The client environment cannot be fetched, installed or identified; the message says why."""


@dataclass(frozen=True)
class LockPin:
    """One distribution a lock pins: its name, version and the sha256 of its file."""

    name: str
    version: str
    sha256: str


def read_lock(text: str) -> tuple[LockPin, ...]:
    """The pins of a lock's ``text``, one ``name==version --hash=sha256:<hex>`` line each; ``#`` lines are comments.

    Raises:
        ClientEnvError: A line is not a pin, or a distribution is pinned twice.
    """
    pins: dict[str, LockPin] = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = _LOCK_LINE.fullmatch(line.strip())
        if match is None:
            raise ClientEnvError(f"the lock line {line!r} is not name==version --hash=sha256:<hex>")
        name = canonical_name(match["name"])
        if name in pins:
            raise ClientEnvError(f"the lock pins {name} twice")
        pins[name] = LockPin(name, match["version"], match["sha256"])
    return tuple(pins.values())


def _resolved(report: Mapping[str, object]) -> dict[str, str]:
    """``name==version`` of each distribution a ``pip install --dry-run --report`` resolved, with its file's sha256."""
    items = report.get("install")
    if not isinstance(items, list):
        raise ClientEnvError("the pip report lists nothing to install")
    return {
        f"{canonical_name(item['metadata']['name'])}=={item['metadata']['version']}": item["download_info"][
            "archive_info"
        ]["hashes"]["sha256"]
        for item in items
    }


def lock_text(client: ClientEnvironment, resolved: Mapping[str, str], source: str, arguments: str) -> str:
    """``client``'s lock for ``resolved``, saying it was made from ``source`` by ``lock`` with ``arguments``."""
    header = _LOCK_HEADER.format(
        client=client.name,
        version=AGENTX_PYTHON_BUILD.version,
        build=AGENTX_PYTHON_BUILD.sha256,
        source=source,
        arguments=arguments,
        lock=client.lock.name,
    )
    return header + "".join(f"{pin} --hash=sha256:{resolved[pin]}\n" for pin in sorted(resolved))


def _run(argv: Sequence[str], what: str) -> str:
    try:
        done = subprocess.run(list(argv), capture_output=True, text=True, check=False)
    except OSError as exc:
        raise ClientEnvError(f"{what} failed: {exc}") from exc
    if done.returncode != 0:
        raise ClientEnvError(f"{what} exited with code {done.returncode}: {done.stderr.strip()[-_TAIL:]}")
    return done.stdout


def _download(url: str, destination: Path) -> None:
    # The build's mirror answers 403 to urllib's default User-Agent.
    request = urllib.request.Request(url, headers={"User-Agent": "inference-suite"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as sink:
        shutil.copyfileobj(response, sink, _CHUNK)


def _checked_archive(archive: Path, build: PinnedArchive) -> None:
    actual = file_sha256(archive)
    if actual != build.sha256:
        raise ClientEnvError(f"{archive} has sha256 {actual}; the interpreter build is pinned at {build.sha256}")


def _unpack(archive: Path, destination: Path) -> Path:
    """Unpack the build into the new directory ``destination``; its interpreter, checked to be the pin's version."""
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".unpack-") as scratch:
        _run(["tar", "-x", "--no-same-owner", "-z", "-f", str(archive), "-C", scratch], f"unpacking {archive}")
        os.rename(Path(scratch, _ARCHIVE_ROOT), destination)
    python = destination / "bin" / "python3"
    version = _run([str(python), "-I", "-c", "import platform; print(platform.python_version())"], "the interpreter")
    if version.strip() != AGENTX_PYTHON_BUILD.version:
        raise ClientEnvError(f"the interpreter build is Python {version.strip()}, not {AGENTX_PYTHON_BUILD.version}")
    return python


def pinned_python(into: Path) -> Path:
    """The interpreter of the pinned build, downloaded, checked against its pin and unpacked into the new directory
    ``into``.

    Raises:
        ClientEnvError: The build downloaded is not the pinned one, or its interpreter is not the pin's version.
        OSError: The build cannot be downloaded.
    """
    with tempfile.TemporaryDirectory(dir=into.parent, prefix=".download-") as scratch:
        archive = Path(scratch, INPUT_ARCHIVE)
        _download(AGENTX_PYTHON_BUILD.url, archive)
        _checked_archive(archive, AGENTX_PYTHON_BUILD)
        return _unpack(archive, into)


def _platform_args() -> list[str]:
    major_minor = ".".join(AGENTX_PYTHON_BUILD.version.split(".")[:2])
    abi = "cp" + major_minor.replace(".", "")
    args = ["--python-version", major_minor, "--implementation", "cp"]
    args += [part for tag in (abi, "abi3", "none") for part in ("--abi", tag)]
    return args + [part for platform in LOCK_PLATFORMS for part in ("--platform", platform)]


def _environments() -> tuple[ClientEnvironment, ...]:
    return AGENTX_CLIENT, LM_EVAL_CLIENT


def fetch_inputs(inputs: Path) -> None:
    """Download the pinned interpreter build and the files both locks pin into the empty directory ``inputs``.

    Raises:
        ClientEnvError: The build is not the pinned one, or a file cannot be had at the hash its lock pins.
    """
    archive = inputs / INPUT_ARCHIVE
    _download(AGENTX_PYTHON_BUILD.url, archive)
    _checked_archive(archive, AGENTX_PYTHON_BUILD)
    with tempfile.TemporaryDirectory(dir=inputs, prefix=".python-") as scratch:
        python = _unpack(archive, Path(scratch, _ARCHIVE_ROOT))
        for client in _environments():
            download = [str(python), *_PIP, "download", *_PIP_QUIET, *client.locked]
            download += [*_platform_args(), "--dest", str(inputs / INPUT_WHEELS), "-r", str(client.lock)]
            _run(download, f"downloading the wheels the {client.name} lock pins")


def _installed(site: Path) -> dict[str, str]:
    """Each distribution installed in ``site``, by canonical name, with its version."""
    installed = {}
    for entry in site.glob("*.dist-info"):
        match = _DIST_INFO.fullmatch(entry.name)
        if match is not None:
            installed[canonical_name(match["name"])] = match["version"]
    return installed


def install(inputs: Path, root: Path) -> None:
    """Build both client environments below ``root`` from ``inputs`` alone, fetching nothing, and patch the AgentX
    client's aiperf to export ``error_osl``.

    Raises:
        ClientEnvError: The build in ``inputs`` is not the pinned one, a file a lock pins is absent from it or
            not at the lock's hash, or the installed aiperf is not the text the patch anchors on.
    """
    _checked_archive(inputs / INPUT_ARCHIVE, AGENTX_PYTHON_BUILD)
    for client in _environments():
        _install(client, inputs, root)
    try:
        aiperf_patch.patch_aiperf(root / CLIENT_SITE_PACKAGES)
    except aiperf_patch.AiperfPatchError as exc:
        raise ClientEnvError(f"the installed AgentX client cannot be patched to export error_osl: {exc}") from exc


def _install(client: ClientEnvironment, inputs: Path, root: Path) -> None:
    """Unpack the build into ``client``'s directory below ``root`` and install its lock there from ``inputs``."""
    python = _unpack(inputs / INPUT_ARCHIVE, root / client.directory)
    bundled = sorted(_installed(root / client.site_packages))
    shutil.copyfile(client.lock, root / client.staged_lock)
    install_args = [
        str(python),
        *_PIP,
        "install",
        *_PIP_QUIET,
        "--no-index",
        "--find-links",
        str(inputs / INPUT_WHEELS),
    ]
    install_args += [*client.locked, "-r", str(root / client.staged_lock)]
    _run(install_args, f"installing the {client.name} from its lock")
    build = {"version": AGENTX_PYTHON_BUILD.version, "sha256": AGENTX_PYTHON_BUILD.sha256, "bundled": bundled}
    (root / client.build_file).write_text(json.dumps(build, sort_keys=True, indent=2) + "\n", encoding=_ENCODING)


def _identified(client: ClientEnvironment, root: Path, inferencex: str) -> NormalisedManifest:
    """The normalised identity of ``client``'s environment staged under ``root``: its interpreter and each distribution
    its lock pins, once the environment holds exactly those."""
    try:
        build = json.loads((root / client.build_file).read_text(encoding=_ENCODING))
        pins = read_lock((root / client.staged_lock).read_text(encoding=_ENCODING))
        version, sha256, bundled = build["version"], build["sha256"], set(build["bundled"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ClientEnvError(f"the {client.name} staged in {root} cannot be read: {exc}") from exc
    pinned = {pin.name: pin.version for pin in pins}
    # A distribution the build ships and the lock pins too is the lock's.
    found = {
        name: installed
        for name, installed in _installed(root / client.site_packages).items()
        if name in pinned or name not in bundled
    }
    if found != pinned:
        differ = sorted(name for name in found.keys() | pinned.keys() if found.get(name) != pinned.get(name))
        raise ClientEnvError(f"the {client.name} in {root} is not what its lock pins: {', '.join(differ)}")
    packages = tuple(PackageIdentity(pin.name, pin.version, pin.sha256) for pin in pins)
    return NormalisedManifest(inferencex, version, sha256, packages)


def client_identity(root: Path, inferencex: str) -> NormalisedManifest:
    """The normalised identity of the client environments staged under ``root`` at the InferenceX pin ``inferencex``:
    the AgentX client's distributions and lm-eval, whose own dependencies its lock alone names.

    Raises:
        ClientEnvError: An environment holds a distribution its lock does not pin, lacks one it does, or holds one at
            another version, or its build record or lock does not read.
    """
    agentx = _identified(AGENTX_CLIENT, root, inferencex)
    scorer = _identified(LM_EVAL_CLIENT, root, inferencex)
    lm_eval = [package for package in scorer.packages if package.name == canonical_name(LM_EVAL_DISTRIBUTION)]
    return replace(agentx, packages=(*agentx.packages, *lm_eval))


def staged_files(root: Path) -> Iterator[Path]:
    """The files of the client environments a staging manifest names: each interpreter, build record and lock, every
    installed distribution's ``RECORD``, and the files staging patched."""
    yield from (root / relative for relative in PATCHED_FILES)
    for client in _environments():
        yield from (root / client.python, root / client.build_file, root / client.staged_lock)
        yield from sorted((root / client.site_packages).glob("*.dist-info/RECORD"))


def _resolve(client: ClientEnvironment, requirements: Path, work: Path) -> dict[str, str]:
    """What ``requirements`` resolves to under the pinned interpreter for :data:`LOCK_PLATFORMS`."""
    python = pinned_python(work / _ARCHIVE_ROOT)

    def report(wanted: Path, *options: str) -> dict[str, str]:
        found = work / "report.json"
        argv = [str(python), *_PIP, "install", *_PIP_QUIET, "--dry-run", "--ignore-installed", *client.binary_only]
        argv += [*options, "--target", str(work / "target"), "--report", str(found), "-r", str(wanted)]
        _run(argv, f"resolving {wanted}")
        return _resolved(json.loads(found.read_text(encoding=_ENCODING)))

    if not client.sdists:
        return report(requirements, *_platform_args())
    # pip resolves dependencies for another platform from wheels alone: the versions come from this host's resolution.
    versions = work / "versions.txt"
    versions.write_text("".join(f"{pin}\n" for pin in sorted(report(requirements))), encoding=_ENCODING)
    return report(versions, "--no-deps", *_platform_args())


def _agentx_lock(requirements: Path) -> str:
    label = "/".join(requirements.parts[-4:])
    with tempfile.TemporaryDirectory(prefix="agentx-lock-") as scratch:
        resolved = _resolve(AGENTX_CLIENT, requirements, Path(scratch))
    source = f"{label} of InferenceX {INFERENCEX_CLIENT_COMMIT}"
    return lock_text(AGENTX_CLIENT, resolved, source, f"--requirements <InferenceX>/inferencex-e2e/{label}")


def _lm_eval_lock() -> str:
    with tempfile.TemporaryDirectory(prefix="lm-eval-lock-") as scratch:
        requirements = Path(scratch, "requirements.txt")
        requirements.write_text(f"{LM_EVAL_REQUIREMENT}\n", encoding=_ENCODING)
        resolved = _resolve(LM_EVAL_CLIENT, requirements, Path(scratch))
    return lock_text(LM_EVAL_CLIENT, resolved, LM_EVAL_REQUIREMENT, "--lm-eval")


def main(argv: Sequence[str] | None = None) -> int:
    """``lock`` prints the lock a client's requirements resolve to under the pinned interpreter."""
    parser = argparse.ArgumentParser(prog="python -m inference_suite.client_env")
    commands = parser.add_subparsers(dest="command", required=True)
    lock_parser = commands.add_parser("lock", help="resolve a client's requirements into its lock")
    client = lock_parser.add_mutually_exclusive_group(required=True)
    client.add_argument("--requirements", type=Path, help="the AgentX client's requirements, as InferenceX pins them")
    client.add_argument("--lm-eval", action="store_true", help="the pinned lm-eval release")
    args = parser.parse_args(argv)
    try:
        sys.stdout.write(_lm_eval_lock() if args.lm_eval else _agentx_lock(args.requirements))
    except ClientEnvError as exc:
        print(f"no lock: {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = [
    "AGENTX_CLIENT",
    "BUILD_FILE",
    "CLIENT_DIR",
    "CLIENT_PYTHON",
    "CLIENT_SITE_PACKAGES",
    "INPUT_ARCHIVE",
    "INPUT_WHEELS",
    "LM_EVAL_CLIENT",
    "LM_EVAL_PYTHON",
    "LM_EVAL_RECORD",
    "LOCK_PLATFORMS",
    "PATCHED_FILES",
    "STAGED_LOCK",
    "ClientEnvError",
    "ClientEnvironment",
    "LockPin",
    "client_identity",
    "fetch_inputs",
    "install",
    "lock_text",
    "main",
    "pinned_python",
    "read_lock",
    "staged_files",
]


if __name__ == "__main__":
    sys.exit(main())
