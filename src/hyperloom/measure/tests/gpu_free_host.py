# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Make tests that run the shipped runner independent of the GPUs of the machine they run on.

The shipped runner reads the model from ``amd-smi`` and the VRAM in use from ``rocm-smi``. On a GPU host the real
tools answer and the runner compares them with the stand-in sheet, so a CPU test would see a hardware mismatch
instead of the outcome it asserts. Tools that exit non-zero ahead of the real ones on ``PATH`` give every host the
same answer: nothing readable, so no hardware check is made.

A conftest imports :func:`machine_without_readable_gpus` to apply it to a whole directory. A module that measures on
real cards sets ``USES_REAL_GPUS = True`` and keeps the host's own tools. A test that installs its own fake tools
prepends them to ``PATH`` inside the test, which runs after this fixture, so they come first.

The runner also reads who holds its cards from the kernel's list (:mod:`hyperloom.sandbox.card_occupancy`), and the
card guard enforces by default: on a GPU host whose cards other work holds, every test that waits for a runner's
signed result would get ``foreign_process_on_card`` instead, and a card pool or a lease built in the test process would
find no free card. A conftest imports :func:`idle_card_list` as well to point the test process at an idle machine of
its own, but a runner is another process and reads the host's list. A test therefore starts its runner through
:data:`IDLE_CARDS_PYTHON` (or :func:`idle_cards_python`, for a template that names an interpreter): this module, run as
``python -m hyperloom.measure.tests.gpu_free_host -m <module> <args>``, points the kernel's list and ``/proc`` at an
idle machine in a temporary directory and then runs ``<module>`` as ``python -m`` would.

A local runner's template starts from the environment the container started with
(:func:`~hyperloom.measure.local_templates.container_env`), which a machine that is no container, or a user who may not
read its first process, refuses. A conftest imports :func:`machine_in_an_empty_container` so that every template reads
an empty container of the test's own instead; a test that needs one with variables starts it with
:func:`start_container`.
"""

from __future__ import annotations

import os
import runpy
import shlex
import stat
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import pytest

from hyperloom.measure import local_templates
from hyperloom.sandbox import card_occupancy
from hyperloom_common import gpu_card
from hyperloom_common.amd_smi import AmdSmiError
from hyperloom_common.gpu_card import SESSION_CARD_ENV
from hyperloom.sandbox.tests.kernel_tree import KernelTree

USES_REAL_GPUS_FLAG = "USES_REAL_GPUS"
_GPU_TOOLS = ("amd-smi", "rocm-smi")
_UNREADABLE_TOOL = "#!/bin/sh\nexit 1\n"
#: What would tell a runner which cards it has: the device masks, and the card a session on this host published.
_DEVICE_ENV = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", SESSION_CARD_ENV)
_MODULE = "hyperloom.measure.tests.gpu_free_host"
#: The interpreter a test starts a runner module with, ``(*IDLE_CARDS_PYTHON, "-m", module, *args)``, so that the runner
#: reads an idle machine of its own instead of the host's cards.
IDLE_CARDS_PYTHON = (sys.executable, "-m", _MODULE)
#: A directory of the test's own, below pytest's base temporary directory, where the test's helpers that are not
#: fixtures (the idle machine of a runner it starts, a fake toolbox's scratch) make their temporary directories instead
#: of the host's: a runner the test kills, or a test run that is killed, never removes them.
TEST_SCRATCH_ENV = "HYPERLOOM_TEST_SCRATCH"


def scratch_root() -> str | None:
    """The directory :data:`TEST_SCRATCH_ENV` names, ``None`` (the host's temporary directory) when it names none."""
    return os.environ.get(TEST_SCRATCH_ENV) or None


def required_scratch_root(helper: str) -> str:
    """The directory :data:`TEST_SCRATCH_ENV` names, for a test helper that must never fall back to the host's
    temporary directory: what it makes there outlives a run that is killed or a worker that exits without finalizers.
    A test package whose conftest imports neither :func:`own_test_scratch` nor :func:`machine_without_readable_gpus`
    names none, and ``helper`` is refused."""
    scratch = scratch_root()
    if scratch is None:
        raise RuntimeError(
            f"{helper} needs {TEST_SCRATCH_ENV}: import the autouse fixture own_test_scratch from {_MODULE} into the "
            "test package's conftest, so its scratch lies below pytest's base temporary directory"
        )
    return scratch


def _unreadable_probe(probe: str) -> str:
    """torch is not a tool on ``PATH`` to shadow, so no card probe of this process runs at all."""
    raise AmdSmiError(f"{probe.split()[0]} could not run (test)")


def _own_scratch(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TEST_SCRATCH_ENV, str(tmp_path_factory.mktemp("scratch")))


@pytest.fixture(autouse=True)
def own_test_scratch(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """:data:`TEST_SCRATCH_ENV` names a directory of the test's own below pytest's base temporary directory. A conftest
    whose package keeps the host's GPUs imports this alone; :func:`machine_without_readable_gpus` includes it."""
    _own_scratch(tmp_path_factory, monkeypatch)


@pytest.fixture(autouse=True)
def machine_without_readable_gpus(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _own_scratch(tmp_path_factory, monkeypatch)
    if getattr(request.module, USES_REAL_GPUS_FLAG, False):
        return
    shadow = tmp_path / "gpu-tools-shadow"
    shadow.mkdir()
    for name in _GPU_TOOLS:
        tool = shadow / name
        tool.write_text(_UNREADABLE_TOOL)
        tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{shadow}{os.pathsep}{os.environ.get('PATH', '')}")
    for name in _DEVICE_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gpu_card, "_probe_output", _unreadable_probe)


def start_container(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: Mapping[str, str],
    *,
    same_mount_ns: bool = True,
    init: str = "bash",
) -> None:
    """Point :func:`~hyperloom.measure.local_templates.container_env` at a container in ``directory`` whose first process
    is ``init``, started with ``env``, and is in another mount namespace unless ``same_mount_ns``."""
    directory.mkdir(parents=True, exist_ok=True)
    environ = directory / "environ"
    environ.write_bytes(b"".join(f"{name}={value}".encode() + b"\0" for name, value in env.items()))
    comm = directory / "comm"
    comm.write_text(f"{init}\n")
    init_ns, own_ns = directory / "init-mnt", directory / "own-mnt"
    for link, target in ((init_ns, "mnt:[1]"), (own_ns, "mnt:[1]" if same_mount_ns else "mnt:[2]")):
        link.unlink(missing_ok=True)
        os.symlink(target, link)
    monkeypatch.setattr(local_templates, "_INIT_ENVIRON", environ)
    monkeypatch.setattr(local_templates, "_INIT_COMM", comm)
    monkeypatch.setattr(local_templates, "_INIT_MOUNT_NS", init_ns)
    monkeypatch.setattr(local_templates, "_OWN_MOUNT_NS", own_ns)


@pytest.fixture(autouse=True)
def machine_in_an_empty_container(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every local runner's template starts from an empty container of the test's own; a module with
    ``USES_REAL_GPUS = True`` reads the host's."""
    if getattr(request.module, USES_REAL_GPUS_FLAG, False):
        return
    start_container(tmp_path / "container", monkeypatch, {})


@pytest.fixture(autouse=True)
def idle_card_list(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The kernel's list and ``/proc`` this process reads are those of an idle machine of the test's own (a test that
    lists holders injects its own reader on top); a module with ``USES_REAL_GPUS = True`` reads the host's."""
    if getattr(request.module, USES_REAL_GPUS_FLAG, False):
        return
    machine = KernelTree(tmp_path / "idle-machine")
    monkeypatch.setattr(card_occupancy, "KFD_PATH", machine.kfd)
    monkeypatch.setattr(card_occupancy, "PROC_PATH", machine.procfs)


def idle_cards_python(directory: Path) -> str:
    """An executable below ``directory`` that a local runner template can name as its interpreter (the template starts
    ``"$0" -m hyperloom.measure.runner run ...``): the module it is given runs on an idle machine of its own."""
    script = directory / "idle-cards-python"
    script.write_text(f'#!/bin/sh\nexec {shlex.join(IDLE_CARDS_PYTHON)} "$@"\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


def _run_on_idle_cards(argv: list[str]) -> None:
    """Run ``-m <module> <args>`` as ``python`` would, with the kernel's list and ``/proc`` of an idle machine."""
    if len(argv) < 2 or argv[0] != "-m":
        raise SystemExit(f"usage: python -m {_MODULE} -m <module> [args...]")
    module, args = argv[1], argv[2:]
    with tempfile.TemporaryDirectory(prefix="hl-idle-machine-", dir=scratch_root()) as root:
        machine = KernelTree(Path(root))
        card_occupancy.KFD_PATH, card_occupancy.PROC_PATH = machine.kfd, machine.procfs
        sys.argv = [module, *args]
        runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    _run_on_idle_cards(sys.argv[1:])
