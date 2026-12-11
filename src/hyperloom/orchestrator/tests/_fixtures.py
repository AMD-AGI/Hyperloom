# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures shared by the orchestrator and inference_optimizer test packages.

Defined here rather than in a common ancestor ``conftest.py``, whose scope would
be every test package in the repo. Each consuming ``conftest.py`` imports them,
which is what registers them with pytest.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

from hyperloom_common.gpu_card import SESSION_CARD_ENV, GpuCard

MI355X_CARD = GpuCard("AMD Instinct MI355X", "75a3", "gfx950", 256, 294912, 8000.0, 2400)
MI325X_CARD = GpuCard("AMD Instinct MI325X", "74a5", "gfx942", 304, 262128, 6144.0, 2100)


#: The file of the frame :func:`pin_a_crashing_tree`'s log ends in, relative to the tree it pins.
PINNED_CRASH_FILE = "engine/model_runner.py"


def pin_a_crashing_tree(session_dir: Path, failure: str = "could not allocate 4096 bytes") -> str:
    """Pin one source tree in the session's bring-up records and return a crash log whose frame is inside it.

    Only a reader given those records names the frame by :data:`PINNED_CRASH_FILE`.
    """
    from hyperloom.bringup.trees import TreeIdentity, path_slug, write_trees
    from hyperloom.inference_optimizer.session.session_paths import bringup_dir

    root = "/opt/venv/lib/python3.10/site-packages/vllm"
    write_trees([TreeIdentity(tree_id=path_slug(root), root=root)], bringup_dir(session_dir))
    return (
        "Traceback (most recent call last):\n"
        f'  File "{root}/{PINNED_CRASH_FILE}", line 884, in load_model\n'
        "    self._load()\n"
        f"RuntimeError: {failure}\n"
    )


def publish_card(monkeypatch, card: GpuCard) -> GpuCard:
    """Make ``card`` the session's card for the rest of the test."""
    monkeypatch.setenv(SESSION_CARD_ENV, json.dumps(dataclasses.asdict(card)))
    return card


@pytest.fixture(autouse=True)
def _isolate_session_layout_env(monkeypatch, tmp_path_factory):
    """Isolate a test from the host: no session-dir pin, no session card, no live GPU power sampling, and a sandbox
    aiter.

    Sampling follows ``amd-smi``, so on a GPU host every watchdog-driven test would otherwise query the real cards.
    Tests of the sampler turn it back on themselves.

    The serving-.so preflight and the kernel lane's cache invalidation move aiter's compiled modules aside, so inside
    an image that ships aiter they would strip the host install. Every discovery route (``find_spec``, the env
    overrides, the probe paths) is pointed at a sandbox; tests that model an install plant their own on top of it.
    """
    monkeypatch.delenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", raising=False)
    monkeypatch.delenv(SESSION_CARD_ENV, raising=False)
    monkeypatch.setenv("HYPERLOOM_GPU_POWER_SAMPLING", "0")

    aiter_sandbox = tmp_path_factory.mktemp("aiter_sandbox")
    (aiter_sandbox / "aiter" / "jit").mkdir(parents=True)
    (aiter_sandbox / "aiter" / "__init__.py").write_text(
        "raise ImportError('tests resolve aiter to a sandbox and must not import it')\n", encoding="utf-8"
    )
    monkeypatch.delitem(sys.modules, "aiter", raising=False)
    monkeypatch.syspath_prepend(str(aiter_sandbox))
    for name in ("AITER_JIT_DIR", "INFERENCE_OPTIMIZER_AITER_JIT_DIR", "VLLM_VENV_ROOT"):
        monkeypatch.delenv(name, raising=False)
    # Not imported here: that would pull the executors (and their third-party deps) into every test, including the
    # packaging lint that runs on bare pytest. A test that reaches the module has imported it by collection time, and
    # the sandbox already wins over the probe paths for discovery.
    aiter_jit = sys.modules.get("hyperloom.rounds.aiter_jit")
    if aiter_jit is not None:
        monkeypatch.setattr(aiter_jit, "AITER_JIT_PROBE_PATHS", ())
    _isolate_framework_trees(monkeypatch)
    _isolate_agent_isolation(monkeypatch)


def _isolate_agent_isolation(monkeypatch) -> None:
    """Launch every specialist, and announce at start-up, as on a host without bubblewrap, unless a test picks a tier
    itself; each test starts with nothing said or counted for the session report.

    The tests of the launch paths run fake CLIs that read and write where a sandbox would not let them, so where
    bubblewrap works (CI installs it) they would run sandboxed. The account tier and the refusals are unchanged.
    """
    import functools

    from hyperloom_common.bwrap import BwrapProbe
    from hyperloom.common import agent_isolation
    from hyperloom.orchestrator.specialists import launch_env

    absent = BwrapProbe(None, None, ("bubblewrap: not found on PATH",))

    def without_bwrap(decide):
        """``decide`` as the module runs it, with its ``bwrap_probe`` finding no bubblewrap while it does."""

        @functools.wraps(decide)
        def decided(*args, **kwargs):
            probe = agent_isolation.bwrap_probe
            agent_isolation.bwrap_probe = lambda *_args: absent
            try:
                return decide(*args, **kwargs)
            finally:
                agent_isolation.bwrap_probe = probe

        return decided

    monkeypatch.setattr(launch_env, "choose_agent_isolation", without_bwrap(agent_isolation.choose_agent_isolation))
    monkeypatch.setattr(
        agent_isolation, "announce_agent_isolation", without_bwrap(agent_isolation.announce_agent_isolation)
    )
    monkeypatch.setattr(agent_isolation, "_STATE", agent_isolation._Process())


def _isolate_framework_trees(monkeypatch) -> None:
    """Leave a test no host framework checkout to stash, reset or seal unless it names one itself, in an SGLang
    session (``FRAMEWORK``) unless it names another.

    The CLI writes ``FRAMEWORK`` and ``FRAMEWORK_REPO_PATH`` into ``os.environ``, so one CLI test
    would otherwise point every later test at the host's live tree.
    """
    from hyperloom.orchestrator.kernel import campaign_baseline

    monkeypatch.setattr(campaign_baseline, "head_import_roots", lambda _framework: ())
    for name in ("FRAMEWORK_REPO_PATH", "INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FRAMEWORK", "sglang")


class NoLaunchBackendInstalled(BaseException):
    """A test launched a subprocess before installing a launch backend.

    A ``BaseException`` on purpose. A production launch site that sits inside a
    bare ``except Exception`` would swallow an ordinary exception here, and the
    test would carry on against a wrong answer instead of stopping.
    """


@pytest.fixture
def launch_backend(monkeypatch):
    """Install a scripted stand-in for ``run_with_session_kill``.

    Call it with any object exposing that function's signature as ``run``. Both
    the definition and the names the eager importers bound are patched, so a
    launch made on a worker thread the test never sees is covered too.
    """
    from hyperloom.rounds import subprocess_kill

    installed: list = []

    def _run(cmd, **kwargs):
        if not installed:
            raise NoLaunchBackendInstalled(f"no launch backend is installed for this test; cmd={list(cmd)[:3]}")
        return installed[-1].run(cmd, **kwargs)

    monkeypatch.setattr(subprocess_kill, "run_with_session_kill", _run)

    def _install(backend):
        installed.append(backend)
        return backend

    return _install


@pytest.fixture
def virtual_clock():
    """A :class:`VirtualClock` for tests whose subject is a deadline.

    :class:`ProgressCadence` measures one path's reporting gaps and blocks for
    real (scaled) time so a heartbeat driver gets to run; that is the right
    instrument for cadence and the wrong one for a multi-tick round, where
    nothing may block at all and the readings production takes have to be the
    clock's. This one is that clock, and can be handed to ``ProgressCadence``
    so a test using both keeps one timeline.
    """
    from hyperloom.orchestrator.rehearsal import VirtualClock

    return VirtualClock()
