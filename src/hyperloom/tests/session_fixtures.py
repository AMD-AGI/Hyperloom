# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Session fixtures that several test packages share: the cards a test publishes, and the autouse isolation of a test
from the host's session layout and its ``amd-smi``.

Defined here rather than in a common ancestor ``conftest.py``, whose scope would
be every test package in the repo. Each consuming ``conftest.py`` (or test module) imports them,
which is what registers them with pytest.
"""

from __future__ import annotations

import dataclasses
import json
import sys

import pytest

from hyperloom_common.gpu_card import SESSION_CARD_ENV, GpuCard
from hyperloom.agent_runtime.tests._isolation import isolate_agent_isolation

MI355X_CARD = GpuCard("AMD Instinct MI355X", "75a3", "gfx950", 256, 294912, 8000.0, 2400)
MI325X_CARD = GpuCard("AMD Instinct MI325X", "74a5", "gfx942", 304, 262128, 6144.0, 2100)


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
    isolate_agent_isolation(monkeypatch)


def _isolate_framework_trees(monkeypatch) -> None:
    """Leave a test no host framework checkout unless it names one itself, in an SGLang session (``FRAMEWORK``)
    unless it names another.

    The CLI writes ``FRAMEWORK`` and ``FRAMEWORK_REPO_PATH`` into ``os.environ``, so one CLI test
    would otherwise point every later test at the host's live tree.
    """
    for name in ("FRAMEWORK_REPO_PATH", "INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FRAMEWORK", "sglang")


@pytest.fixture(autouse=True)
def _kfd_nodes_in_pci_order(monkeypatch):
    """No test reaches a real ``amd-smi list``: ROCm card N is amd-smi card N, so a mask number is its amd-smi index.

    A test of the mapping itself patches ``gpus_in_rocm_order`` again with a board where the two orders differ.
    """
    from hyperloom.common import gpu_power_settings

    monkeypatch.setattr(gpu_power_settings, "gpus_in_rocm_order", lambda: list(range(16)))


@pytest.fixture(autouse=True)
def _no_readable_cards(monkeypatch):
    """No test reaches a real ``amd-smi static``: the machine reads as one whose cards cannot be read.

    A test of a session that has a card patches ``gpu_card.read_cards`` again, or publishes one with ``publish_card``.
    """
    from hyperloom_common import gpu_card
    from hyperloom_common.amd_smi import AmdSmiError

    def _unreadable():
        raise AmdSmiError("amd-smi static could not run (test)")

    monkeypatch.setattr(gpu_card, "read_cards", _unreadable)


@pytest.fixture(autouse=True)
def _no_node_power_management(monkeypatch):
    """No test reaches a real ``amd-smi node``: the node reads as an amd-smi without the command, which records nothing.

    A test of the node settings patches ``read_node_power_settings`` again with the reading it needs.
    """
    from hyperloom.common import gpu_power_settings

    def _absent():
        raise gpu_power_settings.GpuPowerSettingsError("amd-smi node --power-management: no node command (test)")

    monkeypatch.setattr(gpu_power_settings, "read_node_power_settings", _absent)
