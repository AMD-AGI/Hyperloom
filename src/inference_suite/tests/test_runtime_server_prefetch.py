# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A started server's checkpoint is read alongside its boot, the reads end when the log says the main weights are
loaded or else when the boot ends, ready or not, and what they did, with why they stopped, is left in the round's
run_dir."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from hyperloom_common.weight_prefetch import WEIGHT_PREFETCH_ENV
from inference_suite.contracts.layout import WEIGHT_PREFETCH
from inference_suite.runtime import server
from inference_suite.runtime.server import Server
from inference_suite.runtime.watch import Stop
from inference_suite.tests.test_runtime_server import _FAKE_SERVER, _free_gpus, _fast_polls, _Rig  # noqa: F401

pytestmark = pytest.mark.skipif(not os.path.exists("/proc/net/tcp"), reason="needs Linux procfs")


class _Prefetch:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def stop(self, reason: str) -> None:
        self.calls.append(f"stop {reason}")

    def write_outcome(self, path: Path) -> None:
        self.calls.append(f"outcome {path.name}")


@pytest.fixture
def calls(monkeypatch) -> list[str]:
    seen: list[str] = []

    def start(model_path, environ):
        assert environ is os.environ, "the round's own environment, where the sandbox's switch is"
        seen.append(f"start {model_path}")
        return _Prefetch(seen)

    monkeypatch.setattr(server, "start_weight_prefetch", start)
    return seen


def test_the_checkpoint_is_read_while_the_server_boots_and_no_longer_once_it_is_ready(tmp_path, calls) -> None:
    rig = _Rig(tmp_path)
    config = rig.config("r1")
    lifecycle = rig.lifecycle(config)

    acquired = lifecycle.acquire()
    assert isinstance(acquired, Server)
    expected = [f"start {config.server.model_path}", "stop ready", f"outcome {WEIGHT_PREFETCH}"]
    assert calls == expected, "no load-end line: the reads end at ready, before the round"
    lifecycle.release()
    assert len(calls) == 3


def test_the_reads_end_when_the_server_dies_before_it_is_ready(tmp_path, calls) -> None:
    rig = _Rig(tmp_path, "exit")
    assert isinstance(rig.lifecycle(rig.config("r1")).acquire(), Stop)
    assert calls[1:] == ["stop boot_stopped", f"outcome {WEIGHT_PREFETCH}"]


def test_a_prefetch_that_is_off_changes_nothing(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(WEIGHT_PREFETCH_ENV, raising=False)
    rig = _Rig(tmp_path)
    lifecycle = rig.lifecycle(rig.config("r1"))
    assert isinstance(lifecycle.acquire(), Server)
    lifecycle.release()
    assert not (tmp_path / "r1" / WEIGHT_PREFETCH).exists(), "off: no prefetch, no record"


def test_a_prefetch_that_is_on_leaves_what_it_did_in_the_run_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(WEIGHT_PREFETCH_ENV, "1")
    rig = _Rig(tmp_path)
    config = rig.config("r1")
    lifecycle = rig.lifecycle(config)
    assert isinstance(lifecycle.acquire(), Server)
    lifecycle.release()

    record = json.loads((tmp_path / "r1" / WEIGHT_PREFETCH).read_text(encoding="utf-8"))
    assert record["model_dir"] == config.server.model_path
    assert record["skipped"] and record["read_bytes"] == 0 and record["unreadable"] == 0
    assert record["stopped_by"] == "ready" and record["stopped_at"]


_LOAD_END_LINE = "[2026-11-28 10:00:00 TP0] Load weight end. elapsed=600.00 s, type=DeepseekV4ForCausalLM"


def _loads_then_warms_up(rig: _Rig) -> None:
    """The fake server logs SGLang's load-end line, then warms up a while before it is ready."""
    loading = 'print("loading weights", flush=True)'
    script = _FAKE_SERVER.replace(loading, f"{loading}\nprint({_LOAD_END_LINE!r}, flush=True)\ntime.sleep(1.0)")
    assert script != _FAKE_SERVER
    (rig.tmp / "fake_server.py").write_text(script, encoding="utf-8")


def test_the_reads_end_when_the_main_weights_are_loaded_before_the_server_is_ready(tmp_path, calls) -> None:
    rig = _Rig(tmp_path)
    _loads_then_warms_up(rig)
    lifecycle = rig.lifecycle(rig.config("r1"))

    assert isinstance(lifecycle.acquire(), Server)
    assert calls[1:] == ["stop weights_loaded", "stop ready", f"outcome {WEIGHT_PREFETCH}"]
    lifecycle.release()


def test_the_record_names_the_load_end_as_what_stopped_the_reads(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(WEIGHT_PREFETCH_ENV, "1")
    rig = _Rig(tmp_path)
    _loads_then_warms_up(rig)
    lifecycle = rig.lifecycle(rig.config("r1"))
    assert isinstance(lifecycle.acquire(), Server)
    lifecycle.release()

    record = json.loads((tmp_path / "r1" / WEIGHT_PREFETCH).read_text(encoding="utf-8"))
    assert record["stopped_by"] == "weights_loaded", "the first stop's reason, not the later one at ready"


def test_a_draft_model_adds_a_weight_load() -> None:
    assert server._weight_loads(["python", "-m", "sglang.launch_server", "--tp", "8"]) == 1
    assert server._weight_loads(["sglang", "--speculative-algorithm", "EAGLE", "--tp", "8"]) == 2
    assert server._weight_loads(["sglang", "--speculative_algorithm=NEXTN"]) == 2
    assert server._weight_loads(["sglang", "--speculative-algorithm", "NONE"]) == 1
