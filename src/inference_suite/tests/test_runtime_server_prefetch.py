# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A started server's checkpoint is read alongside its boot, the reads end when the log says every rank has ended its
weight loads (a draft's included, where the launch says how many it runs) or else when the boot ends, ready or not, and
what they did, with why they stopped, is left in the round's run_dir."""

from __future__ import annotations

import json
import os
from dataclasses import replace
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


_WEIGHTS_LOADED = "weights_loaded"
_DRAFT_END_LINE = "[2026-11-28 10:10:00 TP0] Load weight end. elapsed=70.00 s, type=DeepseekV4ForCausalLMNextN"


def _loads_target_then_draft(rig: _Rig) -> None:
    """The fake server logs the target's load, pauses, logs the draft's load, then warms a while before it is ready."""
    loading = 'print("loading weights", flush=True)'
    steps = [
        "[2026-11-28 10:00:00 TP0] Load weight begin. avail mem=180.00 GB",
        _LOAD_END_LINE,
        None,
        "[2026-11-28 10:09:00 TP0] Load weight begin. avail mem=40.00 GB",
        None,
        _DRAFT_END_LINE,
        None,
    ]
    body = "\n".join("time.sleep(0.6)" if line is None else f"print({line!r}, flush=True)" for line in steps)
    script = _FAKE_SERVER.replace(loading, f"{loading}\n{body}")
    assert script != _FAKE_SERVER
    (rig.tmp / "fake_server.py").write_text(script, encoding="utf-8")


def _speculative(rig: _Rig, run: str, tmp_path: Path, architecture: str):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": [architecture]}), encoding="utf-8")
    config = rig.config(run)
    config = replace(config, server=replace(config.server, model_path=str(model)))
    launch = replace(rig.launch, argv=(*rig.launch.argv, "--speculative-algo", "EAGLE", "--speculative-num-steps", "3"))
    return rig.lifecycle(config, launch=launch)


@pytest.fixture
def stops(monkeypatch, tmp_path) -> list[str]:
    """Each stop's reason, and at a ``weights_loaded`` stop whether the server log held the draft's load end."""
    seen: list[str] = []

    class _Watching(_Prefetch):
        def stop(self, reason: str) -> None:
            if reason == _WEIGHTS_LOADED:
                log = (tmp_path / "r1" / "server.log").read_text(encoding="utf-8")
                reason = f"{reason} draft_logged={_DRAFT_END_LINE in log}"
            super().stop(reason)

    monkeypatch.setattr(server, "start_weight_prefetch", lambda model_path, environ: _Watching(seen))
    return seen


def test_a_speculative_server_reads_until_its_draft_is_loaded(tmp_path, stops) -> None:
    rig = _Rig(tmp_path)
    _loads_target_then_draft(rig)
    lifecycle = _speculative(rig, "r1", tmp_path, "DeepseekV4ForCausalLM")

    assert isinstance(lifecycle.acquire(), Server)
    expected = [f"stop {_WEIGHTS_LOADED} draft_logged=True", "stop ready", f"outcome {WEIGHT_PREFETCH}"]
    assert stops == expected, "not at the target's end: once the draft's load ended, before ready"
    lifecycle.release()


def test_a_speculative_server_whose_draft_runners_are_not_known_reads_until_ready(tmp_path, calls) -> None:
    rig = _Rig(tmp_path)
    _loads_target_then_draft(rig)
    lifecycle = _speculative(rig, "r1", tmp_path, "MiMoV2ForCausalLM")

    assert isinstance(lifecycle.acquire(), Server)
    assert calls[1:] == ["stop ready", f"outcome {WEIGHT_PREFETCH}"], "no load end stops it: SGLang may add runners"
    lifecycle.release()
