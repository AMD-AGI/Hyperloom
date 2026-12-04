# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Cover serving_smoke, runtime helpers, and harness error paths."""

from __future__ import annotations

import subprocess

from kernelforge.workflows.forge_fusion.models import Recipe
from kernelforge.workflows.forge_fusion.serving_smoke import (
    DecodeLoad,
    SmokeServer,
    _runtime_dir,
    _serving_smoke_launch_cmd,
    _tail_text,
    _vllm_decode_probe,
    serving_smoke,
)
from kernelforge.workflows.forge_fusion.validate import (
    HarnessKernelRunner,
    _parse_harness_json,
    validate_recipe,
)
from kernelforge.workflows.forge_fusion import serving_smoke as serving_smoke_mod
from kernelforge.workflows.forge_fusion import validate

import urllib.request as _urllib_rq


class _FakeResp:
    def __init__(self, payload):
        import json as _j

        self._b = _j.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._b


def _make_urlopen(models_payload=None, models_exc=None, completion_payload=None, completion_exc=None):
    def fake(arg, timeout=None):
        url = arg.full_url if hasattr(arg, "full_url") else str(arg)
        if url.endswith("/v1/models"):
            if models_exc:
                raise models_exc
            return _FakeResp(models_payload)
        if completion_exc:
            raise completion_exc
        return _FakeResp(completion_payload)

    return fake


def test_vllm_probe_models_http_error(monkeypatch):
    monkeypatch.setattr(_urllib_rq, "urlopen", _make_urlopen(models_exc=OSError("boom")))
    ok, detail = _vllm_decode_probe(8899, DecodeLoad(isl=64, osl=8, num_prompts=16, conc=4), 5)
    assert ok is False and "/v1/models probe error" in detail


def test_vllm_probe_empty_model_id(monkeypatch):
    monkeypatch.setattr(_urllib_rq, "urlopen", _make_urlopen(models_payload={"data": [{}]}))
    ok, detail = _vllm_decode_probe(8899, DecodeLoad(isl=64, osl=8, num_prompts=16, conc=4), 5)
    assert ok is False and "no served model id" in detail


def test_vllm_probe_empty_completion_text(monkeypatch):
    monkeypatch.setattr(
        _urllib_rq,
        "urlopen",
        _make_urlopen(models_payload={"data": [{"id": "m"}]}, completion_payload={"choices": [{"text": ""}]}),
    )
    ok, detail = _vllm_decode_probe(8899, DecodeLoad(isl=64, osl=8, num_prompts=16, conc=4), 5)
    assert ok is False and "no output tokens" in detail


def test_vllm_probe_completion_http_error(monkeypatch):
    monkeypatch.setattr(
        _urllib_rq, "urlopen", _make_urlopen(models_payload={"data": [{"id": "m"}]}, completion_exc=OSError("net"))
    )
    ok, detail = _vllm_decode_probe(8899, DecodeLoad(isl=64, osl=8, num_prompts=16, conc=4), 5)
    assert ok is False and "error" in detail


def test_vllm_probe_all_ok(monkeypatch):
    monkeypatch.setattr(
        _urllib_rq,
        "urlopen",
        _make_urlopen(models_payload={"data": [{"id": "m"}]}, completion_payload={"choices": [{"text": "hi"}]}),
    )
    ok, detail = _vllm_decode_probe(8899, DecodeLoad(isl=64, osl=8, num_prompts=16, conc=4), 5)
    assert ok is True and "decode completions ok" in detail


def test_launch_cmd_matches_framework():
    """Repro: serving smoke must launch the framework's own server, not always sglang."""
    for fw in ("vllm", "vllm-aiter"):
        cmd = _serving_smoke_launch_cmd(SmokeServer("/m", {}, framework=fw, port=8977, server_extra=""))
        assert cmd[:2] == ["vllm", "serve"], f"{fw} must launch vllm serve, got {cmd[:2]}"
        assert not any("sglang" in str(c) for c in cmd), f"{fw} must not launch sglang: {cmd}"
    scmd = _serving_smoke_launch_cmd(SmokeServer("/m", {}, framework="sglang", port=8977, server_extra=""))
    assert any("sglang.launch_server" in str(c) for c in scmd)


def test_launch_cmd_matches_session_tp_block_size_and_max_model_len():
    """Serving smoke must boot with the session's TP / KV block size / max len."""
    cmd = _serving_smoke_launch_cmd(
        SmokeServer("/m", {}, framework="vllm", port=8977, server_extra="", tp=8, block_size=128, max_model_len=13312)
    )
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "8"
    assert cmd[cmd.index("--block-size") + 1] == "128"
    assert cmd[cmd.index("--max-model-len") + 1] == "13312"
    scmd = _serving_smoke_launch_cmd(
        SmokeServer("/m", {}, framework="sglang", port=8977, server_extra="", tp=8, block_size=128, max_model_len=13312)
    )
    assert scmd[scmd.index("--tp") + 1] == "8"
    assert scmd[scmd.index("--context-length") + 1] == "13312"
    assert "--block-size" not in scmd


def test_serving_smoke_tp_exposes_enough_gpus(monkeypatch, tmp_path):
    _patch_smoke_common(monkeypatch, tmp_path)
    captured = {}

    def fake_popen(cmd, *a, **k):
        captured["env"] = k.get("env") or {}
        captured["cmd"] = cmd
        return _FakeServer([0])

    monkeypatch.setattr(serving_smoke_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(serving_smoke_mod, "_tail_text", lambda *a, **k: "")
    import time

    monkeypatch.setattr(time, "sleep", lambda *_: None)
    serving_smoke(
        SmokeServer("/m", {"F": "1"}, framework="vllm", gpu="0", tp=8), timeout_s=1, log_path=str(tmp_path / "tp.log")
    )
    assert captured["env"].get("HIP_VISIBLE_DEVICES") == "0,1,2,3,4,5,6,7"
    assert captured["cmd"][captured["cmd"].index("--tensor-parallel-size") + 1] == "8"


def _recipe(**over) -> Recipe:
    base = dict(
        pattern_id="p",
        description="d",
        env_flag="F",
        source_file="/m.py",
        source_hints=["a"],
        fusion_math="y=x",
        eager_reference_hint="h",
        shapes={"T": 8},
        matched_categories=["c"],
        trigger_share=0.3,
    )
    base.update(over)
    return Recipe(**base)


class _Proc:
    def __init__(self, stdout="", stderr="", rc=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = rc


def test_runtime_dir_honors_env(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    d = _runtime_dir("mykind")
    assert d.exists() and d.name == "mykind"


def test_tail_text_missing_and_present(tmp_path):
    assert _tail_text(str(tmp_path / "nope.log")) == ""
    p = tmp_path / "l.log"
    p.write_text("abcdefgh")
    assert _tail_text(str(p), n=3) == "fgh"


# ── serving_smoke ────────────────────────────────────────────────────────────
class _FakeServer:
    def __init__(self, poll_seq):
        self._poll = iter(poll_seq)
        self.returncode = 1
        self.pid = 4242

    def poll(self):
        try:
            return next(self._poll)
        except StopIteration:
            return None


def _patch_smoke_common(monkeypatch, tmp_path):
    monkeypatch.setattr(serving_smoke_mod, "_runtime_dir", lambda kind: tmp_path)
    monkeypatch.setattr(serving_smoke_mod.subprocess, "run", lambda *a, **k: _Proc())
    monkeypatch.setattr(serving_smoke_mod.os, "killpg", lambda *a, **k: None)
    monkeypatch.setattr(serving_smoke_mod.os, "getpgid", lambda pid: pid)


def test_serving_smoke_ready_then_bench_ok(monkeypatch, tmp_path):
    _patch_smoke_common(monkeypatch, tmp_path)
    slog = tmp_path / "s2.log"

    def fake_run(cmd, *a, **k):
        if any("bench_serving" in str(c) for c in cmd):
            return _Proc(stdout="Output token throughput: 999\n", rc=0)
        return _Proc()

    monkeypatch.setattr(serving_smoke_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(serving_smoke_mod, "_tail_text", lambda *a, **k: "The server is fired up and ready to roll!\n")
    monkeypatch.setattr(serving_smoke_mod.subprocess, "Popen", lambda *a, **k: _FakeServer([None, None]))
    import time

    monkeypatch.setattr(time, "sleep", lambda *_: None)
    ok, reason = serving_smoke(SmokeServer("/m", {"F": "1"}), timeout_s=5, log_path=str(slog))
    assert ok is True and "survives" in reason


def test_serving_smoke_crash_during_decode(monkeypatch, tmp_path):
    _patch_smoke_common(monkeypatch, tmp_path)
    slog = tmp_path / "s3.log"
    ready = "Application startup complete.\n"
    crash = ready + "HSA_STATUS_ERROR_EXCEPTION hardware exception\n"
    state = {"tail": ready}

    def fake_run(cmd, *a, **k):
        if any("bench_serving" in str(c) for c in cmd):
            state["tail"] = crash
            return _Proc(stdout="", rc=1)
        return _Proc()

    monkeypatch.setattr(serving_smoke_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(serving_smoke_mod, "_tail_text", lambda *a, **k: state["tail"])
    monkeypatch.setattr(serving_smoke_mod.subprocess, "Popen", lambda *a, **k: _FakeServer([None, None, None]))
    import time

    monkeypatch.setattr(time, "sleep", lambda *_: None)
    ok, reason = serving_smoke(SmokeServer("/m", {"F": "1"}), timeout_s=5, log_path=str(slog))
    assert ok is False and "scheduler crashed" in reason


# ── HarnessKernelRunner error paths ──────────────────────────────────────────
def test_harness_timeout(tmp_path, monkeypatch):
    h = tmp_path / "h.py"
    h.write_text("print('{}')\n")

    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(validate.subprocess, "run", boom)
    runner = HarnessKernelRunner(str(h), workdir=str(tmp_path), timeout_s=1)
    comp = runner.compile_check(_recipe())
    assert comp.ok is False and "timed out" in comp.error


def test_harness_oserror(tmp_path, monkeypatch):
    h = tmp_path / "h.py"
    h.write_text("print('{}')\n")

    def boom(*a, **k):
        raise OSError("no python")

    monkeypatch.setattr(validate.subprocess, "run", boom)
    runner = HarnessKernelRunner(str(h), workdir=str(tmp_path))
    comp = runner.compile_check(_recipe())
    assert comp.ok is False and "could not run" in comp.error


def test_parse_harness_json_no_json_fallback():
    d = _parse_harness_json("no json here", "stderr blob", 3)
    assert d["compiled"] is False and "no JSON" in d["error"]


def test_validate_parity_all_none_fails():
    from kernelforge.workflows.forge_fusion.validate import BenchOutcome, CompileOutcome, ParitySample

    class R:
        def compile_check(self, r):
            return CompileOutcome(ok=True)

        def parity_samples(self, r):
            return [ParitySample(snr_db=None, max_abs_err=None)]

        def microbench(self, r):
            return BenchOutcome()

    vr = validate_recipe(_recipe(), R())
    assert vr.correctness_passed is False and "PARITY FAILED" in vr.note


def test_validate_bench_no_timing_not_kept():
    from kernelforge.workflows.forge_fusion.validate import BenchOutcome, CompileOutcome, ParitySample

    class R:
        def compile_check(self, r):
            return CompileOutcome(ok=True)

        def parity_samples(self, r):
            return [ParitySample(snr_db=50.0)]

        def microbench(self, r):
            return BenchOutcome(eager_us=None, fused_us=None)

    vr = validate_recipe(_recipe(), R())
    assert vr.correctness_passed is True and vr.kept is False
    assert "no timing" in vr.note
