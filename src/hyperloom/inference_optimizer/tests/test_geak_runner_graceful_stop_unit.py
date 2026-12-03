# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Behavioral tests for geak_runner's graceful-stop / flush contract."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from hyperloom.common.geak_checkout import resolve_e2e_runner
from hyperloom.orchestrator.kernel import geak_runner as psr


def _write_fake_runner(tmp_path: Path, body: str) -> Path:
    """A fake run_e2e.py: argv = <handoff> <result>. Body decides behavior."""
    f = tmp_path / "fake_run_e2e.py"
    f.write_text(textwrap.dedent(body), encoding="utf-8")
    return f


def _handoff() -> dict:
    return {
        "schema_version": 1,
        "model_path": "/m",
        "framework": "vllm",
        "tp": 1,
        "workload": {"isl": 8, "osl": 8, "conc": 1},
        "exp_root": "/tmp/x",
    }


def test_resolve_runner_falls_back_to_cache_dir(tmp_path, monkeypatch):
    geak_root = tmp_path / "cache" / "GEAK"
    runner = geak_root / "interface" / "run_e2e.py"
    runner.parent.mkdir(parents=True)
    runner.write_text("# fake\n", encoding="utf-8")
    monkeypatch.delenv("GEAK_E2E_RUNNER", raising=False)
    monkeypatch.delenv("GEAK_ROOT", raising=False)
    monkeypatch.setenv("HYPERLOOM_CACHE_DIR", str(tmp_path / "cache"))

    assert resolve_e2e_runner() == str(runner)


def test_resolve_runner_prefers_newest_pinned_geak_in_cache(tmp_path, monkeypatch):
    import os as _os

    cache = tmp_path / "cache"
    old_runner = cache / "GEAK@1111111" / "interface" / "run_e2e.py"
    new_runner = cache / "GEAK@2222222" / "interface" / "run_e2e.py"
    for r in (old_runner, new_runner):
        r.parent.mkdir(parents=True)
        r.write_text("# fake\n", encoding="utf-8")
    _os.utime(old_runner.parent.parent, (1_000_000, 1_000_000))
    _os.utime(new_runner.parent.parent, (2_000_000, 2_000_000))
    monkeypatch.delenv("GEAK_E2E_RUNNER", raising=False)
    monkeypatch.delenv("GEAK_ROOT", raising=False)
    monkeypatch.setenv("HYPERLOOM_CACHE_DIR", str(cache))

    assert resolve_e2e_runner() == str(new_runner)


def test_sigterm_grace_lets_child_flush_result(tmp_path, monkeypatch):
    """On the hard-timeout path, SIGTERM gives the child time to flush; the flushed result.json is then read back (not discarded as no_result_json)."""
    runner = _write_fake_runner(
        tmp_path,
        """
        import json, signal, sys, time
        handoff, result_path = sys.argv[1], sys.argv[2]
        def _flush(signum, frame):
            with open(result_path, "w") as fh:
                json.dump({"status": "ok", "throughput_speedup": 1.16,
                           "flushed_on_term": True}, fh)
            sys.exit(0)
        signal.signal(signal.SIGTERM, _flush)
        # Outlive the outer hard timeout so the SIGTERM path triggers.
        time.sleep(60)
    """,
    )
    monkeypatch.setenv("GEAK_E2E_RUNNER", str(runner))
    monkeypatch.setenv("GEAK_FLUSH_GRACE_S", "5")

    out = psr.call_geak(_handoff(), tmp_path / "out", timeout_s=2)

    assert out["status"] == "ok"
    assert out["flushed_on_term"] is True
    rp = json.loads((tmp_path / "out" / "result.json").read_text())
    assert rp["flushed_on_term"] is True


def test_successful_run_writes_nothing_on_stderr(tmp_path, monkeypatch, capsys):
    handoff = tmp_path / "handoff.json"
    handoff.write_text(json.dumps(_handoff()), encoding="utf-8")
    monkeypatch.setattr(
        psr,
        "call_geak",
        lambda *_a, **_k: {"status": "ok", "throughput_speedup": 1.1, "stderr_tail": "noise", "error": ""},
    )

    assert psr.main([str(handoff), str(tmp_path / "out"), "--timeout-s", "60"]) == 0
    assert capsys.readouterr().err == ""


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
