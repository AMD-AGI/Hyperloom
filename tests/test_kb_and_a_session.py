# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The carried knowledge base and a 2.0 session: what the two have to do with each other today.

``hyperloom_kb`` is carried from Hyperloom 1.x with its three commands. In 1.x a session's breakdown was given to
``hyperloom-kb-collect``, which published one Experience for each framework attempt. A 2.0 breakdown keeps 1.x's
envelope and holds other events, so the carried collector finds nothing in it. These tests say so, on a breakdown
the front door's own writer made, so that the day either side changes, the change shows here.

The session is made by hand in the shape the engine leaves one. The figures are invented. The collector runs dry:
it reads the document, sends nothing and writes nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.frontdoor import config, deliver, flags, session

collect_cli = pytest.importorskip("hyperloom_kb.collect.cli", reason="the knowledge base needs its extras (PyYAML)")

ENV_KB = ("HYPERLOOM_KB_URL", "HYPERLOOM_KB_TOKEN")


def _row(iteration: int, decision: str, metric: float, change: str) -> dict:
    """A row as the engine writes one: every value is text."""
    return {"iteration": str(iteration), "decision": decision, "metric": str(metric), "change": change}


@pytest.fixture
def breakdown(tmp_path) -> Path:
    """The breakdown of a finished campaign that was graded on output throughput and kept one change of two."""
    session_dir = tmp_path / "workspace" / "my-model" / "20270115T000000Z-abcd1234"
    engine = session_dir / "engine"
    files = {
        session_dir / "manifest.json": {
            "schema": session.MANIFEST_SCHEMA, "session_id": session_dir.name, "created_utc": "20270115T000000Z",
            "hyperloom_version": "2.0.0.dev0", "model": "/models/my-model", "framework": "vllm", "gpu_type": "a-gpu",
            "campaign": {"model": "/models/my-model", "framework": "vllm", "tp": 2, "conc": 8, "isl": 1024,
                         "osl": 512, "max_hours": 1.5, "target_tput": None, "max_model_len": 8192},
            "recorded": {"precision": "fp8", "framework_version": "0.9"}, "noted": [],
            "user_data_path": str(tmp_path / "workspace"), "engine": {"root": "/engine", "commit": "0123abcd"},
            "starts": [{"utc": "20270115T000000Z", "pid": 4242, "argv": []}]},
        session_dir / "engine_config.json": {
            "model_name": "my-model", "server_flags": "--max-num-seqs 256", "server_env": {"A": "1"}},
        engine / "exit.json": {"schema": "arbor.exit/1", "reason": "deadline", "outcome": "finished", "iteration": 3},
        engine / "session.json": {"baseline": 1000.0, "best_metric": 1100.0, "metric_name": "output_throughput",
                                  "metric_direction": "max", "iteration": 3, "lessons": [
            _row(0, "BASELINE", 1000.0, "baseline measurement"),
            _row(2, "KEEP", 1100.0, "m-kv: added --kv-cache-dtype fp8, which halves the cache's memory traffic"),
            _row(3, "REVERT", 1090.0, "m-attn: another attention backend")]},
        engine / "root_baseline" / "bench_output.json": {"output_throughput": 1000.0, "output_throughput_total": 2000.0},
        engine / "iter_2" / "bench_output.json": {"output_throughput": 1100.0, "output_throughput_total": 2200.0},
        engine / "workspace_config.json": {"workspace_config": {
            "server_flags": "--max-num-seqs 256 --kv-cache-dtype fp8", "server_env": {"A": "1"}}},
    }  # fmt: skip
    for path, document in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document))
    written = deliver.write(session_dir)
    assert written[0].name == deliver.BREAKDOWN
    return written[0]


def _dry_run(mapping: str, document: Path, capsys, monkeypatch) -> tuple[int, dict]:
    for name in ENV_KB:
        monkeypatch.delenv(name, raising=False)
    code = collect_cli.main(["--mapping", mapping, "--document", str(document), "--dry-run"])
    out = capsys.readouterr()
    assert out.err == ""
    return code, json.loads(out.out)


def test_the_carried_collector_finds_nothing_in_a_2_0_breakdown(breakdown, capsys, monkeypatch):
    """Exit code 0 and no Experience: a script that runs it after a campaign, as 1.x did, publishes nothing."""
    before = breakdown.read_bytes()
    code, report = _dry_run("hyperloom-sbd-v6", breakdown, capsys, monkeypatch)
    assert code == 0
    assert report["counts"] == {"by_status": {}, "collected": 0, "errors": 0, "skipped": 0, "units": 0}
    assert report["collected"] == [] and report["errors"] == []
    # The reason it gives is 1.x's and is not true of this session, which was graded on throughput: the mapping
    # reads the grading from a block a 2.0 breakdown does not have.
    assert report["blocked_reason"] == "session_not_graded_on_throughput"
    assert breakdown.read_bytes() == before


def test_why_a_2_0_breakdown_has_no_unit_for_1x_s_mapping(breakdown):
    """1.x's mapping makes one Experience of each attempt of a ``framework_agent`` event, in a session whose
    ``metadata.grading`` says it was graded on output throughput. A 2.0 breakdown has neither."""
    document = json.loads(breakdown.read_text())
    assert "grading" not in document["metadata"]
    assert {event["type"] for event in document["timeline"]} == {"baseline", "iteration"}
    assert all("attempts" not in (event.get("ext") or {}) for event in document["timeline"])
    # What the two do agree on: the session's id and the task's identity, under 1.x's names.
    assert document["metadata"]["session"]["session_id"] == "20270115T000000Z-abcd1234"
    task = document["metadata"]["task_config"]
    assert (task["model_name"], task["framework_name"], task["gpu_type"]) == ("my-model", "vllm", "a-gpu")
    assert (task["tp"], task["conc"], task["isl"], task["osl"]) == (2, 8, 1024, 512)


def test_the_other_packaged_mapping_is_not_for_a_session_either(breakdown, capsys, monkeypatch):
    code, report = _dry_run("kernelforge-v1", breakdown, capsys, monkeypatch)
    assert code == 0 and report["counts"]["units"] == 0


def test_a_campaign_shares_through_the_engine_and_only_when_asked():
    """What does share a 2.0 campaign is the engine's own collector, at the campaign's end, and the front door
    turns it off unless the run's environment names a knowledge base. The front door takes 1.x's flags for the
    recipe KB and notes them: a 2.0 campaign reads no knowledge base at its start."""
    assert (config.SHARE, config.ENV_SHARE_URL) == ("kb", "HYPERLOOM_GLOBAL_KB_URL")
    source = Path(flags.__file__).read_text(encoding="utf-8")
    for flag in ("--degraded-kb", "--no-warm-replay", "--no-recipe-sediment", "--warm-replay-min-confidence"):
        assert f'"{flag}"' in source, flag
    front_door = Path(flags.__file__).parent
    assert not [path.name for path in front_door.glob("*.py") if "hyperloom_kb" in path.read_text(encoding="utf-8")]
