# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Ledger records, staleness, probe ranking, and agent-output parsing."""

from __future__ import annotations

import json

from arbor.knowledge import ledger
from arbor.knowledge.ledger import Finding


def test_roundtrip_append_and_load(tmp_path):
    p = tmp_path / "ledger.jsonl"
    ledger.append(p, Finding(id="a", type="FACT", claim="x is 5"))
    ledger.append(p, Finding(id="b", type="ASSUMPTION", claim="y may be 3", falsifier="grep"))
    out = ledger.load(p)
    assert [f.id for f in out] == ["a", "b"]
    assert out[0].type == "FACT"


def test_load_skips_malformed_lines(tmp_path):
    """One corrupt line must not take down a campaign mid-flight."""
    p = tmp_path / "ledger.jsonl"
    ledger.append(p, Finding(id="good", type="FACT", claim="real"))
    with p.open("a") as fh:
        fh.write("{not json at all\n")
        fh.write(json.dumps({"id": "", "type": "FACT", "claim": "no id"}) + "\n")
        fh.write(json.dumps({"id": "x", "type": "NONSENSE", "claim": "bad type"}) + "\n")
        fh.write("\n")
    out = ledger.load(p)
    assert [f.id for f in out] == ["good"]


def test_later_record_supersedes_earlier(tmp_path):
    p = tmp_path / "ledger.jsonl"
    ledger.append(p, Finding(id="cap", type="ASSUMPTION", claim="cap is 48", status="open"))
    ledger.append(p, Finding(id="cap", type="FACT", claim="cap is 48, confirmed", status="closed"))
    cur = ledger.current(ledger.load(p))
    assert len(cur) == 1
    assert cur[0].type == "FACT"
    assert cur[0].status == "closed"


def test_fingerprint_is_stable_and_key_sensitive():
    cfg = {"image": "v1", "concurrency": 32, "unrelated": 9}
    a = ledger.fingerprint(cfg, ["image", "concurrency"])
    b = ledger.fingerprint({"concurrency": 32, "image": "v1", "unrelated": 0}, ["concurrency", "image"])
    assert a == b, "key order and unrelated fields must not matter"
    c = ledger.fingerprint({"image": "v2", "concurrency": 32}, ["image", "concurrency"])
    assert a != c, "a tracked key changing must change the fingerprint"


def test_missing_key_still_changes_fingerprint():
    """A key disappearing is a real environment change, not a no-op."""
    a = ledger.fingerprint({"image": "v1"}, ["image"])
    b = ledger.fingerprint({}, ["image"])
    assert a != b


def test_staleness_detects_config_drift():
    cfg = {"image": "v1", "concurrency": 32}
    f = Finding(id="m", type="FACT", claim="719us", config_keys=["image"],
                config_fingerprint=ledger.fingerprint(cfg, ["image"]))
    fps_same = ledger.stale_fingerprints([f], cfg)
    assert not f.is_stale(fps_same)

    fps_moved = ledger.stale_fingerprints([f], {"image": "v2", "concurrency": 32})
    assert f.is_stale(fps_moved)


def test_finding_without_config_keys_never_goes_stale():
    f = Finding(id="upstream", type="FACT", claim="the upstream fix landed")
    assert not f.is_stale(ledger.stale_fingerprints([f], {"image": "anything"}))


def test_probe_ranking_prefers_cheap_and_blocking():
    cheap_blocker = Finding(id="cheap", type="ASSUMPTION", claim="c",
                            cost_est_min=5, amdahl_share=0.5)
    expensive = Finding(id="exp", type="UNKNOWN", claim="e",
                        cost_est_min=90, amdahl_share=0.5)
    blocked_by_cheap = Finding(id="dep", type="ASSUMPTION", claim="d",
                               gates=["cheap"], cost_est_min=60)
    ranked = ledger.open_probes([expensive, cheap_blocker, blocked_by_cheap])
    assert ranked[0].id == "cheap"


def test_settled_records_are_not_probeable():
    facts = [
        Finding(id="f", type="FACT", claim="settled"),
        Finding(id="d", type="DEAD_END", claim="tried"),
        Finding(id="closed", type="ASSUMPTION", claim="a", status="closed"),
    ]
    assert ledger.open_probes(facts) == []


def test_parse_agent_blocks():
    out = (
        "some reasoning\n"
        'LEDGER: {"id":"a","type":"FACT","claim":"measured 719us"}\n'
        "LEDGER: {malformed\n"
        'LEDGER: {"id":"b","type":"DEAD_END","claim":"no","revisit_if":"new image"}\n'
        "DONE: did a thing\n"
    )
    found = ledger.parse_agent_blocks(out)
    assert [f.id for f in found] == ["a", "b"]
    assert found[1].revisit_if == "new image"


def test_render_flags_stale_and_lists_probes():
    cfg = {"image": "v2"}
    stale = Finding(id="old", type="FACT", claim="719us",
                    config_keys=["image"], config_fingerprint="deadbeef")
    probe = Finding(id="cap", type="ASSUMPTION", claim="row cap is 48",
                    falsifier="log the branch", cost_est_min=15)
    dead = Finding(id="d8", type="DEAD_END", claim="depth 8 rejected",
                   revisit_if="newer image")
    doc = ledger.render([stale, probe, dead], cfg)
    assert "STALE" in doc
    assert "Open uncertainties" in doc
    assert "log the branch" in doc
    assert "revisit if: newer image" in doc


def test_render_empty_is_empty():
    assert ledger.render([], {}) == ""


# ── scope: the image and operating point a record holds at ──────────────────

A = {"image": "sha256:aaaa", "concurrency": 32, "isl": 8192, "osl": 1024, "tp": 8}


def test_scope_survives_parse_and_load(tmp_path):
    """Unknown keys are dropped on both paths, so the field has to be declared."""
    found = ledger.parse_agent_blocks(
        'LEDGER: {"id":"d","type":"DEAD_END","claim":"no","scope":{"image":"sha256:aaaa"}}')
    assert found[0].scope == {"image": "sha256:aaaa"}
    p = tmp_path / "ledger.jsonl"
    ledger.append(p, Finding(id="k", type="DEAD_END", claim="killed", scope=A))
    assert ledger.load(p)[0].scope == A


def test_a_dead_end_from_another_image_is_stale():
    dead = Finding(id="d", type="DEAD_END", claim="INT4 quick-reduce lost", scope=A)
    assert "[STALE: image changed, re-test]" in ledger.render([dead], {}, scope={**A, "image": "sha256:bbbb"})
    assert "STALE" not in ledger.render([dead], {}, scope=A)
    # Either side unknown says nothing about whether the image moved.
    assert "STALE" not in ledger.render([dead], {}, scope={"image": None})
    assert "STALE" not in ledger.render([Finding(id="d", type="DEAD_END", claim="x")], {},
                                        scope={"image": "sha256:bbbb"})


def test_a_field_of_the_wrong_type_is_coerced_not_raised(tmp_path):
    """An agent wrote `amdahl_share` as a sentence, and probe_value's division raised in
    every later iteration's cmd_begin. A number that does not parse is unknown now; one that does is kept."""
    p = tmp_path / "ledger.jsonl"
    with p.open("w") as fh:
        for rec in (
            {"id": "text", "type": "ASSUMPTION", "claim": "experts dominate",
             "amdahl_share": "routed experts ~93% of the step's bytes (inferred)", "cost_est_min": "about 20"},
            {"id": "num", "type": "ASSUMPTION", "claim": "x", "amdahl_share": "0.4", "cost_est_min": "30",
             "gates": "text", "iteration": "7"},
            {"id": "pct", "type": "UNKNOWN", "claim": "y", "amdahl_share": "93%", "config_keys": None},
            {"id": "nan", "type": "UNKNOWN", "claim": "z", "amdahl_share": "nan", "cost_est_min": True},
        ):
            fh.write(json.dumps(rec) + "\n")
    out = {f.id: f for f in ledger.load(p)}
    assert set(out) == {"text", "num", "pct", "nan"}
    assert out["text"].amdahl_share is None and out["text"].cost_est_min is None
    assert out["num"].amdahl_share == 0.4 and out["num"].cost_est_min == 30.0
    assert out["num"].gates == ["text"] and out["num"].iteration == 7
    assert abs(out["pct"].amdahl_share - 0.93) < 1e-9 and out["pct"].config_keys == []
    assert out["nan"].amdahl_share is None and out["nan"].cost_est_min is None
    counts = ledger.gate_counts(list(out.values()))
    assert counts == {"text": 1}
    assert ledger.probe_value(out["text"], counts) == 2 * 1.0 / ledger.DEFAULT_COST_MIN    # unknown share: neutral
    assert [f.id for f in ledger.open_probes(list(out.values()))][0] == "text"
    assert "**text**" in ledger.render(list(out.values()))


def test_a_record_appended_after_an_unended_line_is_still_read(tmp_path):
    """A crash in the middle of an append leaves half a line, and an agent may write its last record without the
    newline. The next record used to join that line, and load skipped both: now it is a line of its own."""
    p = tmp_path / "ledger.jsonl"
    ledger.append(p, Finding(id="f1", type="FACT", claim="one"))
    with p.open("a") as fh:
        fh.write('{"id": "f2", "type": "FACT", "cla')                              # the crash
    ledger.append(p, Finding(id="f3", type="DEAD_END", claim="three"))
    assert [f.id for f in ledger.load(p)] == ["f1", "f3"]

    p.write_text('{"id": "f4", "type": "FACT", "claim": "written by hand"}')        # no newline at its end
    ledger.append(p, Finding(id="f5", type="FACT", claim="five"))
    assert [f.id for f in ledger.load(p)] == ["f4", "f5"]
    text = p.read_text()
    assert text.endswith("\n") and text.count("\n") == 2, "one line each, no blank line between"
