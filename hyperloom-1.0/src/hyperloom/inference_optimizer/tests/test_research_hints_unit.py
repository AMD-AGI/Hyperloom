# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for research-hint artifacts collection + rendering."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from hyperloom.inference_optimizer.session import research_hints as rh
from hyperloom.inference_optimizer.session import session_paths


# ---- _coerce_hint ----


def test_coerce_hint_valid():
    out = rh._coerce_hint(
        {
            "what": " do x ",
            "source": " paper ",
            "domain_tags": "moe",
            "expected_impact": "+5%",
            "accuracy_risk": "low",
        }
    )
    assert out["what"] == "do x"
    assert out["source"] == "paper"
    assert out["domain_tags"] == ["moe"]
    assert out["status"] == "proposed"


def test_a_hint_observed_longer_ago_than_the_window_stops_advising(tmp_path):
    stale = (datetime.now(timezone.utc) - rh.HINT_STALE_AFTER - timedelta(minutes=1)).isoformat()
    rh.append_hints(tmp_path, [{"what": "x", "source": "s", "observed_at": stale}])

    assert rh.load_hints(tmp_path) == []
    # Withheld from readers, still on disk as the record of what was observed.
    assert [h["what"] for h in rh._recorded_hints(tmp_path)] == ["x"]


def test_a_stale_hint_is_not_re_added_as_new(tmp_path):
    stale = (datetime.now(timezone.utc) - rh.HINT_STALE_AFTER - timedelta(minutes=1)).isoformat()
    hint = {"what": "x", "source": "s", "observed_at": stale}
    rh.append_hints(tmp_path, [hint])

    added, _dropped = rh.append_hints(tmp_path, [hint])

    assert added == 0
    assert len(rh._recorded_hints(tmp_path)) == 1


# ---- load / append ----


def test_append_and_load_hints(tmp_path):
    added, dropped = rh.append_hints(
        tmp_path,
        [
            {"what": "enable cudagraph", "source": "blog"},
            {"what": "no source here"},
            {"source": "no claim here"},
            "not a dict",
            {"what": "enable cudagraph", "source": "blog"},
        ],
    )
    assert added == 1
    assert dropped == 3
    hints = rh.load_hints(tmp_path)
    assert len(hints) == 1
    assert session_paths.research_hints_json(tmp_path).exists()
    assert session_paths.research_hints_md(tmp_path).exists()


def test_load_hints_bad_json(tmp_path):
    p = session_paths.research_hints_json(tmp_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not json", encoding="utf-8")
    assert rh.load_hints(tmp_path) == []


def test_write_hints_skeleton(tmp_path):
    rh.write_hints_skeleton(tmp_path)
    md = session_paths.research_hints_md(tmp_path)
    assert md.exists()
    assert "No proven priors" in md.read_text(encoding="utf-8")
    rh.write_hints_skeleton(tmp_path)


def test_render_md_with_hints():
    md = rh._render_md(
        [
            {
                "what": "x",
                "expected_impact": "",
                "accuracy_risk": "",
                "domain_tags": [],
                "status": "proposed",
                "observed_at": "2026-09-22T00:00:00Z",
                "source": "s",
            }
        ]
    )
    assert "## 1. x" in md
    assert "domain_tags: -" in md
    assert "observed_at: 2026-09-22T00:00:00Z" in md


# ---- variant matching ----


def test_match_variants_to_priors():
    hints = [{"what": "enable cudagraph decode", "domain_tags": ["decode"]}]
    variants = [
        {"name": "v1", "description": "use cudagraph for decode"},
        {"name": "v2", "description": "unrelated thing zzz"},
    ]
    out = rh.match_variants_to_priors(variants, hints)
    assert out == {"v1": ["enable cudagraph decode"]}


def test_a_variant_that_matches_no_hint_is_not_flagged():
    variants = [{"name": "decode_variant", "description": "cudagraph decode path"}]
    assert rh.match_variants_to_priors(variants, []) == {}
    assert rh.priors_match_summary(variants, []) == ""


def test_priors_match_summary_rows():
    hints = [{"what": "enable cudagraph decode", "domain_tags": ["decode"]}]
    variants = [{"name": "v1", "description": "cudagraph decode path"}]
    out = rh.priors_match_summary(variants, hints)
    assert "v1" in out


def test_priors_match_summary_lists_the_closest_hints_per_variant():
    hints = [{"what": f"vllm tweak {i}"} for i in range(10)] + [{"what": "vllm cudagraph decode capture"}]
    variants = [{"name": "v1", "description": "vllm cudagraph decode capture sizes"}]
    out = rh.priors_match_summary(variants, hints)
    assert out.count("hint:") == 3
    assert "hint:vllm cudagraph decode capture" in out
    assert "+8 more" in out


def test_summarise_for_prompt(tmp_path):
    rh.append_hints(
        tmp_path,
        [
            {"what": "do x", "source": "s", "expected_impact": "+5%", "accuracy_risk": "low"},
        ],
    )
    out = rh.summarise_for_prompt(tmp_path)
    assert "do x" in out
    assert "source=s" in out


def test_summarise_for_prompt_empty(tmp_path):
    assert rh.summarise_for_prompt(tmp_path) == ""


def test_a_variant_matches_a_hint_on_content_words_not_stopwords():
    hints = [{"what": "Enable CUDAGraph for decode"}]
    variants = [
        {"name": "content", "description": "cudagraph capture sizes"},
        {"name": "stopwords", "description": "enable this for the run"},
    ]
    assert list(rh.match_variants_to_priors(variants, hints)) == ["content"]


def test_load_hints_items_not_list(tmp_path):
    p = session_paths.research_hints_json(tmp_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"hints": {"not": "a list"}}), encoding="utf-8")
    assert rh.load_hints(tmp_path) == []


def test_load_hints_bare_scalar(tmp_path):
    p = session_paths.research_hints_json(tmp_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(5), encoding="utf-8")
    assert rh.load_hints(tmp_path) == []


def test_load_hints_top_level_list(tmp_path):
    p = session_paths.research_hints_json(tmp_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([{"what": "x", "source": "s"}]), encoding="utf-8")
    out = rh.load_hints(tmp_path)
    assert len(out) == 1
    assert out[0]["what"] == "x"


def test_persist_oserror_is_soft(tmp_path, monkeypatch, caplog):
    def _boom(_path, _text):
        raise OSError("disk full")

    monkeypatch.setattr(rh._common_io, "atomic_write_text", _boom)
    with caplog.at_level("WARNING"):
        rh._persist(tmp_path, [{"what": "x", "source": "s"}])
    assert any("persist failed" in r.getMessage() for r in caplog.records)


def test_match_variants_skips_bad_hints_and_variants():
    hints = [
        "not a dict",
        {"what": "  ", "source": "s"},
        {"what": "enable cudagraph decode", "domain_tags": ["decode"]},
    ]
    variants = [
        "not a dict",
        {"description": "cudagraph decode path"},
        {"name": "v1", "description": "cudagraph decode path"},
    ]
    out = rh.match_variants_to_priors(variants, hints)
    assert list(out.keys()) == ["v1"]
    assert "enable cudagraph decode" in out["v1"]
