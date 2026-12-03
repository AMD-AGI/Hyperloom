# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``run_t0_anchor`` after the RecipeKB cutover (local read-modify-write + warm-start lookup)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from hyperloom.orchestrator.knowledge.recipe_kb_t0 import (
    _cascade_warm_start_search,
    _experience_rows,
    T0AnchorRequest,
    run_t0_anchor,
)
from hyperloom.inference_optimizer.recipe_snapshot_constants import RecipeIdentity
from hyperloom.orchestrator.knowledge.recipe_kb import (
    RecipeUpsert,
    LocalRecipeStore,
    LocalRecipeStoreError,
    RecipeKB,
    recipe_canonical_id,
)
from hyperloom_common.gpu_card import GpuCard
from hyperloom.orchestrator.tests._fixtures import MI325X_CARD, MI355X_CARD, publish_card


# Fake SharedState — only the fields the anchor reads
@dataclass
class _FakeSharedState:
    recipe_kb_session_id: str = ""
    warm_start_ts: str = ""
    warm_start_recipe: dict[str, Any] = field(default_factory=dict)
    warm_start_pitfalls: list[Any] = field(default_factory=list)
    warm_start_lessons: list[Any] = field(default_factory=list)
    warm_start_context: dict[str, Any] = field(default_factory=dict)
    framework_name: str = "sglang"
    framework_version: str = "0.4.5"
    precision: str = "fp8"
    tp: int = 8
    ep: int = 0
    conc: int = 0
    isl: int = 0
    osl: int = 0
    max_model_len: int = 0
    model_class: str = ""
    baseline_workload_extra: dict[str, Any] = field(default_factory=dict)
    compute_partition: dict[str, Any] = field(default_factory=dict)

    def save(self, _path: Path) -> None:
        """No-op save — tests don't care about disk persistence here."""


@pytest.fixture
def session_dir(tmp_path: Path) -> Path:
    sd = tmp_path / "session"
    sd.mkdir()
    return sd


@pytest.fixture
def kb(tmp_path: Path) -> RecipeKB:
    """Local-only dispatcher (no remote)."""
    return RecipeKB(
        local=LocalRecipeStore(root=tmp_path / "kb"),
    )


def _expected_cid(state: _FakeSharedState, workload: str, hw: str) -> str:
    return recipe_canonical_id(
        RecipeIdentity(
            model=workload,
            hardware=hw,
            framework_name=state.framework_name,
            framework_version=state.framework_version,
            precision=state.precision,
        )
    )


# happy path
def test_t0_anchor_writes_recipe_row_with_arbor_schema(
    kb: RecipeKB,
    session_dir: Path,
) -> None:
    """First T0 anchor writes a recipe row whose on-disk JSON matches the arbor schema."""
    state = _FakeSharedState()
    run_t0_anchor(
        kb,
        state,
        T0AnchorRequest(
            workload="DeepSeek-R1",
            hw="MI300X",
            image_digest="img-sha-abc",
            stack_fingerprint={"vllm": "0.6.0", "rocm": "7.2", "aiter": "abc1234"},
            extra_attrs={
                "framework_name": "sglang",
                "model_class": "moe",
            },
        ),
        session_dir=session_dir,
    )
    cid = _expected_cid(state, "DeepSeek-R1", "MI300X")
    row = kb.get_recipe(canonical_id=cid)
    assert row is not None
    # arbor-shape top-level identity
    assert row["model"] == "DeepSeek-R1"
    assert row["hardware"] == "MI300X"
    # extras splatted at the top level (arbor convention)
    assert row.get("model_class") == "moe"
    assert row.get("image_digest") == "img-sha-abc"
    assert row.get("tp") == 8


# warm-start surfacing pitfalls / lessons embedded in the recipe row
def test_t0_anchor_surfaces_pitfalls_and_lessons_from_existing_row(
    kb: RecipeKB,
    session_dir: Path,
) -> None:
    """Pre-seeded pitfalls/lessons must surface on shared_state.warm_start_pitfalls/lessons."""
    state = _FakeSharedState()
    cid = _expected_cid(state, "M", "MI300X")
    kb.put_recipe(
        RecipeUpsert(
            canonical_id=cid,
            model="M",
            hardware="MI300X",
            framework_name="sglang",
            framework_version="0.4.5",
            precision="fp8",
            pitfalls=[{"description": "watch for X"}],
            lessons=[{"statement": "Y is the answer", "measured_impact": "+15%"}],
            provenance={"source": "seed", "generator": "ut"},
        )
    )
    run_t0_anchor(
        kb,
        state,
        T0AnchorRequest(workload="M", hw="MI300X", extra_attrs={"framework_name": "sglang"}),
        session_dir=session_dir,
    )
    assert len(state.warm_start_pitfalls) == 1
    assert state.warm_start_pitfalls[0]["description"] == "watch for X"
    assert len(state.warm_start_lessons) == 1
    assert state.warm_start_lessons[0]["statement"] == "Y is the answer"
    # The snapshot is the contract the prompt renderers read; it is flat.
    assert "attrs" not in state.warm_start_pitfalls[0]
    assert "attrs" not in state.warm_start_lessons[0]
    assert state.warm_start_recipe["tier"] == "exact"
    assert state.warm_start_recipe["confidence"] == 1.0


def test_experience_rows_drops_unusable_rows_loudly(caplog: pytest.LogCaptureFixture) -> None:
    """A row the renderer could not have used is dropped here, with a log.

    The renderer used to emit "(none)" off a non-empty list with no log and no
    error, which is why a wrong shape went unnoticed for so long.
    """
    with caplog.at_level("WARNING"):
        rows = _experience_rows(
            [
                {"statement": "kept"},
                {"measured_impact": "no statement"},
                "not-a-row",
            ],
            "statement",
            "lessons",
        )
    assert rows == [{"statement": "kept"}]
    assert "dropped 2 row(s)" in caplog.text
    assert "warm_start_lessons" in caplog.text


# Resume short-circuits
def test_t0_anchor_short_circuits_when_already_anchored(
    kb: RecipeKB,
    session_dir: Path,
) -> None:
    """``recipe_kb_session_id`` AND ``warm_start_ts`` set, no resume → anchor short-circuits."""
    state = _FakeSharedState(
        recipe_kb_session_id="prior-sid",
        warm_start_ts="2026-05-28T00:00:00Z",
    )
    run_t0_anchor(
        kb,
        state,
        T0AnchorRequest(workload="m", hw="mi300x", extra_attrs={"framework_name": "sglang"}, resume=False),
        session_dir=session_dir,
    )
    cid = _expected_cid(state, "m", "mi300x")
    assert kb.get_recipe(canonical_id=cid) is None


def test_t0_anchor_resume_does_not_short_circuit(
    kb: RecipeKB,
    session_dir: Path,
) -> None:
    """``resume=True`` bypasses the skipped-already short-circuit so warm-start gets refreshed."""
    state = _FakeSharedState(
        recipe_kb_session_id="prior-sid",
        warm_start_ts="2026-05-28T00:00:00Z",
    )
    run_t0_anchor(
        kb,
        state,
        T0AnchorRequest(workload="m", hw="mi300x", extra_attrs={"framework_name": "sglang"}, resume=True),
        session_dir=session_dir,
    )
    cid = _expected_cid(state, "m", "mi300x")
    assert kb.get_recipe(canonical_id=cid) is not None


def test_t0_anchor_falls_back_to_session_dir_basename_for_sid(
    kb: RecipeKB,
    session_dir: Path,
) -> None:
    """With no recipe_kb_session_id, the anchor uses the session_dir basename as the local sid."""
    state = _FakeSharedState()
    run_t0_anchor(
        kb,
        state,
        T0AnchorRequest(workload="m", hw="mi300x", extra_attrs={"framework_name": "sglang"}),
        session_dir=session_dir,
    )
    assert state.recipe_kb_session_id == session_dir.name


# _cascade_warm_start_search: the L1-L4 warm-start tier resolution.
_ACTIONABLE = {
    "best_throughput": 100.0,
    "validated_gain_pct": 10.0,
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen",
    "precision": "fp8",
    "best_config": {"extra_server_args": "--trusted"},
}


class _FakeKB:
    """Minimal KB double exposing only get_recipe + search."""

    def __init__(self, *, get_result=None, search_by_labels=None, raises=""):
        self._get_result = get_result
        self._search = search_by_labels or []
        self._raises = raises
        self.search_calls: list[dict] = []

    def get_recipe(self, *, canonical_id):
        if self._raises == "get_recipe":
            raise LocalRecipeStoreError("failed to read recipe.json")
        return self._get_result

    def search(self, *, label_match, limit=5):
        if self._raises == "search":
            raise LocalRecipeStoreError("failed to read recipe.json")
        self.search_calls.append(dict(label_match))
        # Pop the next queued result list per search invocation.
        if self._search:
            return self._search.pop(0)
        return []


def _cascade(kb, cid="CID:target"):
    return _cascade_warm_start_search(
        kb,
        cid=cid,
        identity={
            "canonical_id": cid,
            "hardware": "mi300x",
            "framework_name": "sglang",
            "model_type": "qwen",
            "architectures": "qwen3forcausallm",
            "framework_version": "0.4.5",
            "precision": "fp8",
        },
        shape={},
    )


def test_cascade_l2_skips_same_cid_and_nonactionable():
    # A row with the target cid is skipped; a bare non-actionable row is skipped; only the actionable distinct-cid row
    # is accepted.
    kb = _FakeKB(
        get_result={"canonical_id": "CID:other"},
        search_by_labels=[
            [
                {"canonical_id": "CID:target", **_ACTIONABLE},  # same cid: skip
                {"canonical_id": "CID:bare"},  # not actionable: skip
                {"canonical_id": "CID:l2", **_ACTIONABLE},  # accept
            ]
        ],
    )
    point, tier, conf = _cascade(kb)
    assert tier == "same_arch_class"
    assert point["canonical_id"] == "CID:l2"


# ---------------------------------------------------------------------------
# warm_start event wiring
# ---------------------------------------------------------------------------


def _warm_start_events(session_dir: Path) -> list[dict[str, Any]]:
    from hyperloom.inference_optimizer.session.sbd_v6 import read_timeline_events

    return [event for event in read_timeline_events(session_dir) if event.get("type") == "warm_start"]


def test_t0_anchor_records_its_own_lookup_as_a_timeline_event(
    kb: RecipeKB,
    session_dir: Path,
) -> None:
    """A cold KB is a completed lookup, not a failure.

    What it matches is its own freshly-stamped anchor row, which demotes to
    ``seed_only`` -- so this is also the case that pins the status apart from
    the finding: every first-ever session lands here.
    """
    from hyperloom.inference_optimizer.session.session_binding import session_scope

    state = _FakeSharedState()
    with session_scope(session_dir):
        run_t0_anchor(
            kb,
            state,
            T0AnchorRequest(workload="DeepSeek-R1", hw="MI300X", extra_attrs={"framework_name": "sglang"}),
            session_dir=session_dir,
        )

    events = _warm_start_events(session_dir)
    assert len(events) == 1
    event = events[0]
    assert event["status"] == "succeeded"
    assert event["ext"]["match_status"] == "seed_only"
    # The identity is recorded as T0 queries it, not rebuilt afterwards.
    assert event["ext"]["request"]["canonical_id"] == _expected_cid(state, "DeepSeek-R1", "mi300x")


# --- the partition mode is part of the identity, not a read-side comparison --


# --- the identity keys on the framework release, not on the build it was compiled into --


def test_a_version_t0_fills_in_keeps_its_build_while_the_row_keys_on_its_release(
    kb: RecipeKB,
    session_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session that recorded no version takes the fingerprint's build string, not the release the cid uses."""
    state = _FakeSharedState(framework_version="")
    monkeypatch.delenv("HYPERLOOM_PARTITION_MODE", raising=False)

    run_t0_anchor(
        kb,
        state,
        T0AnchorRequest(
            workload="M",
            hw="MI300X",
            stack_fingerprint={"sglang": "0.4.5+rocm723"},
            extra_attrs={"framework_name": "sglang"},
        ),
        session_dir=session_dir,
    )

    assert state.framework_version == "0.4.5+rocm723"
    assert kb.local.get_recipe(canonical_id=_expected_cid(_FakeSharedState(), "M", "MI300X")) is not None


# --- the session card's arch decides which other labels' rows a session may borrow --


def _anchor(kb: RecipeKB, state: _FakeSharedState, session_dir: Path, hw: str) -> None:
    run_t0_anchor(
        kb,
        state,
        T0AnchorRequest(workload="M", hw=hw, extra_attrs={"framework_name": "sglang"}),
        session_dir=session_dir,
    )


def test_t0_anchor_records_the_session_cards_arch_outside_the_canonical_id(
    kb: RecipeKB,
    session_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publish_card(monkeypatch, MI325X_CARD)
    monkeypatch.delenv("HYPERLOOM_PARTITION_MODE", raising=False)
    state = _FakeSharedState()

    _anchor(kb, state, session_dir, "mi325x")

    row = kb.local.get_recipe(canonical_id=_expected_cid(state, "M", "mi325x"))
    assert row is not None
    assert row["gfx_arch"] == "gfx942"
    assert "gfx942" not in row["canonical_id"]


def _seed_row_on(kb: RecipeKB, hardware: str, gfx_arch: str) -> None:
    identity = {"model": "M", "hardware": hardware, "framework_name": "sglang", "precision": "fp8"}
    kb.put_recipe(
        RecipeUpsert(
            canonical_id=recipe_canonical_id(
                RecipeIdentity(
                    **identity,
                    framework_version="0.4.5",
                    model_type="qwen3",
                    architectures=["Qwen3ForCausalLM"],
                )
            ),
            **identity,
            framework_version="0.4.5",
            best_config={"extra_server_args": "--borrowed-across-labels"},
            sessions=[{"session_id": "s1", "gain_pct": 12.0}],
            provenance={"source": "seed", "generator": "ut"},
            extras={"gfx_arch": gfx_arch} if gfx_arch else None,
        )
    )


def _qwen3_state() -> _FakeSharedState:
    state = _FakeSharedState()
    state.model_type, state.model_architectures = "qwen3", ["Qwen3ForCausalLM"]
    return state


@pytest.mark.parametrize(
    ("card", "row_arch", "borrowed"),
    [
        (MI325X_CARD, "gfx942", True),
        (MI355X_CARD, "gfx942", False),
        (MI325X_CARD, "", False),
    ],
)
def test_a_row_under_another_label_is_borrowed_only_on_the_same_recorded_arch(
    kb: RecipeKB,
    session_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    card: GpuCard,
    row_arch: str,
    borrowed: bool,
) -> None:
    _seed_row_on(kb, "mi300a", row_arch)
    publish_card(monkeypatch, card)
    monkeypatch.delenv("HYPERLOOM_PARTITION_MODE", raising=False)
    state = _qwen3_state()

    _anchor(kb, state, session_dir, "mi325x")

    assert ("--borrowed-across-labels" in json.dumps(state.warm_start_context)) is borrowed
    if borrowed:
        assert (state.warm_start_recipe["tier"], state.warm_start_recipe["confidence"]) == ("same_gpu_isa", 0.85)
