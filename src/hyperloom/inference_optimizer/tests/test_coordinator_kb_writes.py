# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the Coordinator -> recipe-snapshot KB write chain."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.orchestrator.knowledge.knowledge_plane import KnowledgePlane
from hyperloom.orchestrator.tests.mock_backend import MockBackend, MockTurn, ScriptedPlan
from hyperloom.orchestrator.loop.coordinator import AdvisoryServices, Coordinator
from hyperloom.inference_optimizer.recipe_snapshot_constants import RecipeIdentity
from hyperloom.orchestrator.knowledge.recipe_kb import (
    RecipeUpsert,
    LocalRecipeStore,
    LocalRecipeStoreError,
    RecipeKB,
    recipe_canonical_id,
)
from hyperloom.orchestrator.knowledge.config import KnowledgeConfig


_MODEL = "qwen3-30b-a3b"
_HW = "mi300x"
_FW = "sglang"
_FWV = "0.4.5"
_PREC = "fp8"


def _make_coordinator(tmp_path: Path) -> Coordinator:
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    idle = ScriptedPlan(turns=[MockTurn(intents=[])])
    backends = {
        "orchestration": MockBackend(idle),
    }

    kb = RecipeKB(local=LocalRecipeStore(root=tmp_path / "kb"))
    coord = Coordinator(
        session_dir=session_dir,
        backends=backends,
        advisory=AdvisoryServices(knowledge_plane=KnowledgePlane(recipe_kb=kb)),
    )
    ss = coord.shared_state
    ss.model_name = _MODEL
    ss.gpu_type = _HW
    ss.framework = _FW
    ss.framework_version = _FWV
    ss.precision = _PREC
    return coord


def _expected_cid() -> str:
    return recipe_canonical_id(
        RecipeIdentity(
            model=_MODEL,
            hardware=_HW,
            framework_name=_FW,
            framework_version=_FWV,
            precision=_PREC,
        )
    )


def test_kb_amend_recipe_is_noop_in_remote_mode(tmp_path: Path) -> None:
    from types import SimpleNamespace

    coord = _make_coordinator(tmp_path)

    class _ForbiddenRecipeKB:
        def __getattr__(self, name: str):
            raise AssertionError(f"remote amend accessed RecipeKB: {name}")

    coord.knowledge_plane = KnowledgePlane(recipe_kb=_ForbiddenRecipeKB())
    coord.knowledge_plane = SimpleNamespace(
        config=KnowledgeConfig.from_env(
            {
                "KNOWLEDGE_STORE_MODE": "remote",
                "KB_STORE_URL": "https://kb.test",
                "KB_STORE_TOKEN": "token",
            }
        )
    )
    coord.recipe_journal.kb_amend_recipe(append_lesson={"statement": "must not write", "measured_impact": ""})


def _promote(coord: Coordinator, name: str, tput: float, args: str) -> None:
    """Lift a KEEP into the session best the way the dispatcher does before the fact hook."""
    state = coord.shared_state
    if not state.current_best:
        state.baseline_tput = tput / 2
        state.current_best = {"action": "baseline", "tput": tput / 2, "extra_server_args": "", "extra_envs": {}}
    assert coord.writeback.lift_to_current_best(
        "explore", tput, {"name": name, "candidate_extra_server_args": args, "extra_server_args": args}
    )


def test_record_fact_per_variant_stamps_best_config_on_keep(tmp_path: Path) -> None:
    """KEEP with structured variant args must write best_config for warm-replay."""
    from types import SimpleNamespace

    coord = _make_coordinator(tmp_path)
    _promote(coord, "disable_radix", 6700.0, "--disable-radix-cache")
    task = SimpleNamespace(
        kind="explore",
        task_id="t-keep-bc",
        params={},
    )
    coord.recipe_journal._record_fact_per_variant(
        task=task,
        source_session_id="sess-1",
        variant_outcome={
            "outcome": "KEEP",
            "variant_name": "disable_radix",
            "variant": {"extra_server_args": "--disable-radix-cache"},
            "metrics": {"gain_pct": 0.66, "output_throughput": 6700.0},
        },
        adopted=True,
    )
    row = coord.recipe_kb.get_recipe(canonical_id=_expected_cid())
    assert row is not None
    bc = row.get("best_config") or {}
    assert bc.get("extra_server_args") == "--disable-radix-cache"
    assert float(row.get("best_throughput") or 0.0) == 6700.0
    assert any("disable-radix-cache" in str(l.get("statement") or "") for l in (row.get("lessons") or []))


def test_kb_amend_recipe_stamps_architecture_tags(tmp_path: Path) -> None:
    """Amend stamps config.json architecture tags into the recipe."""
    coord = _make_coordinator(tmp_path)
    coord.shared_state.model_architectures = ["LlamaForCausalLM"]
    coord.shared_state.model_type = "llama"
    coord.recipe_journal.kb_amend_recipe(
        append_lesson={"statement": "raise tp to 8", "measured_impact": "+12%"},
    )
    row = coord.recipe_kb.get_recipe(canonical_id=coord.recipe_journal.workload_canonical_id())
    assert row is not None
    assert row.get("architectures") == ["LlamaForCausalLM"]
    assert row.get("model_type") == "llama"


# kb_amend_recipe reads the LOCAL row and preserves T0-stamped extras + audit fields; appends accumulate instead of
# clobbering.
def test_amend_preserves_t0_extras_and_audit(tmp_path: Path) -> None:
    coord = _make_coordinator(tmp_path)
    cid = _expected_cid()
    coord.recipe_kb.put_recipe(
        RecipeUpsert(
            canonical_id=cid,
            model=_MODEL,
            hardware=_HW,
            framework_name=_FW,
            framework_version=_FWV,
            precision=_PREC,
            authority="AUTHORITATIVE",
            confidence=0.99,
            extras={"model_class": "moe", "image_digest": "sha256:abc"},
        )
    )
    coord.recipe_journal.kb_amend_recipe(
        append_lesson={"statement": "x", "measured_impact": "+1%"},
    )
    row = coord.recipe_kb.get_recipe(canonical_id=cid)
    assert row["model_class"] == "moe"
    assert row["image_digest"] == "sha256:abc"
    assert row["authority"] == "AUTHORITATIVE"
    assert row["confidence"] == 0.99


# A bare-baseline CLOSE whose tput exceeds a historical best must NOT overwrite the validated best_config.
def test_close_does_not_clobber_with_bare_baseline_higher_tput(
    tmp_path: Path,
) -> None:
    coord = _make_coordinator(tmp_path)
    cid = _expected_cid()
    coord.recipe_kb.put_recipe(
        RecipeUpsert(
            canonical_id=cid,
            model=_MODEL,
            hardware=_HW,
            framework_name=_FW,
            framework_version=_FWV,
            precision=_PREC,
            best_config={
                "name": "warm_replay",
                "extra_server_args": "--schedule-policy lpm --page-size 16",
                "tput": "2532",
            },
            best_throughput=2532.0,
        )
    )
    # Bare baseline: no validated stack/gain, but a higher tput the better-throughput guard alone would let through.
    ss = coord.shared_state
    ss.current_best = {"action": "baseline", "name": "baseline", "tput": 2813.5}
    ss.optimization_stack = []
    ss.cumulative_gain_validated = 0.0
    coord.recipe_journal.finalize_recipe_and_journal()
    row = coord.recipe_kb.get_recipe(canonical_id=cid)
    assert row["best_throughput"] == 2532.0, "bare-baseline CLOSE clobbered a validated best_throughput"
    assert row["best_config"].get("extra_server_args") == ("--schedule-policy lpm --page-size 16"), (
        "warm_replay launch flags were dropped by a flagless baseline overwrite"
    )


def test_close_below_the_row_keeps_what_worked_and_merges_what_failed(tmp_path: Path) -> None:
    coord = _make_coordinator(tmp_path)
    cid = _expected_cid()
    coord.recipe_kb.put_recipe(
        RecipeUpsert(
            canonical_id=cid,
            model=_MODEL,
            hardware=_HW,
            framework_name=_FW,
            framework_version=_FWV,
            precision=_PREC,
            best_config={"name": "mtp", "extra_server_args": "--speculative-algorithm NEXTN", "tput": "1420"},
            best_throughput=1420.0,
            what_worked=[{"name": "mtp_on", "gain_pct": 35.0}, {"name": "max_running_256", "gain_pct": 5.2}],
            what_failed=[{"name": "fp8_kv_cache", "reason": "accuracy"}, {"name": "chunked_off", "reason": "reverted"}],
        )
    )
    ss = coord.shared_state
    ss.current_best = {"name": "warm_replay", "extra_server_args": "--speculative-algorithm NEXTN", "tput": 1010.0}
    ss.optimization_stack = [
        {
            "action": "replay_warm_recipe",
            "variant_name": "warm_replay",
            "extra_server_args": "--speculative-algorithm NEXTN",
        }
    ]
    ss.cumulative_gain_validated = 0.8
    ss.cumulative_gain_validated_stack_len = 1
    ss.last_action_failures = [
        {"name": "fp8_kv_cache", "reason": "accuracy"},
        {"name": "tp8", "reason": "oom"},
        {"name": "tp8", "reason": "oom"},
    ]

    assert coord.recipe_journal.finalize_recipe_and_journal()["result_type"] == "written"

    row = coord.recipe_kb.get_recipe(canonical_id=cid)
    assert row["best_throughput"] == 1420.0
    assert [r["name"] for r in row["what_worked"]] == ["mtp_on", "max_running_256"]
    assert [(r["name"], r["reason"]) for r in row["what_failed"]] == [
        ("chunked_off", "reverted"),
        ("fp8_kv_cache", "accuracy"),
        ("tp8", "oom"),
    ]


def test_close_overwrites_best_when_validated_win(tmp_path: Path) -> None:
    """Counterpart guard: a genuine validated win DOES update best_config/best_throughput."""
    coord = _make_coordinator(tmp_path)
    cid = _expected_cid()
    coord.recipe_kb.put_recipe(
        RecipeUpsert(
            canonical_id=cid,
            model=_MODEL,
            hardware=_HW,
            framework_name=_FW,
            framework_version=_FWV,
            precision=_PREC,
            best_config={"name": "old", "extra_server_args": "--page-size 16", "tput": "2000"},
            best_throughput=2000.0,
            what_worked=[{"name": "page16", "gain_pct": 3.0}],
            what_failed=[{"name": "tp8", "reason": "oom"}],
        )
    )
    ss = coord.shared_state
    ss.current_best = {
        "name": "tuned",
        "extra_server_args": "--page-size 32 --schedule-policy lpm",
        "tput": 2200.0,
    }
    ss.optimization_stack = [
        {
            "action": "explore",
            "variant_name": "page32",
            "extra_server_args": "--page-size 32 --schedule-policy lpm",
        }
    ]
    ss.cumulative_gain_validated = 10.0
    ss.cumulative_gain_validated_stack_len = 1
    coord.recipe_journal.finalize_recipe_and_journal()
    row = coord.recipe_kb.get_recipe(canonical_id=cid)
    assert row["best_throughput"] == 2200.0
    assert "--page-size 32" in row["best_config"].get("extra_server_args", "")
    assert [r["name"] for r in row["what_worked"]] == ["page32"]
    assert [(r["name"], r["reason"]) for r in row["what_failed"]] == [("tp8", "oom")]


# A per-variant pitfall with an empty variant dict must still carry the variant NAME in its description, not collapse
# to the bare task kind.
def test_pitfall_description_uses_variant_name_not_bare_kind(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    coord = _make_coordinator(tmp_path)
    task = SimpleNamespace(kind="explore", task_id="t-1")
    coord.recipe_journal._record_fact_per_variant(
        task=task,
        source_session_id="sess-1",
        variant_outcome={
            "outcome": "REVERT",
            "variant_name": "page64_no_radix",
            "variant": {},
            "metrics": {"gain_pct": -10.0},
        },
        adopted=False,
    )
    row = coord.recipe_kb.get_recipe(canonical_id=_expected_cid())
    descs = [p.get("description") for p in (row.get("pitfalls") or [])]
    assert any("page64_no_radix" in (d or "") for d in descs), descs
    assert not any((d or "") == f"[{_FW}] explore → regress on {_MODEL}/{_HW}" for d in descs), descs


# --- AgentX stays out of the cross-session KB ----------------------------------


def test_finalize_recipe_is_skipped_under_agentx(native_benchmark, tmp_path, monkeypatch) -> None:
    """The sink the kb_amend_recipe gate cannot reach."""
    monkeypatch.setenv("HYPERLOOM_BENCHMARK_CONFIG", str(native_benchmark))
    coord = _make_coordinator(tmp_path)

    def _must_not_run(*_a, **_k):
        raise AssertionError("AgentX finalize reached a Recipe KB sink")

    monkeypatch.setattr(
        "hyperloom.orchestrator.knowledge.remote_recipe.RemoteRecipeClient.from_env",
        _must_not_run,
    )
    out = coord.recipe_journal.finalize_recipe_and_journal(source="close")
    assert out["status"] == "skipped"
    assert out["reason"] == "agentx_local_store_unsupported"


def test_a_prompt_dataset_session_is_kept_out_of_the_recipe_kb(tmp_path: Path, monkeypatch) -> None:
    from hyperloom.orchestrator.knowledge.recipe_kb_t0 import T0AnchorRequest, run_t0_anchor

    monkeypatch.delenv("HYPERLOOM_BENCHMARK_CONFIG", raising=False)
    coord = _make_coordinator(tmp_path)
    state = coord.shared_state
    state.prompt_dataset = "/data/prompts.jsonl"
    # The coordinator anchored when it was built, and an anchored session is not anchored again.
    state.warm_start_ts = ""

    run_t0_anchor(coord.recipe_kb, state, T0AnchorRequest(workload=_MODEL, hw=_HW), session_dir=coord.session_dir)
    coord.recipe_journal.kb_amend_recipe(append_lesson={"statement": "learnt on real prompts"})
    out = coord.recipe_journal.finalize_recipe_and_journal(source="close")

    assert (out["status"], out["reason"]) == ("skipped", "prompt_dataset_identity_unsupported")
    assert coord.recipe_kb.get_recipe(canonical_id=_expected_cid()) is None


def _fail_authoritative_read(coord: Coordinator) -> None:
    def _boom(**_kwargs):
        raise RuntimeError("authority read down")

    coord.recipe_kb.get_authoritative_recipe = _boom


def test_read_local_recipe_row_propagates_read_failure(tmp_path: Path) -> None:
    coord = _make_coordinator(tmp_path)
    _fail_authoritative_read(coord)
    with pytest.raises(RuntimeError, match="authority read down"):
        coord.recipe_journal.read_local_recipe_row()


def _fact_write_for_three_kept_variants(coord) -> None:
    import asyncio
    from types import SimpleNamespace

    from hyperloom.inference_optimizer.session.optimization_journal import Verdict

    task = SimpleNamespace(kind="explore", task_id="t-ledger", params={})
    variants = [
        {
            "variant_name": f"v{i}",
            "outcome": "KEEP",
            "fingerprint": f"fp{i}",
            "variant": {"extra_server_args": f"--flag-{i}"},
            "metrics": {"base_tput": 100.0, "tput": 110.0, "gain_pct": 10.0},
        }
        for i in range(3)
    ]
    asyncio.run(
        coord.recipe_journal.fact_write_hook(
            task=task,
            result={"round_id": "explore-001", "per_variant_outcomes": variants},
            verdict=Verdict.ADOPTED,
            adopted_variants={"fp0", "fp1", "fp2"},
        )
    )


@pytest.mark.parametrize(
    ("method", "failure"),
    [
        ("put_recipe", OSError("disk full")),
        ("get_authoritative_recipe", LocalRecipeStoreError("recipe row is corrupt")),
        ("get_authoritative_recipe", ValueError("not valid json")),
    ],
    ids=["write-os-error", "read-store-error", "read-value-error"],
)
def test_fact_write_hook_records_every_variant_when_the_recipe_store_fails(
    tmp_path: Path, caplog, method, failure
) -> None:
    """A cross-session KB failure must not cost the session its later variants' rows."""
    coord = _make_coordinator(tmp_path)

    def _boom(*_args, **_kwargs):
        raise failure

    setattr(coord.recipe_kb, method, _boom)

    _fact_write_for_three_kept_variants(coord)

    assert [row["variant_name"] for row in coord.shared_state.attempts] == ["v0", "v1", "v2"]
    assert [entry.variant_name for entry in coord.recipe_journal.ensure_journal().entries] == ["v0", "v1", "v2"]
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert warnings == [
        f"recipe KB write for task t-ledger variant v{i} failed: {type(failure).__name__}: {failure}" for i in range(3)
    ]


def _fact_write_for_one_task(coord, *, result: dict, verdict) -> None:
    import asyncio
    from types import SimpleNamespace

    task = SimpleNamespace(kind="integrate_patch", task_id="t-fact", params={})
    asyncio.run(coord.recipe_journal.fact_write_hook(task=task, result=result, verdict=verdict))


def test_fact_write_hook_files_a_lesson_for_an_adopted_gain(tmp_path: Path) -> None:
    from hyperloom.inference_optimizer.session.optimization_journal import Verdict

    coord = _make_coordinator(tmp_path)
    _fact_write_for_one_task(
        coord, result={"status": "kept", "gain_pct": 6.0, "output_throughput": 950.0}, verdict=Verdict.ADOPTED
    )
    row = coord.recipe_kb.get_recipe(canonical_id=_expected_cid())
    assert [lesson["measured_impact"]["gain_pct"] for lesson in row["lessons"]] == [6.0]


@pytest.mark.parametrize(
    ("recipe_kb_session_id", "stamped"),
    [
        pytest.param("recipe-kb-99", "recipe-kb-99", id="anchored_session_id"),
        pytest.param("", "session", id="session_dir_name"),
    ],
)
def test_fact_write_hook_stamps_the_local_session_id(tmp_path: Path, recipe_kb_session_id: str, stamped: str) -> None:
    from hyperloom.inference_optimizer.session.optimization_journal import Verdict

    coord = _make_coordinator(tmp_path)
    coord.shared_state.recipe_kb_session_id = recipe_kb_session_id
    _fact_write_for_one_task(
        coord, result={"status": "kept", "gain_pct": 6.0, "output_throughput": 950.0}, verdict=Verdict.ADOPTED
    )
    row = coord.recipe_kb.get_recipe(canonical_id=_expected_cid())
    assert row["provenance"]["details"]["source_session_id"] == stamped


@pytest.mark.parametrize(
    ("result", "severities"),
    [
        pytest.param({"error_class": "oom", "reason": "bad"}, ["crash"], id="oom"),
        pytest.param({"status": "crash"}, ["crash"], id="crash_status"),
        pytest.param({"gain_pct": -10.0}, ["regress"], id="regression"),
        pytest.param({"gain_pct": 2.0}, [], id="small_gain"),
        pytest.param({"gain_pct": "bad"}, [], id="unparseable_gain"),
        pytest.param({}, [], id="empty_result"),
    ],
)
def test_fact_write_hook_files_the_pitfall_a_failure_warrants(tmp_path: Path, result: dict, severities: list) -> None:
    from hyperloom.inference_optimizer.session.optimization_journal import Verdict

    coord = _make_coordinator(tmp_path)
    _fact_write_for_one_task(coord, result=result, verdict=Verdict.FAILED)
    row = coord.recipe_kb.get_recipe(canonical_id=_expected_cid()) or {}
    assert [pitfall["severity"] for pitfall in row.get("pitfalls") or []] == severities
