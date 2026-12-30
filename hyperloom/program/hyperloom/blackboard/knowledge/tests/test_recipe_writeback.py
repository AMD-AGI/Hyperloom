# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLOSE writes the final recipe, its files and the session's lessons to the Recipe KB, only past the champion; what
it writes to the local Recipe KB, the next session's PRELUDE reads back."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from hyperloom.common.outside_facts import component_layouts
from hyperloom.common.perf_metric import GRADED_INTVTY_P50, GRADED_TOTAL, TOTAL_TOKEN_THROUGHPUT
from hyperloom.contracts.recipe import (
    DIGEST_PREFIX,
    ComponentPatches,
    KernelArtifact,
    KernelKind,
    LaunchConfig,
    PatchRef,
    Recipe,
    RecipeError,
    with_unexpressed,
)
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.measure.loom_package import take_loom_snapshot
from hyperloom.measure.pins import ImageSource
from hyperloom.measure.tests._recipes import write_tree
from hyperloom_common.kb_store import KBStoreError
from hyperloom.recipe_kb.client import RemoteRecipeClient
from hyperloom.recipe_kb.document import knowledge_to_warm_recipe
from hyperloom.tests.session_fixtures import MI355X_CARD, publish_card
from hyperloom.recipe_kb.kb_store_local import LocalKBStore
from hyperloom.contracts.blackboard.records import BlackboardSnapshot
from hyperloom.contracts.repo import ResolvedPatch
from hyperloom.blackboard.knowledge.recipe_kb import from_recipe_kb_value, to_recipe_kb_value
from hyperloom.blackboard.knowledge.recipe_writeback import (
    AGENTX_COLUMNS,
    AGENTX_OBJECTIVE_SCHEMA,
    KB_METRIC,
    OBJECTIVE_SCHEMA,
    BesideRoot,
    FinalRecipe,
    publish_final_recipe as _publish_final_recipe,
    recipe_identity,
)
from hyperloom.blackboard.knowledge import warm_start
from hyperloom.blackboard.knowledge.tests.fakes import FakeRecipeStore
from hyperloom.blackboard.knowledge.warm_start import ReplayTarget, replay_leads, warm_leads
from hyperloom.blackboard.tests.factories import profile
from hyperloom.blackboard.tests.sessions import METRIC

AGENTX_METRIC = AGENTX_COLUMNS[GRADED_INTVTY_P50].gain

PATCH = b"diff --git a/moe.py b/moe.py\n"
KERNEL = b'{"tile": [128, 128]}\n'
OVERLAY = "patch/overlays/000000/00-0001-moe.patch"
RULE_PACK = {"version": "1", "digest": "sha256:" + "c" * 64}


def publish_final_recipe(
    client: RemoteRecipeClient, snapshot: BlackboardSnapshot, final: FinalRecipe, rule_pack=RULE_PACK
):
    return _publish_final_recipe(client, snapshot, final, rule_pack)


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.fixture
def final(tmp_path: Path) -> FinalRecipe:
    blobs = LocalBlobStore(tmp_path / "blobs")
    blobs.put(PATCH)
    blobs.put(KERNEL)
    recipe = Recipe(
        base_image_digest="rocm/vllm@sha256:" + "a" * 64,
        launch=LaunchConfig(server_args="--max-num-seqs 256"),
        components=(
            ComponentPatches(
                "vllm",
                "https://github.com/vllm-project/vllm",
                "b" * 40,
                (PatchRef("patch/vllm/0001-moe.patch", _sha(PATCH)),),
            ),
        ),
        kernels=(KernelArtifact(KernelKind.GEMM, "moe_e8", "kernel/gemm/moe.json", _sha(KERNEL)),),
    )
    return FinalRecipe("i1", recipe, METRIC, ImageSource.STACK, blobs, BesideRoot(1041.0, 1000.0))


def _champion(value: float) -> dict[str, object]:
    return {"metric": KB_METRIC, "session_id": "older", "value": value}


def test_a_session_past_the_champion_writes_its_recipe_files_and_lessons(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    store = FakeRecipeStore(champion=_champion(1000.0))

    outcome = publish_final_recipe(RemoteRecipeClient(store), snapshot, final)

    assert (outcome.status, outcome.primary_metric, outcome.primary_value) == ("written", KB_METRIC, 1041.0)
    assert outcome.canonical_id.startswith("inference:") and outcome.session_id == "sess-1"
    assert store.uploads == {OVERLAY: PATCH, "kernel/gemm/moe.json": KERNEL}
    assert store.promoted == ("sess-1", KB_METRIC, 1041.0)
    assert store.objective_schema == OBJECTIVE_SCHEMA
    knowledge = store.knowledge
    assert knowledge is not None
    assert knowledge["value"] == to_recipe_kb_value(final.recipe)
    assert knowledge["validated_e2e_gain"] == pytest.approx(4.1)
    assert knowledge["workload_shape"] == {"tp": 8, "conc": 64, "isl": 1024, "osl": 1024}
    assert knowledge["what_worked"][0] == "merge of c1 on c0: +4.10%, merged as i1"
    assert knowledge["what_failed"][0] == "attention / split kv on c0: regressed at -2.00%"
    assert len(knowledge["pitfalls"]) == 2 and len(knowledge["lessons"]) == 2
    assert knowledge["remaining_gaps"] == ["output_tps: 1041.0 is 69% of the roofline bound 1500.0"]
    provenance = knowledge["provenance"]
    assert (provenance["commit_id"], provenance["recipe_digest"]) == ("i1", final.recipe.digest())
    assert provenance["rule_pack"] == RULE_PACK
    assert provenance["base_image_source"] == "stack"
    assert not {"synthesized_patches", "outputs_checked"} & provenance.keys()
    replayed = from_recipe_kb_value(knowledge["value"], base_image_digest=provenance["base_image_digest"])
    assert replayed == final.recipe
    warm = knowledge_to_warm_recipe({"knowledge": knowledge, "session_id": "sess-1"})
    assert (warm["best_throughput"], warm["replay_material_available"], warm["isl"]) == (1041.0, True, 1024)


def test_the_record_names_the_arch_of_the_sessions_card_which_a_reader_borrowing_across_labels_compares(
    snapshot: BlackboardSnapshot, final: FinalRecipe, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_card(monkeypatch, MI355X_CARD)
    store = FakeRecipeStore(champion=_champion(1000.0))

    publish_final_recipe(RemoteRecipeClient(store), snapshot, final)

    assert store.knowledge is not None and store.knowledge["gfx_arch"] == "gfx950"
    assert knowledge_to_warm_recipe({"knowledge": store.knowledge, "session_id": "sess-1"})["gfx_arch"] == "gfx950"


def test_a_patch_a_model_wrote_during_a_merge_is_named_in_the_provenance(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    """The KB says which published patch no branch wrote, and leaves out a model's patch the recipe does not carry."""

    store = FakeRecipeStore(champion=_champion(1000.0))
    published = final.recipe.components[0].patches[0]
    merged = ResolvedPatch("vllm", "patch/vllm/0000-old.patch", published, "claude-x", "resolver-3", 2)
    dropped = ResolvedPatch(
        "vllm", "patch/vllm/0002-other.patch", PatchRef("patch/vllm/m.patch", "d" * 64), "m", "v", 1
    )

    publish_final_recipe(
        RemoteRecipeClient(store), dataclasses.replace(snapshot, resolved_patches=(merged, dropped)), final
    )

    assert store.knowledge is not None
    assert store.knowledge["provenance"]["synthesized_patches"] == [
        {
            "component": "vllm",
            "path": published.path,
            "sha256": published.sha256,
            "replaces": "patch/vllm/0000-old.patch",
            "model": "claude-x",
            "prompt_version": "resolver-3",
            "attempts": 2,
        }
    ]
    assert store.knowledge["value"] == to_recipe_kb_value(final.recipe)


@pytest.fixture
def local_kb(tmp_path: Path) -> RemoteRecipeClient:
    """The Recipe KB of a session without the KB Store: the client over a local directory."""

    return RemoteRecipeClient(LocalKBStore(tmp_path / "recipe-kb"))


def _replay_target(final: FinalRecipe, tmp_path: Path) -> ReplayTarget:
    """A later session's root on the image of ``final``: its components unpatched, no kernels, its own launch."""

    components = tuple(dataclasses.replace(component, patches=()) for component in final.recipe.components)
    root = dataclasses.replace(
        final.recipe, launch=LaunchConfig("--max-num-seqs 128"), components=components, kernels=()
    )
    return ReplayTarget(root, LocalBlobStore(tmp_path / "next-blobs"), tmp_path / "next-warm")


def test_what_close_writes_to_the_local_recipe_kb_the_next_prelude_replays_whole(
    snapshot: BlackboardSnapshot, final: FinalRecipe, local_kb: RemoteRecipeClient, tmp_path: Path
) -> None:
    written = publish_final_recipe(local_kb, snapshot, final)
    target = _replay_target(final, tmp_path)
    [lead] = replay_leads(local_kb, snapshot.profile, warm_leads(local_kb, snapshot.profile), target)

    assert (written.status, written.reason, written.primary_value) == ("written", "", 1041.0)
    assert (lead.canonical_id, lead.session_id, dict(lead.differing)) == (written.canonical_id, "sess-1", {})
    assert lead.gain_pct == pytest.approx(4.1) and lead.replay is not None
    assert (lead.replay.recipe, lead.replay.reason) == (final.recipe, "")
    assert (target.blobs.get(_sha(PATCH)), target.blobs.get(_sha(KERNEL))) == (PATCH, KERNEL)


def test_a_loom_package_recipe_written_to_the_local_recipe_kb_replays_with_its_patches(
    snapshot: BlackboardSnapshot, final: FinalRecipe, local_kb: RemoteRecipeClient, tmp_path: Path
) -> None:
    card = {
        "model": {"id": "demo/q4"},
        "programs": [{"path": "program/decode.loom"}],
        "parameters": ["parameter/q4.gguf"],
    }
    files = {"model.json": json.dumps(card), "program/decode.loom": "decode", "parameter/q4.gguf": "weights"}
    package = write_tree(tmp_path / "Qwen 3 (q4)", files)
    taken = take_loom_snapshot(package, tmp_path / "session" / "tree", component_layouts()["loom"])
    loom = ComponentPatches("loom", taken.repo_url, taken.ref, (PatchRef("patch/loom/0001-rows.patch", _sha(PATCH)),))
    recipe = dataclasses.replace(final.recipe, components=(loom,), kernels=())
    loom_final = dataclasses.replace(final, recipe=recipe)

    written = publish_final_recipe(local_kb, snapshot, loom_final)
    target = _replay_target(loom_final, tmp_path)
    [lead] = replay_leads(local_kb, snapshot.profile, warm_leads(local_kb, snapshot.profile), target)

    assert (written.status, written.reason) == ("written", "")
    assert lead.replay is not None and (lead.replay.recipe, lead.replay.reason) == (recipe, "")
    assert target.blobs.get(_sha(PATCH)) == PATCH
    assert taken.repo_url == "loom-package:Qwen-3-q4"


def test_a_session_short_of_the_local_champion_writes_nothing(
    snapshot: BlackboardSnapshot, final: FinalRecipe, local_kb: RemoteRecipeClient, tmp_path: Path
) -> None:
    canonical_id, scope = recipe_identity(snapshot.profile)
    local_kb.store.set_champion(canonical_id, "older", metric=KB_METRIC, value=2000.0, scope=scope.as_dict())

    outcome = publish_final_recipe(local_kb, snapshot, final)

    assert (outcome.status, outcome.reason) == ("skipped", "not_better_than_champion")
    assert list((tmp_path / "recipe-kb").rglob("sess-1")) == []
    assert local_kb.store.get_rollup(canonical_id, scope=scope.as_dict())["champion"]["session_id"] == "older"


def test_a_local_champion_promoted_while_a_session_writes_stays_champion_over_a_lesser_one(
    snapshot: BlackboardSnapshot, final: FinalRecipe, local_kb: RemoteRecipeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    canonical_id, scope = recipe_identity(snapshot.profile)
    store, put_dir = local_kb.store, local_kb.store.put_dir

    def promoted_meanwhile(*args: Any) -> dict[str, str]:
        store.set_champion(canonical_id, "faster", metric=KB_METRIC, value=2000.0, scope=scope.as_dict())
        return put_dir(*args)

    monkeypatch.setattr(store, "put_dir", promoted_meanwhile)

    outcome = publish_final_recipe(local_kb, snapshot, final)

    assert (outcome.status, outcome.reason) == ("written", "champion_not_promoted")
    assert store.get_rollup(canonical_id, scope=scope.as_dict())["champion"]["session_id"] == "faster"


def test_the_local_recipe_kb_keeps_a_champion_per_scope_and_reads_its_identity_on_another_framework_release(
    snapshot: BlackboardSnapshot, final: FinalRecipe, local_kb: RemoteRecipeClient
) -> None:
    def session(**changes: object) -> BlackboardSnapshot:
        return dataclasses.replace(snapshot, profile=dataclasses.replace(snapshot.profile, **changes))

    publish_final_recipe(local_kb, snapshot, final)
    other_scope = publish_final_recipe(local_kb, session(session_id="sess-2", conc=128), final)
    publish_final_recipe(local_kb, session(session_id="sess-3", model="Qwen/Qwen3-8B"), final)
    leads = warm_leads(local_kb, session(framework_version="0.12.0").profile)

    assert (other_scope.status, other_scope.reason) == ("written", "")
    assert [(lead.canonical_id, lead.session_id) for lead in leads] == [
        (recipe_identity(snapshot.profile)[0], "sess-1")
    ]
    lead = leads[0]
    assert dict(lead.differing) == {"framework_version": (snapshot.profile.framework_version, "0.12.0")}


def _never_waits(seconds: float) -> None:
    raise AssertionError(f"a local Recipe KB read was asked again after {seconds}s")


@pytest.mark.parametrize("spoiled", ["knowledge.json", "moe.json"])
def test_a_local_record_that_cannot_be_read_is_no_lead_or_replay_and_is_not_asked_again(
    snapshot: BlackboardSnapshot,
    final: FinalRecipe,
    local_kb: RemoteRecipeClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spoiled: str,
) -> None:
    publish_final_recipe(local_kb, snapshot, final)
    [path] = (tmp_path / "recipe-kb").rglob(spoiled)
    if spoiled == "knowledge.json":
        path.write_text("{")
    else:
        path.unlink()
    monkeypatch.setattr(warm_start.time, "sleep", _never_waits)

    leads = replay_leads(
        local_kb, snapshot.profile, warm_leads(local_kb, snapshot.profile), _replay_target(final, tmp_path)
    )

    if spoiled == "knowledge.json":
        assert leads == ()
    else:
        [lead] = leads
        assert lead.replay is not None and lead.replay.recipe is None
        assert "local Recipe KB download" in lead.replay.reason


class _ReadOnlyStore(FakeRecipeStore):
    def put_dir(self, canonical_id: str, session_id: str, *_: Any, **__: Any) -> dict[str, str]:
        raise KBStoreError(f"POST /v1/kb/{canonical_id}/sessions/{session_id}/files:grant -> HTTP 403: write_forbidden")


def test_a_write_the_kb_store_refuses_is_logged_as_an_error_and_raised(
    snapshot: BlackboardSnapshot, final: FinalRecipe, caplog: pytest.LogCaptureFixture
) -> None:
    store = _ReadOnlyStore(champion=_champion(1000.0))

    with caplog.at_level(logging.ERROR), pytest.raises(KBStoreError, match="write_forbidden"):
        publish_final_recipe(RemoteRecipeClient(store), snapshot, final)

    (logged,) = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert logged.startswith("the Recipe KB refused the final recipe of sess-1 on inference:") and "403" in logged
    assert (store.knowledge, store.promoted) == (None, None)


def test_a_blob_that_differs_from_its_pinned_hash_stops_the_write(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    blob = final.blobs.root / _sha(KERNEL)
    blob.chmod(0o644)
    blob.write_bytes(b"{}")
    store = FakeRecipeStore()

    with pytest.raises(RecipeError, match="does not hash to its address"):
        publish_final_recipe(RemoteRecipeClient(store), snapshot, final)
    assert store.uploads == {}


def test_a_blob_missing_from_the_store_stops_the_write(
    snapshot: BlackboardSnapshot, final: FinalRecipe, tmp_path: Path
) -> None:
    blobs = LocalBlobStore(tmp_path / "other-blobs")
    blobs.put(PATCH)
    store = FakeRecipeStore()

    with pytest.raises(RecipeError, match="not in the blob store"):
        publish_final_recipe(RemoteRecipeClient(store), snapshot, dataclasses.replace(final, blobs=blobs))
    assert store.uploads == {}


def test_the_final_commit_needs_a_recorded_value(snapshot: BlackboardSnapshot, final: FinalRecipe) -> None:
    with pytest.raises(RecipeError, match="recorded output_tps"):
        publish_final_recipe(
            RemoteRecipeClient(FakeRecipeStore()), snapshot, dataclasses.replace(final, commit_id="c9")
        )


@pytest.mark.parametrize(
    ("session_profile", "reason"),
    [
        (None, "no_session_profile"),
        (profile(tp=0), "invalid_recipe_scope"),
        (profile(dataset="/data/prompts.jsonl"), "invalid_recipe_scope"),
    ],
)
def test_a_session_the_kb_cannot_file_is_skipped_with_the_reason(
    snapshot: BlackboardSnapshot, final: FinalRecipe, session_profile: object, reason: str
) -> None:
    store = FakeRecipeStore()

    outcome = publish_final_recipe(
        RemoteRecipeClient(store), dataclasses.replace(snapshot, profile=session_profile), final
    )

    assert (outcome.status, outcome.reason) == ("skipped", reason)
    assert store.scopes == []


def _agentx(snapshot: BlackboardSnapshot, baseline: dict[str, float], final: dict[str, float]) -> BlackboardSnapshot:
    """The scripted session as an AgentX one: no ISL or OSL, and interactivity recorded at the root and at ``i1``."""

    root = dataclasses.replace(snapshot.baselines[-1], values=baseline)
    records = tuple(
        dataclasses.replace(record, judgement=dataclasses.replace(record.judgement, recorded_value=final))
        if record.commit_id == "i1" and record.judgement is not None
        else record
        for record in snapshot.records
    )
    return dataclasses.replace(
        snapshot, profile=profile(isl=None, osl=None), baselines=(*snapshot.baselines[:-1], root), records=records
    )


def test_an_agentx_session_writes_its_interactivity_gain_as_the_main_flow_does(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    store = FakeRecipeStore(champion={"metric": AGENTX_METRIC, "session_id": "older", "value": 5.0})
    agentx = _agentx(
        snapshot,
        {GRADED_INTVTY_P50: 10.0, TOTAL_TOKEN_THROUGHPUT: 2000.0},
        {GRADED_INTVTY_P50: 11.0, TOTAL_TOKEN_THROUGHPUT: 2100.0},
    )

    beside = dataclasses.replace(final, metric=GRADED_INTVTY_P50, beside=BesideRoot(11.0, 10.0))

    outcome = publish_final_recipe(RemoteRecipeClient(store), agentx, beside)

    assert (outcome.status, outcome.primary_metric) == ("written", AGENTX_METRIC)
    assert outcome.canonical_id.startswith("agentx:")
    assert store.promoted == ("sess-1", AGENTX_METRIC, pytest.approx(10.0))
    assert store.objective_schema == AGENTX_OBJECTIVE_SCHEMA
    knowledge = store.knowledge
    assert knowledge is not None
    metrics = ("candidate_interactivity", "baseline_interactivity", GRADED_TOTAL, "baseline_total_throughput")
    assert [knowledge[key] for key in metrics] == [11.0, 10.0, 2100.0, 2000.0]
    assert KB_METRIC not in knowledge and knowledge["workload_shape"] == {"tp": 8, "conc": 64}
    assert knowledge["provenance"]["outputs_checked"] is False
    assert knowledge["what_worked"][0] == "merge of c1 on c0: +4.10%, merged as i1, outputs not checked"
    warm = knowledge_to_warm_recipe({"knowledge": knowledge, "session_id": "sess-1"})
    assert warm["validated_gain_pct"] == pytest.approx(10.0)


def test_an_agentx_record_holds_the_gain_over_the_root_final_measured_beside_the_commit_and_that_pair(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    """Recorded at 11 over a baseline of 10 that was measured low: FINAL read 11.2 beside a root of 10.9."""

    store = FakeRecipeStore()
    agentx = _agentx(snapshot, {GRADED_INTVTY_P50: 10.0}, {GRADED_INTVTY_P50: 11.0})
    beside = dataclasses.replace(final, metric=GRADED_INTVTY_P50, beside=BesideRoot(11.2, 10.9))

    outcome = publish_final_recipe(RemoteRecipeClient(store), agentx, beside)

    assert outcome.status == "written" and store.knowledge is not None
    assert store.promoted == ("sess-1", AGENTX_METRIC, pytest.approx((11.2 / 10.9 - 1) * 100))
    assert [store.knowledge[key] for key in ("candidate_interactivity", "baseline_interactivity")] == [11.2, 10.9]


def test_an_agentx_recipe_meets_the_champion_on_the_gain_final_measured_beside_the_root(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    """10 % over the baseline, which was measured low, and 2.8 % over the root: a champion of 5 % stays."""

    store = FakeRecipeStore(champion={"metric": AGENTX_METRIC, "session_id": "older", "value": 5.0})
    agentx = _agentx(snapshot, {GRADED_INTVTY_P50: 10.0}, {GRADED_INTVTY_P50: 11.0})
    beside = dataclasses.replace(final, metric=GRADED_INTVTY_P50, beside=BesideRoot(11.2, 10.9))

    outcome = publish_final_recipe(RemoteRecipeClient(store), agentx, beside)

    assert (outcome.status, outcome.reason, store.promoted) == ("skipped", "not_better_than_champion", None)


def test_an_agentx_recipe_beside_which_final_could_not_measure_the_root_is_not_written(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    store = FakeRecipeStore()
    agentx = _agentx(snapshot, {GRADED_INTVTY_P50: 10.0}, {GRADED_INTVTY_P50: 11.0})
    alone = dataclasses.replace(final, metric=GRADED_INTVTY_P50, beside=None)

    outcome = publish_final_recipe(RemoteRecipeClient(store), agentx, alone)

    assert (outcome.status, outcome.reason) == ("skipped", "root_not_measured")
    assert (store.knowledge, store.promoted) == (None, None)


def test_an_agentx_session_without_total_throughput_carries_interactivity_alone_and_meets_the_champion_on_it(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    agentx = _agentx(snapshot, {GRADED_INTVTY_P50: 10.0}, {GRADED_INTVTY_P50: 11.0})
    on_interactivity = dataclasses.replace(final, metric=GRADED_INTVTY_P50, beside=BesideRoot(11.0, 10.0))
    written, kept = (
        FakeRecipeStore(champion={"metric": AGENTX_METRIC, "session_id": "older", "value": value})
        for value in (5.0, 20.0)
    )

    publish_final_recipe(RemoteRecipeClient(written), agentx, on_interactivity)
    outcome = publish_final_recipe(RemoteRecipeClient(kept), agentx, on_interactivity)

    assert written.knowledge is not None
    assert {key: written.knowledge.get(key) for key in (GRADED_TOTAL, "baseline_total_throughput")} == {
        GRADED_TOTAL: None,
        "baseline_total_throughput": None,
    }
    assert (outcome.status, outcome.reason, kept.promoted) == ("skipped", "not_better_than_champion", None)


@pytest.mark.parametrize("champion", [None, {"metric": AGENTX_METRIC, "session_id": "older", "value": 5.0}])
def test_a_total_throughput_session_writes_no_record_beside_the_interactivity_champions_of_its_workload(
    snapshot: BlackboardSnapshot, final: FinalRecipe, champion: dict[str, object] | None
) -> None:
    store = FakeRecipeStore(champion=champion)
    agentx = _agentx(snapshot, {TOTAL_TOKEN_THROUGHPUT: 2000.0}, {TOTAL_TOKEN_THROUGHPUT: 2200.0})

    outcome = publish_final_recipe(
        RemoteRecipeClient(store), agentx, dataclasses.replace(final, metric=TOTAL_TOKEN_THROUGHPUT)
    )

    assert (outcome.status, outcome.reason) == ("skipped", "objective_not_partitioned")
    assert (store.knowledge, store.promoted) == (None, None)


def _recorded_with(snapshot: BlackboardSnapshot, commit_id: str, digest: str) -> BlackboardSnapshot:
    commits = tuple(
        dataclasses.replace(node, recipe_digest=digest) if node.commit_id == commit_id else node
        for node in snapshot.lineage.commits
    )
    return dataclasses.replace(snapshot, lineage=dataclasses.replace(snapshot.lineage, commits=commits))


def test_a_recipe_other_than_the_one_the_blackboard_recorded_is_not_written(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    store = FakeRecipeStore(champion=_champion(1000.0))
    other = _recorded_with(snapshot, "i1", DIGEST_PREFIX + "0" * 64)
    same = _recorded_with(snapshot, "i1", final.recipe.digest())

    refused = publish_final_recipe(RemoteRecipeClient(store), other, final)
    written = publish_final_recipe(RemoteRecipeClient(store), same, final)

    assert (refused.status, refused.reason) == ("skipped", "recipe_digest_mismatch")
    assert written.status == "written"


def test_the_published_server_args_carry_no_credential(snapshot: BlackboardSnapshot, final: FinalRecipe) -> None:
    store = FakeRecipeStore(champion=_champion(1000.0))
    launch = LaunchConfig(server_args="--max-num-seqs 256 --api-key secret")
    keyed = dataclasses.replace(final, recipe=dataclasses.replace(final.recipe, launch=launch))

    assert publish_final_recipe(RemoteRecipeClient(store), snapshot, keyed).status == "written"
    assert store.knowledge["value"]["config"]["extra_server_args"] == "--max-num-seqs 256"


def test_a_recipe_that_leaves_part_of_the_measured_environment_out_is_not_written(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    store = FakeRecipeStore(champion=_champion(1000.0))
    incomplete = dataclasses.replace(final, recipe=with_unexpressed(final.recipe, ["patch:site-packages/vllm/x.py"]))

    outcome = publish_final_recipe(RemoteRecipeClient(store), snapshot, incomplete)

    assert (outcome.status, outcome.reason) == ("skipped", "incomplete_recipe")
    assert (store.uploads, store.knowledge, store.promoted) == ({}, None, None)


def test_a_recipe_env_is_published_as_written_or_the_write_is_skipped_naming_it(
    snapshot: BlackboardSnapshot, final: FinalRecipe
) -> None:
    store = FakeRecipeStore(champion=_champion(1000.0))
    knob = {"HIPDNN_TOKEN_MAJOR_GQA_WMMA": "1"}
    kept = dataclasses.replace(final, recipe=dataclasses.replace(final.recipe, launch=LaunchConfig(envs=knob)))
    unlisted = dataclasses.replace(
        final,
        recipe=dataclasses.replace(
            final.recipe, launch=LaunchConfig(envs={**knob, "VLLM_CACHE": "x=/home/u/cache", "UNKNOWN_TOGGLE": "1"})
        ),
    )

    skipped = publish_final_recipe(RemoteRecipeClient(store), snapshot, unlisted)

    assert (skipped.status, skipped.reason) == ("skipped", "env_not_publishable: UNKNOWN_TOGGLE, VLLM_CACHE")
    assert (store.uploads, store.knowledge, store.promoted) == ({}, None, None)
    assert publish_final_recipe(RemoteRecipeClient(store), snapshot, kept).status == "written"
    assert store.knowledge["value"]["config"]["extra_envs"] == knob


def test_the_identity_follows_the_profile_and_agentx_has_its_own_scheme() -> None:
    inference_id, scope = recipe_identity(profile())
    agentx_id, agentx_scope = recipe_identity(profile(isl=None, osl=None))

    assert inference_id.startswith("inference:") and agentx_id.startswith("agentx:")
    assert scope.as_dict() == {"tp": 8, "conc": 64, "isl": 1024, "osl": 1024}
    assert agentx_scope.as_dict() == {"tp": 8, "conc": 64}


def test_a_session_on_divided_cards_is_filed_under_the_gpu_type_with_their_mode_and_one_on_whole_cards_under_it_alone() -> (
    None
):
    whole, _ = recipe_identity(profile())
    filed = {mode: recipe_identity(profile(partition_mode=mode))[0] for mode in ("SPX", "DPX", "QPX", "CPX")}
    agentx, _ = recipe_identity(profile(isl=None, osl=None, partition_mode="CPX"))

    assert whole.split(":")[2] == "mi355x" and filed["SPX"] == whole
    assert [filed[mode].split(":")[2] for mode in ("DPX", "QPX", "CPX")] == ["mi355x_dpx", "mi355x_qpx", "mi355x_cpx"]
    assert filed["CPX"] == whole.replace(":mi355x:", ":mi355x_cpx:")
    assert agentx.split(":")[:3] == ["agentx", "deepseek-r1", "mi355x_cpx"]
