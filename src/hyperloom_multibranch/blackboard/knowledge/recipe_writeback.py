# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLOSE: the final recipe and what the session learnt, written to the Recipe KB when it beats the champion.

The record carries the columns the single-lineage CLOSE writes: the identity and scope come from the session profile
PRELUDE wrote, ``value`` from :func:`to_recipe_kb_value`, the experience lists from :func:`session_lessons`. The base
image digest and runtime snapshot, which ``value`` leaves out, travel in the provenance, with ``base_image_source``:
``declared`` for an image the session's launcher named, ``stack`` for the identity of the software stack a local session
ran on when its launcher named none, a digest no registry knows. Patch and kernel files are
read from the session's blob store by the hash the recipe pins (the experiment repository holds recipes only), or
copied out of a checkout when no store is given, and staged under the refs ``value`` names; each is checked against
its pinned hash, so the KB stores exactly what was measured.

InferenceX sessions compare ``optimized_throughput`` with the champion of their partition. An AgentX session graded on
P50 interactivity compares its gain over its own baseline (objective ``agentx_keep``) and writes, as the main flow's
AgentX records do, ``interactivity_gain_pct`` with both interactivities, and both total throughputs when the gate
recorded them. One graded on total token throughput writes nothing (``objective_not_partitioned``): the KB partitions
by workload, not objective. Its provenance says ``outputs_checked: false``: that gate reads speed and the request error rate, so a
change to what the model says is kept all the same. When the blackboard recorded the final commit's recipe
digest, a recipe with another digest is skipped
(``recipe_digest_mismatch``): CLOSE was handed some other commit's recipe. A recipe that names anything as unexpressed
does not rebuild what was measured, so it is skipped as well (``incomplete_recipe``).

The provenance names how the warmup of the measurements behind the final commit ran (``warmup_round_seed``): the seed
run_grid noted, or ``unpatched`` when its patch did not apply. Results from before the warmup had a seed of its own
note neither, and the key is left out: their warmup replayed the measured prompts, which reads high.
CLOSE copies the session's rule-pack identity (version and digest from the manifest) into provenance as ``rule_pack``;
the pack itself is not read again at write-back. A patch of the final recipe that a model wrote during a merge
is listed in provenance as ``synthesized_patches``, with the patch it replaced, the model, the prompt version and the
attempts it took; ``value`` itself keeps the shape the single-lineage flow reads.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hyperloom_common import gpu_card
from hyperloom_common.timeutil import epoch_iso
from hyperloom.common.perf_metric import GRADED_INTVTY_P50, GRADED_TOTAL, TOTAL_TOKEN_THROUGHPUT
from hyperloom.contracts.recipe import Recipe, RecipeError
from hyperloom.inference_optimizer.recipe_snapshot_constants import RecipeIdentity, recipe_canonical_id
from hyperloom.measure.compile import BlobStore
from hyperloom.measure.pins import ImageSource
from hyperloom.orchestrator.knowledge.remote_recipe import KBStoreError
from hyperloom.orchestrator.knowledge.remote_recipe.client import RemoteRecipeClient
from hyperloom.orchestrator.knowledge.remote_recipe.models import (
    Artifact,
    KBSelectionProfile,
    KnowledgeBundle,
    RecipeScope,
    RemoteRecipeValidationError,
    RemoteWriteResult,
)
from hyperloom.orchestrator.knowledge.remote_recipe.sanitize import sanitize_shared_knowledge
from hyperloom.orchestrator.knowledge.remote_recipe.values import (
    CURRENT_KNOWLEDGE_SCHEMA_VERSION,
    RECORD_KIND_HYPERLOOM_RECIPE,
)
from hyperloom_multibranch.contracts.blackboard.records import BlackboardSnapshot, SessionProfile
from hyperloom_multibranch.blackboard.knowledge.lessons import session_lessons
from hyperloom_multibranch.blackboard.knowledge.recipe_kb import overlay_ref, to_recipe_kb_value

log = logging.getLogger(__name__)

KB_METRIC = "optimized_throughput"
GAIN_METRIC = "validated_e2e_gain"
OBJECTIVE_SCHEMA = "single_throughput"
AGENTX_OBJECTIVE_SCHEMA = "agentx_keep"
WARMUP_SEED_NOTE = "warmup_round_seed:"
WARMUP_SEED_UNPATCHED = "run_grid_warmup_seed_unpatched"
PRODUCER = "hyperloom-multibranch"
SKIPPED = "skipped"
AGENTX = "agentx"


@dataclass(frozen=True)
class AgentXColumns:
    """How an AgentX record names its gain, the primary metric it is promoted on, and the two values it compares."""

    gain: str
    candidate: str
    baseline: str


#: The columns of an AgentX record by the metric its session is graded on, named as the main flow names them. No name
#: has a ``token`` word: the shared-knowledge sanitizer drops such a key as a secret. The KB files AgentX records by
#: workload, not objective, and its champions are interactivity ones, so a session graded on another metric writes none.
AGENTX_COLUMNS = {
    GRADED_INTVTY_P50: AgentXColumns("interactivity_gain_pct", "candidate_interactivity", "baseline_interactivity"),
}


@dataclass(frozen=True)
class FinalRecipe:
    """The commit CLOSE publishes, its recipe, and where the patch and kernel files the recipe names are read from.

    ``metric`` is the recorded-value metric the session is graded on: output throughput for InferenceX, the
    objective's metric for AgentX (only a key of :data:`AGENTX_COLUMNS` is published). With ``blobs`` (the session's
    blob store) every file is read from it by its pinned sha256 and ``files_root`` is not read; without it the files
    are taken from the checkout at ``files_root``. ``base_image_source`` says whether the recipe's base image was named
    by the session's launcher or is the identity of the software stack it ran on.
    """

    commit_id: str
    recipe: Recipe
    files_root: Path
    metric: str
    base_image_source: ImageSource
    blobs: BlobStore | None = None


def serving_identity(profile: SessionProfile) -> RecipeIdentity:
    """The session's seven serving dimensions, which its recipe id is built from."""

    return RecipeIdentity(
        model=profile.model,
        hardware=profile.hardware,
        framework_name=profile.framework,
        model_type=profile.model_type,
        architectures=list(profile.architectures),
        framework_version=profile.framework_version,
        precision=profile.precision,
    )


def recipe_identity(profile: SessionProfile) -> tuple[str, RecipeScope]:
    """The canonical id and scope a session's record is filed under; raises on a scope the KB cannot partition on,
    which a prompt dataset's is: the scope keys on ISL and OSL."""

    if profile.dataset:
        raise RemoteRecipeValidationError("the Recipe scope keys on isl/osl and files no prompt-dataset session")
    scope = RecipeScope(profile.kernel_optimizer, profile.tp, profile.conc, profile.isl, profile.osl)
    scope.validate()
    return recipe_canonical_id(serving_identity(profile), scheme=scope.identity_scheme), scope


def _metrics(snapshot: BlackboardSnapshot, final: FinalRecipe, scope: RecipeScope) -> dict[str, float]:
    """The record's metrics, named as the main flow names them for the session's kind of workload."""

    current = snapshot.value_of(final.commit_id)
    anchor = snapshot.baseline.values if snapshot.baseline else {}
    value, baseline = current.get(final.metric), anchor.get(final.metric)
    if value is None or not baseline:
        raise RecipeError(f"{final.commit_id} and the baseline need a recorded {final.metric} to publish")
    gain = (value / baseline - 1.0) * 100.0
    if scope.identity_scheme != AGENTX:
        return {KB_METRIC: value, GAIN_METRIC: gain}
    columns = AGENTX_COLUMNS[final.metric]
    metrics = {columns.gain: gain, columns.candidate: value, columns.baseline: baseline}
    total, baseline_total = current.get(TOTAL_TOKEN_THROUGHPUT), anchor.get(TOTAL_TOKEN_THROUGHPUT)
    if total and baseline_total:
        metrics.update({GRADED_TOTAL: total, "baseline_total_throughput": baseline_total})
    return metrics


def _warmup_seed(snapshot: BlackboardSnapshot, commit_id: str) -> dict[str, str]:
    """The ``warmup_round_seed`` the measurements behind ``commit_id``'s recorded value noted, as provenance."""

    made = next((record for record in snapshot.records if record.commit_id == commit_id), None)
    if made is not None and made.judgement is not None:
        request_ids = made.judgement.request_ids
    else:
        request_ids = snapshot.baseline.request_ids if snapshot.baseline else ()
    results = {record.request_id: record.result for record in snapshot.records if record.result is not None}
    notes = [
        note for request_id in request_ids if request_id in results for note in results[request_id].nonfatal_warnings
    ]
    seeds = sorted({note.removeprefix(WARMUP_SEED_NOTE) for note in notes if note.startswith(WARMUP_SEED_NOTE)})
    if WARMUP_SEED_UNPATCHED in notes:
        return {"warmup_round_seed": "unpatched"}
    return {"warmup_round_seed": ",".join(seeds)} if seeds else {}


def knowledge_document(
    snapshot: BlackboardSnapshot,
    profile: SessionProfile,
    final: FinalRecipe,
    scope: RecipeScope,
    rule_pack: Mapping[str, str],
) -> dict[str, object]:
    """The record's knowledge: metrics, workload shape, ``value`` columns, experience lists and provenance.

    ``rule_pack`` is the session's ``{"version", "digest"}`` from the manifest, copied into provenance under that name.
    """

    metrics = _metrics(snapshot, final, scope)
    lessons = session_lessons(snapshot, final.commit_id)
    return sanitize_shared_knowledge(
        {
            "knowledge_schema_version": CURRENT_KNOWLEDGE_SCHEMA_VERSION,
            "record_kind": RECORD_KIND_HYPERLOOM_RECIPE,
            **metrics,
            "workload_shape": {key: item for key, item in scope.as_dict().items() if key != "kernel_optimizer"},
            # A reader borrowing across GPU labels compares this; the KB Store cannot filter on it.
            "gfx_arch": gpu_card.session_gfx(),
            "value": to_recipe_kb_value(final.recipe),
            "what_worked": list(lessons.worked),
            "what_failed": list(lessons.failed),
            "remaining_gaps": list(lessons.gaps),
            "lessons": list(lessons.learned),
            "pitfalls": list(lessons.pitfalls),
            "provenance": {
                "producer": PRODUCER,
                "kernel_optimizer": scope.kernel_optimizer,
                "phase": "CLOSE",
                "session_id": profile.session_id,
                "commit_id": final.commit_id,
                "recipe_digest": final.recipe.digest(),
                "base_image_digest": final.recipe.base_image_digest,
                "base_image_source": final.base_image_source.value,
                "runtime_snapshot": final.recipe.runtime_snapshot,
                "generated_at": epoch_iso(snapshot.taken_at),
                "rule_pack": dict(rule_pack),
                **_warmup_seed(snapshot, final.commit_id),
                **_synthesized(snapshot, final.recipe),
                **_outputs(scope),
            },
        }
    )


def _synthesized(snapshot: BlackboardSnapshot, recipe: Recipe) -> dict[str, list[dict[str, object]]]:
    """The patches of ``recipe`` a model wrote during a merge, as provenance; nothing when no model wrote any."""

    written = {resolved.patch.sha256: resolved for resolved in snapshot.resolved_patches}
    found = [
        {
            "component": component.component,
            "path": patch.path,
            "sha256": patch.sha256,
            "replaces": written[patch.sha256].replaces,
            "model": written[patch.sha256].model,
            "prompt_version": written[patch.sha256].prompt_version,
            "attempts": written[patch.sha256].attempts,
        }
        for component in recipe.components
        for patch in component.patches
        if patch.sha256 in written
    ]
    return {"synthesized_patches": found} if found else {}


def _outputs(scope: RecipeScope) -> dict[str, bool]:
    """``outputs_checked: false`` for an AgentX record; nothing for an InferenceX one, whose gate runs its eval."""

    return {"outputs_checked": False} if scope.identity_scheme == AGENTX else {}


def stage_files(recipe: Recipe, files_root: Path, staging: Path, blobs: BlobStore | None = None) -> list[Artifact]:
    """Stage each patch and kernel file under the ref ``value`` names it by; raises on a file the recipe does not pin.

    The bytes come from ``blobs`` by sha256 when it is given, otherwise from the checkout at ``files_root``.
    """

    def stage(path: str, ref: str, sha256: str) -> Artifact:
        content = blobs.get(sha256) if blobs is not None else _checked_out(files_root / path)
        found = hashlib.sha256(content).hexdigest()
        if found != sha256:
            raise RecipeError(f"{path} has sha256 {found}; the recipe pins {sha256}")
        destination = staging / ref
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        return Artifact(path=ref, source=destination)

    artifacts = [
        stage(patch.path, overlay_ref(stack, member, patch.path), patch.sha256)
        for stack, component in enumerate(recipe.components)
        for member, patch in enumerate(component.patches)
    ]
    artifacts.extend(stage(kernel.ref, kernel.ref, kernel.sha256) for kernel in recipe.kernels)
    return artifacts


def _checked_out(source: Path) -> bytes:
    if not source.is_file():
        raise RecipeError(f"{source} is not in the checkout")
    return source.read_bytes()


def publish_final_recipe(
    client: RemoteRecipeClient,
    snapshot: BlackboardSnapshot,
    final: FinalRecipe,
    rule_pack: Mapping[str, str],
) -> RemoteWriteResult:
    """Write ``final`` when it beats the champion of its partition; the result says what was written or why not.

    ``rule_pack`` is the session's rule-pack identity from the manifest; CLOSE copies it into provenance and does not
    re-read the pack. A refusal by the KB Store, such as a read-only token's ``write_forbidden``, is logged as an
    error and raised.
    """

    profile = snapshot.profile
    if profile is None:
        return RemoteWriteResult(SKIPPED, "no_session_profile")
    try:
        canonical_id, scope = recipe_identity(profile)
    except RemoteRecipeValidationError:
        return RemoteWriteResult(SKIPPED, "invalid_recipe_scope", session_id=profile.session_id)
    if not final.recipe.complete:
        return RemoteWriteResult(SKIPPED, "incomplete_recipe", canonical_id, profile.session_id)
    commit = snapshot.lineage.commit(final.commit_id)
    if commit is not None and commit.recipe_digest not in (None, final.recipe.digest()):
        return RemoteWriteResult(SKIPPED, "recipe_digest_mismatch", canonical_id, profile.session_id)
    agentx = scope.identity_scheme == AGENTX
    if agentx and final.metric not in AGENTX_COLUMNS:
        return RemoteWriteResult(SKIPPED, "objective_not_partitioned", canonical_id, profile.session_id)
    knowledge = knowledge_document(snapshot, profile, final, scope, rule_pack=rule_pack)
    metric, objective = (
        (AGENTX_COLUMNS[final.metric].gain, AGENTX_OBJECTIVE_SCHEMA) if agentx else (KB_METRIC, OBJECTIVE_SCHEMA)
    )
    with tempfile.TemporaryDirectory(prefix="hyperloom-multibranch-recipe-") as temporary:
        staging = Path(temporary)
        bundle = KnowledgeBundle(knowledge, stage_files(final.recipe, final.files_root, staging, final.blobs))
        value = float(knowledge[metric])
        selection = KBSelectionProfile(scope, metric, value, objective, {metric: value})
        try:
            return client.write_if_better(canonical_id, profile.session_id, bundle, selection, files_dir=staging)
        except KBStoreError as exc:
            log.error("the Recipe KB refused the final recipe of %s on %s: %s", profile.session_id, canonical_id, exc)
            raise


__all__ = [
    "AGENTX_COLUMNS",
    "AGENTX_OBJECTIVE_SCHEMA",
    "KB_METRIC",
    "OBJECTIVE_SCHEMA",
    "FinalRecipe",
    "knowledge_document",
    "publish_final_recipe",
    "recipe_identity",
    "serving_identity",
    "stage_files",
]
