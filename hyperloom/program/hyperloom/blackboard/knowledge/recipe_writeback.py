# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLOSE: the final recipe and what the session learnt, written to the Recipe KB when it beats the champion.

The record's identity and scope come from the session profile PRELUDE wrote, ``value`` from :func:`to_recipe_kb_value`,
the experience lists from :func:`session_lessons`. The base image digest and runtime snapshot, which ``value`` leaves
out, travel in the provenance, with ``base_image_source``: ``declared`` for an image the session's launcher named,
``stack`` for the identity of the software stack a local session ran on when its launcher named none, a digest no
registry knows. Patch and kernel files are read from the session's blob store by the hash the recipe pins (the
experiment repository holds recipes only), or copied out of a checkout when no store is given, and staged under the refs
``value`` names; each is checked against its pinned hash, so the KB stores exactly what was measured.

The gain is the one FINAL measured beside the root (:class:`BesideRoot`); a recipe whose gain FINAL could not measure so
is not written (``root_not_measured``), and neither is one over a root value that no second measurement confirmed
(``root_not_confirmed``). InferenceX sessions compare ``optimized_throughput`` with the champion of their
partition. An AgentX session graded on P50 interactivity compares its gain (objective ``agentx_keep``) and writes
``interactivity_gain_pct`` with both interactivities, and both total throughputs when the gate recorded them. One graded
on total token throughput writes nothing (``objective_not_partitioned``): the KB partitions by workload, not objective.
Its provenance says ``outputs_checked: false``: that gate reads speed and the request error rate, so a change to what
the model says is kept all the same. When the blackboard recorded the final commit's recipe digest, a recipe with
another digest is skipped (``recipe_digest_mismatch``): CLOSE was handed some other commit's recipe. A recipe that names
anything as unexpressed does not rebuild what was measured, so it is skipped as well (``incomplete_recipe``), and so is
one with a launch env the shared-knowledge sanitizer does not publish as the recipe has it (``env_not_publishable``,
with the names).

CLOSE copies the session's rule-pack identity (version and digest from the manifest) into provenance as ``rule_pack``;
the pack itself is not read again at write-back. A patch of the final recipe that a model wrote during a merge
is listed in provenance as ``synthesized_patches``, with the patch it replaced, the model, the prompt version and the
attempts it took; ``value`` itself keeps the shape ``knowledge_to_warm_recipe`` reads.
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
from hyperloom.recipe_kb.identity import KbTopology, RecipeIdentity, kb_hardware_slug, recipe_canonical_id
from hyperloom.measure.compile import BlobStore
from hyperloom.measure.pins import ImageSource
from hyperloom_common.kb_store import KBStoreError
from hyperloom.recipe_kb.client import RemoteRecipeClient
from hyperloom.recipe_kb.models import (
    CONFIG_SECTION,
    Artifact,
    KBSelectionProfile,
    KnowledgeBundle,
    RecipeScope,
    RemoteRecipeValidationError,
    RemoteWriteResult,
)
from hyperloom.recipe_kb.sanitize import sanitize_shared_knowledge
from hyperloom.recipe_kb.document import (
    CURRENT_KNOWLEDGE_SCHEMA_VERSION,
    RECORD_KIND_HYPERLOOM_RECIPE,
)
from hyperloom.contracts.blackboard.records import BlackboardSnapshot, SessionProfile
from hyperloom.blackboard.knowledge.lessons import session_lessons
from hyperloom.blackboard.knowledge.recipe_kb import overlay_ref, to_recipe_kb_value

log = logging.getLogger(__name__)

KB_METRIC = "optimized_throughput"
GAIN_METRIC = "validated_e2e_gain"
OBJECTIVE_SCHEMA = "single_throughput"
AGENTX_OBJECTIVE_SCHEMA = "agentx_keep"
PRODUCER = "hyperloom-multibranch"
SKIPPED = "skipped"
AGENTX = "agentx"


@dataclass(frozen=True)
class AgentXColumns:
    """How an AgentX record names its gain, the primary metric it is promoted on, and the two values it compares."""

    gain: str
    candidate: str
    baseline: str


#: The columns of an AgentX record by the metric its session is graded on, as the Recipe KB names them. No name
#: has a ``token`` word: the shared-knowledge sanitizer drops such a key as a secret. The KB files AgentX records by
#: workload, not objective, and its champions are interactivity ones, so a session graded on another metric writes none.
AGENTX_COLUMNS = {
    GRADED_INTVTY_P50: AgentXColumns("interactivity_gain_pct", "candidate_interactivity", "baseline_interactivity"),
}


@dataclass(frozen=True)
class BesideRoot:
    """What FINAL measured of the commit it chose on the session's metric, and of the root beside it: ``None`` where
    the root gave no value. ``confirmed`` is whether a second measurement of the root reads the same."""

    value: float | None
    root: float | None
    confirmed: bool = True


@dataclass(frozen=True)
class FinalRecipe:
    """The commit CLOSE publishes, its recipe, and the session's blob store, which every patch and kernel file the
    recipe names is read from by its pinned sha256.

    ``metric`` is the recorded-value metric the session is graded on: output throughput for InferenceX, the
    objective's metric for AgentX (only a key of :data:`AGENTX_COLUMNS` is published). ``base_image_source`` says whether the recipe's base image was named
    by the session's launcher or is the identity of the software stack it ran on. ``beside`` is what FINAL measured,
    ``None`` where the root was its one candidate: the recorded values are published then.
    """

    commit_id: str
    recipe: Recipe
    metric: str
    base_image_source: ImageSource
    blobs: BlobStore
    beside: BesideRoot | None = None


def serving_identity(profile: SessionProfile) -> RecipeIdentity:
    """The session's seven serving dimensions, which its recipe id is built from. The hardware is the GPU type on
    whole cards and, on cards the session declares divided into compute partitions, the GPU type with their mode, as
    :func:`kb_hardware_slug` names it: a recipe tuned on one is not the other's."""

    return RecipeIdentity(
        model=profile.model,
        hardware=kb_hardware_slug(profile.hardware, KbTopology(partition_mode=profile.partition_mode)),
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
    scope = RecipeScope(profile.tp, profile.conc, profile.isl, profile.osl)
    scope.validate()
    return recipe_canonical_id(serving_identity(profile), scheme=scope.identity_scheme), scope


def _metrics(snapshot: BlackboardSnapshot, final: FinalRecipe, scope: RecipeScope) -> dict[str, float]:
    """The record's metrics, as the Recipe KB names them for the session's kind of workload. The gain is over the root
    as FINAL measured it beside the commit, and an AgentX record holds the two values it compares. Every other value is
    the commit's recorded one, or the baseline that one is read against
    (:meth:`~hyperloom.contracts.blackboard.records.BlackboardSnapshot.baseline_of`), the session's own where it has
    one; so is the gain where the root was FINAL's one candidate. In a session that measured its baseline again on another node the value and the baseline it is divided by
    are so one node's."""

    current = snapshot.value_of(final.commit_id)
    own = snapshot.baseline_of(final.commit_id)
    anchor = own.values if own is not None else {}
    value, baseline = current.get(final.metric), anchor.get(final.metric)
    if value is None or not baseline:
        raise RecipeError(f"{final.commit_id} and the baseline need a recorded {final.metric} to publish")
    measured, root = value, baseline
    if final.beside is not None:
        measured, root = final.beside.value, final.beside.root
    if not measured or not root:
        raise RecipeError(f"FINAL measured no {final.metric} of {final.commit_id} beside the root to publish")
    gain = (measured / root - 1.0) * 100.0
    if scope.identity_scheme != AGENTX:
        return {KB_METRIC: value, GAIN_METRIC: gain}
    columns = AGENTX_COLUMNS[final.metric]
    metrics = {columns.gain: gain, columns.candidate: measured, columns.baseline: root}
    total, baseline_total = current.get(TOTAL_TOKEN_THROUGHPUT), anchor.get(TOTAL_TOKEN_THROUGHPUT)
    if total and baseline_total:
        metrics.update({GRADED_TOTAL: total, "baseline_total_throughput": baseline_total})
    return metrics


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
            "workload_shape": scope.as_dict(),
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
                "phase": "CLOSE",
                "session_id": profile.session_id,
                "commit_id": final.commit_id,
                "recipe_digest": final.recipe.digest(),
                "base_image_digest": final.recipe.base_image_digest,
                "base_image_source": final.base_image_source.value,
                "runtime_snapshot": final.recipe.runtime_snapshot,
                "generated_at": epoch_iso(snapshot.taken_at),
                "rule_pack": dict(rule_pack),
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


def stage_files(recipe: Recipe, staging: Path, blobs: BlobStore) -> list[Artifact]:
    """Stage each patch and kernel file, read from ``blobs`` by sha256, under the ref ``value`` names it by; raises on a
    file the recipe does not pin."""

    def stage(path: str, ref: str, sha256: str) -> Artifact:
        content = blobs.get(sha256)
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
    if final.beside is not None and (final.beside.root is None or not final.beside.confirmed):
        reason = "root_not_measured" if final.beside.root is None else "root_not_confirmed"
        return RemoteWriteResult(SKIPPED, reason, canonical_id, profile.session_id)
    knowledge = knowledge_document(snapshot, profile, final, scope, rule_pack=rule_pack)
    published = knowledge["value"][CONFIG_SECTION]["extra_envs"]
    envs = final.recipe.launch.envs
    if left_out := sorted(name for name in envs if published.get(name) != envs[name]):
        reason = f"env_not_publishable: {', '.join(left_out)}"
        return RemoteWriteResult(SKIPPED, reason, canonical_id, profile.session_id)
    metric, objective = (
        (AGENTX_COLUMNS[final.metric].gain, AGENTX_OBJECTIVE_SCHEMA) if agentx else (KB_METRIC, OBJECTIVE_SCHEMA)
    )
    with tempfile.TemporaryDirectory(prefix="hyperloom-multibranch-recipe-") as temporary:
        staging = Path(temporary)
        bundle = KnowledgeBundle(knowledge, stage_files(final.recipe, staging, final.blobs))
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
    "BesideRoot",
    "FinalRecipe",
    "knowledge_document",
    "publish_final_recipe",
    "recipe_identity",
    "serving_identity",
    "stage_files",
]
