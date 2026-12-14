# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Acceptance of a test request: the checks that refuse a request before it queues.

Steps: the request validates (done by its constructor, plus the toolbox's own: no preset ``request_id``, a
``retest_of`` that names an accepted request, a PROFILE that no live profile already covers); the parent recipe is read
from the experiment repository, and an explore of a specialist branch names that branch's head; the delta applies,
changes an explore's parent recipe, keeps the weight precision of the session's root recipe, spells every flag as a
launch can carry it, holds launch configuration only in a session that keeps no source changes, and the environment
compiles; the measurement surface matches the canonical one, and a test that carries the accuracy evaluation serves
a context that evaluation can run in. Compile, points, surface and the evaluation's context come from hosted
measurement (``hyperloom.measure``) through the one :class:`MeasurementPlanner` seam.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Protocol

from hyperloom.common.outside_facts import TUNABLEOP_ENABLED_ENV, TUNABLEOP_TABLE_ENV, TUNABLEOP_TUNING_ENV
from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest
from hyperloom.contracts.recipe import LaunchConfig, Recipe, RecipeDelta, RecipeError, apply, diff
from hyperloom.common.outside_facts import AITER_META_WHEEL_DIR
from hyperloom.common.benchmark_config import read_benchmark_point
from hyperloom.common.env_safety import launch_settings_naming_path_under
from hyperloom.launch.session_base import ServerBase
from hyperloom.measure.compile import BaseImageMismatchError, BlobStore, CompiledEnvironment
from hyperloom.measure.eval_context import EvalContextError
from hyperloom.measure.points import AcceptedMeasurement, ProfileUnsupported
from hyperloom.measure.fake_gain import (
    GOLDEN_ACCEPTANCE_REFUSAL,
    GoldenLookup,
    CONTEXT_COPY_REFUSAL,
    HARNESS_FLAG_CHANGED,
    SPECULATIVE_DECODING_PINNED,
    harness_flag_refusal,
    launch_golden_acceptance_refusal,
    launch_context_copy_refusal,
    pinned_speculative_refusal,
)
from hyperloom.measure.surface import SurfaceViolation
from hyperloom_multibranch.contracts.blackboard.vocab import INTEGRATION_BRANCH
from hyperloom_multibranch.contracts.repo import ExperimentRepo
from hyperloom_multibranch.contracts.toolbox import LAUNCH_CONFIG_ONLY_CODE, RequestRejected, WorkloadKind
from hyperloom_multibranch.frameworks import framework_traits
from hyperloom_multibranch.toolbox.agentx_checkpoint import CheckpointReferences
from hyperloom_multibranch.toolbox.check_triggers import blob_patch_files, no_patch_files
from hyperloom_multibranch.toolbox.long_context import LongContextSetup, ServedLongContext, launch_served_context
from hyperloom_multibranch.toolbox.long_context import decide as decide_long_context
from hyperloom_multibranch.toolbox.quality_reference import QualityReferenceMissing
from hyperloom_multibranch.toolbox.weight_precision import (
    SPEED_ONLY_LOAD_FORMATS,
    WEIGHT_PRECISION_KEYS,
    WEIGHT_PRECISION_OVERRIDE_FLAGS,
    ambiguous_words,
    weight_precision_changes,
)
from inference_suite.argv import tokenize_server_args_preserving_json
from inference_suite.contracts.launch import unlaunchable_flags


#: PyTorch tunes a GEMM shape the first time a server runs it when TunableOp is switched on (the value ``1``, nothing else
#: enables it) and tuning is not switched off (the value ``0``, nothing else disables it); the variables are named in
#: ``hyperloom.common.outside_facts``.
ONLINE_TUNING_CODE = "online_tuning_unsupported"
CONTEXT_BELOW_EVAL_CODE = "context_below_eval"
NO_EFFECTIVE_CHANGE_CODE = "no_effective_change"
DELTA_NOT_APPLICABLE_CODE = "delta_not_applicable"
PARENT_NOT_HEAD_CODE = "parent_not_head"
QUALITY_REFERENCE_MISSING_CODE = "quality_reference_missing"
RANKS_NOT_CARDS_CODE = "ranks_not_cards"
#: The refusal of a candidate that patches aiter's ``csrc`` or ``hsa`` on a toolbox whose tests cannot build the modules
#: the patch touches; the reason the toolbox gives (``AcceptanceSetup.aiter_builds_missing``) follows it.
AITER_SOURCES_REASON = "aiter csrc/hsa patches need native builds; this toolbox has none configured"
ONLINE_TUNING_REASON = (
    f"{TUNABLEOP_ENABLED_ENV}=1 without {TUNABLEOP_TUNING_ENV}=0 tunes every GEMM shape the first time the server runs it: at "
    "boot, in the warmup, and for each new prompt length of the evaluation. The test then takes a time no candidate "
    "controls and ends at the attempt timeout, and the tuned results file is lost with the server. For tuned GEMMs "
    "put an offline-tuned table with put_kernel_artifact (kind gemm): an aiter table (env such as "
    f"AITER_CONFIG_GEMM_BF16), or a TunableOp table (env {TUNABLEOP_TABLE_ENV}, with {TUNABLEOP_ENABLED_ENV}=1 and "
    f"{TUNABLEOP_TUNING_ENV}=0 in the launch envs; the file is placed for every device ordinal TunableOp reads)"
)

# Every purpose whose result the InferenceX rule gate reads an eval score from: explore and confirm are compared,
# integration and final are checked (accuracy_passes), baseline sets the accuracy bar (write_inferencex_baseline).
_ACCURACY_PURPOSES = (Purpose.BASELINE, Purpose.EXPLORE, Purpose.CONFIRM, Purpose.INTEGRATION, Purpose.FINAL)


def backend_kind(kind: TestKind) -> str:
    """The kind a measurement backend is called with: a sweep is a test over several points."""
    return TestKind.TEST.value if kind is TestKind.SWEEP else kind.value


def check_kind(request: TestRequest, supported: Collection[str] | None) -> None:
    """Refuse a request whose kind the backend does not run, before anything is queued; ``None`` accepts every kind."""
    if supported is not None and backend_kind(request.kind) not in supported:
        raise RequestRejected(
            f"this toolbox's backend runs kinds {sorted(supported)}, not {request.kind.value!r}", "unsupported_kind"
        )


def _check_unmeasured(request: TestRequest) -> None:
    """A profile or repro test is not a measurement: it evaluates no accuracy (the contract refuses several
    concurrencies, and a repro test with no attachment)."""
    if request.kind in (TestKind.PROFILE, TestKind.REPRO) and request.accuracy:
        raise RequestRejected(f"a {request.kind.value} test does not evaluate accuracy")


def _check_explore_changes_something(request: TestRequest) -> None:
    """An explore measures a change; with an empty delta it would re-measure the parent and record the intent as tried."""
    if request.purpose is Purpose.EXPLORE and request.delta.fingerprint() == RecipeDelta().fingerprint():
        raise RequestRejected("an explore test must change something, and its delta is empty", "empty_delta")


def _restated_settings(delta: RecipeDelta) -> str:
    """The flags, environment variables, patches and kernels ``delta`` sets, in one line."""
    config = delta.config
    named = [
        *([f"flags {config.server_args!r}"] if config.server_args else []),
        *(f"env {name}={value}" for name, value in sorted(config.envs.items())),
        *(f"patch {patch.path}" for change in delta.components for patch in change.add_patches),
        *(f"kernel for {artifact.target}" for artifact in delta.add_kernels),
    ]
    return ", ".join(named) or "the settings it names"


def _check_explore_changes_the_parent(parent: Recipe, candidate: Recipe, request: TestRequest) -> None:
    """An explore whose delta applies to no effect would re-measure the parent: every setting it names is there already.

    The comparison is ``hyperloom.contracts.recipe.diff``, the one ``blackboard.changes.same_recipe`` builds on (that
    module sits above the toolbox in the import layers). Confirm, integration, FINAL and baseline tests re-run a recipe
    on purpose and pass.
    """
    if request.purpose is Purpose.EXPLORE and diff(parent, candidate).is_empty:
        raise RequestRejected(
            f"the candidate recipe equals parent commit {request.parent_commit}'s: it already has "
            f"{_restated_settings(request.delta)}; change something the parent does not have",
            NO_EFFECTIVE_CHANGE_CODE,
        )


def _check_online_tuning(candidate: Recipe) -> None:
    """Refuse a candidate that tunes GEMMs while its test runs: its length follows the shapes the test happens to meet."""
    envs = candidate.launch.envs
    if envs.get(TUNABLEOP_ENABLED_ENV) == "1" and envs.get(TUNABLEOP_TUNING_ENV) != "0":
        raise RequestRejected(ONLINE_TUNING_REASON, ONLINE_TUNING_CODE)


def _check_launch_flags(candidate: Recipe) -> None:
    """Refuse a candidate whose server arguments hold a word the runner's launch cannot carry as a flag, which it would
    refuse only after the test's cards were taken. Whether the framework's parser takes each flag is checked in the
    sandbox, where the framework is installed."""
    # ``LaunchConfig`` takes no server arguments this tokenizer cannot split.
    _, argv = tokenize_server_args_preserving_json(candidate.launch.server_args)
    malformed = unlaunchable_flags(argv)
    if malformed:
        raise RequestRejected(
            f"the candidate's server arguments hold {', '.join(map(repr, malformed))}, which no launch can carry as a "
            "flag: a flag is '-' or '--', a letter or digit, then letters, digits, '_', '.' and '-'; any other "
            "character belongs in a value, such as the flag's JSON object",
            DELTA_NOT_APPLICABLE_CODE,
        )


def _series(items: Iterable[str], conjunction: str) -> str:
    """``items`` as a sentence lists them, the last after ``conjunction``: ``a, b and c``."""
    *rest, last = items
    return f"{', '.join(rest)} {conjunction} {last}" if rest else last


def _check_weight_precision(root_commit: str, root: LaunchConfig, candidate: Recipe) -> None:
    """Refuse a candidate whose launch changes the model's weight precision from the session's root recipe, up or down.

    The root's precision is the session's: comparing with the parent instead would let a parent that carries a change
    pass it on. Flags the root sets and the candidate keeps pass, and so does every flag the frameworks do not read as
    one of :data:`~.weight_precision.WEIGHT_PRECISION_FLAGS` (the KV cache dtype, the attention backend, fusions, any
    env var), and every value of a :data:`~.weight_precision.WEIGHT_PRECISION_OVERRIDE_FLAGS` flag that keeps what the
    root's sets under the weight-precision keys.

    A launch the frameworks read in two ways (:func:`~.weight_precision.ambiguous_words`) is refused before the
    comparison, whose reading of it would be one of the two: only where the candidate adds or changes such words, since
    the root's own are the session's launch.
    """
    ambiguous = ambiguous_words(root, candidate.launch)
    if ambiguous:
        raise RequestRejected(
            f"the candidate's launch is ambiguous between frameworks: {'; '.join(repr(pair) for pair in ambiguous)}: "
            "a word that begins with '-' and holds a '.' but no '=' (--flag.key, -O3.0, -0.5) followed by a word that "
            "begins with '-' reads in two ways (vLLM takes a dotted flag's or a number's next word as its value, "
            "argparse in the others reads that word as a flag), so the weight precision it serves cannot be read; "
            "write a dotted value with '=' (--flag.key=value), one that begins with '-' inside the flag's JSON value "
            "(--flag '{\"key\": \"-x\"}'), a level as -O3 or -O=3.0, and no word that begins with '-' right after "
            "such a word (the composed launch writes --flag=-0.5 as --flag -0.5)",
            DELTA_NOT_APPLICABLE_CODE,
        )
    changed = weight_precision_changes(root, candidate.launch)
    if changed:
        raise RequestRejected(
            f"the candidate changes the model's weight precision from the session's root recipe (commit "
            f"{root_commit}): {'; '.join(changed)}; the weight precision of the session cannot change, down or up: "
            "keep the weights' quantization, dtype, checkpoint, revision and config-file flags (--config, "
            "--hf-config-path, --decrypted-config-file), the load format (a change only among "
            f"{_series(SPEED_ONLY_LOAD_FORMATS, 'and')} excepted), and what "
            f"{_series(WEIGHT_PRECISION_OVERRIDE_FLAGS, 'or')} sets under {_series(WEIGHT_PRECISION_KEYS, 'or')} at "
            "any depth, as the root sets them, "
            "giving such a flag the root sets under the root's spelling with its keys kept, and the values of a flag "
            "the root gives more than once in the root's order, since the server keeps one occurrence (the KV cache "
            "dtype, attention compute precision and activation quantization may change); a flag counts in every form "
            "its framework reads as that flag (a prefix of it, '_' for '-', '--flag.key value', '-qVALUE'), and the "
            "word after a '--flag.key' is its value, even one that begins with '-'",
            DELTA_NOT_APPLICABLE_CODE,
        )


def _check_launch_config_only(parent: Recipe, candidate: Recipe, session_dir: Path | None) -> None:
    """Refuse a candidate whose recipe holds a patch or a kernel artifact, a component its parent lacks, or a setting
    whose value names a path under ``session_dir``, a file carried in by name: the session keeps server arguments
    and environment variables only. The recipe is judged, not the delta, so every test of the session is held to
    it: a replay, a merge and FINAL as an explore."""
    patches = sum(len(component.patches) for component in candidate.components)
    added = {item.component for item in candidate.components} - {item.component for item in parent.components}
    held = ((patches, "patch(es)"), (len(candidate.kernels), "kernel artifact(s)"), (len(added), "added component(s)"))
    carried = [f"{count} {what}" for count, what in held if count]
    launch = candidate.launch
    named = launch_settings_naming_path_under(session_dir, launch.server_args, launch.envs) if session_dir else []
    if named:
        carried.append(f"a file of this session named by {', '.join(named)}")
    if carried:
        raise RequestRejected(
            f"this session keeps launch configuration only (--no-source-changes) and the candidate's recipe holds "
            f"{' and '.join(carried)}: test a change to server arguments or environment variables alone",
            LAUNCH_CONFIG_ONLY_CODE,
        )


def _check_aiter_sources(accepted: object, missing: str | None) -> None:
    """Refuse a candidate that patches aiter's ``csrc`` or ``hsa`` when this toolbox cannot build the modules it touches
    (``missing`` says why), also when its launch rebuilds every module (``AITER_REBUILD``): each attempt of its test
    would be refused by its runner, which needs the test's own JIT directory first, and the image's prebuilt modules are
    not the patch."""
    environment = getattr(accepted, "environment", None)
    if missing is None or not isinstance(environment, CompiledEnvironment):
        return
    paths = [
        entry.path for root in environment.roots if root.import_name == AITER_META_WHEEL_DIR for entry in root.entries
    ]
    if paths:
        raise RequestRejected(f"{paths[0]}: {AITER_SOURCES_REASON}: {missing}", DELTA_NOT_APPLICABLE_CODE)


def _check_ranks(accepted: object) -> None:
    """Refuse a candidate whose points would start their framework on a number of ranks other than the cards their test
    holds (each framework says how it counts them, :meth:`~.frameworks.base.FrameworkTraits.ranks_not_cards`): the
    test would take its cards and fail on them, and the failure would not say why."""
    for path in getattr(accepted, "points", ()):
        point = read_benchmark_point(path)
        envs = {name: str(value) for name, value in point.envs.items() if value is not None}
        reason = framework_traits(point.framework).ranks_not_cards(envs)
        if reason:
            raise RequestRejected(reason, RANKS_NOT_CARDS_CODE)


def _check_upstream_label(parent: Recipe, request: TestRequest) -> None:
    """Refuse a delta that moves the upstream label of a component the parent already has.

    Every component is built from the installed package of the session's base image, so a different ``upstream_ref``
    or ``upstream_repo`` would label a measurement with source it never ran. A value equal to the parent's moves
    nothing and passes; a component the parent lacks is a new one, which ``apply`` requires both fields for.
    """
    for change in request.delta.components:
        pinned = parent.component(change.component)
        if pinned is not None and (
            change.upstream_ref not in (None, pinned.upstream_ref)
            or change.upstream_repo not in (None, pinned.upstream_repo)
        ):
            raise RequestRejected(
                f"{change.component} is built from the session's installed package; only patches, launch config and "
                "kernels may change, so drop upstream_ref and upstream_repo from its change",
                "upstream_label_unsupported",
            )


def _no_live_profile(request: TestRequest, recipe_digest: str) -> str | None:
    return None


class MeasurementPlanner(Protocol):
    """Compiles the test environment, generates the measurement points and checks the surface (the compile, points and
    surface steps of acceptance).

    Raises ``RecipeError`` when it cannot: a ``SurfaceViolation`` means the measurement surface differs, a
    ``BaseImageMismatchError`` a recipe on another image, an ``EvalContextError`` a launch whose context the accuracy
    evaluation cannot run in, any other error a delta or patch that does not build.
    The returned object is handed to the executor with every attempt.
    """

    @property
    def blobs(self) -> BlobStore | None:
        """The blob store the planner compiles from, which the long-context check reads the files a recipe's patch
        changes from; ``None`` for a planner that compiles from none, whose every patch then counts as touching."""

    def plan(self, request: TestRequest, parent: Recipe) -> object:
        """The compiled environment, points and surface check of ``request`` on ``parent``, for the executor."""


@dataclass(frozen=True)
class AcceptanceSetup:
    """What acceptance judges a request against: the repository, the planner and the active image.

    ``workload_kind`` is the campaign's workload (default InferenceX): in an InferenceX
    campaign every ``explore`` and ``confirm`` request is accepted with ``accuracy=True``; AgentX leaves requests as
    submitted. A recipe on an image other than ``active_image_digest`` is refused; ``None`` skips the check.
    ``supported_kinds`` are the kinds the backend runs (a sweep counts as ``test``); any other kind is refused at
    acceptance as ``unsupported_kind``, and ``None`` accepts every kind. ``long_context`` is the staged prompt set of the
    long-context check: with it, a test whose change touches attention, the KV cache or prefill (the rule pack's lever
    list says which), whose purpose the pack always checks, or whose request sets ``long_context_check``, runs the check;
    ``None`` runs none. A
    :class:`~.long_context.ServedLongContext` gives each test the model's own set at the context its planned launch serves.
    An AgentX campaign runs no long-context check: its tests' servers are not held up past their rounds for one.

    ``explore_accuracy`` off leaves the accuracy evaluation (GSM8K) out of a plain ``explore`` test (one that does not
    force the long-context check), whose accepted request then records ``accuracy=False``: the check was skipped, and the
    result carries no score that could read as a pass. Confirm, integration, FINAL and baseline tests, and an explore
    that forces the long-context check (a retraction), still run it. It is on by default because the rule gate
    still reads an eval score from every explore (``rulegate.readings.eval_score``); once the gate judges an explore
    without one, the default turns off and this field goes.

    ``aiter_builds_missing`` says why this toolbox's tests cannot build the aiter modules a patch to aiter's ``csrc`` or
    ``hsa`` touches (its runners would refuse every attempt of such a test); with it such a candidate is refused at
    acceptance, naming the patched path. ``None`` (the default) accepts it.

    ``checkpoint`` is an AgentX session's checkpoint (:mod:`.agentx_checkpoint`): the tests it judges carry it, with
    their parent's reference. ``None`` (an InferenceX session's) judges none.

    ``golden`` reads the acceptance InferenceX records for a draft: with it, a candidate that turns a model-based draft
    on over a parent without one is refused unless it forces that acceptance, since a synthetic benchmark's
    repetition loops grade a measured one far above what real prompts reach. ``None`` (an AgentX session's, or one
    that sends a prompt dataset) refuses none.

    ``source_changes`` off is a session that keeps launch configuration only (``run --no-source-changes``): a candidate
    whose recipe holds a patch, a kernel artifact or a component its parent lacks is refused as ``launch_config_only``,
    and so is one whose settings name a path under ``session_dir``, the session's directory (``None`` checks none).

    ``served_base`` is the server half of the session's frozen base launch, which every test's point is rendered over;
    a candidate's benchmark-harness flags are compared with its parent's as each runs over it.
    """

    repo: ExperimentRepo
    planner: MeasurementPlanner
    active_image_digest: str | None
    workload_kind: WorkloadKind = WorkloadKind.INFERENCEX
    supported_kinds: Collection[str] | None = None
    long_context: LongContextSetup | ServedLongContext | None = None
    explore_accuracy: bool = True
    aiter_builds_missing: str | None = None
    checkpoint: CheckpointReferences | None = None
    golden: GoldenLookup | None = None
    source_changes: bool = True
    session_dir: Path | None = None
    served_base: ServerBase = field(default_factory=ServerBase)


@dataclass(frozen=True)
class Prepared:
    """What acceptance learned: the compiled environment, handed to the executor with every attempt, and the digest of
    the recipe the request measures (the parent's with the delta applied; it names the image too)."""

    environment: object
    recipe_digest: str = ""


class Acceptance:
    def __init__(
        self,
        setup: AcceptanceSetup,
        *,
        is_accepted: Callable[[str], bool],
        live_profile: Callable[[TestRequest, str], str | None] = _no_live_profile,
    ) -> None:
        """``live_profile`` answers, for a PROFILE request and the digest of the recipe it measures, the id of a profile
        of the same recipe that is queued, running or measured, or ``None``; the toolbox reads it from its submit log."""
        self._repo = setup.repo
        self._planner = setup.planner
        self._image = setup.active_image_digest
        self._is_accepted = is_accepted
        self._live_profile = live_profile
        self._workload = setup.workload_kind
        blobs = setup.planner.blobs
        self._patch_files = no_patch_files if blobs is None else blob_patch_files(blobs)
        self._long_context = setup.long_context
        self._explore_accuracy = setup.explore_accuracy
        self._aiter_builds_missing = setup.aiter_builds_missing
        self._checkpoint = setup.checkpoint
        self._golden = setup.golden
        self._source_changes = setup.source_changes
        self._session_dir = setup.session_dir
        self._served_base = setup.served_base
        self._root: tuple[str, LaunchConfig] | None = None

    def with_required_accuracy(self, request: TestRequest) -> TestRequest:
        """The request an InferenceX campaign runs: ``baseline``, ``explore``, ``confirm``, ``integration`` and
        ``final`` tests always carry accuracy, except a plain explore when ``explore_accuracy`` is off, which never does.
        A scriptable campaign's always do: its accuracy is the quality gate its round writes anyway.

        The rule gate refuses to judge an InferenceX result that has no score, so acceptance sets the flag (the accepted
        request records it) rather than refusing. AgentX campaigns and every other purpose are unchanged.
        """

        if self._workload is WorkloadKind.AGENTX or request.purpose not in _ACCURACY_PURPOSES:
            return request
        plain_explore = request.purpose is Purpose.EXPLORE and not request.forces_long_context_check
        exempt = plain_explore and not self._explore_accuracy and request.kind is not TestKind.ACCURACY
        wanted = self._workload is WorkloadKind.SCRIPTABLE or not exempt
        return request if request.accuracy == wanted else replace(request, accuracy=wanted)

    async def prepare(self, request: TestRequest, *, replay: bool = False) -> Prepared:
        """Run the checks; ``replay`` re-prepares an already accepted request after a restart (it has its id)."""

        if not replay and request.request_id:
            raise RequestRejected("request_id is assigned by the toolbox; submit the request without one")
        _check_unmeasured(request)
        _check_explore_changes_something(request)
        if not replay and request.retest_of is not None and not self._is_accepted(request.retest_of):
            raise RequestRejected(f"retest_of {request.retest_of!r} names no accepted request", "unknown_retest")
        recipe = await self._read_parent(request)
        self._check_image(recipe)
        if not replay:  # a request an earlier toolbox accepted is not withdrawn by a later rule
            await self._check_parent_is_head(request)
            _check_upstream_label(recipe, request)
        candidate = self._check_delta(recipe, request)
        if not self._source_changes:
            _check_launch_config_only(recipe, candidate, self._session_dir)
        digest = candidate.digest()
        if not replay:
            self._check_profile_exists(request, digest)
        self._check_fake_gain(recipe, candidate)
        if not replay:
            await self._check_golden_acceptance(recipe, candidate)
            _check_explore_changes_the_parent(recipe, candidate, request)
            _check_online_tuning(candidate)
            _check_weight_precision(*await self._root_launch(), candidate)
            _check_launch_flags(candidate)
        planned = self._plan(recipe, request)
        if not replay:
            _check_aiter_sources(planned, self._aiter_builds_missing)
            _check_ranks(planned)
        setup = await self._long_context_setup(planned)
        accepted = self._with_long_context(planned, recipe, candidate, request, setup)
        return Prepared(await self._with_checkpoint(accepted, request), digest)

    async def _with_checkpoint(self, accepted: object, request: TestRequest) -> object:
        """``accepted`` with the AgentX checkpoint its measured round is held to, when it is judged and ``accepted`` can
        carry it."""
        if self._checkpoint is None or not isinstance(accepted, AcceptedMeasurement):
            return accepted
        plan = await self._checkpoint.plan(request)
        return accepted if plan is None else replace(accepted, checkpoint=plan)

    async def _long_context_setup(self, planned: object) -> LongContextSetup | None:
        """The prompt set a test planned as ``planned`` would run the long-context check with: the named one, or the
        model's own at the context the planned launch serves (read, and staged, in a worker thread: staging builds the
        prompts with the model's tokenizer). An AgentX test gets none: its server is not held up for the check."""
        source = self._long_context
        if self._workload is not WorkloadKind.INFERENCEX:
            return None
        if not isinstance(source, ServedLongContext):
            return source
        if not isinstance(planned, AcceptedMeasurement) or not planned.points:
            return None
        return await asyncio.to_thread(lambda: source.at(launch_served_context(planned.points[0])))

    def _with_long_context(
        self, accepted: object, parent: Recipe, candidate: Recipe, request: TestRequest, setup: LongContextSetup | None
    ) -> object:
        """``accepted`` with the long-context check this request runs, when it runs one and ``accepted`` can carry it."""
        plan = decide_long_context(request, parent, candidate, setup, self._patch_files)
        return (
            replace(accepted, long_context=plan)
            if plan is not None and isinstance(accepted, AcceptedMeasurement)
            else accepted
        )

    def _check_profile_exists(self, request: TestRequest, recipe_digest: str) -> None:
        """Refuse a PROFILE of a recipe that already has a live one, and name that one.

        A profile is not a claimed test, so nothing else keeps branches from profiling one recipe over and over; each
        repeat holds a card for a trace the session already has or is about to have. The point is always the
        canonical one (a profile ignores ``concurrency``), so the recipe the request measures, whose digest names its
        image too, says whether it is the same measurement, whatever commit holds it: a merge commit whose recipe is
        its source's is the same profile. The caller waits for the existing request instead.
        """

        if request.kind is not TestKind.PROFILE:
            return
        existing = self._live_profile(request, recipe_digest)
        if existing is not None:
            raise RequestRejected(
                f"the recipe of commit {request.parent_commit} already has a profile, request {existing}, queued, "
                "running or measured; wait_test on it, or read the commit's op shares from the blackboard",
                "profile_exists",
                existing_request_id=existing,
            )

    async def _root_launch(self) -> tuple[str, LaunchConfig]:
        """The session's root commit and its launch as every candidate's is composed (``apply`` with no change, which
        keeps the last of a flag the root gives twice, as a candidate's launch does); read once, since a repository
        takes one root."""
        if self._root is None:
            commit = await self._repo.root()
            root = await self._repo.read_recipe(commit)
            self._root = commit, apply(root, RecipeDelta()).launch
        return self._root

    async def _read_parent(self, request: TestRequest) -> Recipe:
        try:
            return await self._repo.read_recipe(request.parent_commit)
        except KeyError:
            raise RequestRejected(
                f"parent commit {request.parent_commit!r} is not in the experiment repository", "unknown_parent"
            ) from None

    async def _check_parent_is_head(self, request: TestRequest) -> None:
        """Refuse an explore of a specialist branch whose parent is not that branch's head, and name the head.

        The rule gate lands a gain only while the branch is still at the commit it was measured against, so the test
        and its confirm could only be recorded. Every other test measures a commit wherever it is and passes: a
        confirm repeats the parent of its explore, which a sibling's commit may have left behind; a profile, a
        reproduction, a health or an accuracy test lands nothing; the session's own tests name commits of any branch
        under the integration branch, which takes commits from the integrator alone. A branch the repository has not
        cut has no head to be off: whether it may submit is the queue policy's check.
        """
        if request.purpose is not Purpose.EXPLORE or request.branch == INTEGRATION_BRANCH:
            return
        try:
            head = await self._repo.head(request.branch)
        except KeyError:
            return
        if request.parent_commit != head:
            raise RequestRejected(
                f"parent commit {request.parent_commit} is not the head of branch {request.branch}, which is at "
                f"{head}: a gain lands only while its branch is at the commit it was measured against, so this test "
                f"could only be recorded; submit the change on {head}",
                PARENT_NOT_HEAD_CODE,
            )

    def _check_image(self, recipe: Recipe) -> None:
        """Refuse a recipe on another base image. Only the base image is compared, as the compile does
        (:func:`~hyperloom.measure.compile.check_base_image`): a ``runtime_snapshot`` names no image to compare, and the
        compile refuses one beside native stacks (``RuntimeSourcesConflict``, ``delta_not_applicable``)."""
        if self._image is not None and recipe.base_image_digest != self._image:
            raise RequestRejected(
                f"recipe base image {recipe.base_image_digest} is not the active framework image {self._image}",
                "base_image_mismatch",
            )

    @staticmethod
    def _check_delta(recipe: Recipe, request: TestRequest) -> Recipe:
        try:
            return apply(recipe, request.delta)
        except RecipeError as error:
            raise RequestRejected(
                f"the delta does not fit the parent recipe: {error}", DELTA_NOT_APPLICABLE_CODE
            ) from error

    def _check_fake_gain(self, parent: Recipe, candidate: Recipe) -> None:
        """Refuse a candidate whose gain main refuses as fake: its launch is compared with its parent's.

        Either workload pins speculative decoding as main does (#1885): a draft whose acceptance length the parent
        simulates stays as the parent sets it, and a draft the parent verifies keeps its measured acceptance. Either
        also keeps its parent's benchmark harness (#2805), read over the session's base. InferenceX runs a synthetic
        benchmark, where a context-copy draft is refused as well (#1904).
        """
        refusals = (
            (pinned_speculative_refusal, SPECULATIVE_DECODING_PINNED),
            (partial(harness_flag_refusal, self._served_base), HARNESS_FLAG_CHANGED),
        )
        if self._workload is WorkloadKind.INFERENCEX:
            refusals = ((launch_context_copy_refusal, CONTEXT_COPY_REFUSAL), *refusals)
        for refusal, code in refusals:
            reason = refusal(parent.launch, candidate.launch)
            if reason:
                raise RequestRejected(reason, code)

    async def _check_golden_acceptance(self, parent: Recipe, candidate: Recipe) -> None:
        """Refuse a candidate that turns a model-based draft on at an acceptance InferenceX does not record for it.

        The lookup runs the staged InferenceX interpreter, so it runs off the event loop.
        """
        if self._golden is None:
            return
        reason = await asyncio.to_thread(
            launch_golden_acceptance_refusal, parent.launch, candidate.launch, self._golden
        )
        if reason:
            raise RequestRejected(reason, GOLDEN_ACCEPTANCE_REFUSAL)

    def _plan(self, recipe: Recipe, request: TestRequest) -> object:
        try:
            return self._planner.plan(request, recipe)
        except SurfaceViolation as error:
            raise RequestRejected(
                f"measurement surface differs from the canonical one: {error}", "surface_mismatch"
            ) from error
        except BaseImageMismatchError as error:
            raise RequestRejected(str(error), "base_image_mismatch") from error
        except EvalContextError as error:
            raise RequestRejected(str(error), CONTEXT_BELOW_EVAL_CODE) from error
        except ProfileUnsupported as error:
            raise RequestRejected(str(error), "unsupported_kind") from error
        except QualityReferenceMissing as error:
            raise RequestRejected(str(error), QUALITY_REFERENCE_MISSING_CODE) from error
        except RecipeError as error:
            raise RequestRejected(f"the environment does not compile: {error}", DELTA_NOT_APPLICABLE_CODE) from error
