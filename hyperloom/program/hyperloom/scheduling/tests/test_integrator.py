# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The integrator against the local blackboard, the git experiment repository, the toolbox's fake and the rule gate.

The root runs ``--max-num-seqs 64``; branch ``s1`` commits ``c1`` (+4%, ``vllm`` pinned with a patch and
``--max-num-seqs 256``) and then ``c2`` (+2%, ``--max-num-seqs 128``), so ``c1`` is tried first. What a merge test
measures follows from the tags of the recipe it builds (:data:`CURVES`). The repository applies the merged patches to
a ``vllm`` package the bench lays out; a conflicting ``c1`` carries a second patch of the same line.

The toolbox's fake reads each parent's recipe from the bench's repository, as the real toolbox does, so a merge onto a
head that already pins ``vllm`` is accepted with a delta of patches alone; the root pins no component.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.common.perf_metric import (
    DECODE_SPEED_P50,
    GRADED_DURATION,
    GRADED_ERROR_RATE,
    GRADED_INTVTY,
    GRADED_INTVTY_P50,
    GRADED_OUTPUT,
    TOTAL_TOKEN_THROUGHPUT,
)
from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest, TestResult
from hyperloom.contracts.recipe import (
    ComponentChange,
    ConfigDelta,
    KernelArtifact,
    KernelKind,
    LaunchConfig,
    PatchRef,
    Recipe,
    RecipeDelta,
    apply,
)
from hyperloom.measure.compile import LocalBlobStore, PackageBase
from hyperloom.measure.runner.native.server_options import OptionInventory, ServerOption
from hyperloom.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom.contracts.blackboard.records import CommittedCommit, JudgementWrite, LineageEvent
from hyperloom.contracts.blackboard.vocab import Conclusion, LineageKind, MergeOutcome
from hyperloom.contracts.gate import RegressionOutcome
from hyperloom.contracts.repo import RebasedPatch, ReplacedPatch, RepoMerge, ResolvedPatch, UnitedTable
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.blackboard import LocalBlackboard
from hyperloom.blackboard.knowledge.warm_start import PreparedReplay
from hyperloom.blackboard.rsi.stranded import StrandedLead
from hyperloom.blackboard.tests.factories import FakeClock, intent, judgement, request, result
from hyperloom.repo.git_repo import GitExperimentRepo
from hyperloom.scheduling.candidates import MERGE_INFRA_RETRIES, NOT_STACKABLE_ANSWERS, Candidates
from hyperloom.session.clock import Clock
from hyperloom.scheduling.decisions import DecisionKind, DecisionLog
from hyperloom.scheduling.events import IntegrationProfiler
from hyperloom.scheduling.explore import EXPLORE_TICK_SECONDS, ExploreWindow
from hyperloom.scheduling.integrator import (
    ADOPTING_LEAD,
    ALREADY_ON_HEAD,
    BUNDLING,
    BundlingIntegrator,
    CONFLICT_TRUNCATED,
    CONFLICT_UNRESOLVED,
    FOUNDATION_FIX_VERDICTS,
    NO_PATCH,
    PROMPT_VERSION,
    RESOLVER_ATTEMPTS,
    RESOLVER_SYSTEM_PROMPT,
    RESOLVER_UNREACHED,
    RESOLVER_UNREACHED_RETRIES,
    SUPERSEDED,
    ConflictLoss,
    Integrator,
    LlmPatchResolver,
    MergeRecords,
    MergeReport,
    NOT_CHECKED_AT_CANCEL,
    NOT_OFFERED_AGAIN,
    not_stackable_reason,
)
from hyperloom.contracts.llm import STOPPED_AT_MAX_TOKENS, CompletionFailed, CompletionReply
from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom.rulegate import agentx
from hyperloom.rulegate.inferencex import BASELINE_TESTS
from hyperloom.rulegate.power import (
    GPU_POWER_BUDGET_EXCEEDED,
    GPU_POWER_MAX_W,
    GPU_POWER_TOTAL_W,
    PowerBudget,
)
from hyperloom.session.requests import SessionChecks, SessionTests, integration_test_request
from hyperloom.session.settings import InferenceXShape, Workload
from hyperloom.scheduling.tests.loop_doubles import QuietEvents, doubled_loop
from hyperloom.scheduling.tests.peer_fakes import (
    BASE_IMAGE_DIGEST,
    MAIN_POINT,
    TAG_FLAG,
    recipe_tags,
    tagged,
    Curves,
    FakeRegressionCheck,
    RecordingToolbox,
    ScriptedCompletion,
    measure_no_throughput,
    recipe_effect,
    session_gate,
)
from hyperloom.scheduling.tests.test_branches import NOW
from hyperloom.tests.fakes import quick_polls  # noqa: F401
from hyperloom.toolbox.attempts import DEFAULT_MAX_INFRA_RETRIES, TestJob
from hyperloom.toolbox.tests.fake_model import Fate

COMPONENT = "vllm"
UPSTREAM_REF = "a" * 40
UPSTREAM_REPO = "https://example.com/vllm.git"


def _patch_text(file: str, before: str, after: str) -> str:
    path = f"{COMPONENT}/{file}"
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-{before}\n+{after}\n"


CANDIDATE_TEXT = _patch_text("x.py", "old", "candidate")
#: A second patch of ``c1`` that no longer applies once its first one is applied.
CONFLICTING_TEXT = _patch_text("x.py", "old", "second")
RESOLVED_TEXT = _patch_text("x.py", "candidate", "resolved")
REFUSAL = "the base image moved"
RESOLVER_MODEL = "resolver-model"
GAINS = {"c1": 4.0, "c2": 2.0}
ARGS = {"c1": "--max-num-seqs 256", "c2": "--max-num-seqs 128"}
#: ``c1`` merged onto the root gains 3%, ``c2`` 2%, and ``c2`` onto a head holding ``c1`` gains another 1.9%.
CURVES: Curves = {
    frozenset({"c1"}): {MAIN_POINT: 1030.0},
    frozenset({"c2"}): {MAIN_POINT: 1020.0},
    frozenset({"c1", "c2"}): {MAIN_POINT: 1050.0},
}


#: Clock seconds between two looks for a commit to fill an idle slot of the round.
TICK_SECONDS = 5.0
#: Real seconds between two looks at the toolbox while the merge it waits for is computed off the event loop.
POLL_SECONDS = 0.01
#: Real seconds a look waits for the round to reach the state it waits for before the test fails instead of hanging.
WAIT_SECONDS = 5.0


async def _instant(seconds: float) -> None:
    await asyncio.sleep(0)


async def _poll(seconds: float) -> None:
    """The round's wait before it looks for a newly committed commit again; the bench's merges run in real time."""

    await asyncio.sleep(POLL_SECONDS)


async def _until(ready: Callable[[], bool]) -> None:
    """Wait for ``ready`` while the round runs on the event loop beside this look."""

    async def looking() -> None:
        while not ready():
            await asyncio.sleep(POLL_SECONDS)

    await asyncio.wait_for(looking(), WAIT_SECONDS)


class HeldRetests(RecordingToolbox):
    """Holds every attempt once a confirming retest is submitted; a test double, not a placeholder."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.confirming = asyncio.Event()

    async def submit_test(self, request: TestRequest) -> str:
        if request.purpose is not Purpose.CONFIRM:
            return await super().submit_test(request)
        self.executor.gate.clear()
        accepted = await super().submit_test(request)
        self.confirming.set()
        return accepted


class HeldRepo(GitExperimentRepo):
    """Holds every merge until ``released`` is set; a test double, not a placeholder."""

    committing: asyncio.Event
    released: asyncio.Event

    async def commit_integration(self, onto: str, delta: RecipeDelta, merged_from: Sequence[str]) -> str:
        self.committing.set()
        await self.released.wait()
        return await super().commit_integration(onto, delta, merged_from)


def _package(root: Path) -> PackageBase:
    """The installed ``vllm`` the repository applies merged patches to: two files that read ``old``."""

    package = root / COMPONENT
    package.mkdir(parents=True)
    (package / "x.py").write_text("old\n")
    (package / "y.py").write_text("old\n")
    return PackageBase(COMPONENT, package, None, None)


@dataclass
class Bench:
    root_dir: Path
    clock: FakeClock
    repo: GitExperimentRepo
    root: str
    commits: dict[str, str]
    deltas: dict[str, RecipeDelta]
    toolbox: RecordingToolbox
    completion: ScriptedCompletion
    integrator: Integrator
    decisions: Path
    regression: FakeRegressionCheck
    #: The integrator of a run that carries the session on: a new one over the same repository, records and checks.
    next_run: Callable[[], Integrator]

    def handle(self, role: Role) -> LocalBlackboard:
        return LocalBlackboard(self.root_dir, Writer(role, role.value), clock=self.clock)

    async def outcome(self, tag: str) -> MergeOutcome | None:
        committed = await self.handle(Role.OBSERVER).committed()
        found = next(item for item in committed if item.commit_id == self.commits[tag])
        return found.last_merge.outcome if found.last_merge is not None else None

    def merge_tests(self) -> dict[str, TestRequest]:
        return {rid: test for rid, test in self.toolbox.requests.items() if test.purpose is Purpose.INTEGRATION}

    def logged(self) -> list[dict[str, object]]:
        return [json.loads(line) for line in self.decisions.read_text().splitlines()]

    def refuse(self, tag: str) -> None:
        """The toolbox refuses every merge test that carries ``tag``."""

        def refused(test: TestRequest) -> RequestRejected | None:
            carries = test.purpose is Purpose.INTEGRATION and f"{TAG_FLAG}{tag}" in test.delta.config.server_args
            return RequestRejected(REFUSAL, "base_image_mismatch") if carries else None

        self.toolbox.reject_if(refused)


async def _one(bench: Bench) -> MergeReport | None:
    """A round one merge wide: the report of the one candidate tried, or ``None`` when none was."""

    reports = await bench.integrator.integrate_next(1, TICK_SECONDS, ())
    assert len(reports) <= 1
    return reports[0] if reports else None


ROOT_RECIPE = Recipe(BASE_IMAGE_DIGEST, LaunchConfig(server_args="--max-num-seqs 64"))


def _change(tag: str, patches: tuple[PatchRef, ...] = ()) -> RecipeDelta:
    config = ConfigDelta(server_args=f"{ARGS[tag]} {TAG_FLAG}{tag}")
    pinned = ComponentChange(COMPONENT, UPSTREAM_REF, UPSTREAM_REPO, add_patches=patches) if patches else None
    components = () if pinned is None else (pinned,)
    return RecipeDelta(config=config, components=components)


async def _commit_specialist_work(bench: Bench, invalid: bool, foundation: str, tags: tuple[str, ...]) -> None:
    """``s1`` commits ``tags`` in turn; with ``invalid``, ``c1`` also moves the base image, which no merge carries,
    and the gate judged the commit of tag ``foundation`` a foundation fix."""

    scheduler, toolbox, gate = (bench.handle(role) for role in (Role.SCHEDULER, Role.TOOLBOX, Role.GATE))
    await scheduler.record_lineage(LineageEvent(LineageKind.OPEN, "s1", from_commit=bench.root, reason="first batch"))
    await bench.repo.create_branch("s1", bench.root)
    parent = bench.root
    for tag in tags:
        recipe = apply(await bench.repo.read_recipe(parent), bench.deltas[tag])
        if invalid and tag == "c1":
            recipe = replace(recipe, base_image_digest="sha256:" + "1" * 64)
        commit = await bench.repo.commit("s1", parent, recipe, tag)
        test = request(f"r{tag}", intent("s1", parent, mechanism=tag), bench.deltas[tag])
        await toolbox.write_request(test)
        await toolbox.write_result(result(test.request_id))
        await gate.write_judgement(
            JudgementWrite(
                test.request_id,
                judgement(GAINS[tag], (test.request_id,), foundation_fix=tag == foundation),
                Conclusion.COMMITTED,
                commit,
            )
        )
        bench.commits[tag], parent = commit, commit


async def _bench(
    tmp_path: Path,
    curves: Curves = CURVES,
    *,
    accuracy: dict[str, float] | None = None,
    invalid: bool = False,
    foundation: str = "",
    conflicting: bool = False,
    tags: tuple[str, ...] = ("c1", "c2"),
    toolbox_type: type[RecordingToolbox] = RecordingToolbox,
    repo_type: type[GitExperimentRepo] = GitExperimentRepo,
    completion_type: type[ScriptedCompletion] = ScriptedCompletion,
    bundles: bool = False,
    options: OptionInventory | None = None,
) -> Bench:
    clock = FakeClock()
    blackboard = tmp_path / "blackboard"
    package = _package(tmp_path / "site")
    repo = repo_type(tmp_path / "repo", LocalBlobStore(tmp_path / "blobs"), lambda layout: package)
    root = await repo.init_root(ROOT_RECIPE)
    await LocalBlackboard(blackboard, Writer(Role.SCHEDULER, "scheduler"), clock=clock).record_lineage(
        LineageEvent(LineageKind.ROOT, INTEGRATION_BRANCH, commit_id=root)
    )
    toolbox_blackboard = LocalBlackboard(blackboard, Writer(Role.TOOLBOX, "toolbox"), clock=clock)
    toolbox = toolbox_type(toolbox_blackboard, recipe_effect(tmp_path / "repo", curves), accuracy, repo=repo)
    merger = LocalBlackboard(blackboard, Writer(Role.INTEGRATOR, "integrator"), clock=clock)
    tests = SessionTests(toolbox, Clock(now=clock, sleep=_instant))
    gate = session_gate(LocalBlackboard(blackboard, Writer(Role.GATE, "gate"), clock=clock), toolbox)
    baseline = integration_test_request(TestKind.TEST, Purpose.BASELINE, root)
    await gate.establish_baseline(root, [await tests.submit(baseline) for _ in range(BASELINE_TESTS)])
    completion = completion_type()
    decisions = tmp_path / "MB-decisions.jsonl"
    resolver = LlmPatchResolver(completion, repo, RESOLVER_MODEL)
    records = MergeRecords(merger, DecisionLog(decisions, Clock(now=clock)))
    regression = FakeRegressionCheck()
    checks = SessionChecks(tests, gate, regression)

    def run() -> Integrator:
        made = (BundlingIntegrator if bundles else Integrator)(records, repo, checks, resolver, Clock(clock, _poll))
        made.options = options
        return made

    texts = (CANDIDATE_TEXT, CONFLICTING_TEXT) if conflicting else (CANDIDATE_TEXT,)
    patches = tuple([await repo.store_patch(COMPONENT, text) for text in texts])
    deltas = {"c1": _change("c1", patches), "c2": _change("c2")}
    made = Bench(blackboard, clock, repo, root, {}, deltas, toolbox, completion, run(), decisions, regression, run)
    await _commit_specialist_work(made, invalid, foundation, tags)
    return made


@pytest.fixture
async def bench(tmp_path: Path) -> Bench:
    return await _bench(tmp_path)


#: The Recipe KB champion PRELUDE prepares for the bench's root: ``c1``'s launch config and no whole recipe, as a
#: lead the KB could not give the champion's files for gives. It gains the 3% ``c1`` gains on the root.
CHAMPION = PreparedReplay("inference:champion", None, LaunchConfig(server_args=f"{ARGS['c1']} {TAG_FLAG}c1"))


def _anchored() -> asyncio.Future[None]:
    """A baseline anchoring that has ended, as the bench's root has its baseline."""

    done = asyncio.get_running_loop().create_future()
    done.set_result(None)
    return done


async def test_a_champion_that_improves_on_the_root_is_where_explore_opens(bench: Bench) -> None:
    opened = await bench.integrator.replay_champion(CHAMPION, bench.root, _anchored())

    head = await bench.repo.head(INTEGRATION_BRANCH)
    assert opened.start_commit == head != bench.root and opened.kept
    [request_id], [test] = bench.merge_tests(), bench.merge_tests().values()
    assert (test.kind, test.branch_id, test.parent_commit) == (TestKind.TEST, INTEGRATION_BRANCH, bench.root)
    replayed = await bench.repo.read_recipe(head)
    assert replayed == apply(await bench.repo.read_recipe(bench.root), test.delta)
    record = await bench.handle(Role.OBSERVER).record(request_id)
    assert (record.conclusion, record.commit_id) == (Conclusion.MERGED, head)
    assert record.judgement is not None and record.judgement.gain_pct == pytest.approx(3.0)
    lineage = (await bench.handle(Role.OBSERVER).snapshot()).lineage
    assert lineage.commit(head).recipe_digest == replayed.digest()
    [logged] = bench.logged()
    assert logged["detail"] == {
        "champion": CHAMPION.canonical_id,
        "onto": bench.root,
        "request_id": request_id,
        "merged_commit": head,
    }


def _confirms(bench: Bench) -> dict[str, TestRequest]:
    return {rid: test for rid, test in bench.toolbox.requests.items() if test.purpose is Purpose.CONFIRM}


async def _until(holds: Callable[[], bool]) -> None:
    while not holds():
        await asyncio.sleep(0.01)


def _hold_confirms(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirms never end: one the judgement does not need is still running when it is taken back."""

    run = bench.toolbox.executor.run

    async def held(job: TestJob) -> TestResult:
        if job.request.purpose is Purpose.CONFIRM:
            await asyncio.Event().wait()
        return await run(job)

    monkeypatch.setattr(bench.toolbox.executor, "run", held)


async def test_a_champion_and_its_confirm_are_submitted_at_once_and_judged_once_the_baseline_is_anchored(
    bench: Bench,
) -> None:
    anchored = asyncio.get_running_loop().create_future()

    replaying = asyncio.ensure_future(bench.integrator.replay_champion(CHAMPION, bench.root, anchored))
    await asyncio.wait_for(_until(lambda: bool(_confirms(bench))), 10)
    [request_id], [(confirm, retest)] = bench.merge_tests(), _confirms(bench).items()
    while (await bench.handle(Role.OBSERVER).record(request_id)).result is None:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.1)

    assert retest.retest_of == request_id and retest.delta == bench.merge_tests()[request_id].delta
    assert not replaying.done() and await bench.repo.head(INTEGRATION_BRANCH) == bench.root
    anchored.set_result(None)
    assert (await replaying).start_commit == await bench.repo.head(INTEGRATION_BRANCH) != bench.root
    record = await bench.handle(Role.OBSERVER).record(request_id)
    assert record.judgement is not None and record.judgement.request_ids == (request_id, confirm)
    assert list(_confirms(bench)) == [confirm] and bench.toolbox.withdrawn == {}


async def test_a_flat_champion_takes_its_confirm_back_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1"}): {MAIN_POINT: 1000.0}})
    _hold_confirms(bench, monkeypatch)

    opened = await bench.integrator.replay_champion(CHAMPION, bench.root, _anchored())

    assert (opened.start_commit, opened.kept, opened.ran) == (bench.root, False, True)
    [request_id], [confirm] = bench.merge_tests(), _confirms(bench)
    record = await bench.handle(Role.OBSERVER).record(request_id)
    assert record.judgement is not None and record.judgement.request_ids == (request_id,)
    assert list(bench.toolbox.withdrawn) == [confirm]


async def test_a_champion_that_does_not_measure_takes_its_confirm_back(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hold_confirms(bench, monkeypatch)
    bench.toolbox.script(lambda test: test.purpose is Purpose.INTEGRATION, [Fate.MEASUREMENT])

    opened = await bench.integrator.replay_champion(CHAMPION, bench.root, _anchored())

    assert (opened.start_commit, opened.kept, opened.ran) == (bench.root, False, False)
    [confirm] = _confirms(bench)
    assert list(bench.toolbox.withdrawn) == [confirm]
    [logged] = bench.logged()
    assert str(logged["reason"]).startswith("the replay did not measure") and opened.reason == logged["reason"]


async def test_a_champion_that_does_not_improve_leaves_explore_on_the_root(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1"}): {MAIN_POINT: 950.0}})

    opened = await bench.integrator.replay_champion(CHAMPION, bench.root, _anchored())

    assert opened.start_commit == bench.root == await bench.repo.head(INTEGRATION_BRANCH) and not opened.kept
    [request_id] = bench.merge_tests()
    record = await bench.handle(Role.OBSERVER).record(request_id)
    assert (record.conclusion, record.commit_id) == (Conclusion.NOT_STACKABLE, None)
    [logged] = bench.logged()
    assert str(logged["reason"]).startswith("regressed")


async def test_a_champion_the_toolbox_refuses_leaves_explore_on_the_root(bench: Bench) -> None:
    """A refusal the PRELUDE preflight cannot foresee, such as backpressure, must not end the session before EXPLORE:
    the champion is no specialist's work and nothing of the session needs it."""

    bench.refuse("c1")

    opened = await bench.integrator.replay_champion(CHAMPION, bench.root, _anchored())

    assert opened.start_commit == bench.root == await bench.repo.head(INTEGRATION_BRANCH) and not _confirms(bench)
    assert not (opened.kept or opened.ran)
    [logged] = bench.logged()
    assert logged["reason"] == f"the toolbox refused the replay: {REFUSAL}"
    assert logged["detail"] == {
        "champion": CHAMPION.canonical_id,
        "onto": bench.root,
        "request_id": "",
        "merged_commit": "",
    }


async def test_a_champion_the_root_carries_already_is_never_tested(bench: Bench) -> None:
    opened = await bench.integrator.replay_champion(
        replace(CHAMPION, launch=ROOT_RECIPE.launch), bench.root, _anchored()
    )

    assert (opened.start_commit, opened.kept) == (bench.root, True) and not bench.merge_tests()
    [logged] = bench.logged()
    assert logged["reason"] == ALREADY_ON_HEAD


async def test_an_improving_merge_is_tested_and_confirmed_from_the_head_then_written(bench: Bench) -> None:
    report = await _one(bench)

    head = await bench.repo.head(INTEGRATION_BRANCH)
    assert report is not None and report.outcome is MergeOutcome.MERGED
    assert (report.candidate, report.onto, report.merged_commit) == (bench.commits["c1"], bench.root, head)
    [test] = bench.merge_tests().values()
    assert (test.kind, test.branch_id, test.parent_commit) == (TestKind.TEST, INTEGRATION_BRANCH, bench.root)
    assert (test.accuracy, test.intent_fingerprint, test.priority) == (True, None, None)
    [retest] = [test for test in bench.toolbox.requests.values() if test.purpose is Purpose.CONFIRM]
    assert retest.retest_of in bench.merge_tests() and retest.delta == test.delta
    first = (await bench.handle(Role.OBSERVER).record(str(retest.retest_of))).result
    assert first is not None and first.sandbox is not None
    assert retest.avoid_nodes == (first.sandbox.node_name,)
    merged = await bench.repo.read_recipe(head)
    assert merged == apply(await bench.repo.read_recipe(bench.root), test.delta)
    assert merged == await bench.repo.read_recipe(bench.commits["c1"])
    record = await bench.handle(Role.OBSERVER).record(str(report.request_id))
    assert (record.conclusion, record.commit_id) == (Conclusion.MERGED, head)
    assert record.judgement is not None and record.judgement.gain_pct == pytest.approx(3.0)
    assert (report.gain_pct, report.threshold_pct) == (record.judgement.gain_pct, record.judgement.threshold_pct)
    lineage = (await bench.handle(Role.OBSERVER).snapshot()).lineage
    assert lineage.commit(head).recipe_digest == merged.digest()
    [logged] = bench.logged()
    assert (logged["kind"], logged["branch"]) == (DecisionKind.MERGE.value, INTEGRATION_BRANCH)
    assert logged["detail"]["config_conflicts"] == []


@pytest.mark.parametrize(
    ("value", "inaccurate", "verdict"),
    [(1005.0, False, "flat"), (950.0, False, "regressed"), (1030.0, True, "blocked")],
    ids=["flat", "regressed", "inaccurate"],
)
async def test_a_merge_that_does_not_improve_is_not_stackable(
    tmp_path: Path, value: float, inaccurate: bool, verdict: str
) -> None:
    curves = {**CURVES, frozenset({"c1"}): {MAIN_POINT: value}}
    bench = await _bench(tmp_path, curves)
    if inaccurate:
        bench = await _bench(tmp_path / "again", curves, accuracy={bench.deltas["c1"].fingerprint(): 0.5})

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.NOT_STACKABLE
    assert report.reason.startswith(verdict)
    assert (report.gain_pct, report.threshold_pct) == (None, None)
    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root
    record = await bench.handle(Role.OBSERVER).record(str(report.request_id))
    assert (record.conclusion, record.commit_id) == (Conclusion.NOT_STACKABLE, None)
    assert await bench.outcome("c1") is MergeOutcome.NOT_STACKABLE


async def test_an_improving_merge_the_regression_set_fails_stays_pending_and_is_tried_on_the_next_head(
    tmp_path: Path,
) -> None:
    """``c2``'s change is made on a branch of its own, so that the merge onto the next head does not carry ``c1``."""

    bench = await _bench(tmp_path, tags=("c1",))
    c2 = await _committed_elsewhere(bench, bench.deltas["c2"], GAINS["c2"])
    bench.regression.failures = {bench.root: "case kv-overflow reproduced"}

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.PENDING
    assert report.reason == "the regression set failed: case kv-overflow reproduced"
    [test] = bench.merge_tests().values()
    assert bench.regression.calls == [(bench.root, test.delta, (bench.commits["c1"],))]
    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root
    record = await bench.handle(Role.OBSERVER).record(str(report.request_id))
    assert (record.conclusion, record.commit_id) == (None, None)
    assert await bench.outcome("c1") is MergeOutcome.PENDING
    assert [row["reason"] for row in bench.logged()] == [report.reason]

    bench.regression.failures = {}
    merged, retried = await _one(bench), await _one(bench)

    assert merged is not None and (merged.candidate, merged.outcome) == (c2, MergeOutcome.MERGED)
    assert retried is not None and (retried.candidate, retried.onto) == (bench.commits["c1"], merged.merged_commit)
    assert retried.outcome is MergeOutcome.MERGED


async def test_a_merge_an_earlier_run_never_concluded_is_tested_once_more_on_its_head_by_the_run_that_carries_on(
    tmp_path: Path,
) -> None:
    """A run ends with ``c1``'s merge measured and never landed, as a round cut at a run's end leaves one. The head
    stands where it was, and ``c1`` is recorded as tried on it: without a second test there it would wait for another
    merge to move the head."""

    bench = await _bench(tmp_path, tags=("c1",))
    bench.regression.failures = {bench.root: "case kv-overflow reproduced"}
    left = await _one(bench)
    assert left is not None and left.outcome is MergeOutcome.PENDING
    assert await _one(bench) is None, "the run that tested it does not test it again on the same head"

    bench.integrator = bench.next_run()
    still = await _one(bench)

    assert still is not None and (still.candidate, still.onto) == (bench.commits["c1"], bench.root)
    assert still.outcome is MergeOutcome.PENDING and len(bench.merge_tests()) == 2
    assert await _one(bench) is None, "and the run that carried on tests it there once"

    bench.regression.failures = {}
    bench.integrator = bench.next_run()
    landed = await _one(bench)

    assert landed is not None and (landed.candidate, landed.onto) == (bench.commits["c1"], bench.root)
    assert landed.outcome is MergeOutcome.MERGED and len(bench.merge_tests()) == 3


async def _cut(bench: Bench, k: int) -> list[str]:
    """Run a round ``k`` merges wide until ``k`` more merge tests run, then end the run, which takes them back; the
    candidates the tests were made for, in the order they were asked for."""

    before = list(bench.merge_tests())
    bench.toolbox.executor.gate.clear()
    merging = asyncio.ensure_future(bench.integrator.integrate_next(k, TICK_SECONDS, ()))
    await _until(lambda: len(bench.merge_tests()) == len(before) + k)
    candidates = list(bench.integrator.unfinished())
    await _cancel(merging)
    await bench.integrator.abandon()
    bench.toolbox.executor.gate.set()
    return candidates


async def test_a_commit_whose_own_merge_test_answered_on_the_head_stays_answered_when_the_test_of_one_built_on_it_is_cut(
    tmp_path: Path,
) -> None:
    """``c1`` alone is not stackable on the root. The test of ``c2``, built on it, carries ``c1`` too, so ``c1``'s latest
    merge attempt is the one the run's end took back; what its own test said there still holds."""

    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1"}): {MAIN_POINT: 1000.0}})
    c1, c2 = bench.commits["c1"], bench.commits["c2"]
    answered = await _one(bench)
    assert answered is not None and (answered.candidate, answered.outcome) == (c1, MergeOutcome.NOT_STACKABLE)
    assert await _cut(bench, 1) == [c2]

    bench.integrator = bench.next_run()
    carried_on = await _one(bench)

    assert carried_on is not None and (carried_on.candidate, carried_on.onto) == (c2, bench.root)
    assert carried_on.outcome is MergeOutcome.MERGED and await _merged_into(bench, c1) == carried_on.merged_commit


@pytest.mark.parametrize(("value", "verdict"), [(1005.0, "flat"), (950.0, "regressed")], ids=["flat", "regressed"])
async def test_a_foundation_fix_that_passes_the_accuracy_gate_and_the_regression_set_merges_without_a_gain(
    tmp_path: Path, value: float, verdict: str
) -> None:
    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1"}): {MAIN_POINT: value}}, foundation="c1")

    report = await _one(bench)

    head = await bench.repo.head(INTEGRATION_BRANCH)
    assert report is not None and report.outcome is MergeOutcome.MERGED and report.foundation_fix
    assert (report.candidate, report.merged_commit) == (bench.commits["c1"], head)
    assert report.reason.startswith(f"a foundation fix, {verdict} ")
    [test] = bench.merge_tests().values()
    assert bench.regression.calls == [(bench.root, test.delta, (bench.commits["c1"],))]
    record = await bench.handle(Role.OBSERVER).record(str(report.request_id))
    assert (record.conclusion, record.commit_id) == (Conclusion.MERGED, head)
    assert record.judgement is not None and report.gain_pct == record.judgement.gain_pct
    [logged] = bench.logged()
    assert logged["detail"]["foundation_fix"] is True
    assert (logged["detail"]["gain_pct"], logged["detail"]["threshold_pct"]) == (report.gain_pct, report.threshold_pct)


async def test_a_foundation_fix_the_regression_set_fails_stays_pending(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1"}): {MAIN_POINT: 950.0}}, foundation="c1")
    bench.regression.failures = {bench.root: "case kv-overflow reproduced"}

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.PENDING and report.foundation_fix
    assert report.reason == "the regression set failed: case kv-overflow reproduced"
    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root


async def test_a_foundation_fix_the_accuracy_gate_fails_is_not_stackable_and_runs_no_regression_set(
    tmp_path: Path,
) -> None:
    curves = {**CURVES, frozenset({"c1"}): {MAIN_POINT: 950.0}}
    bench = await _bench(tmp_path, curves)
    bench = await _bench(tmp_path / "again", curves, accuracy={bench.deltas["c1"].fingerprint(): 0.5}, foundation="c1")

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.NOT_STACKABLE
    assert report.reason.startswith("regressed")
    assert bench.regression.calls == []
    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root


#: A foundation fix's change: a tag flag of its own and the environment variable it sets.
FIX = RecipeDelta(config=ConfigDelta(server_args=f"{TAG_FLAG}fix", envs={"HL_FIX": "1"}))


async def test_a_foundation_fix_whose_parent_is_merged_carries_only_itself_and_merges_without_a_gain(
    tmp_path: Path,
) -> None:
    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1", "fix"}): {MAIN_POINT: 1030.0}}, tags=("c1",))
    parent = await _one(bench)
    assert parent is not None and parent.outcome is MergeOutcome.MERGED
    fix = await _committed_on(bench, "s1", bench.commits["c1"], FIX, 0.0, foundation=True, name="fix")

    report = await _one(bench)

    assert report is not None and (report.candidate, report.onto) == (fix, parent.merged_commit)
    assert report.outcome is MergeOutcome.MERGED and report.foundation_fix
    assert report.reason.startswith("a foundation fix, flat ")


async def test_a_foundation_fix_that_carries_a_parent_never_merged_is_judged_like_any_candidate(
    tmp_path: Path,
) -> None:
    """``c2``, a foundation fix cut from ``c1``, which regresses, would bring ``c1`` onto the integration head with it."""

    regressed: Curves = {frozenset({"c1"}): {MAIN_POINT: 950.0}, frozenset({"c1", "c2"}): {MAIN_POINT: 950.0}}
    bench = await _bench(tmp_path, regressed, foundation="c2")

    report = await _one(bench)

    assert report is not None and (report.candidate, report.onto) == (bench.commits["c2"], bench.root)
    assert report.outcome is MergeOutcome.NOT_STACKABLE and not report.foundation_fix
    assert report.reason.startswith("regressed ")
    assert bench.regression.calls == []
    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root
    assert await bench.outcome("c1") is MergeOutcome.NOT_STACKABLE


@pytest.mark.parametrize("verdict", [Verdict.NEEDS_CONFIRM, Verdict.BLOCKED, Verdict.INCONCLUSIVE])
def test_a_foundation_fix_on_an_unsettled_or_refused_verdict_is_not_stackable(verdict: Verdict) -> None:
    judged = Judgement(verdict, 5.0, 1.0, ("r1",), {}, accuracy=AccuracyVerdict.PASSED)

    assert not_stackable_reason(judged, foundation_fix=True) == f"{verdict.value} +5.00% on the integration head"


@pytest.mark.parametrize("verdict", [Verdict.FLAT, Verdict.REGRESSED])
def test_a_foundation_fix_without_a_gain_may_be_merged_only_once_it_passed_the_accuracy_gate(verdict: Verdict) -> None:
    judged = Judgement(verdict, -2.0, 1.0, ("r1",), {}, accuracy=AccuracyVerdict.PASSED)

    assert verdict in FOUNDATION_FIX_VERDICTS
    assert not_stackable_reason(judged, foundation_fix=True) == ""
    assert not_stackable_reason(judged, foundation_fix=False) == f"{verdict.value} -2.00% on the integration head"
    assert not_stackable_reason(replace(judged, accuracy=AccuracyVerdict.FAILED), foundation_fix=True)
    assert not_stackable_reason(replace(judged, accuracy=AccuracyVerdict.NOT_MEASURED), foundation_fix=True)


def test_an_improvement_judged_without_its_eval_is_not_stackable() -> None:
    judged = Judgement(Verdict.IMPROVED, 5.0, 1.0, ("r1",), {}, accuracy=AccuracyVerdict.NOT_MEASURED)

    reason = not_stackable_reason(judged, foundation_fix=False)

    assert reason == "improved on the integration head with its accuracy not_measured"
    assert not_stackable_reason(replace(judged, accuracy=AccuracyVerdict.PASSED), foundation_fix=False) == ""


AGENTX_PARENT = {
    GRADED_INTVTY_P50: 100.0,
    GRADED_INTVTY: 100.0,
    GRADED_OUTPUT: 1000.0,
    GRADED_ERROR_RATE: 0.0,
    GRADED_DURATION: 10.0,
    TOTAL_TOKEN_THROUGHPUT: 5000.0,
    DECODE_SPEED_P50: 50.0,
}


def test_an_agentx_foundation_fix_whose_p50_falls_with_its_guards_intact_may_be_merged() -> None:
    judged = agentx.compare(
        {**AGENTX_PARENT, GRADED_INTVTY_P50: 50.0},
        agentx.Against(AGENTX_PARENT),
        "r1",
        AgentXObjective.P50_INTERACTIVITY,
    )

    assert judged.verdict is Verdict.REGRESSED and judged.accuracy is AccuracyVerdict.PASSED
    assert not_stackable_reason(judged, foundation_fix=True) == ""


def test_an_agentx_foundation_fix_that_breaks_a_guard_is_not_stackable() -> None:
    judged = agentx.compare(
        {**AGENTX_PARENT, TOTAL_TOKEN_THROUGHPUT: 2500.0},
        agentx.Against(AGENTX_PARENT),
        "r1",
        AgentXObjective.P50_INTERACTIVITY,
    )

    assert judged.verdict is Verdict.REGRESSED and judged.accuracy is AccuracyVerdict.PASSED
    reason = not_stackable_reason(judged, foundation_fix=True)
    assert reason == "a foundation fix, regressed on the integration head, refused by total_regressed"


def test_an_agentx_foundation_fix_that_breaks_the_power_budget_is_not_stackable() -> None:
    drawn = {GPU_POWER_TOTAL_W: 3350.0, GPU_POWER_MAX_W: 850.0}
    judged = agentx.compare(
        {**AGENTX_PARENT, GRADED_INTVTY_P50: 50.0, **drawn},
        agentx.Against(AGENTX_PARENT, budget=PowerBudget(per_gpu_w=800.0)),
        "r1",
        AgentXObjective.P50_INTERACTIVITY,
    )

    assert judged.verdict is Verdict.REGRESSED and judged.accuracy is AccuracyVerdict.PASSED
    reason = not_stackable_reason(judged, foundation_fix=True)
    assert reason == f"a foundation fix, regressed on the integration head, refused by {GPU_POWER_BUDGET_EXCEEDED}"


async def test_a_merge_measuring_no_throughput_stays_pending_and_merging_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = await _bench(tmp_path)
    measure_no_throughput(monkeypatch)

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.PENDING
    assert report.reason.startswith("the merge test failed: ") and "positive" in report.reason
    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root


async def test_a_merge_that_could_not_be_measured_is_tried_again_on_the_next_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``c2``'s change is made on a branch of its own, so that the merge onto the next head does not carry ``c1``."""

    bench = await _bench(tmp_path, tags=("c1",))
    c2 = await _committed_elsewhere(bench, bench.deltas["c2"], GAINS["c2"])
    with monkeypatch.context() as patch:
        measure_no_throughput(patch)
        unmeasured = await _one(bench)

    merged = await _one(bench)
    retried = await _one(bench)

    c1 = bench.commits["c1"]
    assert unmeasured is not None and (unmeasured.candidate, unmeasured.onto) == (c1, bench.root)
    assert unmeasured.outcome is MergeOutcome.PENDING and unmeasured.reason.startswith("the merge test failed")
    assert (await bench.handle(Role.OBSERVER).record(str(unmeasured.request_id))).conclusion is None
    assert merged is not None and (merged.candidate, merged.outcome) == (c2, MergeOutcome.MERGED)
    assert retried is not None and (retried.candidate, retried.onto) == (c1, merged.merged_commit)
    assert retried.outcome is MergeOutcome.MERGED


async def test_a_not_stackable_commit_is_tried_again_once_a_merge_changed_what_its_change_names(
    tmp_path: Path,
) -> None:
    """``c2``'s change is made on a branch of its own, so that its merge does not carry ``c1``."""

    curves = {frozenset({"c1"}): {MAIN_POINT: 1005.0}, frozenset({"c2"}): {MAIN_POINT: 1020.0}}
    bench = await _bench(tmp_path, {**curves, frozenset({"c1", "c2"}): {MAIN_POINT: 1025.0}}, tags=("c1",))
    c2 = await _committed_elsewhere(bench, bench.deltas["c2"], GAINS["c2"])

    tried = [await _one(bench) for _ in range(4)]

    head = await bench.repo.head(INTEGRATION_BRANCH)
    c1 = bench.commits["c1"]
    assert [(report.candidate, report.onto, report.outcome) for report in tried if report is not None] == [
        (c1, bench.root, MergeOutcome.NOT_STACKABLE),
        (c2, bench.root, MergeOutcome.MERGED),
        (c1, head, MergeOutcome.NOT_STACKABLE),
    ]
    assert tried[3] is None
    assert [row["detail"]["config_conflicts"] for row in bench.logged()] == [
        [],
        [],
        [{"name": "--max-num-seqs", "before": "128", "after": "256"}],
    ]


async def test_a_merge_carries_the_commits_its_candidate_builds_on_that_were_never_merged(tmp_path: Path) -> None:
    """``c1`` alone is not stackable; ``c2`` built on it brings its change, and the merge lands both, so ``c1`` is
    merged rather than left behind its branch's lead."""

    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1"}): {MAIN_POINT: 1005.0}})

    refused, carrying = await _one(bench), await _one(bench)

    c1, c2 = bench.commits["c1"], bench.commits["c2"]
    assert refused is not None and (refused.candidate, refused.outcome) == (c1, MergeOutcome.NOT_STACKABLE)
    assert carrying is not None and (carrying.candidate, carrying.onto) == (c2, bench.root)
    assert carrying.outcome is MergeOutcome.MERGED and carrying.gain_pct == pytest.approx(5.0)
    assert await bench.repo.read_recipe(str(carrying.merged_commit)) == await bench.repo.read_recipe(c2)
    observer = bench.handle(Role.OBSERVER)
    assert {item.commit_id: item.merged_into for item in await observer.committed()} == {
        c1: carrying.merged_commit,
        c2: carrying.merged_commit,
    }
    assert (await observer.snapshot()).lineage.commit(str(carrying.merged_commit)).merged_from == (c1, c2)
    assert await _one(bench) is None


#: A change that names nothing ``c1`` or ``c2`` name: an environment variable and a tag flag of its own.
APART = RecipeDelta(config=ConfigDelta(server_args=f"{TAG_FLAG}apart", envs={"HL_APART": "1"}))


async def test_a_not_stackable_commit_whose_change_the_head_did_not_touch_is_not_tried_again(bench: Bench) -> None:
    apart = await _committed_elsewhere(bench, APART, 9.0)

    rounds = [await _one(bench) for _ in range(4)]

    c1, c2 = bench.commits["c1"], bench.commits["c2"]
    assert [(report.candidate, report.outcome) for report in rounds if report is not None] == [
        (apart, MergeOutcome.NOT_STACKABLE),
        (c1, MergeOutcome.MERGED),
        (c2, MergeOutcome.MERGED),
    ]
    assert rounds[3] is None
    tried = [test for test in bench.merge_tests().values() if f"{TAG_FLAG}apart" in test.delta.config.server_args]
    assert len(tried) == 1


async def test_a_merge_test_the_candidate_failed_is_not_tried_again_on_a_head_its_change_does_not_name(
    bench: Bench,
) -> None:
    apart = await _committed_elsewhere(bench, APART, 9.0)
    bench.toolbox.script(lambda test: f"{TAG_FLAG}apart" in test.delta.config.server_args, [Fate.CANDIDATE])

    rounds = [await _one(bench) for _ in range(4)]

    c1, c2 = bench.commits["c1"], bench.commits["c2"]
    assert [(report.candidate, report.outcome) for report in rounds if report is not None] == [
        (apart, MergeOutcome.PENDING),
        (c1, MergeOutcome.MERGED),
        (c2, MergeOutcome.MERGED),
    ]
    assert rounds[0] is not None and "candidate_failed" in rounds[0].reason and "serve_flag" in rounds[0].reason
    assert rounds[3] is None
    tried = [test for test in bench.merge_tests().values() if f"{TAG_FLAG}apart" in test.delta.config.server_args]
    assert len(tried) == 1


#: ``k1``, ``k2``, ``e1`` and ``e2``, each committed on a branch of its own, move the head four times in turn; only
#: ``e2`` sets a variable ``apart`` sets.
LATER: dict[str, RecipeDelta] = {
    "k1": tagged("k1"),
    "k2": tagged("k2"),
    "e1": RecipeDelta(config=ConfigDelta(server_args=f"{TAG_FLAG}e1", envs={"HL_E1": "1"})),
    "e2": RecipeDelta(config=ConfigDelta(server_args=f"{TAG_FLAG}e2", envs={"HL_APART": "2"})),
}
LATER_CURVES: Curves = {
    frozenset(list(LATER)[:count]): {MAIN_POINT: 1000.0 + 30.0 * count} for count in range(1, len(LATER) + 1)
}


async def _committed_alone(bench: Bench, name: str, delta: RecipeDelta, gain: float = 1.0) -> str:
    """``name``, ``delta`` committed on the root of a new branch ``name`` and judged ``gain``."""

    await bench.handle(Role.SCHEDULER).record_lineage(
        LineageEvent(LineageKind.OPEN, name, from_commit=bench.root, reason="refill")
    )
    await bench.repo.create_branch(name, bench.root)
    return await _committed_on(bench, name, bench.root, delta, gain, name=name)


async def test_a_merge_test_ended_by_the_infrastructure_is_retried_on_the_next_heads_up_to_the_cap(
    tmp_path: Path,
) -> None:
    """Past the cap such a test holds as an answer: ``apart`` comes back only on the head ``e2``, which sets what it
    sets, moved to. Each later commit arrives after ``apart``'s last try, so a commit never tried does not go first."""

    bench = await _bench(tmp_path, LATER_CURVES, tags=())
    apart = await _committed_elsewhere(bench, APART, 9.0)
    infra_ending = [Fate.INFRA] * (DEFAULT_MAX_INFRA_RETRIES + 1)
    bench.toolbox.script(lambda test: f"{TAG_FLAG}apart" in test.delta.config.server_args, infra_ending)

    rounds = [await _one(bench)]
    for name, delta in LATER.items():
        await _committed_alone(bench, name, delta)
        rounds += [await _one(bench), await _one(bench)]
    rounds.append(await _one(bench))

    tried = [report for report in rounds if report is not None and report.candidate == apart]
    heads = [report.merged_commit for report in rounds if report is not None and report.merged_commit is not None]
    assert len(heads) == 4 and rounds[-1] is None
    assert [report.onto for report in tried] == [bench.root, *heads[:2], heads[3]]
    assert all(report.outcome is MergeOutcome.PENDING for report in tried)
    assert all(report.reason.startswith("the merge test failed") for report in tried)
    assert len(tried) == MERGE_INFRA_RETRIES + 2


async def test_a_merge_test_the_infrastructure_ends_in_every_run_is_retried_on_its_head_up_to_the_cap(
    tmp_path: Path,
) -> None:
    """Each run finds the head where it was and the test of the run before with no answer; past the cap a test on a node
    that fails every one of them is not asked for once more by every run that follows."""

    bench = await _bench(tmp_path, tags=("c1",))
    infra_ending = [Fate.INFRA] * (DEFAULT_MAX_INFRA_RETRIES + 1)
    bench.toolbox.script(lambda test: test.purpose is Purpose.INTEGRATION, infra_ending)

    tried = []
    for _run in range(MERGE_INFRA_RETRIES + 3):
        tried.append(await _one(bench))
        bench.integrator = bench.next_run()

    ended = [report.reason.startswith("the merge test failed") for report in tried if report is not None]
    assert ended == [True] * (MERGE_INFRA_RETRIES + 1) and tried[-2:] == [None, None]


#: ``parent`` and ``child``, one after the other on ``s1``, and ``across``, on a branch of its own, which sets the
#: variable ``parent`` sets and nothing ``child`` sets.
PARENT = RecipeDelta(config=ConfigDelta(server_args=f"{TAG_FLAG}parent", envs={"HL_PARENT": "1"}))
CHILD = RecipeDelta(config=ConfigDelta(server_args=f"{TAG_FLAG}child", envs={"HL_CHILD": "1"}))
ACROSS = RecipeDelta(config=ConfigDelta(server_args=f"{TAG_FLAG}across", envs={"HL_PARENT": "2"}))


async def test_a_not_stackable_commit_is_tried_again_once_a_merge_changed_what_a_parent_it_carries_names(
    tmp_path: Path,
) -> None:
    curves: Curves = {
        frozenset({"parent", "child"}): {MAIN_POINT: 1005.0},
        frozenset({"across"}): {MAIN_POINT: 1030.0},
        frozenset({"across", "parent", "child"}): {MAIN_POINT: 1060.0},
    }
    bench = await _bench(tmp_path, curves, tags=())
    parent = await _committed_on(bench, "s1", bench.root, PARENT, 1.0, name="parent")
    child = await _committed_on(bench, "s1", parent, CHILD, 5.0, name="child")
    across = await _committed_elsewhere(bench, ACROSS, 0.5)

    rounds = [await _one(bench) for _ in range(3)]

    merged = {item.commit_id: item.merged_into for item in await bench.handle(Role.OBSERVER).committed()}
    assert [(report.candidate, report.onto, report.outcome) for report in rounds if report is not None] == [
        (child, bench.root, MergeOutcome.NOT_STACKABLE),
        (across, bench.root, MergeOutcome.MERGED),
        (child, merged[across], MergeOutcome.MERGED),
    ]


async def test_a_not_stackable_commit_is_not_tried_again_on_a_head_that_patched_the_component_elsewhere(
    bench: Bench,
) -> None:
    aside = await bench.repo.store_patch(COMPONENT, _patch_text("y.py", "old", "aside"))
    pinned = ComponentChange(COMPONENT, UPSTREAM_REF, UPSTREAM_REPO, add_patches=(aside,))
    delta = RecipeDelta(config=ConfigDelta(server_args=f"{TAG_FLAG}aside"), components=(pinned,))
    elsewhere = await _committed_elsewhere(bench, delta, 9.0)

    rounds = [await _one(bench) for _ in range(4)]

    c1, c2 = bench.commits["c1"], bench.commits["c2"]
    assert [(report.candidate, report.outcome) for report in rounds if report is not None] == [
        (elsewhere, MergeOutcome.NOT_STACKABLE),
        (c1, MergeOutcome.MERGED),
        (c2, MergeOutcome.MERGED),
    ]
    assert rounds[3] is None
    tried = [test for test in bench.merge_tests().values() if f"{TAG_FLAG}aside" in test.delta.config.server_args]
    assert len(tried) == 1


#: ``n1``, ``n2`` and ``n3``, each committed on a branch of its own, each set the variable ``apart`` sets.
RESETTING = {
    name: RecipeDelta(config=ConfigDelta(server_args=f"{TAG_FLAG}{name}", envs={"HL_APART": value}))
    for name, value in (("n1", "2"), ("n2", "3"), ("n3", "4"))
}
RESETTING_CURVES: Curves = {
    frozenset({"n1"}): {MAIN_POINT: 1030.0},
    frozenset({"n1", "n2"}): {MAIN_POINT: 1060.0},
    frozenset({"n1", "n2", "n3"}): {MAIN_POINT: 1090.0},
}


async def test_a_commit_not_stackable_on_two_heads_is_not_offered_again_and_new_commits_go_before_a_retry(
    tmp_path: Path,
) -> None:
    """Every head after the root sets what ``apart`` sets, which brings a not-stackable answer back; ``apart``'s own
    gain is the largest, yet ``n2``, never tried, goes before it on ``n1``'s head."""

    bench = await _bench(tmp_path, RESETTING_CURVES, tags=())
    apart = await _committed_elsewhere(bench, APART, 9.0)
    n1 = await _committed_alone(bench, "n1", RESETTING["n1"], 1.5)
    n2 = await _committed_alone(bench, "n2", RESETTING["n2"], 1.0)

    rounds = [await _one(bench) for _ in range(4)]
    n3 = await _committed_alone(bench, "n3", RESETTING["n3"], 0.5)
    later = [await _one(bench) for _ in range(2)]

    heads = [report.merged_commit for report in rounds + later if report is not None and report.merged_commit]
    assert [(report.candidate, report.onto, report.outcome) for report in rounds if report is not None] == [
        (apart, bench.root, MergeOutcome.NOT_STACKABLE),
        (n1, bench.root, MergeOutcome.MERGED),
        (n2, heads[0], MergeOutcome.MERGED),
        (apart, heads[1], MergeOutcome.NOT_STACKABLE),
    ]
    assert later[0] is not None and (later[0].candidate, later[0].outcome) == (n3, MergeOutcome.MERGED)
    assert later[1] is None
    retried = rounds[3]
    assert retried is not None and retried.reason.endswith(f"{NOT_OFFERED_AGAIN}: {apart}")
    assert bench.logged()[3]["reason"] == retried.reason
    assert rounds[0] is not None and NOT_OFFERED_AGAIN not in rounds[0].reason
    counts = {item.commit_id: item.not_stackable for item in await bench.handle(Role.OBSERVER).committed()}
    assert counts[apart] == NOT_STACKABLE_ANSWERS


#: ``c1`` and ``c2`` committed on branches of their own: ``c1``, whose own gain is the larger, gains 2% on the root,
#: ``c2`` 4%, and ``c1`` another 2.9% on a head holding ``c2``.
HEAD_GAINS: Curves = {
    frozenset({"c1"}): {MAIN_POINT: 1020.0},
    frozenset({"c2"}): {MAIN_POINT: 1040.0},
    frozenset({"c1", "c2"}): {MAIN_POINT: 1070.0},
}


async def test_a_round_tests_k_candidates_at_once_and_merges_the_one_that_gains_most_on_the_head(
    tmp_path: Path,
) -> None:
    bench = await _bench(tmp_path, HEAD_GAINS, tags=("c1",))
    c1, c2 = bench.commits["c1"], await _committed_elsewhere(bench, _change("c2"), 2.0)

    first = await bench.integrator.integrate_next(2, TICK_SECONDS, ())
    merged = await bench.repo.head(INTEGRATION_BRANCH)
    second = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    assert [(r.candidate, r.onto, r.outcome, r.reason) for r in first] == [
        (c2, bench.root, MergeOutcome.MERGED, "improved +4.00% on the integration head"),
        (c1, bench.root, MergeOutcome.PENDING, SUPERSEDED),
    ]
    superseded = await bench.handle(Role.OBSERVER).record(str(first[1].request_id))
    assert superseded.conclusion is None
    assert [(r.candidate, r.onto, r.outcome) for r in second] == [(c1, merged, MergeOutcome.MERGED)]
    head = await bench.repo.read_recipe(await bench.repo.head(INTEGRATION_BRANCH))
    assert TAG_FLAG + "c1" in head.launch.server_args and TAG_FLAG + "c2" in head.launch.server_args
    assert await bench.integrator.integrate_next(2, TICK_SECONDS, ()) == ()


async def test_a_superseded_commit_is_tried_on_the_new_head_before_a_commit_no_merge_attempt_took(
    tmp_path: Path,
) -> None:
    """``n1``, committed after the round, has the largest own gain, yet ``c1``, which the round superseded, goes
    first."""

    bench = await _bench(tmp_path, HEAD_GAINS, tags=("c1",))
    await _committed_elsewhere(bench, _change("c2"), 2.0)
    first = await bench.integrator.integrate_next(2, TICK_SECONDS, ())
    await _committed_alone(bench, "n1", tagged("n1"), 9.0)

    again = await _one(bench)

    c1 = bench.commits["c1"]
    assert [(r.candidate, r.reason) for r in first][1] == (c1, SUPERSEDED)
    assert again is not None and (again.candidate, again.outcome) == (c1, MergeOutcome.MERGED)


async def test_a_candidate_that_may_merge_waits_for_the_round_s_other_tests_and_no_test_starts_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``c1`` ends first and may merge, ``c2`` is still tested and gains more; the commit made meanwhile gets no slot
    of the round, three wide as it is."""

    bench = await _bench(tmp_path, HEAD_GAINS, tags=("c1",))
    c1, c2 = bench.commits["c1"], await _committed_elsewhere(bench, _change("c2"), 2.0)
    released = _hold(bench, monkeypatch, _carries_c2)
    merging = asyncio.ensure_future(bench.integrator.integrate_next(3, TICK_SECONDS, ()))
    await _until(lambda: any(confirm in bench.toolbox.results for confirm in _confirms(bench)))
    await asyncio.sleep(20 * POLL_SECONDS)

    await _committed_alone(bench, "n1", tagged("n1"))
    await asyncio.sleep(20 * POLL_SECONDS)
    assert not merging.done() and await bench.repo.head(INTEGRATION_BRANCH) == bench.root
    assert [sources for _, _, sources in bench.regression.calls] == [(c1,)]
    released.set()
    reports = await merging

    assert [(r.candidate, r.outcome) for r in reports] == [(c2, MergeOutcome.MERGED), (c1, MergeOutcome.PENDING)]
    assert [sources for _, _, sources in bench.regression.calls] == [(c1,), (c2,)]
    assert len(bench.merge_tests()) == 2


async def test_a_commit_made_during_a_round_takes_the_slot_the_round_had_nothing_to_fill(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, tags=("c1",))
    bench.toolbox.executor.gate.clear()
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))
    await _until(lambda: len(bench.merge_tests()) == 1)

    arrived = await _committed_elsewhere(bench, _change("c2"), 2.0)
    await _until(lambda: len(bench.merge_tests()) == 2)
    bench.toolbox.executor.gate.set()
    reports = await merging

    assert len(reports) == 2
    assert {(report.candidate, report.onto) for report in reports} == {
        (bench.commits["c1"], bench.root),
        (arrived, bench.root),
    }
    assert {report.outcome for report in reports} == {MergeOutcome.MERGED, MergeOutcome.PENDING}


async def _committed_elsewhere(bench: Bench, delta: RecipeDelta, gain: float, *, foundation: bool = False) -> str:
    """A commit of a new branch ``s2`` on the root, that the gate judged ``gain``, a foundation fix with
    ``foundation``, and committed."""

    scheduler = bench.handle(Role.SCHEDULER)
    await scheduler.record_lineage(LineageEvent(LineageKind.OPEN, "s2", from_commit=bench.root, reason="refill"))
    await bench.repo.create_branch("s2", bench.root)
    return await _committed_on(bench, "s2", bench.root, delta, gain, foundation=foundation)


async def _committed_on(
    bench: Bench,
    branch: str,
    parent: str,
    delta: RecipeDelta,
    gain: float,
    *,
    foundation: bool = False,
    name: str = "d1",
) -> str:
    """Commit ``name``, ``delta`` on ``parent`` of the open ``branch``, that the gate judged ``gain``, a foundation fix
    with ``foundation``, and committed."""

    toolbox, gate = bench.handle(Role.TOOLBOX), bench.handle(Role.GATE)
    commit = await bench.repo.commit(branch, parent, apply(await bench.repo.read_recipe(parent), delta), name)
    test = request(f"r{name}", intent(branch, parent, mechanism=name), delta)
    await toolbox.write_request(test)
    await toolbox.write_result(result(test.request_id))
    judged = judgement(gain, (test.request_id,), foundation_fix=foundation)
    await gate.write_judgement(JudgementWrite(test.request_id, judged, Conclusion.COMMITTED, commit))
    return commit


async def _committed_again(bench: Bench) -> str:
    """A commit of a new branch ``s2`` that makes ``c1``'s change again, committed on the root."""

    return await _committed_elsewhere(bench, RecipeDelta(config=bench.deltas["c1"].config), 5.0)


#: The shapes the head's rows won in the united slot, as ``union_rows`` names them by their key columns.
KEPT_SHAPES = ({"M": "1024", "N": "4096"},)
UNITED = UnitedTable(
    KernelArtifact(KernelKind.GEMM, "linear", "kernel/theirs.csv", "c" * 64),
    KernelArtifact(KernelKind.GEMM, "linear", "kernel/ours.csv", "d" * 64),
    KernelArtifact(KernelKind.GEMM, "linear", "kernel/united.csv", "e" * 64),
    KEPT_SHAPES,
)
UNITED_ROW = {
    "kind": KernelKind.GEMM.value,
    "target": "linear",
    "theirs": "c" * 64,
    "ours": "d" * 64,
    "table": "e" * 64,
    "kept_head_shapes": [dict(shape) for shape in KEPT_SHAPES],
}


class UnitingRepo(GitExperimentRepo):
    """Reports every merge as uniting one kernel slot; a test double for the union a merge makes where a table's
    shapes can be keyed, which needs an aiter install this bench has none of."""

    async def merge(self, candidate: str, onto: str, protected: frozenset[str] = frozenset()) -> RepoMerge:
        return replace(await super().merge(candidate, onto, protected), united_tables=(UNITED,))


async def test_a_merge_that_unites_two_kernel_tables_says_so_in_the_decision_log(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, repo_type=UnitingRepo)

    merged = await _one(bench)
    again = await _committed_again(bench)
    reports = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    assert merged is not None and merged.outcome is MergeOutcome.MERGED
    [skipped] = [report for report in reports if report.candidate == again]
    assert skipped.outcome is MergeOutcome.ALREADY_ON_HEAD
    rows = {entry["detail"]["candidate"]: entry["detail"]["united_tables"] for entry in bench.logged()}
    assert rows[merged.candidate] == [UNITED_ROW]
    assert rows[again] == [UNITED_ROW]


async def test_a_merge_that_leaves_the_head_s_recipe_unchanged_is_skipped_untested(bench: Bench) -> None:
    await _one(bench)
    head = await bench.repo.head(INTEGRATION_BRANCH)
    again = await _committed_again(bench)

    reports = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    [skipped] = [report for report in reports if report.candidate == again]
    assert (skipped.onto, skipped.outcome, skipped.reason) == (head, MergeOutcome.ALREADY_ON_HEAD, ALREADY_ON_HEAD)
    assert skipped.request_id is None
    assert [test.parent_commit for test in bench.merge_tests().values()] == [bench.root, head]
    assert [report.candidate for report in reports] == [again, bench.commits["c2"]]
    [recorded] = [item for item in await bench.handle(Role.OBSERVER).committed() if item.commit_id == again]
    assert recorded.last_merge is not None and recorded.last_merge.outcome is MergeOutcome.ALREADY_ON_HEAD
    [logged] = [entry for entry in bench.logged() if entry["detail"]["candidate"] == again]
    assert (logged["reason"], logged["detail"]["outcome"]) == (ALREADY_ON_HEAD, MergeOutcome.ALREADY_ON_HEAD.value)


#: Another spelling of the option ``c1``'s commit sets, as ``-bs`` is of ``--backend-sampling``.
C1_ALIAS = "-c1"
OPTIONS = OptionInventory("llama-server", "0" * 64, "", (ServerOption((C1_ALIAS, f"{TAG_FLAG}c1"), "", False),))


async def test_a_merge_that_only_respells_an_option_of_the_head_is_skipped_untested(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, options=OPTIONS)
    await _one(bench)
    head = await bench.repo.head(INTEGRATION_BRANCH)
    respelled = ConfigDelta(server_args=f"{ARGS['c1']} {C1_ALIAS}")
    again = await _committed_elsewhere(bench, RecipeDelta(config=respelled), 5.0)

    reports = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    [skipped] = [report for report in reports if report.candidate == again]
    assert (skipped.onto, skipped.outcome, skipped.request_id) == (head, MergeOutcome.ALREADY_ON_HEAD, None)
    assert [test.parent_commit for test in bench.merge_tests().values()] == [bench.root, head]


async def test_a_commit_already_on_the_head_is_not_tried_again_when_the_head_moves(bench: Bench) -> None:
    await _one(bench)
    again = await _committed_again(bench)
    [skipped] = await bench.integrator.integrate_next(1, TICK_SECONDS, ())
    head = await bench.repo.head(INTEGRATION_BRANCH)

    moved = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    assert (skipped.candidate, skipped.outcome) == (again, MergeOutcome.ALREADY_ON_HEAD)
    assert await bench.repo.head(INTEGRATION_BRANCH) != head
    assert again not in {report.candidate for report in moved}
    assert await bench.integrator.integrate_next(2, TICK_SECONDS, ()) == ()


async def test_commits_of_a_stopped_branch_stay_eligible(bench: Bench) -> None:
    scheduler = bench.handle(Role.SCHEDULER)
    await scheduler.record_lineage(LineageEvent(LineageKind.STOP, "s1", reason="judge: no progress"))
    await scheduler.release_branch("s1")

    report = await _one(bench)

    assert report is not None and (report.candidate, report.outcome) == (bench.commits["c1"], MergeOutcome.MERGED)


async def test_a_patch_that_does_not_apply_on_the_head_is_rewritten_before_the_merge_is_tested(
    tmp_path: Path,
) -> None:
    bench = await _bench(tmp_path, conflicting=True)
    bench.completion.fallback = "```json\n" + json.dumps({"patch": RESOLVED_TEXT}) + "\n```"

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.MERGED
    [(system, prompt)] = bench.completion.calls
    assert system == RESOLVER_SYSTEM_PROMPT
    assert prompt.index(CONFLICTING_TEXT) < prompt.index(CANDIDATE_TEXT)
    [test] = bench.merge_tests().values()
    [change] = test.delta.components
    first, rewritten = change.add_patches
    assert first == bench.deltas["c1"].components[0].add_patches[0]
    head = await bench.repo.head(INTEGRATION_BRANCH)
    assert await bench.repo.patch_text(head, rewritten.path) == RESOLVED_TEXT
    assert rewritten in (await bench.repo.read_recipe(head)).component(COMPONENT).patches
    conflicting = bench.deltas["c1"].components[0].add_patches[1]
    written = ResolvedPatch(COMPONENT, conflicting.path, rewritten, RESOLVER_MODEL, PROMPT_VERSION, 1)
    assert (await bench.handle(Role.OBSERVER).snapshot()).resolved_patches == (written,)
    assert report.resolved_patches == (written,)
    [logged] = bench.logged()
    assert logged["detail"]["resolved_patches"] == [
        {"component": COMPONENT, "replaces": conflicting.path, "patch": rewritten.path, "attempts": 1}
    ]


#: What the transport says of a call the gateway ended before the model answered.
GATEWAY_TIMEOUT = "patch_resolve call failed: RuntimeError: HTTP 504 Gateway Timeout"


@pytest.mark.parametrize(
    ("scripted", "named", "loss", "calls"),
    [
        (ScriptedCompletion(fallback=json.dumps({"patch": None})), CONFLICT_UNRESOLVED, ConflictLoss.UNRESOLVED, 1),
        (
            ScriptedCompletion(error=CompletionFailed(GATEWAY_TIMEOUT)),
            RESOLVER_UNREACHED,
            ConflictLoss.RESOLVER_UNREACHED,
            1 + RESOLVER_UNREACHED_RETRIES,
        ),
        (
            ScriptedCompletion(fallback='{"patch": "diff --git a/vllm/x.py', stop_reason=STOPPED_AT_MAX_TOKENS),
            CONFLICT_TRUNCATED,
            ConflictLoss.TRUNCATED,
            1,
        ),
    ],
    ids=["model-declines", "call-fails", "answer-cut-off"],
)
async def test_an_unresolved_patch_conflict_is_skipped_and_recorded(
    tmp_path: Path, scripted: ScriptedCompletion, named: str, loss: ConflictLoss, calls: int
) -> None:
    """A conflict the model declined, one it was never asked about and one whose answer the output cap cut off are
    all skipped, under reasons that tell them apart: a failed call or a cut-off answer says nothing about whether
    the two patches can be combined. Only a call that failed is made again, and only once."""

    bench = await _bench(tmp_path, conflicting=True)
    bench.completion.fallback, bench.completion.error = scripted.fallback, scripted.error
    bench.completion.stop_reason = scripted.stop_reason

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.CONFLICT_SKIPPED
    assert report.reason.startswith(named) and report.request_id is None
    assert report.lost_to is loss and bench.logged()[0]["detail"]["lost_to"] == loss.value
    assert len(bench.completion.calls) == calls
    conflicting = bench.deltas["c1"].components[0].add_patches[1]
    assert conflicting.path in report.reason
    assert await bench.outcome("c1") is MergeOutcome.CONFLICT_SKIPPED
    assert bench.merge_tests() == {}
    following = await _one(bench)
    assert following is not None and following.candidate == bench.commits["c2"]


REBASED = RebasedPatch(COMPONENT, "patch/vllm/0001-x.patch", PatchRef("patch/vllm/0001-x.rebased.patch", "f" * 64))


class RebasingRepo(GitExperimentRepo):
    """Reports every merge as having rebased one patch three ways; a test double for the rebase, which needs a file of
    more lines than the bench's package holds."""

    async def merge(self, candidate: str, onto: str, protected: frozenset[str] = frozenset()) -> RepoMerge:
        return replace(await super().merge(candidate, onto, protected), rebased_patches=(REBASED,))


async def test_a_merge_lost_to_a_conflict_names_the_patches_the_rebase_settled_in_the_merge_log(
    tmp_path: Path,
) -> None:
    bench = await _bench(tmp_path, conflicting=True, repo_type=RebasingRepo)
    bench.completion.fallback = json.dumps({"patch": None})

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.CONFLICT_SKIPPED
    assert report.rebased_patches == (REBASED,) and report.resolved_patches == ()
    [logged] = bench.logged()
    assert logged["detail"]["rebased_patches"] == [{"component": COMPONENT, "path": REBASED.path}]
    assert logged["detail"]["resolved_patches"] == []


#: A patch of the line ``c1``'s patch rewrites as well, so that ``c1``'s patch replaces it where it may.
HEAD_TEXT = _patch_text("x.py", "old", "head")


async def _committed_head_patch(bench: Bench, *, foundation: bool) -> str:
    """Branch ``s2``'s commit of :data:`HEAD_TEXT` on the root, judged +9% and so merged before ``c1``."""

    patch = await bench.repo.store_patch(COMPONENT, HEAD_TEXT)
    pinned = ComponentChange(COMPONENT, UPSTREAM_REF, UPSTREAM_REPO, add_patches=(patch,))
    delta = RecipeDelta(config=ConfigDelta(server_args=f"{TAG_FLAG}head"), components=(pinned,))
    return await _committed_elsewhere(bench, delta, 9.0, foundation=foundation)


async def test_a_patch_a_foundation_fix_brought_is_never_replaced_by_a_later_merge(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, {frozenset({"head"}): {MAIN_POINT: 1040.0}}, tags=("c1",))
    fix = await _committed_head_patch(bench, foundation=True)

    merged, conflicted = await _one(bench), await _one(bench)

    assert merged is not None and (merged.candidate, merged.outcome) == (fix, MergeOutcome.MERGED)
    assert conflicted is not None and conflicted.candidate == bench.commits["c1"]
    assert conflicted.outcome is MergeOutcome.CONFLICT_SKIPPED and conflicted.reason.startswith(CONFLICT_UNRESOLVED)
    assert HEAD_TEXT in bench.completion.calls[0][1]
    head = await bench.repo.read_recipe(await bench.repo.head(INTEGRATION_BRANCH))
    [kept] = head.component(COMPONENT).patches
    assert await bench.repo.patch_text(merged.merged_commit, kept.path) == HEAD_TEXT


async def test_a_merge_that_takes_a_head_patch_out_says_so_in_its_reason_and_the_merge_log(tmp_path: Path) -> None:
    curves = {frozenset({"head"}): {MAIN_POINT: 1040.0}, frozenset({"head", "c1"}): {MAIN_POINT: 1070.0}}
    bench = await _bench(tmp_path, curves, tags=("c1",))
    await _committed_head_patch(bench, foundation=False)

    first, replacing = await _one(bench), await _one(bench)

    assert first is not None and replacing is not None and replacing.candidate == bench.commits["c1"]
    [taken] = (await bench.repo.read_recipe(str(first.merged_commit))).component(COMPONENT).patches
    [by] = bench.deltas["c1"].components[0].add_patches
    assert replacing.outcome is MergeOutcome.MERGED
    assert replacing.replaced_patches == (ReplacedPatch(COMPONENT, (taken.path,), by),)
    swap = f"took out the head's {COMPONENT} patch {taken.path} for the candidate's {by.path}"
    assert replacing.reason == f"improved +2.88% on the integration head; {swap}"
    assert (await bench.repo.read_recipe(str(replacing.merged_commit))).component(COMPONENT).patches == (by,)
    logged = bench.logged()[-1]
    assert logged["reason"] == replacing.reason
    assert logged["detail"]["replaced_patches"] == [{"component": COMPONENT, "removed": [taken.path], "by": by.path}]
    assert bench.logged()[0]["detail"]["replaced_patches"] == []


#: A rewrite of the conflicting patch against a line no stack of the bench holds, so it applies nowhere.
STRAY_TEXT = _patch_text("x.py", "stray", "resolved")


async def test_a_rewrite_that_does_not_apply_is_an_unresolved_conflict_and_spends_no_merge_test(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, conflicting=True)
    bench.completion.fallback = json.dumps({"patch": STRAY_TEXT})

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.CONFLICT_SKIPPED and report.request_id is None
    conflicting = bench.deltas["c1"].components[0].add_patches[1]
    assert report.reason.startswith(CONFLICT_UNRESOLVED)
    assert f"no rewrite of {conflicting.path} applied in {RESOLVER_ATTEMPTS} attempts, the last: " in report.reason
    assert "does not apply" in report.reason
    assert len(bench.completion.calls) == RESOLVER_ATTEMPTS
    assert bench.merge_tests() == {}
    assert await bench.outcome("c1") is MergeOutcome.CONFLICT_SKIPPED


@pytest.mark.parametrize(
    ("first", "quoted"),
    [(json.dumps({"patch": STRAY_TEXT}), "does not apply"), ("no rewrite today", NO_PATCH)],
    ids=["does-not-apply", "no-patch"],
)
async def test_a_rewrite_that_does_not_apply_is_asked_for_again_with_why(
    tmp_path: Path, first: str, quoted: str
) -> None:
    bench = await _bench(tmp_path, conflicting=True)
    bench.completion.replies = [first, json.dumps({"patch": RESOLVED_TEXT})]

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.MERGED
    [written] = (await bench.handle(Role.OBSERVER).snapshot()).resolved_patches
    assert written.attempts == RESOLVER_ATTEMPTS
    (_, asked), (_, again) = bench.completion.calls
    assert again.startswith(asked)
    feedback = again.removeprefix(asked)
    assert feedback.startswith("\n\nYour last rewrite failed to apply: ") and quoted in feedback


@dataclass
class UnreachedFirst(ScriptedCompletion):
    """Fails the first ``unreached`` calls as the gateway timing out, then answers as scripted."""

    unreached: int = 0

    async def __call__(self, system: str, user: str) -> CompletionReply:
        if self.unreached:
            self.unreached -= 1
            self.calls.append((system, user))
            raise CompletionFailed(GATEWAY_TIMEOUT)
        return await super().__call__(system, user)


async def test_a_resolver_call_that_failed_is_made_again_and_counts_as_no_answer(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, conflicting=True, completion_type=UnreachedFirst)
    assert isinstance(bench.completion, UnreachedFirst)
    bench.completion.unreached = RESOLVER_UNREACHED_RETRIES
    bench.completion.replies = [json.dumps({"patch": STRAY_TEXT}), json.dumps({"patch": RESOLVED_TEXT})]

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.MERGED
    [written] = (await bench.handle(Role.OBSERVER).snapshot()).resolved_patches
    assert written.attempts == RESOLVER_ATTEMPTS
    asked = [user for _, user in bench.completion.calls]
    assert len(asked) == RESOLVER_UNREACHED_RETRIES + RESOLVER_ATTEMPTS
    assert len(set(asked[: RESOLVER_UNREACHED_RETRIES + 1])) == 1


async def test_a_merge_the_recipe_contract_refuses_is_skipped_and_the_round_goes_on(tmp_path: Path) -> None:
    """``c2`` carries ``c1``'s change of the base image and is refused with it; ``c2``'s change made again on a branch
    of its own is merged."""

    bench = await _bench(tmp_path, invalid=True)
    apart = await _committed_elsewhere(bench, bench.deltas["c2"], 1.0)

    reports = await bench.integrator.integrate_next(3, TICK_SECONDS, ())

    assert [(r.candidate, r.outcome) for r in reports] == [
        (bench.commits["c1"], MergeOutcome.CONFLICT_SKIPPED),
        (bench.commits["c2"], MergeOutcome.CONFLICT_SKIPPED),
        (apart, MergeOutcome.MERGED),
    ]
    assert all("does not combine" in r.reason and "base image" in r.reason for r in reports[:2])
    assert await bench.outcome("c1") is MergeOutcome.CONFLICT_SKIPPED


async def _commit_moving_the_component(bench: Bench, ref: str) -> str:
    """Branch ``s2`` starts from the root and commits ``c3``, a server argument whose recipe labels ``vllm`` with the
    upstream commit ``ref`` instead of the one the root recorded."""

    scheduler, toolbox, gate = (bench.handle(role) for role in (Role.SCHEDULER, Role.TOOLBOX, Role.GATE))
    await scheduler.record_lineage(LineageEvent(LineageKind.OPEN, "s2", from_commit=bench.root, reason="second batch"))
    await bench.repo.create_branch("s2", bench.root)
    config = ConfigDelta(server_args=f"--max-num-batched-tokens 2048 {TAG_FLAG}c3")
    change = RecipeDelta(config, components=(ComponentChange(COMPONENT, ref, UPSTREAM_REPO),))
    commit = await bench.repo.commit("s2", bench.root, apply(await bench.repo.read_recipe(bench.root), change), "c3")
    test = request("rc3", intent("s2", bench.root, mechanism="c3"), change)
    await toolbox.write_request(test)
    await toolbox.write_result(result(test.request_id))
    await gate.write_judgement(
        JudgementWrite(test.request_id, judgement(1.0, (test.request_id,)), Conclusion.COMMITTED, commit)
    )
    return commit


async def test_a_candidate_naming_another_upstream_commit_is_merged_and_the_head_keeps_its_pin(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1", "c2", "c3"}): {MAIN_POINT: 1080.0}})
    for _ in range(2):
        await _one(bench)
    head = await bench.repo.head(INTEGRATION_BRANCH)
    ref = "b" * 40
    moved = await _commit_moving_the_component(bench, ref)

    report = await _one(bench)

    assert report is not None and (report.candidate, report.onto, report.outcome) == (
        moved,
        head,
        MergeOutcome.MERGED,
    )
    assert report.request_id is not None and "does not combine" not in report.reason
    tested_refs = {change.upstream_ref for test in bench.merge_tests().values() for change in test.delta.components}
    assert ref not in tested_refs
    assert await bench.handle(Role.OBSERVER).search(f"both sides moved {COMPONENT}") == ()
    [logged] = [row for row in bench.logged() if row["detail"]["candidate"] == moved]
    assert (logged["kind"], logged["branch"]) == (DecisionKind.MERGE.value, INTEGRATION_BRANCH)
    assert logged["detail"]["outcome"] == MergeOutcome.MERGED.value
    pinned = (await bench.repo.read_recipe(await bench.repo.head(INTEGRATION_BRANCH))).component(COMPONENT)
    assert pinned is not None and pinned.upstream_ref == UPSTREAM_REF


async def test_a_merge_test_the_toolbox_refuses_is_skipped_and_the_round_goes_on(bench: Bench) -> None:
    """``c2``'s merge carries ``c1`` and is refused with it; ``c2``'s change made again on a branch of its own is
    merged."""

    bench.refuse("c1")
    apart = await _committed_elsewhere(bench, bench.deltas["c2"], 1.0)

    reports = await bench.integrator.integrate_next(3, TICK_SECONDS, ())

    assert [(r.candidate, r.outcome) for r in reports] == [
        (bench.commits["c1"], MergeOutcome.CONFLICT_SKIPPED),
        (bench.commits["c2"], MergeOutcome.CONFLICT_SKIPPED),
        (apart, MergeOutcome.MERGED),
    ]
    assert all("base_image_mismatch" in r.reason and r.request_id is None for r in reports[:2])
    assert bench.completion.calls == []
    assert await bench.outcome("c1") is MergeOutcome.CONFLICT_SKIPPED


async def test_a_merge_test_that_measures_nothing_writes_nothing_to_the_integration_branch(bench: Bench) -> None:
    bench.toolbox.script(lambda test: test.purpose is Purpose.INTEGRATION, [Fate.MEASUREMENT])

    report = await _one(bench)

    assert report is not None and report.outcome is MergeOutcome.PENDING and report.request_id
    assert "measurement_failed" in report.reason
    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root
    assert await bench.outcome("c1") is MergeOutcome.PENDING


async def test_nothing_to_integrate_once_every_commit_is_merged(bench: Bench) -> None:
    merged = [await _one(bench) for _ in range(2)]

    assert [report.outcome for report in merged if report is not None] == [MergeOutcome.MERGED] * 2
    assert await _one(bench) is None
    assert len(bench.logged()) == 2


def _leading(branch: str, head: str) -> tuple[StrandedLead, ...]:
    """``branch`` stranded at ``head``, 10% ahead of integration over a 1% bar; the integrator reads only those two."""

    return (StrandedLead(branch, True, head, GRADED_OUTPUT, 1100.0, 1000.0, 10.0, 1.0, ()),)


async def test_a_stranded_lead_s_head_is_adopted_first_and_lands_what_its_branch_holds(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1"}): {MAIN_POINT: 1005.0}})
    refused = await _one(bench)
    c1, c2 = bench.commits["c1"], bench.commits["c2"]

    [adopted] = await bench.integrator.integrate_next(2, TICK_SECONDS, _leading("s1", c2))

    assert refused is not None and (refused.candidate, refused.outcome) == (c1, MergeOutcome.NOT_STACKABLE)
    assert (adopted.candidate, adopted.onto, adopted.adopts) == (c2, bench.root, "s1")
    assert adopted.outcome is MergeOutcome.MERGED and not adopted.foundation_fix
    assert adopted.reason.startswith(f"{ADOPTING_LEAD.format('s1')}: improved ")
    assert set(bench.merge_tests()) == {str(refused.request_id), str(adopted.request_id)}
    assert await bench.repo.read_recipe(str(adopted.merged_commit)) == await bench.repo.read_recipe(c2)
    merged = {item.commit_id: item.merged_into for item in await bench.handle(Role.OBSERVER).committed()}
    assert merged == {c1: adopted.merged_commit, c2: adopted.merged_commit}
    assert [(row["reason"], row["detail"]["adopts"]) for row in bench.logged()] == [
        (refused.reason, ""),
        (adopted.reason, "s1"),
    ]


async def test_a_lead_adoption_that_may_merge_goes_before_a_candidate_that_gains_more_on_the_head(
    tmp_path: Path,
) -> None:
    bench = await _bench(tmp_path, HEAD_GAINS, tags=("c1",))
    c1, c2 = bench.commits["c1"], await _committed_elsewhere(bench, _change("c2"), 2.0)

    reports = await bench.integrator.integrate_next(2, TICK_SECONDS, _leading("s1", c1))

    assert [(r.candidate, r.adopts, r.outcome) for r in reports] == [
        (c1, "s1", MergeOutcome.MERGED),
        (c2, "", MergeOutcome.PENDING),
    ]


async def test_a_lead_is_adopted_once_per_integration_head_and_a_skipped_adoption_says_it_is_one(bench: Bench) -> None:
    bench.refuse("c2")
    c1, c2 = bench.commits["c1"], bench.commits["c2"]

    [skipped] = await bench.integrator.integrate_next(1, TICK_SECONDS, _leading("s1", c2))
    [following] = await bench.integrator.integrate_next(1, TICK_SECONDS, _leading("s1", c2))

    adopting = f"{ADOPTING_LEAD.format('s1')}: "
    assert (skipped.candidate, skipped.outcome) == (c2, MergeOutcome.CONFLICT_SKIPPED)
    assert skipped.reason.startswith(f"{adopting}the toolbox refused the merge test: ")
    [recorded] = [item for item in await bench.handle(Role.OBSERVER).committed() if item.commit_id == c2]
    assert recorded.last_merge is not None and recorded.last_merge.reason == skipped.reason
    assert (following.candidate, following.adopts, following.outcome) == (c1, "", MergeOutcome.MERGED)


async def test_a_lead_whose_head_was_already_tried_on_this_head_is_not_adopted(tmp_path: Path) -> None:
    """Adopting it would test the same merge on the same head again, which differs only by noise."""

    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1"}): {MAIN_POINT: 1005.0}})
    refused = await _one(bench)
    c1 = bench.commits["c1"]

    reports = await bench.integrator.integrate_next(1, TICK_SECONDS, _leading("s1", c1))

    assert refused is not None and (refused.candidate, refused.outcome) == (c1, MergeOutcome.NOT_STACKABLE)
    assert all(not report.adopts and report.candidate != c1 for report in reports)
    assert len(bench.merge_tests()) == 1 + len(reports)


async def test_a_lead_adoption_is_never_judged_as_a_foundation_fix(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, {frozenset({"c1"}): {MAIN_POINT: 950.0}}, foundation="c1", tags=("c1",))

    [adopted] = await bench.integrator.integrate_next(1, TICK_SECONDS, _leading("s1", bench.commits["c1"]))

    assert adopted.outcome is MergeOutcome.NOT_STACKABLE and not adopted.foundation_fix
    assert adopted.reason.startswith(f"{ADOPTING_LEAD.format('s1')}: regressed ")
    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root


async def _cancel(task: asyncio.Task[object]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_merge_cancelled_during_its_test_is_abandoned_and_its_test_withdrawn(bench: Bench) -> None:
    bench.toolbox.executor.gate.clear()
    merging = asyncio.ensure_future(bench.integrator.integrate_next(1, TICK_SECONDS, ()))
    await _until(lambda: bool(bench.merge_tests()))

    await _cancel(merging)
    await bench.integrator.abandon()

    [request_id] = bench.merge_tests()
    assert bench.toolbox.withdrawn.keys() == {request_id}
    assert (await bench.handle(Role.OBSERVER).record(request_id)).withdrawn_at is not None
    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root


async def test_a_merge_cancelled_while_it_is_retested_is_abandoned_and_its_retest_withdrawn(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, toolbox_type=HeldRetests)
    held = bench.toolbox
    assert isinstance(held, HeldRetests)
    merging = asyncio.ensure_future(bench.integrator.integrate_next(1, TICK_SECONDS, ()))
    await held.confirming.wait()

    await _cancel(merging)
    await bench.integrator.abandon()

    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root
    [retest] = [rid for rid, test in held.requests.items() if test.purpose is Purpose.CONFIRM]
    assert held.withdrawn.keys() == {retest}


async def test_a_merge_cancelled_while_committing_is_still_recorded_and_logged(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, repo_type=HeldRepo)
    repo = bench.repo
    assert isinstance(repo, HeldRepo)
    repo.committing, repo.released = asyncio.Event(), asyncio.Event()
    merging = asyncio.ensure_future(bench.integrator.integrate_next(1, TICK_SECONDS, ()))
    await repo.committing.wait()

    await _cancel(merging)
    abandoning = asyncio.ensure_future(bench.integrator.abandon())
    repo.released.set()
    await abandoning

    [request_id] = bench.merge_tests()
    record = await bench.handle(Role.OBSERVER).record(request_id)
    assert (record.conclusion, record.commit_id) == (Conclusion.MERGED, await repo.head(INTEGRATION_BRANCH))
    assert bench.toolbox.withdrawn == {}
    [logged] = bench.logged()
    assert (logged["detail"]["outcome"], logged["detail"]["merged_commit"]) == ("merged", record.commit_id)


def _hold(bench: Bench, monkeypatch: pytest.MonkeyPatch, held: Callable[[TestRequest], bool]) -> asyncio.Event:
    """The tests ``held`` picks do not end until the event returned is set; every other test runs as it does."""

    run, released = bench.toolbox.executor.run, asyncio.Event()

    async def gated(job: TestJob) -> TestResult:
        if held(job.request):
            await released.wait()
        return await run(job)

    monkeypatch.setattr(bench.toolbox.executor, "run", gated)
    return released


def _carries_c2(test: TestRequest) -> bool:
    return f"{TAG_FLAG}c2" in test.delta.config.server_args


def _carries(tag: str) -> Callable[[TestRequest], bool]:
    return lambda test: f"{TAG_FLAG}{tag}" in test.delta.config.server_args


async def test_a_cancelled_round_merges_what_the_regression_set_passed_on_and_logs_a_larger_gain_it_did_not_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``c1`` and ``c2`` ended and may merge while ``n1`` is still tested. The regression set ran on ``c1``, the first
    to end; ``c2`` gained more, but nothing runs its regression set once the round is cancelled."""

    bench = await _bench(tmp_path, HEAD_GAINS, tags=("c1",))
    c1, c2 = bench.commits["c1"], await _committed_elsewhere(bench, _change("c2"), 2.0)
    await _committed_alone(bench, "n1", tagged("n1"))
    _hold(bench, monkeypatch, _carries("n1"))
    merging = asyncio.ensure_future(bench.integrator.integrate_next(3, TICK_SECONDS, ()))
    await _until(lambda: len(_confirms(bench)) == 2 and all(done in bench.toolbox.results for done in _confirms(bench)))
    await asyncio.sleep(20 * POLL_SECONDS)

    await _cancel(merging)
    await bench.integrator.abandon()

    merged = {item.commit_id: item.merged_into for item in await bench.handle(Role.OBSERVER).committed()}
    assert merged[c1] == await bench.repo.head(INTEGRATION_BRANCH) != bench.root and merged[c2] is None
    assert [sources for _, _, sources in bench.regression.calls] == [(c1,)]
    not_checked = f"{NOT_CHECKED_AT_CANCEL}; judged improved +4.00% on the integration head"
    assert [(entry["detail"]["candidate"], entry["detail"]["outcome"]) for entry in bench.logged()] == [
        (c2, "pending"),
        (c1, "merged"),
    ]
    assert bench.logged()[0]["reason"] == not_checked


async def test_a_round_cancelled_after_an_earlier_round_merged_still_merges_the_candidate_it_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = await _bench(tmp_path, HEAD_GAINS, tags=("c1",))
    c2 = await _committed_elsewhere(bench, _change("c2"), 2.0)
    await _committed_alone(bench, "n1", tagged("n1"))
    earlier = await _one(bench)
    assert earlier is not None and earlier.outcome is MergeOutcome.MERGED
    _hold(bench, monkeypatch, _carries("n1"))
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))
    await asyncio.wait_for(_until(lambda: len(bench.regression.calls) == 2), WAIT_SECONDS)

    await _cancel(merging)
    await bench.integrator.abandon()

    merged = {item.commit_id: item.merged_into for item in await bench.handle(Role.OBSERVER).committed()}
    assert merged[c2] == await bench.repo.head(INTEGRATION_BRANCH) != earlier.merged_commit


async def test_a_round_cancelled_while_committing_supersedes_the_candidate_it_held_and_merges_only_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The regression set passed on ``c1`` as its test ended; ``c2`` gained more and is being committed when the
    round is cancelled, so ``c1`` must not be merged onto the same head as well."""

    bench = await _bench(tmp_path, HEAD_GAINS, tags=("c1",), repo_type=HeldRepo)
    repo = bench.repo
    assert isinstance(repo, HeldRepo)
    repo.committing, repo.released = asyncio.Event(), asyncio.Event()
    c1, c2 = bench.commits["c1"], await _committed_elsewhere(bench, _change("c2"), 2.0)
    tested = _hold(bench, monkeypatch, _carries_c2)
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))
    await asyncio.wait_for(_until(lambda: bool(bench.regression.calls)), WAIT_SECONDS)
    tested.set()
    await repo.committing.wait()

    await asyncio.wait_for(_cancel(merging), WAIT_SECONDS)
    abandoning = asyncio.ensure_future(bench.integrator.abandon())
    repo.released.set()
    await abandoning

    merged = {item.commit_id: item.merged_into for item in await bench.handle(Role.OBSERVER).committed()}
    assert merged == {c1: None, c2: await repo.head(INTEGRATION_BRANCH)}
    assert [
        (entry["detail"]["candidate"], entry["detail"]["outcome"], entry["reason"]) for entry in bench.logged()
    ] == [
        (c1, "pending", SUPERSEDED),
        (c2, "merged", "improved +4.00% on the integration head"),
    ]


async def test_a_cancelled_round_logs_a_merge_that_may_merge_and_still_waited_for_a_test_started_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = await _bench(tmp_path, HEAD_GAINS, tags=("c1",))
    c2 = await _committed_elsewhere(bench, _change("c2"), 2.0)
    _hold(bench, monkeypatch, _carries("c1"))
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))
    await _until(lambda: any(confirm in bench.toolbox.results for confirm in _confirms(bench)))
    await asyncio.sleep(20 * POLL_SECONDS)

    await _cancel(merging)
    await bench.integrator.abandon()

    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root and bench.regression.calls == []
    [logged] = bench.logged()
    assert (logged["detail"]["candidate"], logged["detail"]["outcome"]) == (c2, "pending")
    assert logged["reason"].startswith(NOT_CHECKED_AT_CANCEL)


async def test_a_held_candidate_the_regression_set_fails_is_reported_as_its_test_ends_and_the_round_merges_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = await _bench(tmp_path, HEAD_GAINS, tags=("c1",))
    c1, c2 = bench.commits["c1"], await _committed_elsewhere(bench, _change("c2"), 2.0)

    async def fails_c1(
        base_commit: str, candidate_delta: RecipeDelta, *, sources: tuple[str, ...]
    ) -> RegressionOutcome:
        return RegressionOutcome(sources != (c1,), "case kv-overflow reproduced" if sources == (c1,) else "")

    monkeypatch.setattr(bench.regression, "check", fails_c1)
    released = _hold(bench, monkeypatch, _carries_c2)
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))
    await asyncio.wait_for(_until(bench.decisions.exists), WAIT_SECONDS)

    [failed] = bench.logged()
    assert (failed["detail"]["candidate"], failed["reason"]) == (
        c1,
        "the regression set failed: case kv-overflow reproduced",
    )
    released.set()
    reports = await merging

    assert [(r.candidate, r.outcome) for r in reports] == [(c1, MergeOutcome.PENDING), (c2, MergeOutcome.MERGED)]


async def test_a_merge_test_without_a_confirm_is_taken_back_when_the_rounds_end_and_no_other_starts(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    released = _hold(bench, monkeypatch, lambda test: test.purpose is Purpose.CONFIRM or _carries_c2(test))
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))
    await _until(lambda: len(bench.merge_tests()) == 2 and bool(_confirms(bench)))

    finishing = asyncio.ensure_future(bench.integrator.finish_round())
    await _until(lambda: bool(bench.toolbox.withdrawn))
    [unconfirmed] = [request_id for request_id, test in bench.merge_tests().items() if _carries_c2(test)]
    assert bench.toolbox.withdrawn.keys() == {unconfirmed} and not finishing.done()
    released.set()
    await asyncio.wait_for(finishing, WAIT_SECONDS)
    reports = await merging

    assert [(report.candidate, report.outcome) for report in reports] == [(bench.commits["c1"], MergeOutcome.MERGED)]
    assert await bench.integrator.integrate_next(2, TICK_SECONDS, ()) == ()
    assert len(bench.merge_tests()) == 2 and bench.toolbox.withdrawn.keys() == {unconfirmed}


async def test_a_round_with_no_merge_waiting_for_its_confirm_is_over_as_soon_as_the_rounds_end(bench: Bench) -> None:
    bench.toolbox.executor.gate.clear()
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))
    await _until(lambda: len(bench.merge_tests()) == 2)

    await asyncio.wait_for(bench.integrator.finish_round(), WAIT_SECONDS)

    assert await merging == ()
    assert bench.toolbox.withdrawn.keys() == set(bench.merge_tests())
    assert await bench.repo.head(INTEGRATION_BRANCH) == bench.root and not bench.decisions.exists()


async def test_a_merge_confirmed_after_the_rounds_ended_waits_for_the_other_confirm_and_the_larger_gain_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = await _bench(tmp_path, HEAD_GAINS, tags=("c1",))
    c1, c2 = bench.commits["c1"], await _committed_elsewhere(bench, _change("c2"), 2.0)
    released = _hold(bench, monkeypatch, lambda test: test.purpose is Purpose.CONFIRM and _carries_c2(test))
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))
    await _until(lambda: len(_confirms(bench)) == 2)

    finishing = asyncio.ensure_future(bench.integrator.finish_round())
    await asyncio.wait_for(_until(lambda: bool(bench.regression.calls)), WAIT_SECONDS)
    await asyncio.sleep(20 * POLL_SECONDS)
    assert not finishing.done() and await bench.repo.head(INTEGRATION_BRANCH) == bench.root
    released.set()
    await asyncio.wait_for(finishing, WAIT_SECONDS)
    reports = await merging

    assert [(r.candidate, r.outcome) for r in reports] == [(c2, MergeOutcome.MERGED), (c1, MergeOutcome.PENDING)]
    assert not bench.toolbox.withdrawn


async def test_a_commit_found_while_the_rounds_end_gets_no_merge_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rounds end, and take the round's one test back, while the round looks for a commit to fill its free slot."""

    bench = await _bench(tmp_path, tags=("c1",))
    bench.toolbox.executor.gate.clear()
    offered_on, finishing = Candidates.offered_on, []

    async def ending_meanwhile(self: Candidates, head: str) -> tuple[CommittedCommit, ...]:
        offered = await offered_on(self, head)
        if any(commit.commit_id != bench.commits["c1"] for commit in offered) and not finishing:
            finishing.append(asyncio.ensure_future(bench.integrator.finish_round()))
            await _until(lambda: bool(bench.toolbox.withdrawn))
        return offered

    monkeypatch.setattr(Candidates, "offered_on", ending_meanwhile)
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))
    await _until(lambda: len(bench.merge_tests()) == 1)
    await _committed_elsewhere(bench, _change("c2"), 2.0)

    assert await asyncio.wait_for(merging, WAIT_SECONDS) == ()
    await asyncio.wait_for(finishing[0], WAIT_SECONDS)
    assert len(bench.merge_tests()) == 1


class _HeadProfile(QuietEvents):
    """The session's events with a profile of the integration head: stopping it takes its PROFILE test back."""

    def __init__(self, profiler: IntegrationProfiler) -> None:
        self._profiler = profiler

    async def stop_profiling(self) -> None:
        await self._profiler.stop()


async def test_a_merge_whose_confirm_waits_behind_the_head_s_profile_when_explore_ends_still_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The head's profile, queued while the merge test ran, starts as that test ends, before the gate asks for the
    confirm, and no test starts beside a running profile. EXPLORE takes the profile back before it gives the confirm
    its time, so the confirm runs in that time and the merge lands."""

    bench = await _bench(tmp_path / "bench", tags=("c1",))
    loop = doubled_loop(tmp_path / "loop")
    session_tests = SessionTests(bench.toolbox, loop.time.clock)
    profiler = IntegrationProfiler(bench.toolbox, session_tests, bench.handle(Role.OBSERVER), loop.time.clock)
    loop.explorer._integrator = bench.integrator  # type: ignore[assignment]
    loop.explorer._events = _HeadProfile(profiler)  # type: ignore[assignment]
    merge_test_ends = _hold(bench, monkeypatch, lambda test: test.purpose is Purpose.INTEGRATION)
    _hold(bench, monkeypatch, lambda test: test.kind is TestKind.PROFILE)
    run = bench.toolbox.executor.run

    async def on_a_clock_that_stands(job: TestJob) -> TestResult:
        """The bench's round works in real time, which the virtual clock cannot see: the clock stands from the
        confirm's start, so what the round does with it takes no clock time."""

        if job.request.purpose is Purpose.CONFIRM:
            loop.time.hold()
        return await run(job)

    monkeypatch.setattr(bench.toolbox.executor, "run", on_a_clock_that_stands)
    window = ExploreWindow(
        bench.root, bench.root, NOW + EXPLORE_TICK_SECONDS, NOW + 3600.0, 600.0, math.inf, math.inf, (), ()
    )
    loop.time.hold()
    exploring = asyncio.ensure_future(loop.explorer.run(window))
    await _until(lambda: bool(bench.merge_tests()))
    profiler.start(bench.root, bench.root)
    await _until(lambda: any(test.kind is TestKind.PROFILE for test in bench.toolbox.requests.values()))
    merge_test_ends.set()
    await _until(lambda: bool(_confirms(bench)))
    assert profiler.running and not bench.toolbox.results.keys() & _confirms(bench).keys()
    loop.time.release()

    await asyncio.wait_for(exploring, WAIT_SECONDS)

    assert await bench.outcome("c1") is MergeOutcome.MERGED, "the confirm ran in the time EXPLORE gave it"
    assert await bench.repo.head(INTEGRATION_BRANCH) != bench.root


#: ``d1`` and ``e1``, each made on a branch of its own off the root, gain 2% and 1% on it, and 4% together.
BUNDLED: Curves = {
    **CURVES,
    frozenset({"d1"}): {MAIN_POINT: 1020.0},
    frozenset({"e1"}): {MAIN_POINT: 1010.0},
    frozenset({"d1", "e1"}): {MAIN_POINT: 1040.0},
    frozenset({"c1", "d1"}): {MAIN_POINT: 1050.0},
    frozenset({"c1", "d1", "e1"}): {MAIN_POINT: 1060.0},
}


async def _committed_off_root(bench: Bench, branch: str, tag: str, gain: float) -> str:
    """Commit ``tag``'s change on a new ``branch`` off the root, judged ``gain`` and committed."""

    scheduler = bench.handle(Role.SCHEDULER)
    await scheduler.record_lineage(LineageEvent(LineageKind.OPEN, branch, from_commit=bench.root, reason="refill"))
    await bench.repo.create_branch(branch, bench.root)
    return await _committed_on(bench, branch, bench.root, tagged(tag), gain, name=tag)


async def _merged_into(bench: Bench, commit: str) -> str | None:
    committed = await bench.handle(Role.OBSERVER).committed()
    return next(item.merged_into for item in committed if item.commit_id == commit)


def test_only_an_agentx_workload_bundles_its_merges() -> None:
    agentx = Workload("org/model", "sglang", 4, 10, "fp4", "mi355x", None)
    inferencex = replace(agentx, inferencex=InferenceXShape(1024, 1024))

    assert agentx.bundles_merges and not inferencex.bundles_merges


def test_an_inferencex_integration_branch_opens_at_two_tests_at_once_and_an_agentx_one_at_one() -> None:
    agentx = Workload("org/model", "sglang", 4, 10, "fp4", "mi355x", None)
    inferencex = replace(agentx, inferencex=InferenceXShape(1024, 1024))

    assert (inferencex.integration_k, agentx.integration_k) == (2, 1)


async def test_a_bundle_that_improves_lands_as_one_commit_of_every_member_after_one_merge_test(
    tmp_path: Path,
) -> None:
    bench = await _bench(tmp_path, BUNDLED, tags=("c1",), bundles=True)
    d1 = await _committed_off_root(bench, "s2", "d1", 2.0)
    c1 = bench.commits["c1"]

    [report] = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    head = await bench.repo.head(INTEGRATION_BRANCH)
    assert (report.candidate, report.members, report.outcome) == (c1, (c1, d1), MergeOutcome.MERGED)
    assert (report.onto, report.merged_commit, report.gain_pct) == (bench.root, head, pytest.approx(5.0))
    [test] = bench.merge_tests().values()
    assert recipe_tags(apply(await bench.repo.read_recipe(bench.root), test.delta)) == {"c1", "d1"}
    assert bench.regression.calls == [(bench.root, test.delta, (c1, d1))]
    assert [await _merged_into(bench, commit) for commit in (c1, d1)] == [head, head]
    assert recipe_tags(await bench.repo.read_recipe(head)) == {"c1", "d1"}
    [logged] = bench.logged()
    assert (logged["detail"]["members"], logged["detail"]["merged_commit"]) == ([c1, d1], head)
    assert logged["reason"].startswith(BUNDLING.format(f"{c1}, {d1}"))
    assert await bench.integrator.integrate_next(2, TICK_SECONDS, ()) == ()


async def test_a_bundle_that_does_not_improve_falls_back_to_one_merge_test_per_member(tmp_path: Path) -> None:
    bench = await _bench(
        tmp_path, {**BUNDLED, frozenset({"c1", "d1"}): {MAIN_POINT: 1005.0}}, tags=("c1",), bundles=True
    )
    d1 = await _committed_off_root(bench, "s2", "d1", 2.0)
    c1 = bench.commits["c1"]

    [bundle] = await bench.integrator.integrate_next(2, TICK_SECONDS, ())
    singles = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    assert (bundle.members, bundle.outcome, bundle.merged_commit) == ((c1, d1), MergeOutcome.NOT_STACKABLE, None)
    assert [sources for _, _, sources in bench.regression.calls] == [(c1,)]
    merged = await bench.repo.head(INTEGRATION_BRANCH)
    assert [(r.candidate, r.members, r.onto, r.outcome) for r in singles] == [
        (c1, (), bench.root, MergeOutcome.MERGED),
        (d1, (), bench.root, MergeOutcome.PENDING),
    ]
    assert singles[0].merged_commit == merged and singles[1].reason == SUPERSEDED
    assert await _merged_into(bench, c1) == merged and await _merged_into(bench, d1) is None
    assert len(bench.merge_tests()) == 3
    assert [row["detail"]["members"] for row in bench.logged()] == [[c1, d1], [], []]


async def test_the_members_of_a_bundle_that_did_not_improve_are_not_bundled_again_when_their_own_tests_are_cut(
    tmp_path: Path,
) -> None:
    """The bundle's verdict on the head answers nothing about ``c1`` or ``d1`` alone, which their own tests were to
    answer; a second test of the same bundle there would differ from the first by noise alone."""

    curves = {**BUNDLED, frozenset({"c1", "d1"}): {MAIN_POINT: 1005.0}}
    bench = await _bench(tmp_path, curves, tags=("c1",), bundles=True)
    c1, d1 = bench.commits["c1"], await _committed_off_root(bench, "s2", "d1", 2.0)
    [bundle] = await bench.integrator.integrate_next(2, TICK_SECONDS, ())
    assert (bundle.members, bundle.outcome) == ((c1, d1), MergeOutcome.NOT_STACKABLE)
    assert await _cut(bench, 2) == [c1, d1]

    bench.integrator = bench.next_run()
    alone = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    assert [(report.candidate, report.members, report.onto) for report in alone] == [
        (c1, (), bench.root),
        (d1, (), bench.root),
    ]
    assert alone[0].outcome is MergeOutcome.MERGED and alone[1].reason == SUPERSEDED


async def test_a_commit_bundled_with_one_built_on_it_is_offered_again_as_well_when_the_bundle_s_test_is_cut(
    tmp_path: Path,
) -> None:
    """The bundle's test was made for ``c1`` as much as for ``c2``, which is built on it. The two regress together, and
    ``c1`` gains alone: a run that carried on with ``c2`` only would find ``c1`` not stackable with it."""

    bench = await _bench(tmp_path, {**CURVES, frozenset({"c1", "c2"}): {MAIN_POINT: 950.0}}, bundles=True)
    c1, c2 = bench.commits["c1"], bench.commits["c2"]
    assert await _cut(bench, 1) == [c1]

    bench.integrator = bench.next_run()
    bundle, alone = await _one(bench), await _one(bench)

    assert bundle is not None and (bundle.members, bundle.outcome) == ((c1, c2), MergeOutcome.NOT_STACKABLE)
    assert alone is not None and (alone.candidate, alone.outcome) == (c1, MergeOutcome.MERGED)


async def test_the_members_of_a_bundle_that_did_not_improve_are_each_tested_alone_when_the_run_ends_before_their_own_tests(
    tmp_path: Path,
) -> None:
    """One merge at a time, the run ends during ``c1``'s own test, with ``d1`` and ``e1`` still to come. Only that run
    knew what it owed them. They are not bundled again on the head ``c1`` moved: that is the recipe the bundle tested."""

    curves = {**BUNDLED, frozenset({"c1", "d1", "e1"}): {MAIN_POINT: 1005.0}}
    bench = await _bench(tmp_path, curves, tags=("c1",), bundles=True)
    c1 = bench.commits["c1"]
    d1 = await _committed_off_root(bench, "s2", "d1", 2.0)
    e1 = await _committed_off_root(bench, "s3", "e1", 1.0)
    bundle = await _one(bench)
    assert bundle is not None and (bundle.members, bundle.outcome) == ((c1, d1, e1), MergeOutcome.NOT_STACKABLE)
    assert await _cut(bench, 1) == [c1]

    bench.integrator = bench.next_run()
    rounds = [await _one(bench) for _ in range(4)]

    assert [(report.candidate, report.members, report.outcome) for report in rounds if report is not None] == [
        (c1, (), MergeOutcome.MERGED),
        (d1, (), MergeOutcome.MERGED),
        (e1, (), MergeOutcome.NOT_STACKABLE),
    ]


async def test_a_member_that_does_not_combine_is_left_out_of_the_bundle_and_takes_the_single_path(
    tmp_path: Path,
) -> None:
    """``c1`` moves the base image, which no merge carries: the bundle carries ``d1`` and ``e1``, and ``c1`` is
    tried on its own on the same head, while the bundle's test still runs."""

    bench = await _bench(tmp_path, BUNDLED, tags=("c1",), invalid=True, bundles=True)
    d1 = await _committed_off_root(bench, "s2", "d1", 2.0)
    e1 = await _committed_off_root(bench, "s3", "e1", 1.0)
    bench.toolbox.executor.gate.clear()
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))

    async def skipped() -> None:
        while await bench.outcome("c1") is None:
            await asyncio.sleep(POLL_SECONDS)

    await asyncio.wait_for(skipped(), WAIT_SECONDS)
    bench.toolbox.executor.gate.set()
    single, bundle = await merging

    c1 = bench.commits["c1"]
    assert (bundle.members, bundle.onto, bundle.outcome) == ((d1, e1), bench.root, MergeOutcome.MERGED)
    assert (single.candidate, single.members, single.onto) == (c1, (), bench.root)
    assert single.outcome is MergeOutcome.CONFLICT_SKIPPED and single.reason.startswith("the merge does not combine")
    [test] = bench.merge_tests().values()
    assert recipe_tags(apply(await bench.repo.read_recipe(bench.root), test.delta)) == {"d1", "e1"}


async def test_a_foundation_fix_is_never_bundled(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, BUNDLED, tags=("c1",), foundation="c1", bundles=True)
    d1 = await _committed_off_root(bench, "s2", "d1", 2.0)
    e1 = await _committed_off_root(bench, "s3", "e1", 1.0)

    reports = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    c1 = bench.commits["c1"]
    assert [(report.candidate, report.members) for report in reports] == [(c1, ()), (d1, (d1, e1))]
    assert reports[0].outcome is MergeOutcome.MERGED and reports[0].foundation_fix


async def test_a_bundle_cancelled_while_committing_is_still_recorded_with_every_member(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, BUNDLED, tags=("c1",), repo_type=HeldRepo, bundles=True)
    d1 = await _committed_off_root(bench, "s2", "d1", 2.0)
    repo = bench.repo
    assert isinstance(repo, HeldRepo)
    repo.committing, repo.released = asyncio.Event(), asyncio.Event()
    merging = asyncio.ensure_future(bench.integrator.integrate_next(2, TICK_SECONDS, ()))
    await repo.committing.wait()

    await _cancel(merging)
    abandoning = asyncio.ensure_future(bench.integrator.abandon())
    repo.released.set()
    await abandoning

    head = await repo.head(INTEGRATION_BRANCH)
    [request_id] = bench.merge_tests()
    record = await bench.handle(Role.OBSERVER).record(request_id)
    assert (record.conclusion, record.commit_id) == (Conclusion.MERGED, head)
    assert [await _merged_into(bench, commit) for commit in (bench.commits["c1"], d1)] == [head, head]
    [logged] = bench.logged()
    assert (logged["detail"]["members"], logged["detail"]["merged_commit"]) == ([bench.commits["c1"], d1], head)


async def test_the_members_of_a_bundle_that_failed_are_each_tested_alone_after_the_head_moved(tmp_path: Path) -> None:
    """The foundation fix ``c1`` merges in the round the bundle of ``d1`` and ``e1`` regresses in, so the head moves
    before either member had a test of its own; ``d1``, which gains on its own, is still tested alone and merged."""

    curves = {
        **BUNDLED,
        frozenset({"d1", "e1"}): {MAIN_POINT: 950.0},
        frozenset({"c1", "d1"}): {MAIN_POINT: 1060.0},
    }
    bench = await _bench(tmp_path, curves, tags=("c1",), foundation="c1", bundles=True)
    d1 = await _committed_off_root(bench, "s2", "d1", 2.0)
    e1 = await _committed_off_root(bench, "s3", "e1", 1.0)

    first = await bench.integrator.integrate_next(2, TICK_SECONDS, ())
    later = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    assert [(report.members, report.outcome) for report in first] == [
        ((d1, e1), MergeOutcome.NOT_STACKABLE),
        ((), MergeOutcome.MERGED),
    ]
    moved = first[1].merged_commit
    assert [(report.candidate, report.members, report.onto) for report in later] == [(e1, (), moved), (d1, (), moved)]
    assert later[1].outcome is MergeOutcome.MERGED
    assert await _merged_into(bench, d1) == later[1].merged_commit


async def test_a_superseded_bundle_is_offered_together_again_on_the_new_head(tmp_path: Path) -> None:
    curves = {**BUNDLED, frozenset({"c1", "d1", "e1"}): {MAIN_POINT: 1080.0}}
    bench = await _bench(tmp_path, curves, tags=("c1",), foundation="c1", bundles=True)
    d1 = await _committed_off_root(bench, "s2", "d1", 2.0)
    e1 = await _committed_off_root(bench, "s3", "e1", 1.0)

    first = await bench.integrator.integrate_next(2, TICK_SECONDS, ())
    [again] = await bench.integrator.integrate_next(2, TICK_SECONDS, ())

    assert [(report.members, report.reason) for report in first][1] == (
        (d1, e1),
        f"{BUNDLING.format(f'{d1}, {e1}')}: {SUPERSEDED}",
    )
    assert (again.members, again.onto, again.outcome) == ((d1, e1), first[0].merged_commit, MergeOutcome.MERGED)
