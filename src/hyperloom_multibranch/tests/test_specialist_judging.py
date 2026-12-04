# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import asyncio
import functools
import hashlib
import json
from dataclasses import asdict, replace

import pytest

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.measurement import (
    NOT_REPRODUCED,
    REPRODUCED,
    AttachmentRef,
    JitCacheState,
    Purpose,
    TestKind,
    TestRequest,
    Validity,
)
from hyperloom.contracts.recipe import LaunchConfig, Recipe, RecipeDelta
from hyperloom.measure.compile import LocalBlobStore
from hyperloom_multibranch.contracts.fork import AdmissionStatus
from hyperloom_multibranch.contracts.judgement import ACCURACY_SCORE, AccuracyVerdict, Verdict
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.blackboard.records import LineageEvent, RetractionRef
from hyperloom_multibranch.contracts.blackboard.vocab import (
    INTEGRATION_BRANCH,
    BranchDriver,
    Conclusion,
    LineageKind,
)
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.tests.factories import delta, intent, judgement, request
from hyperloom_multibranch.rulegate.baseline import write_inferencex_baseline
from hyperloom_multibranch.rulegate.gate import RuleGate
from hyperloom_multibranch.rulegate.inferencex import DROPPED_REQUESTS, GAIN_NOT_CONFIRMED
from hyperloom_multibranch.rulegate.critic import CriticVerdict, FixReview
from hyperloom_multibranch.rulegate.fix_case import FIX_CASE_ID, pack_case
from hyperloom_multibranch.rulegate.regression import ReproRunner
from hyperloom_multibranch.rulegate.rules import RETRACTION_ID, InferenceXRule
from hyperloom_multibranch.specialist.fix_check import FixChecking, declares_fix
from hyperloom_multibranch.specialist.judging import NOTICE, BranchJudge, Judging
from hyperloom.contracts.tests.long_context_checks import long_context_check
from hyperloom_multibranch.tests.fakes import (
    InMemoryRepo,
    RecordingScheduler,
    RecordingVerifier,
    ReproToolbox,
    quick_polls,  # noqa: F401
)
from hyperloom_multibranch.toolbox.tests import fake as fake_toolbox
from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.toolbox.acceptance import AcceptanceSetup
from hyperloom_multibranch.toolbox.tests.fake import FakeToolbox
from hyperloom_multibranch.toolbox.tests.fake_model import Fate, FakeToolboxConfig, NoiseModel

ROOT, BRANCH, CONC = "c0", "s1", 64
RECIPE = Recipe("rocm/vllm@sha256:" + "c" * 64, LaunchConfig(server_args="--max-num-seqs 128"))
QUIET = NoiseModel(node_bias_median=0.0, node_bias_p90=0.0, test_noise_sigma=0.0)
FAST, FAST_TOO, FLAT, WRONG, BROKEN = (delta(f"--max-num-seqs {n}") for n in (256, 384, 136, 512, 1024))
SLOW = delta("--max-num-seqs 64")
EFFECTS = {change.fingerprint(): 0.05 for change in (FAST, FAST_TOO, WRONG)} | {
    FLAT.fingerprint(): 0.005,
    SLOW.fingerprint(): -0.05,
}


def _request(
    branch: str,
    purpose: Purpose,
    change: RecipeDelta | None = None,
    accuracy: bool = True,
    parent: str = ROOT,
    retest_of: str | None = None,
    concurrency: tuple[int, ...] = (),
) -> TestRequest:
    return TestRequest(
        kind=TestKind.TEST,
        purpose=purpose,
        branch_id=branch,
        parent_commit=parent,
        delta=change or RecipeDelta(),
        accuracy=accuracy,
        retest_of=retest_of,
        concurrency=concurrency,
    )


class _Checked(LocalBlackboard):
    """The toolbox's blackboard, every result of which ran the long-context check to the end."""

    async def write_result(self, result):
        return await super().write_result(replace(result, long_context=long_context_check(64, 64)))


class _Session:
    """PRELUDE done and s1 open at the root: the fake toolbox measures, the real gate settles, s1's judge acts."""

    def __init__(self, root, driver=BranchDriver.SPECIALIST, checked=False, board=None, **config):
        self.driver = driver
        toolbox_writer = Writer(Role.TOOLBOX, "toolbox")
        self.toolbox = FakeToolbox(
            FakeToolboxConfig(
                noise=QUIET,
                accuracy_metric=ACCURACY_METRICS[0],
                effects=EFFECTS,
                accuracy_scores={WRONG.fingerprint(): 0.80},
                **config,
            ),
            blackboard=(board or (_Checked if checked else LocalBlackboard))(root, toolbox_writer),
            autorun=False,
        )
        self.scheduler = LocalBlackboard(root, Writer(Role.SCHEDULER, "scheduler"))
        self.gate_blackboard = LocalBlackboard(root, Writer(Role.GATE, "gate"))
        self.runtime = LocalBlackboard(root, Writer(Role.SPECIALIST_RUNTIME, BRANCH, BRANCH))
        self.repo = InMemoryRepo(RECIPE)
        self.verifier = RecordingVerifier()
        self.gate = RuleGate(
            self.gate_blackboard, self.repo, RecordingScheduler(AdmissionStatus.ACCEPTED), self.verifier
        )
        self.fixes: FixChecking | None = None
        self.blobs = LocalBlobStore(root.parent / "judge-blobs")
        self.blobs.put(RETRACTION_DOCUMENT)
        self.judge = self.new_judge()

    def new_judge(self) -> BranchJudge:
        rule = InferenceXRule(self.runtime, CONC)
        return BranchJudge(BRANCH, self.runtime, Judging(self.gate, self.toolbox, rule, self.blobs, self.fixes))

    def check_fixes(self, root, critic: "_Critic", *, parent_reproduces: bool = True) -> AttachmentRef:
        """Check declared fixes with a repro toolbox whose case reproduces on an unchanged commit (when
        ``parent_reproduces``) and runs clean on a changed one; returns the case to attach."""

        def answer(request: TestRequest) -> str:
            unchanged = request.delta == RecipeDelta()
            return REPRODUCED if unchanged and parent_reproduces else NOT_REPRODUCED

        blobs = LocalBlobStore(root / "blobs")
        repro = ReproToolbox(LocalBlackboard(root / "blackboard", Writer(Role.TOOLBOX, "repro")), answer)
        runner = ReproRunner(repro, self.runtime, RecordingVerifier())
        self.fixes = FixChecking(runner, critic, blobs, "qwen3-8b on vllm, TP 1, ISL 1024, OSL 1024, concurrency 64")
        self.judge = self.new_judge()
        sha = blobs.put(pack_case("curl -s $HL_BASE_URL/v1/completions -d @long.json | grep -q nan && exit 1", "nan"))
        return AttachmentRef(FIX_CASE_ID, "dir", sha)

    async def declare(self, change: RecipeDelta, case: AttachmentRef) -> str:
        return await self.toolbox.submit_test(replace(_request(BRANCH, Purpose.EXPLORE, change), attachments=(case,)))

    async def prelude(self) -> None:
        root_event = LineageEvent(LineageKind.ROOT, INTEGRATION_BRANCH, commit_id=ROOT, recipe_digest=RECIPE.digest())
        await self.scheduler.record_lineage(root_event)
        await self.repo.create_branch(BRANCH, ROOT)
        await self.scheduler.record_lineage(
            LineageEvent(LineageKind.OPEN, BRANCH, from_commit=ROOT, driver=self.driver)
        )
        ids = [await self.toolbox.submit_test(_request(INTEGRATION_BRANCH, Purpose.BASELINE)) for _ in range(3)]
        await self.toolbox.drain()
        baselines = [await self.gate_blackboard.record(request_id) for request_id in ids]
        await write_inferencex_baseline(self.gate_blackboard, ROOT, baselines, CONC)

    async def explore(self, change: RecipeDelta) -> str:
        return await self.toolbox.submit_test(_request(BRANCH, Purpose.EXPLORE, change))

    async def step(self) -> None:
        """Measure what is queued, then let the judge act on it."""
        await self.toolbox.drain()
        await self.judge.reconcile()

    def retests(self) -> list[TestRequest]:
        return [request for request in self.toolbox.requests.values() if request.purpose is Purpose.CONFIRM]

    async def notices(self) -> list[str]:
        return [r.entry.content for r in await self.runtime.branch_log(BRANCH) if r.entry.content.startswith(NOTICE)]


@pytest.fixture
async def session(tmp_path):
    session = _Session(tmp_path / "blackboard")
    await session.prelude()
    return session


async def test_a_gain_is_retested_on_another_node_and_lands_on_its_branch(session):
    first = await session.explore(FAST)
    await session.step()
    (retest,) = session.retests()
    first_node = (await session.runtime.record(first)).result.sandbox.node_name
    assert (retest.retest_of, retest.parent_commit, retest.delta, retest.accuracy) == (first, ROOT, FAST, True)
    assert retest.avoid_nodes == (first_node,)

    await session.step()

    record = await session.runtime.record(first)
    assert record.judgement.verdict is Verdict.IMPROVED
    assert set(record.judgement.recorded_value) == {GRADED_OUTPUT, ACCURACY_SCORE}
    assert (record.conclusion, record.commit_id) == (Conclusion.COMMITTED, await session.repo.head(BRANCH))
    assert (await session.runtime.record(retest.request_id)).result.sandbox.node_name != first_node
    (notice,) = await session.notices()
    assert notice.startswith(f"{NOTICE} {first} landed on your branch at +") and f"% over {ROOT};" in notice
    assert notice.endswith(f"; your next candidates go on the new head {record.commit_id}")


async def test_the_retest_carries_the_files_the_candidate_was_measured_with(session):
    attached = (AttachmentRef("tuned-moe-config", "file", "a" * 64),)
    await session.toolbox.submit_test(replace(_request(BRANCH, Purpose.EXPLORE, FAST), attachments=attached))
    await session.step()

    (retest,) = session.retests()
    assert retest.attachments == attached


async def test_a_gain_whose_result_does_not_re_verify_is_not_committed_and_the_specialist_is_told(session):
    first = await session.explore(FAST)
    session.verifier.rejects = frozenset({first})
    await session.step()
    await session.step()
    await session.judge.reconcile()

    record = await session.runtime.record(first)
    assert (record.conclusion, record.commit_id) == (Conclusion.UNVERIFIED, None)
    assert await session.repo.head(BRANCH) == ROOT
    (notice,) = await session.notices()
    assert f"{first} was not committed: a result behind it did not re-verify against its signed bundle" in notice


async def test_a_flat_candidate_is_recorded_without_a_retest(session):
    first = await session.explore(FLAT)
    await session.step()

    record = await session.runtime.record(first)
    assert (record.judgement.verdict, record.conclusion) == (Verdict.FLAT, Conclusion.RECORDED_ONLY)
    assert session.retests() == []
    assert await session.repo.head(BRANCH) == ROOT


async def test_a_gain_whose_retest_fails_as_a_candidate_is_recorded_regressed(session):
    session.toolbox.script(lambda request: request.purpose is Purpose.CONFIRM, [Fate.CANDIDATE] * 4)
    first = await session.explore(FAST)
    await session.step()
    (retest,) = session.retests()
    await session.step()

    record = await session.runtime.record(first)
    assert record.conclusion is Conclusion.RECORDED_ONLY
    assert (record.judgement.verdict, record.judgement.refused_by[-1]) == (Verdict.REGRESSED, "candidate_failed")
    assert record.judgement.request_ids == (first, retest.request_id)
    assert await session.repo.head(BRANCH) == ROOT
    (notice,) = await session.notices()
    assert notice.startswith(f"{NOTICE} the retest of {first} ended candidate_failed")
    assert notice.endswith("recorded as regressed")


async def test_a_gain_whose_retest_failed_to_measure_is_left_unjudged(session):
    session.toolbox.script(lambda request: request.purpose is Purpose.CONFIRM, [Fate.MEASUREMENT])
    first = await session.explore(FAST)
    await session.step()
    await session.step()

    assert (await session.runtime.record(first)).judgement is None
    (notice,) = await session.notices()
    assert notice.endswith("nothing was judged")


async def test_a_candidate_whose_retest_was_refused_stays_unjudged_after_later_results(session):
    refusals = [RequestRejected("the branch has no quota", code="branch_stopped")]
    session.toolbox.reject_if(
        lambda request: refusals.pop() if request.purpose is Purpose.CONFIRM and refusals else None
    )
    first = await session.explore(FAST)
    await session.step()
    await session.explore(FLAT)
    await session.step()
    await session.step()

    assert (await session.runtime.record(first)).judgement is None
    assert session.retests() == []
    assert await session.repo.head(BRANCH) == ROOT
    (notice,) = [notice for notice in await session.notices() if first in notice]
    assert notice.endswith("nothing was judged")


class _CutOff:
    """Cancels the first branch log write whose content holds ``text``, as a stop landing between a gate step and
    its notice does."""

    def __init__(self, session: "_Session", text: str) -> None:
        self.append, self.text, self.fired = session.runtime.append_branch_log, text, False
        session.runtime.append_branch_log = self

    async def __call__(self, entry):
        if not self.fired and self.text in entry.content:
            self.fired = True
            raise asyncio.CancelledError
        return await self.append(entry)


async def test_a_commit_whose_notice_a_stop_cut_off_is_announced_by_the_next_judge(session):
    first = await session.explore(FAST)
    await session.step()
    _CutOff(session, "landed on your branch")
    with pytest.raises(asyncio.CancelledError):
        await session.step()
    assert (await session.runtime.record(first)).conclusion is Conclusion.COMMITTED

    await session.new_judge().reconcile()
    await session.new_judge().reconcile()

    (notice,) = await session.notices()
    assert notice.startswith(f"{NOTICE} {first} landed on your branch at +") and f"% over {ROOT};" in notice
    assert notice.endswith(f"; your next candidates go on the new head {await session.repo.head(BRANCH)}")


async def test_a_fork_whose_notice_a_stop_cut_off_is_announced_by_the_next_judge(session, tmp_path):
    first = await session.declare(SLOW, session.check_fixes(tmp_path, _Critic()))
    _CutOff(session, "goes to a new branch")
    with pytest.raises(asyncio.CancelledError):
        await session.step()
    assert (await session.runtime.record(first)).conclusion is Conclusion.SPLIT_REQUESTED

    await session.new_judge().reconcile()
    await session.new_judge().reconcile()

    asked, forked = await session.notices()
    assert f"{first} fixes a defect of {ROOT}; its fork is asked for" in asked
    assert f"{first} fixes a defect of {ROOT}: it goes to a new branch cut at that commit" in forked


async def test_a_gain_whose_moved_on_notice_a_stop_cut_off_is_announced_by_the_next_judge(session):
    first, second = await session.explore(FAST), await session.explore(FAST_TOO)
    await session.step()
    _CutOff(session, "has moved on")
    with pytest.raises(asyncio.CancelledError):
        await session.step()
    assert (await session.runtime.record(second)).conclusion is Conclusion.RECORDED_ONLY

    await session.new_judge().reconcile()
    await session.new_judge().reconcile()

    assert [notice for notice in await session.notices() if second in notice] == [
        f"{NOTICE} {second} improved on {ROOT}, but the branch has moved on; "
        f"submit it again on the head {await session.repo.head(BRANCH)} as a new test"
    ]


def _refusing_forks(session: "_Session") -> None:
    scheduler = RecordingScheduler(AdmissionStatus.REJECTED)
    session.gate = RuleGate(session.gate_blackboard, session.repo, scheduler, session.verifier)


async def test_a_fix_whose_fork_is_refused_tells_its_specialist_once_though_a_stop_follows_the_refusal(
    session, tmp_path
):
    _refusing_forks(session)
    first = await session.declare(SLOW, session.check_fixes(tmp_path, _Critic()))
    fork = session.gate.fork

    async def stopped_after(*args, **kwargs):
        await fork(*args, **kwargs)
        raise asyncio.CancelledError

    session.gate.fork = stopped_after
    with pytest.raises(asyncio.CancelledError):
        await session.step()
    assert (await session.runtime.record(first)).conclusion is Conclusion.RECORDED_ONLY

    await session.new_judge().reconcile()
    await session.new_judge().reconcile()

    refused = [notice for notice in await session.notices() if f"{first} fixes a defect" in notice]
    assert len(refused) == 1 and "refused" in refused[0] and refused[0].endswith("it is recorded only")


async def test_a_fix_whose_fork_is_refused_is_recorded_only_and_its_specialist_told_once(session, tmp_path):
    _refusing_forks(session)
    first = await session.declare(SLOW, session.check_fixes(tmp_path, _Critic()))
    await session.step()
    await session.new_judge().reconcile()

    assert (await session.runtime.record(first)).conclusion is Conclusion.RECORDED_ONLY
    asked, refused = await session.notices()
    assert asked.startswith(f"rule gate: {first} fixes a defect of {ROOT}; its fork is asked for")
    assert f"{first} fixes a defect of {ROOT}: its fork was refused (" in refused


async def test_a_gain_the_retest_does_not_repeat_is_recorded_only(tmp_path):
    session = _Session(tmp_path / "blackboard", effect_fn=lambda r: 0.05 if r.purpose is Purpose.EXPLORE else 0.0)
    await session.prelude()
    first = await session.explore(FAST)
    await session.step()
    await session.step()

    record = await session.runtime.record(first)
    assert (record.judgement.verdict, record.judgement.refused_by) == (Verdict.FLAT, (GAIN_NOT_CONFIRMED,))
    assert record.conclusion is Conclusion.RECORDED_ONLY


async def test_a_gain_the_accuracy_gate_holds_back_twice_is_held_for_the_specialist_once(session):
    first = await session.explore(WRONG)
    await session.step()
    await session.step()
    await session.new_judge().reconcile()

    record = await session.runtime.record(first)
    assert (record.judgement.verdict, record.conclusion) == (Verdict.BLOCKED, Conclusion.DIAGNOSIS_PENDING)
    assert len(session.retests()) == 1
    (notice,) = await session.notices()
    assert notice == (
        f"{NOTICE} {first} held its gain on the retest and is held back by the accuracy gate; "
        "diagnose it, then request_repair or decline_repair"
    )


async def test_a_gain_that_drops_requests_on_both_measurements_is_held_for_the_specialist(tmp_path):
    session = _Session(tmp_path / "blackboard", error_rates={FAST.fingerprint(): 1.0})
    await session.prelude()
    first = await session.explore(FAST)
    await session.step()
    await session.step()

    record = await session.runtime.record(first)
    assert (record.judgement.verdict, record.judgement.refused_by) == (Verdict.BLOCKED, (DROPPED_REQUESTS,))
    assert record.conclusion is Conclusion.DIAGNOSIS_PENDING
    assert await session.repo.head(BRANCH) == ROOT
    (notice,) = await session.notices()
    assert f"{first} held its gain on the retest and is held back by {DROPPED_REQUESTS};" in notice


RETRACTS = RetractionRef(iteration=7, keep=2, finding="findings/f7.md", retracted_commit="c-retracted")
RETRACTION_DOCUMENT = json.dumps(asdict(RETRACTS), sort_keys=True).encode()
RETRACTION = AttachmentRef(RETRACTION_ID, "file", hashlib.sha256(RETRACTION_DOCUMENT).hexdigest())


def _retraction(change: RecipeDelta) -> TestRequest:
    """An autonomous branch's import of a retraction: marked, with the long-context check forced."""
    explore = _request(BRANCH, Purpose.EXPLORE, change)
    return replace(explore, attachments=(RETRACTION,), long_context_check=True)


async def _retraction_session(tmp_path, driver=BranchDriver.AUTONOMOUS, **config) -> _Session:
    session = _Session(tmp_path / "blackboard", driver, checked=True, **config)
    await session.prelude()
    return session


async def test_a_retraction_slower_than_its_parent_lands_held_to_its_errors_and_consistency_not_its_speed(tmp_path):
    session = await _retraction_session(tmp_path)
    first = await session.toolbox.submit_test(_retraction(SLOW))
    await session.step()

    record = await session.runtime.record(first)
    assert (record.judgement.verdict, record.judgement.accuracy) == (Verdict.REGRESSED, AccuracyVerdict.PASSED)
    assert (record.conclusion, record.commit_id) == (Conclusion.COMMITTED, await session.repo.head(BRANCH))
    assert (record.retracts, record.landed_retraction) == (RETRACTS, True)
    assert session.retests() == [] and session.verifier.asked == [first]
    (notice,) = await session.notices()
    assert notice.startswith(f"{NOTICE} {first} landed on your branch as a retraction at -")


async def test_a_landed_retraction_is_announced_once_as_a_retraction_and_never_as_a_gain(tmp_path):
    session = await _retraction_session(tmp_path)
    first = await session.toolbox.submit_test(_retraction(SLOW))
    await session.step()

    await session.step()
    await session.new_judge().reconcile()

    (notice,) = await session.notices()
    assert notice.startswith(f"{NOTICE} {first} landed on your branch as a retraction at -")


@pytest.mark.parametrize(
    ("driver", "request_of"),
    [
        (BranchDriver.SPECIALIST, _retraction),
        (
            BranchDriver.AUTONOMOUS,
            lambda change: replace(_request(BRANCH, Purpose.EXPLORE, change), attachments=(RETRACTION,)),
        ),
        (BranchDriver.AUTONOMOUS, lambda change: _request(BRANCH, Purpose.EXPLORE, change)),
    ],
    ids=["a-specialist-branch-s-test", "checks-not-forced", "no-mark"],
)
async def test_a_slower_test_that_is_no_autonomous_branch_s_retraction_is_recorded_only(tmp_path, driver, request_of):
    session = await _retraction_session(tmp_path, driver)
    first = await session.toolbox.submit_test(request_of(SLOW))
    await session.step()

    record = await session.runtime.record(first)
    assert (record.judgement.verdict, record.conclusion) == (Verdict.REGRESSED, Conclusion.RECORDED_ONLY)
    assert await session.repo.head(BRANCH) == ROOT


async def test_a_retraction_that_drops_requests_is_recorded_only(tmp_path):
    session = await _retraction_session(tmp_path, error_rates={SLOW.fingerprint(): 1.0})
    first = await session.toolbox.submit_test(_retraction(SLOW))
    await session.step()

    record = await session.runtime.record(first)
    assert DROPPED_REQUESTS in record.judgement.refused_by
    assert (record.conclusion, await session.repo.head(BRANCH)) == (Conclusion.RECORDED_ONLY, ROOT)


class _Critic:
    def __init__(self, reachable: bool = True) -> None:
        self.reachable, self.reviews = reachable, []

    async def review(self, review: FixReview) -> CriticVerdict:
        self.reviews.append(review)
        return CriticVerdict(self.reachable, "a 4k prompt triggers it" if self.reachable else "only 64k prompts do")


async def test_a_proven_reachable_fix_that_costs_nothing_lands_with_its_case(session, tmp_path):
    critic = _Critic()
    first = await session.declare(FLAT, session.check_fixes(tmp_path, critic))
    await session.step()

    record = await session.runtime.record(first)
    head = await session.repo.head(BRANCH)
    assert (record.conclusion, record.commit_id) == (Conclusion.COMMITTED_WITH_REPRO, head)
    assert (record.judgement.fixes_correctness, record.judgement.foundation_fix) == (True, True)
    assert [case.fix_commit for case in await session.runtime.regression_cases_for(head)] == [head]
    assert critic.reviews[0].case.diagnosis == "nan"
    (notice,) = await session.notices()
    assert "with its repro case, which now guards every later commit" in notice


async def test_a_proven_reachable_fix_that_costs_performance_asks_for_its_fork(session, tmp_path):
    first = await session.declare(SLOW, session.check_fixes(tmp_path, _Critic()))
    await session.step()

    record = await session.runtime.record(first)
    assert (record.conclusion, await session.repo.head(BRANCH)) == (Conclusion.SPLIT_REQUESTED, ROOT)
    await session.new_judge().reconcile()
    asked, forked = await session.notices()
    assert f"{first} fixes a defect of {ROOT}; its fork is asked for, and if it is refused" in asked
    assert f"{first} fixes a defect of {ROOT}: it goes to a new branch cut at that commit" in forked


@pytest.mark.parametrize(
    ("checked", "reachable", "parent_reproduces", "why"),
    [
        (True, True, False, "its fix is not proven: the case did not reproduce on the parent"),
        (True, False, True, "the reviewer refused its fix: only 64k prompts do"),
        (False, True, True, "this session does not check correctness fixes"),
    ],
    ids=["not-proven", "refused", "unchecked"],
)
async def test_a_fix_that_does_not_count_is_judged_on_its_performance_alone(
    session, tmp_path, checked, reachable, parent_reproduces, why
):
    case = session.check_fixes(tmp_path, _Critic(reachable), parent_reproduces=parent_reproduces)
    if not checked:
        session.fixes = None
        session.judge = session.new_judge()
    first = await session.declare(FLAT, case)
    await session.step()

    record = await session.runtime.record(first)
    assert (record.conclusion, record.judgement.fixes_correctness) == (Conclusion.RECORDED_ONLY, False)
    (notice,) = await session.notices()
    assert notice.startswith(f"{NOTICE} {first} is judged on its performance alone: {why}")


async def test_a_gain_that_carries_a_proven_case_lands_on_its_gain_and_keeps_the_case_unreviewed(session, tmp_path):
    critic = _Critic()
    first = await session.declare(FAST, session.check_fixes(tmp_path, critic))
    await session.step()
    await session.step()

    record = await session.runtime.record(first)
    head = await session.repo.head(BRANCH)
    assert (record.conclusion, record.judgement.fixes_correctness) == (Conclusion.COMMITTED, False)
    assert len(await session.runtime.regression_cases_for(head)) == 1
    assert critic.reviews == []


async def test_a_failed_measurement_takes_no_judgement(session):
    session.toolbox.script(lambda request: request.delta == BROKEN, [Fate.MEASUREMENT])
    first = await session.explore(BROKEN)
    await session.step()

    record = await session.runtime.record(first)
    assert record.result.validity is Validity.MEASUREMENT_FAILED
    assert record.judgement is None
    assert session.retests() == []
    assert await session.notices() == []


async def test_an_inferencex_test_without_the_graded_concurrency_is_not_judged(session):
    first = await session.toolbox.submit_test(_request(BRANCH, Purpose.EXPLORE, FAST, concurrency=(CONC * 2,)))
    await session.step()

    assert (await session.runtime.record(first)).judgement is None
    assert session.retests() == []
    (notice,) = await session.notices()
    assert f"{first} cannot be judged" in notice


async def test_of_two_gains_on_one_parent_the_second_does_not_land(session):
    first, second = await session.explore(FAST), await session.explore(FAST_TOO)
    await session.step()
    await session.step()
    await session.new_judge().reconcile()

    landed, moved = await session.runtime.record(first), await session.runtime.record(second)
    assert landed.conclusion is Conclusion.COMMITTED
    assert (moved.judgement.verdict, moved.conclusion, moved.commit_id) == (
        Verdict.IMPROVED,
        Conclusion.RECORDED_ONLY,
        None,
    )
    assert await session.repo.head(BRANCH) == landed.commit_id
    first_landed, second_moved = await session.notices()
    assert f"{first} landed on your branch" in first_landed
    assert second_moved == (
        f"{NOTICE} {second} improved on {ROOT}, but the branch has moved on; "
        f"submit it again on the head {landed.commit_id} as a new test"
    )


def _stacking(request: TestRequest) -> float:
    """What a change is worth: more on a commit than on the root, so a change on a commit clears the bar over it."""
    if request.delta == RecipeDelta():
        return 0.0
    return 0.05 if request.parent_commit == ROOT else 0.12


async def test_a_gain_its_moved_on_branch_kept_out_is_told_once_however_far_the_head_moves(tmp_path):
    session = _Session(tmp_path / "blackboard", effect_fn=_stacking)
    await session.prelude()
    first, second = await session.explore(FAST), await session.explore(FAST_TOO)
    await session.step()
    await session.step()
    head = await session.repo.head(BRANCH)
    await session.toolbox.submit_test(_request(BRANCH, Purpose.EXPLORE, FLAT, parent=head))
    await session.step()
    await session.step()
    await session.new_judge().reconcile()

    assert (await session.runtime.record(first)).commit_id == head != await session.repo.head(BRANCH)
    assert [notice for notice in await session.notices() if second in notice] == [
        f"{NOTICE} {second} improved on {ROOT}, but the branch has moved on; "
        f"submit it again on the head {head} as a new test"
    ]


async def _first_reading_off_the_head(session: "_Session") -> tuple[str, str]:
    """A gain landed, then a change measured above the bar on the parent the branch left; the head and that test."""
    await session.explore(FAST)
    await session.step()
    await session.step()
    late = await session.explore(FAST_TOO)
    return await session.repo.head(BRANCH), late


async def test_a_first_reading_on_a_parent_the_branch_left_is_recorded_without_a_retest(session):
    head, late = await _first_reading_off_the_head(session)
    assert head != ROOT
    await session.step()
    await session.step()
    await session.new_judge().reconcile()

    record = await session.runtime.record(late)
    assert (record.judgement.verdict, record.conclusion, record.commit_id) == (
        Verdict.NEEDS_CONFIRM,
        Conclusion.RECORDED_ONLY,
        None,
    )
    assert record.judgement.request_ids == (late,)
    assert late not in {retest.retest_of for retest in session.retests()}
    assert await session.repo.head(BRANCH) == head
    assert [notice for notice in await session.notices() if late in notice] == [
        f"{NOTICE} {late} read {record.judgement.gain_pct:+.2f}% over {ROOT}, which is not your branch head, "
        f"and was not retested; submit it again on the head {head} as a new test"
    ]


async def test_a_first_reading_off_the_head_whose_notice_a_stop_cut_off_is_told_by_the_next_judge(session):
    head, late = await _first_reading_off_the_head(session)
    _CutOff(session, "was not retested")
    with pytest.raises(asyncio.CancelledError):
        await session.step()
    assert (await session.runtime.record(late)).conclusion is Conclusion.RECORDED_ONLY

    await session.new_judge().reconcile()
    await session.new_judge().reconcile()

    (notice,) = [notice for notice in await session.notices() if late in notice]
    assert notice.endswith(f"and was not retested; submit it again on the head {head} as a new test")
    assert late not in {retest.retest_of for retest in session.retests()}


async def test_a_candidate_on_a_commit_the_blackboard_does_not_know_does_not_stop_the_branch(session):
    stray = await session.toolbox.submit_test(_request(BRANCH, Purpose.EXPLORE, FLAT, parent=BRANCH))
    await session.explore(FAST)
    await session.step()

    assert len(session.retests()) == 1
    (notice,) = await session.notices()
    assert f"{stray} cannot be judged" in notice


@pytest.mark.parametrize(
    ("change", "attached"),
    [(FAST_TOO, ()), (FAST, (AttachmentRef("other", "file", "b" * 64),))],
    ids=["another change", "other files"],
)
async def test_a_retest_of_another_candidate_does_not_settle_it(session, change, attached):
    first = await session.explore(FAST)
    await session.toolbox.drain()
    other = replace(_request(BRANCH, Purpose.CONFIRM, change, retest_of=first), attachments=attached)
    stray = await session.toolbox.submit_test(other)
    await session.step()
    await session.step()

    (own,) = [retest.request_id for retest in session.retests() if retest.request_id != stray]
    record = await session.runtime.record(first)
    assert (record.conclusion, record.judgement.request_ids) == (Conclusion.COMMITTED, (first, own))


async def test_a_restarted_judge_takes_each_step_once(session):
    await session.explore(FAST)
    await session.step()

    await session.new_judge().reconcile()

    assert len(session.retests()) == 1


async def test_the_judge_wakes_when_a_result_arrives(session):
    running = asyncio.create_task(session.judge.run(poll_seconds=0.01))
    first = await session.explore(FLAT)
    await session.toolbox.drain()
    for _ in range(500):
        if (await session.runtime.record(first)).judgement is not None:
            break
        await asyncio.sleep(0.01)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert (await session.runtime.record(first)).conclusion is Conclusion.RECORDED_ONLY


def test_only_a_notice_that_no_judgement_follows_closes_a_candidate():
    from hyperloom_multibranch.specialist.judging import left_unjudged

    assert left_unjudged(f"{NOTICE} r1 cannot be judged: no score")
    assert left_unjudged(f"{NOTICE} the retest of r1 failed; nothing was judged")
    assert left_unjudged(f"{NOTICE} r1 was not committed: a result behind it did not re-verify")
    assert not left_unjudged(f"{NOTICE} r1 is judged on its performance alone: the case is not available")
    assert not left_unjudged(f"{NOTICE} r1 held its gain on the retest and is held back by the accuracy gate")


@pytest.mark.parametrize(
    ("accuracy", "declared"),
    [(AccuracyVerdict.PASSED, True), (AccuracyVerdict.FAILED, False), (AccuracyVerdict.NOT_MEASURED, False)],
)
def test_a_fix_is_declared_only_on_a_judgement_whose_eval_passed(accuracy, declared):
    case = AttachmentRef(FIX_CASE_ID, "dir", "a" * 64)
    candidate = request("r1", intent("s1", ROOT), attachments=(case,))
    judged = replace(judgement(0.0, ("r1",), verdict=Verdict.FLAT), accuracy=accuracy)

    assert declares_fix(candidate, judged) is declared


@pytest.fixture
async def skipping(tmp_path, monkeypatch):
    """A session whose toolbox leaves the eval out of a plain explore."""
    monkeypatch.setattr(fake_toolbox, "AcceptanceSetup", functools.partial(AcceptanceSetup, explore_accuracy=False))
    session = _Session(tmp_path / "blackboard")
    await session.prelude()
    return session


async def test_a_gain_first_measured_without_an_eval_lands_on_a_retest_that_passes_the_accuracy_gate(skipping):
    first = await skipping.explore(FAST)
    assert (await skipping.runtime.record(first)).request.accuracy is False
    await skipping.step()
    (retest,) = skipping.retests()
    assert retest.accuracy is True
    await skipping.step()

    record = await skipping.runtime.record(first)
    assert (record.judgement.verdict, record.conclusion) == (Verdict.IMPROVED, Conclusion.COMMITTED)
    assert record.judgement.accuracy is AccuracyVerdict.PASSED
    assert record.judgement.recorded_value[ACCURACY_SCORE] == pytest.approx(0.93, abs=0.01)


async def test_a_gain_first_measured_without_an_eval_is_held_for_diagnosis_when_its_retest_fails_the_eval(skipping):
    first = await skipping.explore(WRONG)
    await skipping.step()
    await skipping.step()

    record = await skipping.runtime.record(first)
    assert (record.judgement.verdict, record.conclusion) == (Verdict.BLOCKED, Conclusion.DIAGNOSIS_PENDING)
    assert record.judgement.accuracy is AccuracyVerdict.FAILED
    assert any("held back by the accuracy gate" in notice for notice in await skipping.notices())


@pytest.mark.parametrize("change", [FLAT, SLOW], ids=["flat", "regressed"])
async def test_a_candidate_measured_without_an_eval_below_the_bar_is_recorded_with_no_accuracy(skipping, change):
    first = await skipping.explore(change)
    await skipping.step()

    record = await skipping.runtime.record(first)
    assert record.conclusion is Conclusion.RECORDED_ONLY
    assert record.judgement.accuracy is AccuracyVerdict.NOT_MEASURED
    assert set(record.judgement.recorded_value) == {GRADED_OUTPUT}
    assert skipping.retests() == []


async def test_a_flat_fix_measured_without_an_eval_is_not_checked_as_a_fix(skipping, tmp_path):
    first = await skipping.declare(FLAT, skipping.check_fixes(tmp_path, _Critic()))
    await skipping.step()

    record = await skipping.runtime.record(first)
    assert (record.conclusion, record.judgement.fixes_correctness) == (Conclusion.RECORDED_ONLY, False)
    assert await skipping.repo.head(BRANCH) == ROOT


class _ColdCandidates(LocalBlackboard):
    """The toolbox's blackboard, whose results state the compiled-code cache as hosted results do: the tests named in
    :attr:`cold` met it ``miss``, every other ``hit``."""

    cold: set[str] = set()

    async def write_result(self, result):
        state = JitCacheState("aiter_jit", "miss" if result.request_id in self.cold else "hit")
        return await super().write_result(replace(result, jit_cache=(state,)))


@pytest.fixture
async def cold_session(tmp_path):
    _ColdCandidates.cold = set()
    session = _Session(tmp_path / "blackboard", board=_ColdCandidates)
    await session.prelude()
    return session


async def test_a_candidate_that_met_the_cache_cold_while_its_parents_tests_met_it_warm_is_flagged_as_judged(
    cold_session,
):
    """A specialist's candidate is judged by its branch judge, not the gate's compare: the flag is set there too."""
    first = await cold_session.explore(FLAT)
    _ColdCandidates.cold.add(first)
    await cold_session.step()

    record = await cold_session.runtime.record(first)
    assert record.judgement.verdict is Verdict.FLAT, "the flag changes no verdict"
    assert record.judgement.cache_states_differ == ("aiter_jit: miss vs hit",)


async def test_a_gain_and_its_retest_that_met_the_cache_as_the_parents_tests_did_are_not_flagged(cold_session):
    first = await cold_session.explore(FAST)
    await cold_session.step()
    await cold_session.step()

    record = await cold_session.runtime.record(first)
    assert record.judgement.verdict is Verdict.IMPROVED and len(record.judgement.request_ids) == 2
    assert record.judgement.cache_states_differ == ()


async def test_a_retest_that_met_the_cache_cold_flags_the_gain_it_confirms(cold_session):
    first = await cold_session.explore(FAST)
    await cold_session.step()
    (retest,) = cold_session.retests()
    _ColdCandidates.cold.add(retest.request_id)
    await cold_session.step()

    record = await cold_session.runtime.record(first)
    assert record.judgement.verdict is Verdict.IMPROVED
    assert record.judgement.cache_states_differ == ("aiter_jit: hit/miss vs hit",)


class _RootSpy(InferenceXRule):
    """The InferenceX rule, recording the root values each judgement was handed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.roots: list[tuple[str, dict]] = []

    async def first(self, record, parent, root):
        self.roots.append(("first", dict(root)))
        return await super().first(record, parent, root)

    async def retest(self, first, record, parent, root):
        self.roots.append(("retest", dict(root)))
        return await super().retest(first, record, parent, root)


async def test_the_judge_holds_a_candidate_and_its_retest_to_the_root_s_baseline(session):
    spy = _RootSpy(session.runtime, CONC)
    session.judge = BranchJudge(BRANCH, session.runtime, Judging(session.gate, session.toolbox, spy, session.blobs))
    await session.explore(FAST)
    await session.step()
    await session.step()

    root = dict((await session.runtime.baseline()).values)
    assert root
    assert {step for step, _ in spy.roots} == {"first", "retest"}
    assert all(values == root for _, values in spy.roots)
