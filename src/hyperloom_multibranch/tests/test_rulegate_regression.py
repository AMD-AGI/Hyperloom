# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import asyncio
import hashlib
import re

import pytest

from hyperloom.contracts.measurement import (
    NOT_REPRODUCED,
    REPRODUCED,
    AttachmentRef,
    Purpose,
    TestKind,
    TestRequest,
    Validity,
)
from hyperloom.contracts.recipe import LaunchConfig, Recipe, RecipeDelta, apply
from hyperloom_multibranch.contracts.gate import RegressionOutcome
from hyperloom_multibranch.contracts.judgement import Verdict
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.blackboard.records import (
    BaselineRecord,
    LineageEvent,
    RegressionCase,
    JudgementWrite,
)
from hyperloom_multibranch.contracts.blackboard.vocab import INTEGRATION_BRANCH, Conclusion, LineageKind
from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.tests.factories import delta, judgement, result
from hyperloom_multibranch.rulegate import regression
from hyperloom_multibranch.rulegate.regression import (
    RESUBMIT_SECONDS,
    FixNotProven,
    PooledCase,
    RegressionSet,
    ReproRunner,
    prove_fix,
    register_case,
)
from hyperloom_multibranch.tests.fakes import InMemoryRepo, RecordingVerifier, ReproAnswer, ReproToolbox

BASELINE = Recipe("rocm/vllm@sha256:" + "c" * 64, LaunchConfig(server_args="--max-num-seqs 128"))
ROOT = "c0"
OVERFLOW = (AttachmentRef("fp8_overflow", "dir", "b" * 64),)
NAN = (AttachmentRef("nan_logits", "dir", "d" * 64),)
FIX = delta("--kv-cache-dtype fp8 --clamp-scales")
GUARD = delta("--guard-nan-logits")
MERGE = delta("--max-num-seqs 256")
NO_DELTA = RecipeDelta()
OOB = (AttachmentRef("oob_8k", "dir", "e" * 64),)
BOUNDS = delta("--max-model-len 8192 --check-bounds")
ON_C1 = TestRequest(TestKind.TEST, Purpose.EXPLORE, "s1", "c1", BOUNDS, request_id="r9")


class _Toolbox(ReproToolbox):
    """A repro toolbox that also stores the cases it is given, unless it ``refuses_cases``."""

    refuses_cases = False

    async def put_attachment(self, attachment_id, kind, data):
        if self.refuses_cases:
            raise RequestRejected("the archive expands past 64 MiB", "attachment_too_large")
        return AttachmentRef(attachment_id, kind, hashlib.sha256(data).hexdigest())


def _pooled(data: bytes, origin: str) -> PooledCase:
    return PooledCase(hashlib.sha256(data).hexdigest(), data, origin)


class _Pool:
    """The cases other sessions registered, and how often they were asked for."""

    def __init__(self, *cases: PooledCase) -> None:
        self.given = cases
        self.reads = 0

    async def cases(self) -> tuple[PooledCase, ...]:
        self.reads += 1
        return self.given


@pytest.fixture(autouse=True)
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The seconds the runner waited, each wait cut to one turn of the loop."""

    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(regression, "sleep", sleep)
    return slept


class _Rig:
    """A toolbox that runs repro tests, writing to a local blackboard, and a runner reading it as the gate."""

    def __init__(self, root, answer=lambda request: NOT_REPRODUCED, verifier=None):
        self.toolbox = _Toolbox(LocalBlackboard(root, Writer(Role.TOOLBOX, "toolbox")), answer)
        self.blackboard = LocalBlackboard(root, Writer(Role.GATE, "gate"))
        self.verifier = verifier or RecordingVerifier()
        self.runner = ReproRunner(self.toolbox, self.blackboard, self.verifier)


async def test_a_full_queue_is_waited_out(tmp_path, sleeps):
    rig = _Rig(tmp_path)
    rig.toolbox.busy = 2

    run = await rig.runner.run("c1", FIX, OVERFLOW, branch="s1")

    assert run.verdict == NOT_REPRODUCED
    assert len(rig.toolbox.submitted) == 1
    assert sleeps == [RESUBMIT_SECONDS, RESUBMIT_SECONDS]


async def test_a_verdict_that_does_not_re_verify_is_no_verdict(tmp_path):
    rig = _Rig(tmp_path, verifier=RecordingVerifier({"p1"}))

    run = await rig.runner.run("c1", FIX, OVERFLOW, branch="s1")

    assert (run.verdict, run.failure) == ("", "p1 did not re-verify: the manifest hash is not the recorded one")


async def test_a_cancelled_run_takes_its_test_back(tmp_path, sleeps):
    rig = _Rig(tmp_path)
    rig.toolbox.hold = True
    running = asyncio.create_task(rig.runner.run("c1", FIX, OVERFLOW, branch="s1"))
    while not sleeps:
        await asyncio.sleep(0)

    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert rig.toolbox.cancelled == ["p1"]
    assert (await rig.blackboard.record("p1")).withdrawal_reason == "cancelled by its caller"


class _Session(_Rig):
    """``c0`` is the root; ``s1``'s fix ``c1`` carries the case ``fp8_overflow`` (request ``p1``) and ``s2``'s fix
    ``c2`` the case ``nan_logits`` (``p2``). Each case's answer is in ``answers``, ``not_reproduced`` until set."""

    def __init__(self, root):
        self.answers = {}
        super().__init__(root, self._answer)
        self.scheduler = LocalBlackboard(root, Writer(Role.SCHEDULER, "scheduler"))
        self.repo = InMemoryRepo(BASELINE)
        self.regression = RegressionSet(self.blackboard, self.runner, self.repo)

    async def start(self) -> None:
        await self.scheduler.record_lineage(LineageEvent(LineageKind.ROOT, INTEGRATION_BRANCH, commit_id=ROOT))
        await self.blackboard.write_baseline(BaselineRecord(ROOT, {"output_tps": 1000.0}, {}, {}, ("b1", "b2")))
        await self._fix("s1", FIX, OVERFLOW)
        await self._fix("s2", GUARD, NAN)

    async def _fix(self, branch, change, case) -> None:
        await self.scheduler.record_lineage(LineageEvent(LineageKind.OPEN, branch, from_commit=ROOT, reason="opened"))
        await self.repo.create_branch(branch, ROOT)
        measured = TestRequest(TestKind.TEST, Purpose.EXPLORE, branch, ROOT, change, request_id=f"r-{branch}")
        await self.toolbox.blackboard.write_request(measured)
        await self.toolbox.blackboard.write_result(result(measured.request_id))
        commit = await self.repo.commit(branch, ROOT, apply(BASELINE, change), "a correctness fix")
        flat = judgement(0.1, (measured.request_id,), verdict=Verdict.FLAT, fixes_correctness=True)
        await self.blackboard.write_judgement(
            JudgementWrite(measured.request_id, flat, Conclusion.COMMITTED_WITH_REPRO, commit)
        )
        repro = TestRequest(TestKind.REPRO, Purpose.REPRO, branch, ROOT, change, attachments=case)
        case_request = await self.toolbox.submit_test(repro)
        await self.blackboard.add_regression_case(RegressionCase(case[0].id, commit, case_request))

    def _answer(self, request):
        """A case's answer, by the case's content or else its name, or what a callable answer makes of the request."""

        (case,) = request.attachments
        answer = self.answers.get(case.sha256, self.answers.get(case.id, NOT_REPRODUCED))
        return answer(request) if callable(answer) else answer

    def runs(self) -> list[TestRequest]:
        """The repro tests run after the session's own two."""

        return self.toolbox.submitted[2:]

    def pooled_set(self, *cases: PooledCase, pool: _Pool | None = None) -> RegressionSet:
        """A regression set of this session over a pool of ``cases``."""

        return RegressionSet(self.blackboard, self.runner, self.repo, pool=pool or _Pool(*cases))

    def seeded(self) -> list[TestRequest]:
        """The repro tests run on the root unchanged, the pool's cases."""

        return [run for run in self.runs() if (run.parent_commit, run.delta) == (ROOT, NO_DELTA)]

    async def prove(self, candidate: TestRequest):
        return await prove_fix(self.runner, self.blackboard, candidate, OOB)


@pytest.fixture
async def session(tmp_path):
    session = _Session(tmp_path / "blackboard")
    await session.start()
    return session


async def test_a_case_the_toolbox_refuses_fails_the_set(session):
    session.toolbox.refuse = lambda request: True

    outcome = await session.regression.check("c1", MERGE, sources=())

    assert not outcome.passed
    assert outcome.reason.startswith("fp8_overflow: refused by the toolbox (unknown_parent:")


async def test_every_failed_case_is_named(session):
    session.answers.update({"fp8_overflow": REPRODUCED, "nan_logits": None})

    outcome = await session.regression.check("c1", MERGE, sources=("c2",))

    assert outcome.reason == "fp8_overflow: reproduced; nan_logits: withdrawn (the branch was stopped)"


def _fixed_on(fix: str, *, root: ReproAnswer = REPRODUCED):
    """A case that reproduces on every commit but ``fix``, the root answering ``root``."""

    def answer(request):
        if request.parent_commit == fix:
            return NOT_REPRODUCED
        return root if request.parent_commit == ROOT else REPRODUCED

    return answer


async def test_a_case_that_reproduces_on_a_commit_but_runs_clean_on_the_root_fails_every_case_check(session):
    session.answers.update({"fp8_overflow": _fixed_on("c1", root=NOT_REPRODUCED), "nan_logits": _fixed_on("c2")})

    outcome = await session.regression.check_every_case("c2")

    assert outcome == RegressionOutcome(False, "fp8_overflow: reproduced", cases=2)


async def test_final_case_seconds_are_the_cases_own_runs_still_to_make_on_the_commits_and_the_root(tmp_path):
    session = _Session(tmp_path / "blackboard")
    session.toolbox.seconds = lambda request: {"fp8_overflow": 400.0, "nan_logits": 900.0}[request.attachments[0].id]
    await session.start()
    session.answers.update({"fp8_overflow": _fixed_on("c1"), "nan_logits": _fixed_on("c2")})

    before = await session.regression.final_case_seconds(("c2", "c1", "c2"), 600.0)
    await session.regression.check_every_case("c2")

    each = (400.0, 900.0)
    assert before == each * 3, "each case as long as its own repro test, on c2, c1 and the root, each commit once"
    assert await session.regression.final_case_seconds(("c2",), 600.0) == (900.0,), "c2's verdicts and the root's rerun"
    assert await session.regression.final_case_seconds((ROOT,), 600.0) == (900.0,), (
        "the root as a candidate counts once"
    )


async def test_final_case_seconds_count_the_pool_s_unpulled_cases_on_the_root_then_on_each_commit_and_the_root(
    session,
):
    held, fresh = _pooled(b"clean case", "past-1 c7"), _pooled(b"fresh case", "past-2 c9")
    await session.pooled_set(held).check("c1", MERGE, sources=())
    regression_set = session.pooled_set(held, fresh)

    before = await regression_set.final_case_seconds(("c1", "c2"), 600.0)
    await regression_set.check_every_case("c1")
    after = await regression_set.final_case_seconds(("c2",), 600.0)

    assert before.count(600.0) == 4, "only the fresh case: its pull on the root, then on c1, c2 and the root"
    assert 600.0 not in after, "once pulled, the pool's cases are the root's, timed by their own runs"


@pytest.mark.parametrize("verdict", [NOT_REPRODUCED, REPRODUCED])
async def test_a_case_s_verdict_on_a_recipe_is_not_asked_for_again(session, verdict):
    session.answers["fp8_overflow"] = verdict
    first = await session.regression.check("c1", NO_DELTA, sources=())

    again = await session.regression.check(ROOT, FIX, sources=("c1",))

    assert again == first
    assert len(session.runs()) == 1


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (lambda request: NOT_REPRODUCED, "the case did not reproduce on the parent c1: not_reproduced"),
        (lambda request: None, "the case did not reproduce on the parent c1: withdrawn (the branch was stopped)"),
        (lambda request: REPRODUCED, "the case did not run clean on the candidate: reproduced"),
        (
            lambda request: Validity.MEASUREMENT_FAILED if request.delta == BOUNDS else REPRODUCED,
            "the case did not run clean on the candidate: ended measurement_failed (the server did not start)",
        ),
    ],
)
async def test_a_fix_its_case_does_not_tell_from_its_parent_is_not_proven(session, answer, reason):
    session.answers["oob_8k"] = answer

    with pytest.raises(FixNotProven, match=re.escape(reason)) as raised:
        await session.prove(ON_C1)

    assert raised.value.reason == reason


async def test_a_fix_s_clean_run_is_registered_as_the_case_of_its_commit(session):
    run = await session.runner.run("c1", BOUNDS, OOB, branch="s1")

    case = await register_case(session.blackboard, "c2", run.request_id)

    assert case == RegressionCase("oob_8k", "c2", run.request_id)
    assert case in await session.blackboard.regression_cases_for("c2")


@pytest.mark.parametrize("answer", [REPRODUCED, None, ""])
async def test_a_pooled_case_that_does_not_run_clean_on_the_root_is_no_case_of_it(session, answer):
    case = _pooled(b"clean case", "past-1 c7")
    session.answers[case.case_id] = answer

    outcome = await session.pooled_set(case).check("c1", MERGE, sources=())

    assert outcome == RegressionOutcome(True, cases=1)
    assert await session.blackboard.regression_cases_for(ROOT) == ()


async def test_a_pooled_case_the_toolbox_will_not_store_is_left_out_and_the_check_goes_on(session):
    session.toolbox.refuses_cases = True

    outcome = await session.pooled_set(_pooled(b"clean case", "past-1 c7")).check("c1", MERGE, sources=())

    assert outcome == RegressionOutcome(True, cases=1)
    assert session.seeded() == [] and await session.blackboard.regression_cases_for(ROOT) == ()
