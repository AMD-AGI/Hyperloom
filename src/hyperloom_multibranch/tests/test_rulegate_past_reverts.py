# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An explore one session's rule gate reverts for speed is refused by a later session's toolbox, through the
measurement store ``HYPERLOOM_MEASUREMENT_STORE`` names."""

from pathlib import Path

import pytest

from hyperloom.common import measurement_store
from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest
from hyperloom.contracts.recipe import Recipe, RecipeDelta
from hyperloom.measure.compile import LocalBlobStore
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.tests.factories import delta
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.blackboard.records import LineageEvent
from hyperloom_multibranch.contracts.blackboard.vocab import INTEGRATION_BRANCH, Conclusion, LineageKind
from hyperloom_multibranch.contracts.fork import AdmissionStatus
from hyperloom_multibranch.contracts.judgement import Verdict
from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.rulegate.baseline import write_inferencex_baseline
from hyperloom_multibranch.rulegate.gate import RuleGate
from hyperloom_multibranch.rulegate.past_reverts import PastReverts
from hyperloom_multibranch.rulegate.rules import InferenceXRule
from hyperloom_multibranch.specialist.judging import BranchJudge, Judging
from hyperloom_multibranch.tests.fakes import InMemoryRepo, RecordingScheduler, RecordingVerifier
from hyperloom_multibranch.toolbox.tests.fake import FakeToolbox, FakeWiring
from hyperloom_multibranch.toolbox.tests.fake_model import FakeToolboxConfig, NoiseModel

BRANCH, CONC = "s1", 64
QUIET = NoiseModel(node_bias_median=0.0, node_bias_p90=0.0, test_noise_sigma=0.0)
SLOW = delta("--max-num-seqs 64")
CONDITIONS = {"workload": {"model": "/models/m", "tp": 1, "conc": CONC}, "base_launch": "sha256:" + "b" * 64}


def _request(branch: str, purpose: Purpose, change: RecipeDelta) -> TestRequest:
    return TestRequest(TestKind.TEST, purpose, branch, "c0", change, accuracy=True)


class _Session:
    """One session's PRELUDE done and s1 open at its root, every parent recipe the fake toolbox's empty one: its
    toolbox measures and accepts against ``conditions``, its gate settles and files under them."""

    def __init__(self, root: Path, conditions: dict) -> None:
        reverts = PastReverts(root.name, conditions)
        config = FakeToolboxConfig(
            noise=QUIET, accuracy_metric=ACCURACY_METRICS[0], effects={SLOW.fingerprint(): -0.05}
        )
        board = root / "blackboard"
        self.toolbox = FakeToolbox(
            config,
            blackboard=LocalBlackboard(board, Writer(Role.TOOLBOX, "toolbox")),
            autorun=False,
            wiring=FakeWiring(past_reverts=reverts),
        )
        self.scheduler = LocalBlackboard(board, Writer(Role.SCHEDULER, "scheduler"))
        self.gate_blackboard = LocalBlackboard(board, Writer(Role.GATE, "gate"))
        self.runtime = LocalBlackboard(board, Writer(Role.SPECIALIST_RUNTIME, BRANCH, BRANCH))
        self.repo = InMemoryRepo(Recipe(config.image_digest))
        scheduler, verifier = RecordingScheduler(AdmissionStatus.ACCEPTED), RecordingVerifier()
        gate = RuleGate(self.gate_blackboard, self.repo, scheduler, verifier, reverts)
        judging = Judging(gate, self.toolbox, InferenceXRule(self.runtime, CONC), LocalBlobStore(root / "blobs"))
        self.judge = BranchJudge(BRANCH, self.runtime, judging)

    async def prelude(self) -> None:
        await self.scheduler.record_lineage(LineageEvent(LineageKind.ROOT, INTEGRATION_BRANCH, commit_id="c0"))
        await self.repo.create_branch(BRANCH, "c0")
        await self.scheduler.record_lineage(LineageEvent(LineageKind.OPEN, BRANCH, from_commit="c0"))
        baseline = _request(INTEGRATION_BRANCH, Purpose.BASELINE, RecipeDelta())
        ids = [await self.toolbox.submit_test(baseline) for _ in range(3)]
        await self.toolbox.drain()
        records = [await self.gate_blackboard.record(request_id) for request_id in ids]
        await write_inferencex_baseline(self.gate_blackboard, "c0", records, CONC)

    async def explore(self, change: RecipeDelta) -> str:
        return await self.toolbox.submit_test(_request(BRANCH, Purpose.EXPLORE, change))

    async def measure_and_judge(self) -> None:
        await self.toolbox.drain()
        await self.judge.reconcile()


async def _session(root: Path, conditions: dict = CONDITIONS) -> _Session:
    session = _Session(root, conditions)
    await session.prelude()
    return session


async def _reverted_in_a_first_session(tmp_path: Path) -> None:
    first = await _session(tmp_path / "first")
    request_id = await first.explore(SLOW)
    await first.measure_and_judge()
    record = await first.runtime.record(request_id)
    assert (record.judgement.verdict, record.conclusion) == (Verdict.REGRESSED, Conclusion.RECORDED_ONLY)


@pytest.fixture
def store(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "measurements"
    monkeypatch.setenv(measurement_store.ENV_STORE, str(root))
    return root


async def test_a_later_session_refuses_an_explore_an_earlier_one_reverted_for_speed(store, tmp_path):
    await _reverted_in_a_first_session(tmp_path)
    second = await _session(tmp_path / "second")

    with pytest.raises(RequestRejected) as refused:
        await second.explore(SLOW)

    assert refused.value.code == "reverted_before"
    assert "-5.00% against the same parent recipe, regressed" in refused.value.reason
    assert "of session first" in refused.value.reason and "try another change" in refused.value.reason
    assert [r for r in second.toolbox.requests.values() if r.purpose is Purpose.EXPLORE] == []


async def test_a_session_measured_under_other_conditions_measures_the_explore_again(store, tmp_path):
    await _reverted_in_a_first_session(tmp_path)
    other = await _session(tmp_path / "other", {**CONDITIONS, "base_launch": "sha256:" + "c" * 64})

    assert await other.explore(SLOW)


async def test_without_a_store_nothing_is_filed_and_the_explore_is_measured_again(tmp_path, monkeypatch):
    monkeypatch.delenv(measurement_store.ENV_STORE, raising=False)
    await _reverted_in_a_first_session(tmp_path)
    second = await _session(tmp_path / "second")

    assert await second.explore(SLOW)
