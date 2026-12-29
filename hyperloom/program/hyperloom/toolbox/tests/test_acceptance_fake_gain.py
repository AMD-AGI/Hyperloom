# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Acceptance refuses a request whose gain main refuses as fake, before anything launches."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.contracts.recipe import ConfigDelta, LaunchConfig, Recipe, RecipeDelta
from hyperloom.launch.frozen_base import ServerBase
from hyperloom.rounds.spec_decode_golden import GoldenLookup
from inference_suite import SourceGolden
from inference_suite.contracts.base_launch import GoldenCurve
from hyperloom.contracts.toolbox import RejectionCode, RequestRejected, WorkloadKind
from hyperloom.toolbox.tests.helpers import IMAGE, FakeRepo, build, req
from hyperloom.contracts.measurement import Purpose
from hyperloom.measure.fake_gain import FAKE_GAINS, FakeGain
from hyperloom.measure.tests.hosted_fixtures import make_rig
from hyperloom.toolbox.tests.test_hosted_executor_cacheless import SGLANG_OFF, _run

#: Every code a refusal may carry.
_CODES = {code.value for code in RejectionCode}

COPY_CODE = "speculative_context_copy_on_synthetic"
NGRAM = '--speculative-config \'{"method": "ngram", "num_speculative_tokens": 4}\''


def _repo(server_args: str = "", envs: dict[str, str] | None = None) -> FakeRepo:
    return FakeRepo(Recipe(base_image_digest=IMAGE, launch=LaunchConfig(server_args=server_args, envs=envs or {})))


async def _refused_with(
    tmp_path: Path,
    repo: FakeRepo,
    kind: WorkloadKind,
    server_args: str,
    golden: GoldenLookup | None = None,
    served: ServerBase | None = None,
) -> str | None:
    rig = build(tmp_path, repo=repo, workload_kind=kind, golden=golden, served_base=served)
    try:
        await rig.toolbox.submit_test(req(server_args=server_args))
    except RequestRejected as refused:
        assert rig.planner.calls == [], "a refused request must not reach the compiler"
        assert rig.blackboard._state().requests == {}
        return refused.code
    return None


@pytest.mark.parametrize(
    "server_args",
    [
        NGRAM,
        "--speculative-config.method ngram_gpu",
        "--speculative-config.method suffix",
        '--speculative-config \'{"model": "[ngram]"}\'',
        "--speculative-algorithm NGRAM",
        "--spec-type draft-mtp,ngram-mod",
    ],
)
async def test_an_inferencex_candidate_that_adds_a_context_copy_draft_is_refused(
    tmp_path: Path, server_args: str
) -> None:
    assert await _refused_with(tmp_path, _repo(), WorkloadKind.INFERENCEX, server_args) == COPY_CODE


async def test_an_inferencex_candidate_that_tunes_the_copy_draft_of_its_base_is_refused(tmp_path: Path) -> None:
    base = _repo("--speculative-algorithm NGRAM --speculative-num-draft-tokens 4")
    code = await _refused_with(tmp_path, base, WorkloadKind.INFERENCEX, "--speculative-num-draft-tokens 8")
    assert code == COPY_CODE


@pytest.mark.parametrize(
    "server_args",
    [
        '--speculative-config \'{"method": "eagle3", "num_speculative_tokens": 3}\'',
        "--speculative-algorithm EAGLE",
        "--max-num-seqs 128",
    ],
)
async def test_an_inferencex_model_based_draft_or_no_draft_is_accepted(tmp_path: Path, server_args: str) -> None:
    assert await _refused_with(tmp_path, _repo(), WorkloadKind.INFERENCEX, server_args) is None


async def test_an_inferencex_candidate_that_leaves_the_base_copy_draft_alone_is_accepted(tmp_path: Path) -> None:
    base = _repo("--speculative-algorithm NGRAM")
    assert await _refused_with(tmp_path, base, WorkloadKind.INFERENCEX, "--max-num-seqs 128") is None


async def test_an_agentx_campaign_does_not_refuse_a_context_copy_draft(tmp_path: Path) -> None:
    assert await _refused_with(tmp_path, _repo(), WorkloadKind.AGENTX, NGRAM) is None


# --- AgentX: a draft whose acceptance the parent simulates stays pinned ---

PINNED_CODE = "speculative_decoding_pinned"
SIMULATING = "--speculative-algorithm EAGLE --speculative-num-steps 3"
SIM_ENV = {"SGLANG_SIMULATE_ACC_LEN": "3.6"}


@pytest.mark.parametrize("server_args", ["--speculative-num-steps 5", "--speculative-algorithm NEXTN"])
async def test_an_agentx_candidate_that_changes_the_pinned_draft_is_refused(tmp_path: Path, server_args: str) -> None:
    code = await _refused_with(tmp_path, _repo(SIMULATING, SIM_ENV), WorkloadKind.AGENTX, server_args)
    assert code == PINNED_CODE


async def test_an_agentx_candidate_that_leaves_the_pinned_draft_alone_is_accepted(tmp_path: Path) -> None:
    code = await _refused_with(tmp_path, _repo(SIMULATING, SIM_ENV), WorkloadKind.AGENTX, "--max-running-requests 8")
    assert code is None


async def test_an_agentx_candidate_that_starts_simulating_over_a_real_draft_is_refused(tmp_path: Path) -> None:
    rig = build(tmp_path, repo=_repo(SIMULATING), workload_kind=WorkloadKind.AGENTX)
    change = RecipeDelta(config=ConfigDelta(envs=SIM_ENV))
    with pytest.raises(RequestRejected) as refused:
        await rig.toolbox.submit_test(req(change=change))
    assert refused.value.code == PINNED_CODE


async def test_an_agentx_candidate_may_enable_a_draft_the_parent_does_not_run(tmp_path: Path) -> None:
    assert await _refused_with(tmp_path, _repo(), WorkloadKind.AGENTX, SIMULATING) is None


async def test_an_inferencex_campaign_pins_a_simulated_draft_as_main_does(tmp_path: Path) -> None:
    code = await _refused_with(
        tmp_path, _repo(SIMULATING, SIM_ENV), WorkloadKind.INFERENCEX, "--speculative-num-steps 5"
    )
    assert code == PINNED_CODE


# --- InferenceX: a draft the parent verifies keeps its measured acceptance ---

LLAMACPP_MTP = "-md /models/mtp-head.gguf --spec-type draft-mtp --spec-draft-n-max 5"
SYNTHETIC_LENGTH = "--spec-synth-len 4"


# --- InferenceX: a model-based draft a candidate turns on runs at the acceptance InferenceX records for it ---

GOLDEN_CODE = "speculative_acceptance_not_golden_on_synthetic"
MTP = '--speculative-config \'{"method": "mtp", "num_speculative_tokens": 3}\''
FORCED_MTP = (
    '--speculative-config \'{"method": "mtp", "num_speculative_tokens": 3, '
    '"rejection_sample_method": "synthetic", "synthetic_acceptance_length": %s}\''
)
_CURVE = GoldenCurve(
    repo="https://github.com/SemiAnalysisAI/InferenceX",
    commit="4" * 40,
    path="inferencex-e2e/infx/golden_al_distribution/m__mtp__native__default-default.yaml",
    sha256="a" * 64,
)


def golden_lookup() -> GoldenLookup:
    return GoldenLookup("vllm", lambda argv: SourceGolden(2.32, curve=_CURVE))


@pytest.mark.parametrize("server_args", [MTP, FORCED_MTP % "3.5"], ids=["real-draft", "another-value"])
async def test_an_inferencex_candidate_that_turns_a_draft_on_off_its_golden_acceptance_is_refused(
    tmp_path: Path, server_args: str
) -> None:
    assert await _refused_with(tmp_path, _repo(), WorkloadKind.INFERENCEX, server_args, golden_lookup()) == GOLDEN_CODE


async def test_an_inferencex_candidate_that_forces_its_golden_acceptance_is_accepted(tmp_path: Path) -> None:
    assert await _refused_with(tmp_path, _repo(), WorkloadKind.INFERENCEX, FORCED_MTP % "2.32", golden_lookup()) is None


@pytest.mark.parametrize("server_args", [MTP, FORCED_MTP % "3.9"], ids=["drops-the-forcing", "another-value"])
async def test_a_candidate_of_a_parent_forced_to_its_golden_acceptance_keeps_that_forcing(
    tmp_path: Path, server_args: str
) -> None:
    parent = _repo(FORCED_MTP % "2.32")

    code = await _refused_with(tmp_path, parent, WorkloadKind.INFERENCEX, server_args, golden_lookup())

    assert code == PINNED_CODE


async def test_a_parent_that_already_drafts_leaves_its_candidates_to_the_other_checks(tmp_path: Path) -> None:
    code = await _refused_with(tmp_path, _repo(MTP), WorkloadKind.INFERENCEX, "--max-num-seqs 128", golden_lookup())
    assert code is None


# --- either workload: a candidate keeps its parent's benchmark harness, read over the session's base ---

HARNESS_CODE = "harness_flag_changed"
CACHE_OFF = "--no-enable-prefix-caching"
SERVED_CACHE_OFF = ServerBase(args=f"--max-model-len 8192 {CACHE_OFF}")


@pytest.mark.parametrize("kind", [WorkloadKind.INFERENCEX, WorkloadKind.AGENTX])
async def test_a_candidate_that_turns_the_prefix_cache_off_is_refused(tmp_path: Path, kind: WorkloadKind) -> None:
    assert await _refused_with(tmp_path, _repo(), kind, f"--max-num-seqs 128 {CACHE_OFF}") == HARNESS_CODE


async def test_a_candidate_that_turns_the_cache_on_over_a_base_that_turns_it_off_is_refused(tmp_path: Path) -> None:
    code = await _refused_with(
        tmp_path, _repo(), WorkloadKind.INFERENCEX, "--enable-prefix-caching", served=SERVED_CACHE_OFF
    )
    assert code == HARNESS_CODE


async def test_a_candidate_that_removes_the_base_harness_flag_is_refused(tmp_path: Path) -> None:
    rig = build(tmp_path, repo=_repo(), workload_kind=WorkloadKind.AGENTX, served_base=SERVED_CACHE_OFF)
    change = RecipeDelta(config=ConfigDelta(remove_args=(CACHE_OFF,)))
    with pytest.raises(RequestRejected) as refused:
        await rig.toolbox.submit_test(req(change=change))
    assert refused.value.code == HARNESS_CODE


@pytest.mark.parametrize("server_args", ["--max-num-seqs 128", CACHE_OFF], ids=["leaves-it", "restates-it"])
async def test_a_candidate_that_keeps_the_base_harness_is_accepted(tmp_path: Path, server_args: str) -> None:
    code = await _refused_with(tmp_path, _repo(), WorkloadKind.INFERENCEX, server_args, served=SERVED_CACHE_OFF)
    assert code is None


# -- the fake-gain catalog: every row is refused by its real enforcement point with exactly the row's code.


ROWS = {row.name: row for row in FAKE_GAINS}


def test_the_catalog_has_the_known_rows_with_a_known_enforcement_point() -> None:
    assert set(ROWS) == {
        "context_copy_draft_on_synthetic",
        "model_draft_on_synthetic_off_golden",
        "declared_acceptance_over_verified_draft",
        "speculative_decoding_pinned",
        "benchmark_harness_flag_differs",
        "agentx_baseline_prefix_cache_off",
    }
    assert {row.where for row in FAKE_GAINS} <= {"acceptance", "executor"}
    assert all(row.shows_as and callable(row.check) for row in FAKE_GAINS)


def test_an_acceptance_row_code_is_a_rejection_code_and_an_executor_row_code_is_not() -> None:
    for row in FAKE_GAINS:
        assert (row.refusal_code in _CODES) is (row.where == "acceptance"), row.name


def _row(name: str) -> FakeGain:
    return ROWS[name]


async def test_the_context_copy_row_is_refused_by_acceptance(tmp_path: Path) -> None:
    row = _row("context_copy_draft_on_synthetic")
    assert await _refused_with(tmp_path, _repo(), WorkloadKind.INFERENCEX, NGRAM) == row.refusal_code


async def test_the_golden_acceptance_row_is_refused_by_acceptance(tmp_path: Path) -> None:
    row = _row("model_draft_on_synthetic_off_golden")
    code = await _refused_with(tmp_path, _repo(), WorkloadKind.INFERENCEX, MTP, golden_lookup())
    assert code == row.refusal_code


async def test_the_pinned_speculative_row_is_refused_by_acceptance(tmp_path: Path) -> None:
    row = _row("speculative_decoding_pinned")
    code = await _refused_with(tmp_path, _repo(SIMULATING, SIM_ENV), WorkloadKind.AGENTX, "--speculative-num-steps 5")
    assert code == row.refusal_code


async def test_the_declared_acceptance_row_is_refused_by_acceptance(tmp_path: Path) -> None:
    row = _row("declared_acceptance_over_verified_draft")
    code = await _refused_with(tmp_path, _repo(LLAMACPP_MTP), WorkloadKind.INFERENCEX, SYNTHETIC_LENGTH)
    assert code == row.refusal_code


async def test_the_harness_flag_row_is_refused_by_acceptance(tmp_path: Path) -> None:
    row = _row("benchmark_harness_flag_differs")
    assert await _refused_with(tmp_path, _repo(), WorkloadKind.INFERENCEX, CACHE_OFF) == row.refusal_code


async def test_the_cacheless_baseline_row_is_refused_by_the_executor(tmp_path: Path) -> None:
    row = _row("agentx_baseline_prefix_cache_off")
    made = make_rig(tmp_path)
    try:
        result = await _run(tmp_path, made, SGLANG_OFF, WorkloadKind.AGENTX, Purpose.BASELINE)
    finally:
        made.backend.close()
        made.provider.close()
    assert (result.failure_reason or "").startswith(f"{row.refusal_code}: ")


@pytest.mark.parametrize(("server_args", "code"), [("--max-num-seqs 128", None), (CACHE_OFF, HARNESS_CODE)])
async def test_a_session_its_client_command_measures_judges_a_candidates_harness_by_its_server_args_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server_args: str, code: str | None
) -> None:
    monkeypatch.setenv("HYPERLOOM_CLIENT_COMMAND", "/opt/bench/client --suite smoke")

    assert await _refused_with(tmp_path, _repo(), WorkloadKind.INFERENCEX, server_args) == code
