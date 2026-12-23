"""Tests for `quantize_via_prompt` — retry orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest

from hyperloom.agents.quantization.driver.outcomes import OutcomeId
from hyperloom.agents.quantization.driver.retry import (
    DEFAULT_QUARK_GIT_URL,
    QuantSkillRunOptions,
    _resolve_interactive,
    quantize_via_prompt,
)
from hyperloom.agents.quantization.driver.runner import AttemptContext, AttemptResult, _attempt_finished


# ───────────────────────────────────────────────────────────────────────────── helpers
# ─────────────────────────────────────────────────────────────────────────────


class _StubRunner:
    """Records calls + lets each attempt mutate workspace before returning."""

    def __init__(self, side_effects: list[Callable[[Path, int], str | None]]):
        self.side_effects = side_effects
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, attempt_context: AttemptContext, **kwargs: Any) -> AttemptResult:
        self.calls.append(attempt_context)
        workspace = Path(attempt_context.workspace)
        attempt = attempt_context.attempt_number
        idx = attempt - 1
        sdk_error = ""
        if idx < len(self.side_effects):
            err = self.side_effects[idx](workspace, attempt)
            if err:
                sdk_error = err
        return AttemptResult(sdk_error=sdk_error)


def _materialize_clean_workspace(build_workspace, **overrides):
    """Build a complete-success workspace at a known path."""

    return build_workspace(**overrides)


@pytest.fixture
def quark_root(tmp_path: Path) -> Path:
    """A dummy quark_root dir so the bootstrap check passes."""

    qr = tmp_path / "quark_root"
    qr.mkdir()
    return qr


# ───────────────────────────────────────────────────────────────────────────── bootstrap — quark_root resolution
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_quark_root_missing_fast_path(tmp_path, monkeypatch):
    # QUARK_ROOT unset -> bootstrap fails without using an internal default path.
    monkeypatch.delenv("QUARK_ROOT", raising=False)

    async def _never_called(**kwargs: Any) -> AttemptResult:  # pragma: no cover
        raise AssertionError("runner should not be invoked when bootstrap fails")

    result = await quantize_via_prompt(
        "do it",
        workspace=tmp_path / "ws",
        runner_fn=_never_called,
    )
    assert result.status == "failed"
    assert result.assessment.final == OutcomeId.quark_root_missing
    assert result.assessment.notes == (
        "quark_root is not configured (set $QUARK_ROOT or pass options=QuantSkillRunOptions(quark_root=...); "
        f"clone from {DEFAULT_QUARK_GIT_URL})",
    )
    assert result.quantized_model_dir is None


@pytest.mark.asyncio
async def test_quark_root_nonexistent_dir_fast_path(tmp_path):
    async def _never_called(**kwargs: Any) -> AttemptResult:  # pragma: no cover
        raise AssertionError("runner should not be invoked")

    result = await quantize_via_prompt(
        "do it",
        workspace=tmp_path / "ws",
        options=QuantSkillRunOptions(quark_root=tmp_path / "does_not_exist"),
        runner_fn=_never_called,
    )
    assert result.status == "failed"
    assert result.assessment.final == OutcomeId.quark_root_missing
    assert result.assessment.notes == (
        f"quark_root path does not exist or is not a directory: {tmp_path / 'does_not_exist'} "
        "(set $QUARK_ROOT or pass options=QuantSkillRunOptions(quark_root=...); "
        f"clone from {DEFAULT_QUARK_GIT_URL})",
    )


# ───────────────────────────────────────────────────────────────────────────── happy path — single clean attempt
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_single_clean_attempt_returns_success(tmp_path, quark_root, build_workspace):
    ws = tmp_path / "ws"

    def populate(workspace: Path, attempt: int) -> str | None:
        build_workspace(workspace=workspace)
        return None

    runner = _StubRunner([populate])
    result = await quantize_via_prompt(
        "fp8 it", workspace=ws, options=QuantSkillRunOptions(quark_root=quark_root, interactive=False), runner_fn=runner
    )
    assert result.status == "success"
    assert result.assessment.final is None
    assert result.assessment.attempts == (None,)
    assert result.assessment.recovered is False
    assert result.quantized_model_dir is not None
    assert result.quantized_model_dir.exists()
    assert len(runner.calls) == 1


# ───────────────────────────────────────────────────────────────────────────── retry hypothesis gate
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_no_retry_without_fix_hypothesis(tmp_path, quark_root, build_workspace):
    """A failed attempt without fix_hypothesis_attempt_2.md → no retry."""

    ws = tmp_path / "ws"

    def populate(workspace: Path, attempt: int) -> str | None:
        build_workspace(
            workspace=workspace,
            include_weights=False,
            include_validation_report=False,
        )
        return None

    runner = _StubRunner([populate])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=3),
        runner_fn=runner,
    )
    assert len(runner.calls) == 1  # gated; no retry
    assert result.assessment.final == OutcomeId.must_have_weights_missing
    assert any("no_fix_hypothesis" in n for n in result.assessment.notes)


@pytest.mark.asyncio
async def test_retry_with_hypothesis_then_recover(tmp_path, quark_root, build_workspace):
    """Attempt 1 fails with weights missing, hypothesis written, attempt 2 clean."""

    ws = tmp_path / "ws"

    def fail_then_hypothesize(workspace: Path, attempt: int) -> str | None:
        build_workspace(
            workspace=workspace,
            include_weights=False,
            include_validation_report=False,
        )
        (workspace / "fix_hypothesis_attempt_2.md").write_text(
            "## Fix\nRerun export with disk space cleared.\n", encoding="utf-8"
        )
        return None

    def succeed(workspace: Path, attempt: int) -> str | None:
        # Clear any prior broken state, then build a clean workspace.
        for f in workspace.iterdir():
            if f.is_file():
                f.unlink()
            elif f.is_dir():
                import shutil

                shutil.rmtree(f)
        build_workspace(workspace=workspace)
        return None

    runner = _StubRunner([fail_then_hypothesize, succeed])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=2),
        runner_fn=runner,
    )
    assert len(runner.calls) == 2
    assert result.assessment.final is None
    assert result.assessment.recovered is True
    assert result.assessment.attempts == (OutcomeId.must_have_weights_missing, None)
    assert result.status == "success"


@pytest.mark.asyncio
async def test_a_retry_does_not_start_with_the_previous_attempts_end(tmp_path, quark_root, build_workspace):
    """Every attempt shares the workspace, and an attempt's end is judged from the files in it.

    Attempt 1 stops the way SKILL.md section 6 says: ``blocked.md`` plus a fix
    hypothesis. If those end markers are still there, attempt 2 counts as
    finished before its session does anything, so a session that stops after
    one reply is never continued and its outcome is attempt 1's.
    """

    ws = tmp_path / "ws"
    finished_at_start: list[bool] = []

    def block_with_hypothesis(workspace: Path, attempt: int) -> str | None:
        build_workspace(
            workspace=workspace,
            include_weights=False,
            blocked_md="Export crashed.\n",
        )
        (workspace / "fix_hypothesis_attempt_2.md").write_text("## Fix\nExport shard by shard.\n", encoding="utf-8")
        return None

    def stop_at_once(workspace: Path, attempt: int) -> str | None:
        finished_at_start.append(_attempt_finished(workspace))
        return None

    runner = _StubRunner([block_with_hypothesis, stop_at_once])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=1),
        runner_fn=runner,
    )

    assert len(runner.calls) == 2
    assert finished_at_start == [False]
    assert result.assessment.attempts == (OutcomeId.blocked, OutcomeId.unclassified_failure)
    assert "Export crashed" in (result.run_dir / "blocked.md.attempt_1").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_retry_that_writes_nothing_does_not_pass_on_the_previous_attempts_model(
    tmp_path, quark_root, build_workspace
):
    """The previous attempt's model and validation report stay for the retry to build on.

    With that attempt's end archived, they are also everything a retry that
    stops at once leaves behind, and the classifier would grade them as a
    clean success the retry never produced.
    """

    ws = tmp_path / "ws"

    def block_after_validation(workspace: Path, attempt: int) -> str | None:
        build_workspace(
            workspace=workspace,
            include_eval_report=False,
            blocked_md="Eval failed.\n",
        )
        (workspace / "fix_hypothesis_attempt_2.md").write_text("## Fix\nPin the eval seed.\n", encoding="utf-8")
        return None

    runner = _StubRunner([block_after_validation, lambda workspace, attempt: None])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=1),
        runner_fn=runner,
    )

    assert len(runner.calls) == 2
    assert result.assessment.attempts == (OutcomeId.blocked, OutcomeId.unclassified_failure)
    assert result.status == "failed"
    assert result.quantized_model_dir is None


@pytest.mark.asyncio
@pytest.mark.parametrize("raised", [None, "CUDA out of memory"])
async def test_an_unfinished_retry_is_not_judged_on_inherited_reports(tmp_path, quark_root, build_workspace, raised):
    """An inherited validation report with an auxiliary-files failure would grade the retry ``partial``."""

    ws = tmp_path / "ws"

    def block_after_validation(workspace: Path, attempt: int) -> str | None:
        build_workspace(
            workspace=workspace,
            validation_tag="aux_fail",
            include_eval_report=False,
            blocked_md="Eval failed.\n",
        )
        (workspace / "fix_hypothesis_attempt_2.md").write_text("## Fix\nCopy the aux files.\n", encoding="utf-8")
        return None

    runner = _StubRunner([block_after_validation, lambda workspace, attempt: raised])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=1),
        runner_fn=runner,
    )

    assert result.assessment.attempts == (OutcomeId.blocked, OutcomeId.unclassified_failure)
    assert result.status == "failed"
    assert result.quantized_model_dir is None


@pytest.mark.asyncio
async def test_a_retry_that_stops_before_eval_is_sent_back_to_finish_it(tmp_path, quark_root, build_workspace):
    """The owed-end check and the judge must agree on what ends an attempt.

    A retry that stops after validation has produced no eval result yet. Counting that as finished stops the session
    from being continued, and then the judge fails it for having no end of its own.
    """

    ws = tmp_path / "ws"

    def block_after_validation(workspace: Path, attempt: int) -> str | None:
        build_workspace(
            workspace=workspace,
            include_eval_report=False,
            blocked_md="Eval failed.\n",
        )
        (workspace / "fix_hypothesis_attempt_2.md").write_text("## Fix\nPin the eval seed.\n", encoding="utf-8")
        return None

    def stop_before_eval(workspace: Path, attempt: int) -> str | None:
        build_workspace(workspace=workspace, include_eval_report=False)
        if not _attempt_finished(workspace):
            # The owed-end check sends the session back, and it finishes eval.
            build_workspace(workspace=workspace)
        return None

    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=1),
        runner_fn=_StubRunner([block_after_validation, stop_before_eval]),
    )

    assert result.assessment.attempts == (OutcomeId.blocked, None)
    assert result.status == "success"


@pytest.mark.asyncio
async def test_a_rerun_after_a_run_that_wrote_nothing_does_not_pass_on_an_older_model(
    tmp_path, quark_root, build_workspace
):
    """The first run's model stays in its own run directory; a later run that writes nothing does not pass on it."""

    ws = tmp_path / "ws"

    async def run(side_effect):
        return await quantize_via_prompt(
            "fp8 it",
            workspace=ws,
            options=QuantSkillRunOptions(quark_root=quark_root, interactive=False),
            runner_fn=_StubRunner([side_effect]),
        )

    first = await run(lambda workspace, attempt: build_workspace(workspace=workspace) and None)
    await run(lambda workspace, attempt: None)
    third = await run(lambda workspace, attempt: None)

    assert first.status == "success"
    assert third.assessment.attempts == (OutcomeId.unclassified_failure,)
    assert third.status == "failed"


@pytest.mark.asyncio
async def test_a_rerun_does_not_read_files_left_directly_in_the_model_workspace(tmp_path, quark_root, build_workspace):
    """Runs before per-run directories wrote straight into the model workspace; a new run neither reads nor moves them."""

    ws = tmp_path / "ws"
    build_workspace(workspace=ws, include_weights=False, blocked_md="Export crashed.\n")
    (ws / "fix_hypothesis_attempt_2.md").write_text("x", encoding="utf-8")
    finished_at_start: list[bool] = []

    def succeed(workspace: Path, attempt: int) -> str | None:
        finished_at_start.append(_attempt_finished(workspace))
        build_workspace(workspace=workspace)
        return None

    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False),
        runner_fn=_StubRunner([succeed]),
    )

    assert finished_at_start == [False]
    assert result.status == "success"
    assert result.assessment.attempts == (None,)
    assert "Export crashed" in (ws / "blocked.md").read_text(encoding="utf-8")
    assert (ws / "fix_hypothesis_attempt_2.md").is_file()


@pytest.mark.asyncio
async def test_an_attempt_that_writes_no_end_does_not_succeed(tmp_path, quark_root):
    """A session that stops before writing anything leaves an empty run directory, which is no quantized model."""

    result = await quantize_via_prompt(
        "fp8 it",
        workspace=tmp_path / "ws",
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False),
        runner_fn=_StubRunner([lambda workspace, attempt: None]),
    )

    assert result.assessment.attempts == (OutcomeId.unclassified_failure,)
    assert result.status == "failed"
    assert result.quantized_model_dir is None


@pytest.mark.asyncio
async def test_an_exported_model_without_an_eval_end_does_not_succeed(tmp_path, quark_root, build_workspace):
    """SKILL.md owes an eval report or the reason eval was skipped; a model nobody evaluated is not a success."""

    def export_without_eval(workspace: Path, attempt: int) -> str | None:
        build_workspace(workspace=workspace, include_eval_report=False)
        return None

    result = await quantize_via_prompt(
        "fp8 it",
        workspace=tmp_path / "ws",
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False),
        runner_fn=_StubRunner([export_without_eval]),
    )

    assert (result.run_dir / "run_manifest.yaml").is_file()
    assert result.assessment.attempts == (OutcomeId.unclassified_failure,)
    assert result.status == "failed"
    assert result.quantized_model_dir is None


def _fail_with_hypothesis(build_workspace):
    def fail(workspace: Path, attempt: int) -> str | None:
        build_workspace(workspace=workspace, include_weights=False, include_validation_report=False)
        (workspace / f"fix_hypothesis_attempt_{attempt + 1}.md").write_text("x", encoding="utf-8")
        return None

    return fail


@pytest.mark.asyncio
async def test_retries_are_capped_per_run_and_a_rerun_gets_its_own(tmp_path, quark_root, build_workspace):
    """The --quantize prelude reruns a model on the same workspace; the earlier run's retries are not this run's."""

    ws = tmp_path / "ws"
    fail = _fail_with_hypothesis(build_workspace)
    for _ in range(2):
        runner = _StubRunner([fail, fail, fail])
        logged: list[str] = []
        result = await quantize_via_prompt(
            "fp8 it",
            workspace=ws,
            options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=1),
            runner_fn=runner,
            log=logged.append,
        )
        assert len(runner.calls) == 2
        assert any("max_attempts_exhausted:counter=1/1" in n for n in result.assessment.notes)
        assert [m for m in logged if "retrying after" in m] == [
            "quantization-agent: retrying after outcome=must_have_weights_missing (retry 1/1)"
        ]


@pytest.mark.asyncio
async def test_a_rerun_does_not_retry_on_a_hypothesis_an_earlier_run_wrote(tmp_path, quark_root, build_workspace):
    ws = tmp_path / "ws"
    fail = _fail_with_hypothesis(build_workspace)

    def fail_without_hypothesis(workspace: Path, attempt: int) -> str | None:
        build_workspace(workspace=workspace, include_weights=False, include_validation_report=False)
        return None

    first = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False),
        runner_fn=_StubRunner([fail]),
    )
    runner = _StubRunner([fail_without_hypothesis, fail])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=1),
        runner_fn=runner,
    )

    assert len(runner.calls) == 1
    assert any("no_fix_hypothesis" in n for n in result.assessment.notes)
    assert (first.run_dir / "fix_hypothesis_attempt_2.md").is_file()


@pytest.mark.asyncio
async def test_each_run_quantizes_in_its_own_run_directory(tmp_path, quark_root, build_workspace):
    """A rerun of the same model must not overwrite the model an earlier session may still be serving."""

    ws = tmp_path / "ws"
    attempt_dirs: list[Path] = []

    def succeed(workspace: Path, attempt: int) -> str | None:
        attempt_dirs.append(workspace)
        build_workspace(workspace=workspace)
        return None

    first = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False),
        runner_fn=_StubRunner([succeed]),
    )
    second = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False),
        runner_fn=_StubRunner([succeed]),
    )

    assert attempt_dirs == [first.run_dir, second.run_dir]
    assert first.run_dir != second.run_dir
    assert {run_dir.parent for run_dir in attempt_dirs} == {ws.resolve() / "runs"}
    assert first.quantized_model_dir.is_relative_to(first.run_dir)
    assert second.quantized_model_dir.is_relative_to(second.run_dir)


@pytest.mark.asyncio
async def test_a_rerun_does_not_take_the_eval_threshold_an_earlier_prompt_set(tmp_path, quark_root, build_workspace):
    """SKILL.md writes ``eval_gap_threshold.txt`` from the prompt it was given, so it belongs to that run only."""

    ws = tmp_path / "ws"
    gap = {"metric_name": "gsm8k", "source_score": 0.5, "quantized_score": 0.4, "relative_gap": 0.2}

    def accept_a_wide_gap(workspace: Path, attempt: int) -> str | None:
        build_workspace(workspace=workspace, eval_report=gap, eval_gap_threshold=0.5)
        return None

    def measure_the_same_gap(workspace: Path, attempt: int) -> str | None:
        build_workspace(workspace=workspace, eval_report=gap)
        return None

    first = await quantize_via_prompt(
        "fp8 it, a 50% gap is fine",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False),
        runner_fn=_StubRunner([accept_a_wide_gap]),
    )
    second = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False),
        runner_fn=_StubRunner([measure_the_same_gap]),
    )

    assert first.status == "success"
    assert second.assessment.final == OutcomeId.eval_gap_exceeded


@pytest.mark.asyncio
async def test_max_requantize_attempts_zero_no_retry(tmp_path, quark_root, build_workspace):
    ws = tmp_path / "ws"

    def fail(workspace: Path, attempt: int) -> str | None:
        build_workspace(
            workspace=workspace,
            include_weights=False,
            include_validation_report=False,
        )
        (workspace / "fix_hypothesis_attempt_2.md").write_text("x", encoding="utf-8")
        return None

    runner = _StubRunner([fail])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=0),
        runner_fn=runner,
    )
    assert len(runner.calls) == 1
    assert any("max_attempts_exhausted" in n for n in result.assessment.notes)


# ───────────────────────────────────────────────────────────────────────────── what the agent reports
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_md5_mismatch_stops_the_run_even_with_a_hypothesis(tmp_path, quark_root, build_workspace):
    def md5_fail(workspace: Path, attempt: int) -> str | None:
        build_workspace(workspace=workspace, validation_tag="md5_fail")
        (workspace / "fix_hypothesis_attempt_2.md").write_text("x", encoding="utf-8")
        return None

    runner = _StubRunner([md5_fail])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=tmp_path / "ws",
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=3),
        runner_fn=runner,
    )
    assert len(runner.calls) == 1
    assert result.assessment.final == OutcomeId.must_validate_md5_mismatch
    assert result.status == "failed"
    assert result.quantized_model_dir is None
    assert result.assessment.notes == ("not_retryable:must_validate_md5_mismatch",)


@pytest.mark.asyncio
async def test_the_agents_reason_for_stopping_and_the_sessions_error_are_noted(tmp_path, quark_root, build_workspace):
    def stop(workspace: Path, attempt: int) -> str | None:
        build_workspace(workspace=workspace, include_eval_report=False, blocked_md="\nThe fix needs a Quark change.\n")
        return "ProcessError: exit 1"

    result = await quantize_via_prompt(
        "fp8 it",
        workspace=tmp_path / "ws",
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False),
        runner_fn=_StubRunner([stop]),
    )
    assert result.assessment.final == OutcomeId.blocked
    assert result.assessment.notes == (
        "attempt_1_raised:ProcessError: exit 1",
        "no_fix_hypothesis",
        "blocked:The fix needs a Quark change.",
    )


# ───────────────────────────────────────────────────────────────────────────── eval_gap_exceeded with operator
# acceptance ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_eval_gap_exceeded_accepted_by_operator_promotes_to_accepted(
    tmp_path, quark_root, build_workspace, monkeypatch
):
    ws = tmp_path / "ws"

    def gap_exceeded(workspace: Path, attempt: int) -> str | None:
        build_workspace(
            workspace=workspace,
            eval_report={
                "metric_name": "gsm8k",
                "dataset": "gsm8k",
                "backend": "vllm",
                "source_score": 0.5,
                "quantized_score": 0.4,
                "relative_gap": 0.20,
            },
        )
        return None

    # Stub the operator prompt to answer "y".
    from hyperloom.agents.quantization.driver import retry as retry_mod

    monkeypatch.setattr(retry_mod, "_ask_operator", lambda msg: True)

    runner = _StubRunner([gap_exceeded])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=True, acceptable_eval_gap=0.03),
        runner_fn=runner,
    )
    assert result.assessment.final == OutcomeId.eval_gap_accepted
    assert result.assessment.attempts[-1] == OutcomeId.eval_gap_accepted
    assert result.status == "success"
    assert result.quantized_model_dir is not None


@pytest.mark.asyncio
async def test_eval_gap_exceeded_rejected_stays_partial(tmp_path, quark_root, build_workspace, monkeypatch):
    ws = tmp_path / "ws"

    def gap_exceeded(workspace: Path, attempt: int) -> str | None:
        build_workspace(
            workspace=workspace,
            eval_report={
                "metric_name": "gsm8k",
                "dataset": "gsm8k",
                "backend": "vllm",
                "source_score": 0.5,
                "quantized_score": 0.4,
                "relative_gap": 0.20,
            },
        )
        return None

    from hyperloom.agents.quantization.driver import retry as retry_mod

    monkeypatch.setattr(retry_mod, "_ask_operator", lambda msg: False)

    runner = _StubRunner([gap_exceeded])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=True, acceptable_eval_gap=0.03),
        runner_fn=runner,
    )
    assert result.assessment.final == OutcomeId.eval_gap_exceeded
    assert result.status == "partial"


# ───────────────────────────────────────────────────────────────────────────── a partial result is not retried ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_skipped_eval_is_partial_and_not_retried(tmp_path, quark_root, build_workspace):
    ws = tmp_path / "ws"

    def env_unavailable(workspace: Path, attempt: int) -> str | None:
        build_workspace(
            workspace=workspace,
            include_eval_report=False,
            eval_skipped_reason="docker missing",
        )
        (workspace / "fix_hypothesis_attempt_2.md").write_text("x", encoding="utf-8")
        return None

    runner = _StubRunner([env_unavailable])
    result = await quantize_via_prompt(
        "fp8 it",
        workspace=ws,
        options=QuantSkillRunOptions(quark_root=quark_root, interactive=False, max_requantize_attempts=3),
        runner_fn=runner,
    )
    assert len(runner.calls) == 1
    assert result.assessment.final == OutcomeId.eval_env_unavailable
    assert result.status == "partial"
    assert result.assessment.notes == ()


# ───────────────────────────────────────────────────────────────────────────── _resolve_interactive
# ─────────────────────────────────────────────────────────────────────────────


def test_resolve_interactive_auto_no_tty(monkeypatch):
    import sys

    class _NotTTY:
        def isatty(self) -> bool:
            return False

    monkeypatch.setattr(sys, "stdin", _NotTTY())
    monkeypatch.setattr(sys, "stderr", _NotTTY())
    assert _resolve_interactive(None) is False
