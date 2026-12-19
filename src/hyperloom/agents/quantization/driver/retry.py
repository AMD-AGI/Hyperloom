"""Multi-attempt orchestration: ``quantize_via_prompt`` public entry."""

from __future__ import annotations

import os
import secrets
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .assessment import Assessment, build_assessment, judge_attempt
from .outcomes import RETRYABLE, OutcomeId, status_of
from .result_collector import ATTEMPT_MARKER_FILES, collect_artifacts, strict_validation_enabled
from .runner import AttemptContext, RunOneAttemptFn, run_one_attempt


# Upstream git URL for the Quark repo; quoted in the quark_root_missing error so operators know where to clone from.
DEFAULT_QUARK_GIT_URL = "https://github.com/amd/Quark.git"
_QUARK_ROOT_HINT = (
    f"set $QUARK_ROOT or pass options=QuantSkillRunOptions(quark_root=...); clone from {DEFAULT_QUARK_GIT_URL}"
)


@dataclass(frozen=True)
class QuantSkillRunResult:
    """Public return shape of :func:`quantize_via_prompt`."""

    status: str  # "success" | "partial" | "failed"
    quantized_model_dir: Path | None
    assessment: Assessment
    # The directory this run's attempts wrote into; None when the run failed before it started.
    run_dir: Path | None = None


@dataclass(frozen=True)
class QuantSkillRunOptions:
    """Operator settings of one :func:`quantize_via_prompt` run."""

    quark_root: str | os.PathLike | None = None
    interactive: bool | None = None
    acceptable_eval_gap: float | None = None
    max_requantize_attempts: int = 1
    model: str | None = None


_RUNS_DIR = "runs"


def _new_run_dir(workspace: Path) -> Path:
    """Create ``<workspace>/runs/<utc-timestamp>-<random>`` for one run, never reusing an existing one.

    Every file a run writes, the exported model included, has to outlive the run without another run of the
    same model reading or overwriting it, so each run gets a directory of its own.
    """
    runs = workspace / _RUNS_DIR
    runs.mkdir(parents=True, exist_ok=True)
    while True:
        run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
        try:
            (runs / run_id).mkdir()
        except FileExistsError:
            continue
        return runs / run_id


_ARCHIVE_INFIX = ".attempt_"
#: How much of what the agent or its session said a note keeps.
_NOTE_CHARS = 300


def _archive_earlier_end(workspace: Path) -> None:
    """Rename the markers an earlier attempt of this run left to the next free ``.attempt_<k>``.

    Archiving is what lets the next attempt be judged on its own files.
    """
    present = [name for name in ATTEMPT_MARKER_FILES if (workspace / name).is_file()]
    archived = [
        int(suffix)
        for name in ATTEMPT_MARKER_FILES
        for path in workspace.glob(f"{name}{_ARCHIVE_INFIX}*")
        if (suffix := path.name.removeprefix(f"{name}{_ARCHIVE_INFIX}")).isdigit()
    ]
    index = max(archived, default=0) + 1
    for name in present:
        (workspace / name).replace(workspace / f"{name}{_ARCHIVE_INFIX}{index}")


# interactive prompt


def _resolve_interactive(interactive: bool | None) -> bool:
    """Resolve the effective interactive mode."""
    if interactive is not None:
        return interactive
    # Auto: enable only if both stdin and stderr are ttys.
    try:
        return sys.stdin.isatty() and sys.stderr.isatty()
    except (AttributeError, OSError):
        return False


def _ask_operator(message: str) -> bool:
    """Prompt the operator on stderr for a yes/no decision."""
    print(message, file=sys.stderr, flush=True)
    try:
        line = sys.stdin.readline()
    except (EOFError, KeyboardInterrupt):
        return False
    return line.strip().lower() in ("y", "yes")


# retry decision


def _fix_hypothesis_path(workspace: Path, attempt_number: int) -> Path:
    """Where SKILL.md writes its hypothesis for the attempt after ``attempt_number``."""

    return workspace / f"fix_hypothesis_attempt_{attempt_number + 1}.md"


@dataclass(frozen=True)
class _RetryPolicy:
    """What decides a run's next step besides the attempt: whether an operator answers, how many retries the run
    has, and whether a skipped MD5 or config.json check fails it."""

    interactive: bool
    max_requantize_attempts: int
    strict_validation: bool


@dataclass(frozen=True)
class _RetryDecision:
    """Outcome of one ``_decide_next_step`` call."""

    retry: bool
    note: str
    promote_to: OutcomeId | None = None


def _decide_next_step(
    outcome: OutcomeId | None, *, policy: _RetryPolicy, fix_hypothesis: Path, counter: int
) -> _RetryDecision:
    """Decide whether to retry, accept, or stop after one attempt.

    An exceeded eval gap is the operator's to accept, not a reason to quantize again. A failed attempt another attempt
    may fix (:data:`RETRYABLE`) is retried when the agent wrote a fix hypothesis for the next one and the run has
    retries left.
    """
    interactive, max_requantize_attempts = policy.interactive, policy.max_requantize_attempts
    if outcome is OutcomeId.eval_gap_exceeded:
        if interactive and _ask_operator(
            f"[quantization-agent] Eval gap exceeded ({outcome.value}). Accept partial result? [y/N]: "
        ):
            return _RetryDecision(
                retry=False,
                note="eval_gap_accepted_by_operator",
                promote_to=OutcomeId.eval_gap_accepted,
            )
        return _RetryDecision(retry=False, note="eval_gap_exceeded_rejected")
    if status_of(outcome, strict_validation=policy.strict_validation) != "failed":
        return _RetryDecision(retry=False, note="")
    if outcome not in RETRYABLE:
        return _RetryDecision(retry=False, note=f"not_retryable:{outcome.value}")
    if counter >= max_requantize_attempts:
        return _RetryDecision(
            retry=False,
            note=f"max_attempts_exhausted:counter={counter}/{max_requantize_attempts}",
        )
    if not fix_hypothesis.is_file():
        return _RetryDecision(retry=False, note="no_fix_hypothesis")
    if interactive and not _ask_operator(
        f"[quantization-agent] Outcome `{outcome.value}` → fix hypothesis at {fix_hypothesis.name}. Retry? [y/N]: "
    ):
        return _RetryDecision(retry=False, note="operator_declined_retry")
    return _RetryDecision(retry=True, note="")


def _missing_quark_root(quark_root: str | os.PathLike | None) -> str:
    """Why ``quark_root`` names no Quark checkout; empty when it names one."""
    if not quark_root:
        return f"quark_root is not configured ({_QUARK_ROOT_HINT})"
    path = Path(quark_root).expanduser()
    if not path.is_dir():
        return f"quark_root path does not exist or is not a directory: {path} ({_QUARK_ROOT_HINT})"
    return ""


# main entry


async def quantize_via_prompt(
    prompt: str,
    *,
    workspace: str | os.PathLike,
    options: QuantSkillRunOptions = QuantSkillRunOptions(),
    runner_fn: RunOneAttemptFn | None = None,
    log: Callable[[str], None] | None = None,
) -> QuantSkillRunResult:
    """Run the quantization-agent against ``prompt`` and return a result."""
    workspace_path = Path(workspace).resolve()
    workspace_path.mkdir(parents=True, exist_ok=True)

    quark_root = os.environ.get("QUARK_ROOT") if options.quark_root is None else options.quark_root
    missing = _missing_quark_root(quark_root)
    if missing:
        return _build_failed_bootstrap_result(OutcomeId.quark_root_missing, missing)
    quark_root_path = Path(quark_root).expanduser()

    policy = _RetryPolicy(
        interactive=_resolve_interactive(options.interactive),
        max_requantize_attempts=options.max_requantize_attempts,
        strict_validation=strict_validation_enabled(),
    )
    run_attempt: RunOneAttemptFn = runner_fn or run_one_attempt
    run_dir = _new_run_dir(workspace_path)

    attempts_list: list[OutcomeId | None] = []
    notes: list[str] = []
    last_outcome: OutcomeId | None = None

    attempt_n = 1
    while True:
        attempt = AttemptContext(
            user_prompt=prompt,
            workspace=run_dir,
            quark_root=quark_root_path,
            attempt_number=attempt_n,
            acceptable_eval_gap=options.acceptable_eval_gap,
            interactive=policy.interactive,
            previous_outcome=last_outcome.value if last_outcome is not None else None,
        )
        _archive_earlier_end(run_dir)
        sdk_error = (await run_attempt(attempt, model=options.model, log=log)).sdk_error
        if sdk_error:
            notes.append(f"attempt_{attempt_n}_raised:{sdk_error[:_NOTE_CHARS]}")
        outcome = judge_attempt(
            collect_artifacts(run_dir), sdk_error=sdk_error, acceptable_eval_gap=options.acceptable_eval_gap
        )
        attempts_list.append(outcome)
        last_outcome = outcome

        decision = _decide_next_step(
            outcome, policy=policy, fix_hypothesis=_fix_hypothesis_path(run_dir, attempt_n), counter=attempt_n - 1
        )
        if decision.note:
            notes.append(decision.note)
        if decision.promote_to is not None:
            # Rewrite the final attempt so the Assessment is self-consistent.
            attempts_list[-1] = decision.promote_to
            last_outcome = decision.promote_to
        if not decision.retry:
            break

        if log:
            log(
                f"quantization-agent: retrying after outcome={outcome.value} (retry {attempt_n}/{policy.max_requantize_attempts})"
            )
        attempt_n += 1

    return _run_result(run_dir, attempts_list, notes, strict_validation=policy.strict_validation)


def _run_result(
    run_dir: Path, attempts: list[OutcomeId | None], notes: list[str], *, strict_validation: bool
) -> QuantSkillRunResult:
    """Assess the run's attempts on what ``run_dir`` holds and build the public result."""
    artifacts = collect_artifacts(run_dir)
    if attempts[-1] is OutcomeId.blocked and artifacts.blocked_reason:
        notes.append(f"blocked:{artifacts.blocked_reason.strip()[:_NOTE_CHARS]}")
    assessment = build_assessment(attempts, artifacts=artifacts, notes=tuple(notes))

    status = status_of(assessment.final, strict_validation=strict_validation)
    quantized_model_dir = (
        artifacts.quantized_model_dir
        if status != "failed" and artifacts.quantized_model_dir and artifacts.has_weights
        else None
    )
    return QuantSkillRunResult(
        status=status,
        quantized_model_dir=quantized_model_dir,
        assessment=assessment,
        run_dir=run_dir,
    )


def _build_failed_bootstrap_result(outcome: OutcomeId, note: str) -> QuantSkillRunResult:
    """Fast-path failure that bypasses the SDK (used for bootstrap errors)."""

    return QuantSkillRunResult(
        status="failed",
        quantized_model_dir=None,
        assessment=Assessment(
            final=outcome,
            attempts=(outcome,),
            recovered=False,
            eval_gap=None,
            notes=(note,),
        ),
    )


__all__ = [
    "QuantSkillRunOptions",
    "QuantSkillRunResult",
    "quantize_via_prompt",
]
