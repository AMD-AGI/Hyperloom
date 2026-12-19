"""Branch coverage for hyperloom.agents.quantization.driver.retry helpers."""

from __future__ import annotations

import sys
from types import SimpleNamespace

from hyperloom.agents.quantization.driver import retry
from hyperloom.agents.quantization.driver.outcomes import OutcomeId


def test_resolve_interactive_explicit_and_error(monkeypatch) -> None:
    assert retry._resolve_interactive(True) is True
    assert retry._resolve_interactive(False) is False

    # isatty raising -> auto-detect returns False.
    def _boom():
        raise OSError("no tty")

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=_boom))
    assert retry._resolve_interactive(None) is False


def test_ask_operator_yes_and_eof(monkeypatch) -> None:
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(readline=lambda: "yes\n"))
    assert retry._ask_operator("ok?") is True

    # EOF / interrupt -> False.
    def _raise():
        raise EOFError

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(readline=_raise))
    assert retry._ask_operator("ok?") is False


def test_decide_next_step_operator_declines_retry(tmp_path, monkeypatch) -> None:
    outcome = OutcomeId.blocked
    # Fix hypothesis present so we reach the operator prompt.
    (tmp_path / "fix_hypothesis_attempt_2.md").write_text("plan", encoding="utf-8")
    monkeypatch.setattr(retry, "_ask_operator", lambda _msg: False)
    decision = retry._decide_next_step(
        outcome,
        policy=retry._RetryPolicy(interactive=True, max_requantize_attempts=3, strict_validation=True),
        fix_hypothesis=tmp_path / "fix_hypothesis_attempt_2.md",
        counter=0,
    )
    # Operator declined -> no retry.
    assert decision.retry is False
    assert decision.note == "operator_declined_retry"


def test_decide_next_step_no_fix_hypothesis(tmp_path) -> None:
    outcome = OutcomeId.blocked
    decision = retry._decide_next_step(
        outcome,
        policy=retry._RetryPolicy(interactive=False, max_requantize_attempts=3, strict_validation=True),
        fix_hypothesis=tmp_path / "fix_hypothesis_attempt_2.md",
        counter=0,
    )
    assert decision.retry is False
    assert decision.note == "no_fix_hypothesis"


def test_decide_next_step_does_not_retry_an_attempt_that_left_a_model(tmp_path) -> None:
    """A partial result is the caller's to take; quantizing again is for an attempt that failed."""
    (tmp_path / "fix_hypothesis_attempt_2.md").write_text("plan", encoding="utf-8")
    decision = retry._decide_next_step(
        OutcomeId.eval_env_unavailable,
        policy=retry._RetryPolicy(interactive=False, max_requantize_attempts=1, strict_validation=True),
        fix_hypothesis=tmp_path / "fix_hypothesis_attempt_2.md",
        counter=0,
    )
    assert decision == retry._RetryDecision(retry=False, note="")
