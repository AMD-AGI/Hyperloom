"""``hyperloom quantize``'s status and exit code for what an attempt leaves, through the command itself.

The cases are the ones the attempt judge must grade as the 30-outcome classifier it replaced did: the status and the
exit code a caller such as a workflow step branches on.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from hyperloom.agents.quantization import cli
from hyperloom.agents.quantization.driver import retry
from hyperloom.agents.quantization.driver.runner import AttemptContext, AttemptResult


def _quantize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, attempt: Callable[[Path], str]
) -> tuple[int, dict[str, Any]]:
    """Run the command with an agent whose single attempt is ``attempt``; return its exit code and summary."""

    async def run_one_attempt(context: AttemptContext, **kwargs: Any) -> AttemptResult:
        return AttemptResult(sdk_error=attempt(Path(context.workspace)) if context.attempt_number == 1 else "")

    monkeypatch.setattr(retry, "run_one_attempt", run_one_attempt)
    (tmp_path / "quark").mkdir(parents=True)
    argv = ["--prompt", "fp8", "--workspace", str(tmp_path / "ws"), "--quark-root", str(tmp_path / "quark")]
    code = cli.main([*argv, "--interactive", "off"])
    return code, json.loads(capsys.readouterr().out)


def _leaves(build_workspace, sdk_error: str = "", **overrides: Any) -> Callable[[Path], str]:
    def attempt(workspace: Path) -> str:
        build_workspace(workspace=workspace, **overrides)
        return sdk_error

    return attempt


@pytest.mark.parametrize(
    ("overrides", "status", "model"),
    [
        ({}, "success", True),
        # A config.json the validator finds diverged from the source's is an incomplete audit of a usable model.
        ({"validation_tag": "config_fail"}, "partial", True),
        ({"validation_tag": "aux_fail"}, "partial", True),
        ({"include_validation_report": False}, "partial", True),
        ({"include_eval_report": False, "eval_skipped_reason": "docker is not available"}, "partial", True),
        ({"eval_report": {"source_score": 0.5, "quantized_score": 0.4, "relative_gap": 0.2}}, "partial", True),
        # A manifest that names no model leaves nothing to hand on, and is no failure of the run.
        ({"include_manifest": False}, "partial", False),
        ({"validation_tag": "md5_fail"}, "failed", False),
        ({"validation_tag": "fuzzy_fail"}, "failed", False),
        ({"include_weights": False}, "failed", False),
        ({"include_tokenizer": False}, "failed", False),
        # The serving engine would not load the quantized model, whatever the agent called it.
        (
            {"include_eval_report": False, "eval_skipped_reason": "vLLM failed to load the quantized model"},
            "failed",
            False,
        ),
        ({"blocked_md": "vLLM cannot load the quantized model.\n", "include_eval_report": False}, "failed", False),
    ],
)
def test_the_status_and_exit_code_follow_what_the_attempt_left(
    tmp_path, monkeypatch, capsys, build_workspace, overrides, status, model
) -> None:
    code, summary = _quantize(tmp_path, monkeypatch, capsys, _leaves(build_workspace, **overrides))

    assert summary["status"] == status
    assert code == (1 if status == "failed" else 0)
    assert (summary["quantized_model_dir"] is not None) is model
    assert summary["run_dir"] is not None


@pytest.mark.parametrize(("strict", "status", "code"), [("1", "failed", 1), ("0", "partial", 0)])
def test_a_skipped_check_beside_a_failed_auxiliary_one_is_partial_and_alone_follows_strictness(
    tmp_path, monkeypatch, capsys, build_workspace, strict, status, code
) -> None:
    monkeypatch.setenv("HYPERLOOM_QUANT_STRICT_VALIDATION", strict)
    workspace = tmp_path / "skipped"
    skipped = _quantize(
        workspace, monkeypatch, capsys, _leaves(build_workspace, validation_tag="must_validate_skipped")
    )
    assert (skipped[0], skipped[1]["status"]) == (code, status)

    def aux_failed_and_md5_skipped(ws: Path) -> str:
        build_workspace(workspace=ws, validation_tag="must_validate_skipped")
        report = ws / "validation_report.md"
        report.write_text(
            report.read_text(encoding="utf-8").replace("auxiliary files**: ok", "auxiliary files**: FAIL")
        )
        return ""

    both = _quantize(tmp_path / "both", monkeypatch, capsys, aux_failed_and_md5_skipped)
    assert (both[0], both[1]["status"]) == (0, "partial")


@pytest.mark.parametrize(
    ("sdk_error", "status"),
    [
        ("ProcessError: Command failed with exit code 1", "partial"),
        ("RuntimeError: vllm engine died", "failed"),
        ("CLIConnectionError: lost", "failed"),
    ],
)
def test_a_session_that_raised_after_its_end(tmp_path, monkeypatch, capsys, build_workspace, sdk_error, status) -> None:
    code, summary = _quantize(tmp_path, monkeypatch, capsys, _leaves(build_workspace, sdk_error=sdk_error))
    assert (code, summary["status"]) == ((1 if status == "failed" else 0), status)
