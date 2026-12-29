"""Branch coverage for hyperloom.agents.quantization.driver.runner / result_collector."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.agents.quantization.driver import result_collector as rc
from hyperloom.agents.quantization.driver import runner


# --------------------------------------------------------------------------- # runner.run_one_attempt #
# --------------------------------------------------------------------------- #
async def test_an_attempt_logs_each_non_empty_text_fragment_of_a_message(tmp_path: Path) -> None:
    message = SimpleNamespace(
        content=[SimpleNamespace(text="from-object"), {"text": "from-dict"}, SimpleNamespace(text="")],
        result="final-result",
    )

    async def _query(*, prompt, options):
        yield message

    logs: list[str] = []
    await runner.run_one_attempt(
        runner.AttemptContext(user_prompt="quantize", workspace=tmp_path / "ws", quark_root=tmp_path),
        log=logs.append,
        sdk=runner.ClaudeAgentSdk(query=_query, options_cls=dict),
    )
    assert [line for line in logs if line.startswith("[claude-sdk] ")] == [
        "[claude-sdk] from-object",
        "[claude-sdk] from-dict",
        "[claude-sdk] final-result",
    ]


async def test_run_one_attempt_captures_sdk_error(tmp_path: Path) -> None:
    logs: list[str] = []

    class _Options:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def _factory(*, prompt, options):
        async def _gen():
            raise RuntimeError("sdk blew up")
            yield  # pragma: no cover - unreachable, makes this an async generator

        return _gen()

    result = await runner.run_one_attempt(
        runner.AttemptContext(user_prompt="quantize", workspace=tmp_path / "ws", quark_root=tmp_path),
        log=logs.append,
        sdk=runner.ClaudeAgentSdk(query=_factory, options_cls=_Options),
    )
    # SDK error captured, not raised.
    assert "sdk blew up" in result.sdk_error
    assert any("WARNING" in line for line in logs)


def test_run_one_attempt_missing_skill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    monkeypatch.setattr(runner, "resolve_skill_path", lambda: tmp_path / "nope_SKILL.md")
    with pytest.raises(FileNotFoundError):
        asyncio.run(
            runner.run_one_attempt(
                runner.AttemptContext(user_prompt="x", workspace=tmp_path / "ws", quark_root=tmp_path),
                sdk=runner.ClaudeAgentSdk(query=lambda **k: iter(()), options_cls=dict),
            )
        )


# --------------------------------------------------------------------------- # result_collector branches #
# --------------------------------------------------------------------------- #
def test_read_text_oserror_on_directory(tmp_path: Path) -> None:
    # Reading a directory raises an OSError that is swallowed.
    assert rc._read_text(tmp_path) is None


async def test_an_attempt_runs_on_the_harness_when_the_platform_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hyperloom_common.llm import llm_config
    from hyperloom.common.deepseek_task import DeepSeekTaskResult

    seen: dict[str, object] = {}

    async def _drive(request, owed=None):
        seen["request"], seen["owed"] = request, owed
        return DeepSeekTaskResult(text="quantized", error="")

    monkeypatch.setattr(llm_config, "resolve_agent_backend", lambda: llm_config.AGENT_BACKEND_DEEPSEEK)
    monkeypatch.setattr(runner, "run_deepseek_task", _drive)
    logs: list[str] = []

    result = await runner.run_one_attempt(
        runner.AttemptContext(user_prompt="quantize", workspace=tmp_path / "ws", quark_root=tmp_path, attempt_number=2),
        model="deepseek-v4-flash",
        log=logs.append,
    )

    request = seen["request"]
    assert request.cwd == tmp_path / "ws"
    assert request.child_env is not None
    assert seen["owed"] is not None
    assert result.sdk_error == ""
    assert any("DeepSeek runner" in line and "attempt=2" in line for line in logs)


def test_an_attempt_is_unfinished_until_it_is_blocked_or_has_an_eval_result(tmp_path: Path) -> None:
    """An attempt that stops after one reply must not read as a quantized model whose path is ``None``.

    The attempt owes the eval report, or the reason it skipped it.
    """
    assert not runner._attempt_finished(tmp_path)

    (tmp_path / "eval_skipped.txt").write_text("no eval environment\n", encoding="utf-8")
    assert runner._attempt_finished(tmp_path)


def test_a_blocked_attempt_is_finished(tmp_path: Path) -> None:
    (tmp_path / "blocked.md").write_text("Calibration dataset unreachable.\n", encoding="utf-8")

    assert runner._attempt_finished(tmp_path)


async def test_an_interactive_attempt_is_not_continued(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its checkpoints wait for an answer a headless session never gets."""
    from hyperloom_common.llm import llm_config
    from hyperloom.common.deepseek_task import DeepSeekTaskResult

    seen: dict[str, object] = {}

    async def _drive(request, owed=None):
        seen["owed"] = owed
        return DeepSeekTaskResult()

    monkeypatch.setattr(llm_config, "resolve_agent_backend", lambda: llm_config.AGENT_BACKEND_DEEPSEEK)
    monkeypatch.setattr(runner, "run_deepseek_task", _drive)

    await runner.run_one_attempt(
        runner.AttemptContext(user_prompt="q", workspace=tmp_path / "ws", quark_root=tmp_path, interactive=True),
    )

    assert seen["owed"] is None
