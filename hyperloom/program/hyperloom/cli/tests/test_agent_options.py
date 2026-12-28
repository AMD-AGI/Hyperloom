# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--max-rounds``: how many map rounds a session's component agents get."""

from __future__ import annotations

import pytest

from hyperloom.cli import options as cli_options
from hyperloom.session import local_peers
from hyperloom.session.settings import RunSettings

#: A workload with nothing left for this machine to tell: the model's directory is not read for a precision.
WORKLOAD = [
    *("--model", "/models/Llama-3-8B", "--framework", "vllm", "--tp", "2", "--isl", "1024", "--osl", "512"),
    *("--conc", "16", "--precision", "fp8", "--workload", "inferencex", "--gpu-type", "mi300x"),
]
AGENT = ["--autonomous-agent", "/agents/a"]


@pytest.fixture(autouse=True)
def one_test_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """One test of the workload's TP fits where the session measures, whatever cards this machine has."""
    monkeypatch.setattr(local_peers, "machine_parallel_tests", lambda tp: 1)


def _settings(*extra: str) -> RunSettings:
    args = cli_options.build_parser().parse_args(["run", *WORKLOAD, *extra])
    return cli_options.settings_from(args)


def test_a_session_gets_one_map_round_unless_asked() -> None:
    assert _settings().map_rounds == 1
    assert _settings(*AGENT).map_rounds == 1


def test_the_count_asked_for_is_the_session_s_setting() -> None:
    assert _settings(*AGENT, "--max-rounds", "3").map_rounds == 3
    assert _settings("--max-rounds", "1").map_rounds == 1


@pytest.mark.parametrize("count", ["0", "-2"])
def test_a_count_below_one_is_a_usage_error(count: str) -> None:
    with pytest.raises(ValueError, match="--max-rounds must be at least 1"):
        _settings(*AGENT, "--max-rounds", count)


def test_more_than_one_round_with_no_agent_is_a_usage_error() -> None:
    with pytest.raises(ValueError, match="--max-rounds needs an --autonomous-agent"):
        _settings("--max-rounds", "2")


def test_a_resume_takes_the_session_s_count_and_no_other() -> None:
    args = cli_options.build_parser().parse_args(["run", "--resume", "s", "--max-rounds", "2"])

    with pytest.raises(ValueError, match="--resume takes the session's own settings.*given: .*map_rounds"):
        cli_options.refuse_options_beside_resume(args)


def test_the_help_says_what_a_round_is_and_who_must_approve_it(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli_options.build_parser().parse_args(["run", "--help"])

    text = " ".join(capsys.readouterr().out.split())
    assert "--max-rounds N" in text
    assert "maps again from the integration head" in text and "takes --no-review-gate" in text
