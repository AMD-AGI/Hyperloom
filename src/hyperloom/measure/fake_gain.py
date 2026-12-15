# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Public names for main's refusals of a fake gain, so the multi-branch toolbox refuses the same requests.

Main refuses six gains that a measurement can show without the candidate being better: a context-copying
speculative draft on a synthetic benchmark, a model-based draft turned on there at another acceptance than InferenceX
records for it, a simulated acceptance in place of a draft the base verifies, a change of a
draft whose acceptance length is simulated, a benchmark-harness flag set otherwise than for the reference, and an
AgentX baseline served with the prefix cache off. Its flow does that in the explore and baseline executors, and
refuses the context-copying draft in the integrate bench and the PRELUDE warm replay too; a test launched through
``hyperloom.measure`` never reaches them. This module re-exports the checks without copying their logic.

``FAKE_GAINS`` is the catalog of the known fake gains. The rule: each newly found fake gain lands as a check, a row
here and a test together; the test sends a minimal example through the real enforcement point named in the row.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.common.launch_log_evidence import observed_server_config_from_log
from hyperloom.contracts.recipe import LaunchConfig
from hyperloom.launch.server_args import harness_flag_change_reason, merge_server_args
from hyperloom.launch.frozen_base import ServerBase
from hyperloom.rounds.spec_decode_golden import (
    GOLDEN_ACCEPTANCE_REFUSAL,
    GoldenLookup,
    golden_acceptance_refusal,
)
from hyperloom.rounds.workload.agentx_prefix_cache import PREFIX_CACHE_OFF_ERROR_CLASS, refuse_cacheless_agentx_baseline
from hyperloom.rounds.spec_decode_context_copy import CONTEXT_COPY_REFUSAL, context_copy_refusal
from hyperloom.rounds.round_folder import RoundFolder, is_round_folder
from hyperloom.rounds.spec_decode_pin import (
    SpeculativeDecodingPinnedError,
    declared_acceptance_reason,
    refuse_unpinned_speculative_change,
)
from inference_suite.argv import remove_server_args
from inference_suite.contracts.layout import SERVER_LOG

#: The ``RequestRejected`` code a candidate is refused under when it changes the draft or simulated acceptance its
#: parent pins; main's grid records the same refusal as a candidate ``serve_flag`` failure.
SPECULATIVE_DECODING_PINNED = "speculative_decoding_pinned"
#: The ``RequestRejected`` code a candidate is refused under when a benchmark-harness flag is in effect for it or its
#: parent alone; main's grid records the same refusal as a candidate ``serve_flag`` failure.
HARNESS_FLAG_CHANGED = "harness_flag_changed"


class RoundUnreadable(ValueError):
    """An inference_suite round whose report or launch breaks its contract: no measurement to judge."""


__all__ = [
    "CONTEXT_COPY_REFUSAL",
    "GOLDEN_ACCEPTANCE_REFUSAL",
    "PREFIX_CACHE_OFF_ERROR_CLASS",
    "FAKE_GAINS",
    "FakeGain",
    "HARNESS_FLAG_CHANGED",
    "RoundUnreadable",
    "SPECULATIVE_DECODING_PINNED",
    "baseline_prefix_cache_refusal",
    "declared_acceptance_refusal",
    "harness_flag_refusal",
    "launch_context_copy_refusal",
    "launch_golden_acceptance_refusal",
    "pinned_speculative_refusal",
]


def _argv(launch: LaunchConfig) -> tuple[str, dict[str, Any]]:
    return launch.server_args, dict(launch.envs)


def launch_context_copy_refusal(base: LaunchConfig, candidate: LaunchConfig) -> str:
    """Why ``candidate`` may not run on a synthetic (InferenceX) benchmark, or ``""``; main's #1904 check."""
    return context_copy_refusal(*_argv(base), *_argv(candidate))


def launch_golden_acceptance_refusal(base: LaunchConfig, candidate: LaunchConfig, lookup: GoldenLookup) -> str:
    """Why ``candidate`` may not turn a model-based draft on over ``base`` on a synthetic (InferenceX) benchmark, or
    ``""``: it must force the acceptance InferenceX records for that draft, which ``lookup`` reads; main's explore
    check."""
    return golden_acceptance_refusal(*_argv(base), *_argv(candidate), lookup)


def declared_acceptance_refusal(base: LaunchConfig, candidate: LaunchConfig) -> str:
    """Why ``candidate`` may not simulate the acceptance of a draft its base verifies, or ``""``; the half of main's
    #1885 that holds on every workload."""
    return declared_acceptance_reason(*_argv(base), *_argv(candidate)) or ""


def pinned_speculative_refusal(base: LaunchConfig, candidate: LaunchConfig) -> str:
    """Why ``candidate`` may not change the draft or simulated acceptance its base pins, or ``""``; main's #1885."""
    try:
        refuse_unpinned_speculative_change(*_argv(base), *_argv(candidate))
    except SpeculativeDecodingPinnedError as error:
        return str(error)
    return ""


def harness_flag_refusal(served: ServerBase, parent: LaunchConfig, candidate: LaunchConfig) -> str:
    """Why ``candidate`` may not be measured against ``parent``, or ``""``: a benchmark-harness flag is in effect for
    one of them alone; main's #2805 check. Each launch is read as its point renders it over the session's ``served``
    base: the base's argv without the options the launch removes from it, then the launch's own arguments, so the
    last of a flag's two spellings decides whether a base that sets it is overridden."""

    def laid_over(launch: LaunchConfig) -> str:
        return merge_server_args(remove_server_args(served.args, launch.remove_args), launch.server_args)

    return harness_flag_change_reason(laid_over(parent), laid_over(candidate)) or ""


def _server_log(round_dir: Path) -> str | None:
    """The server log of a round: the one in its directory, else the newest below it (a warm-up round's launch)."""
    direct = round_dir / SERVER_LOG
    if direct.is_file():
        return str(direct)
    found = sorted(round_dir.rglob(SERVER_LOG), key=lambda path: path.stat().st_mtime)
    return str(found[-1]) if found else None


def baseline_prefix_cache_refusal(round_dir: Path) -> str:
    """Why an AgentX baseline round served with the prefix cache off may not end ``succeeded``, or ``""``.

    ``round_dir`` is the inference_suite run_dir the round landed in; main's #1884 check reads the launch its
    ``launch.json`` records. A round ``round_measurement`` does not call a valid measurement is not the succeeded round
    main checks, and is left alone. A run_dir whose report or launch breaks its contract, or a directory that is no
    run_dir, raises :class:`RoundUnreadable`.
    """
    if not is_round_folder(round_dir):
        raise RoundUnreadable(f"{round_dir}: not an inference_suite run_dir")
    return _suite_round_refusal(round_dir, _server_log(round_dir))


def _suite_round_refusal(run_dir: Path, log: str | None) -> str:
    try:
        folder = RoundFolder.read(run_dir)
    except (OSError, ValueError) as error:
        raise RoundUnreadable(f"{run_dir}: {error}") from error
    if folder.launch is None or not folder.measurement()["valid_measurement"]:
        return ""
    framework = folder.launch.framework.name.value
    return _cacheless_refusal(
        run_dir,
        {
            "framework": framework,
            "observed_server_config": observed_server_config_from_log(log, framework) if log else {},
        },
    )


def _cacheless_refusal(run_dir: Path, evidence: dict[str, Any]) -> str:
    measured: dict[str, Any] = {"status": "succeeded", "workspace": str(run_dir), "launch_evidence": evidence}
    refuse_cacheless_agentx_baseline(measured)
    return str(measured.get("error") or "") if measured["status"] != "succeeded" else ""


@dataclass(frozen=True)
class FakeGain:
    """One known fake gain: how it shows, what refuses it, and where."""

    name: str
    shows_as: str
    refusal_code: str  # the ``RequestRejected`` code, or the prefix of the failure reason the executor writes
    check: Callable[..., str]
    where: str  # "acceptance" (before anything launches) or "executor" (the round that ran)


_ACCEPTANCE = "acceptance"

FAKE_GAINS = (
    FakeGain(
        name="context_copy_draft_on_synthetic",
        shows_as="A speculative draft that copies the context accepts nearly every token of a synthetic benchmark.",
        refusal_code=CONTEXT_COPY_REFUSAL,
        check=launch_context_copy_refusal,
        where=_ACCEPTANCE,
    ),
    FakeGain(
        name="model_draft_on_synthetic_off_golden",
        shows_as=(
            "A model-based draft turned on over a base without one accepts a synthetic benchmark's repetition loops "
            "far above what InferenceX records for it on real prompts."
        ),
        refusal_code=GOLDEN_ACCEPTANCE_REFUSAL,
        check=launch_golden_acceptance_refusal,
        where=_ACCEPTANCE,
    ),
    FakeGain(
        name="declared_acceptance_over_verified_draft",
        shows_as="Simulating the acceptance of a draft the parent verifies reports a declared length, not a measured one.",
        refusal_code=SPECULATIVE_DECODING_PINNED,
        check=declared_acceptance_refusal,
        where=_ACCEPTANCE,
    ),
    FakeGain(
        name=SPECULATIVE_DECODING_PINNED,
        shows_as="Changing a draft whose acceptance length the parent simulates moves the number without a real draft.",
        refusal_code=SPECULATIVE_DECODING_PINNED,
        check=pinned_speculative_refusal,
        where=_ACCEPTANCE,
    ),
    FakeGain(
        name="benchmark_harness_flag_differs",
        shows_as=(
            "A benchmark-harness flag such as --no-enable-prefix-caching, in effect for a candidate and not its parent "
            "or the reverse, measures the two under different conditions and is not a lever."
        ),
        refusal_code=HARNESS_FLAG_CHANGED,
        check=harness_flag_refusal,
        where=_ACCEPTANCE,
    ),
    FakeGain(
        name="agentx_baseline_prefix_cache_off",
        shows_as="An AgentX baseline served with the prefix cache off makes every later candidate look faster.",
        refusal_code=PREFIX_CACHE_OFF_ERROR_CLASS,
        check=baseline_prefix_cache_refusal,
        where="executor",
    ),
)
