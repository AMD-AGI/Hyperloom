# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import errno
import importlib
import shlex
import sys
import time
from pathlib import Path

import pytest

from hyperloom.common import failure_signature
from hyperloom.measure import failures, returncodes
from hyperloom.measure.tests import test_log_causes
from hyperloom.measure.failures import (
    CARDS_UNOBSERVABLE,
    LOG_TAIL_CHARS,
    Disposition,
    FailureClass,
    FailureClassification,
    FailureEvidence,
    StepFailure,
    classify_test_failure,
    decides_test,
)
from inference_suite import WARMUP_ERROR_PREFIX, framework_version
from inference_suite.contracts import Deadlines, FailedStep
from inference_suite.framework_probe import FrameworkProbeError, probe_install, run_probe
from inference_suite.frameworks import Framework
from inference_suite.recipe.image_version import recipe_image_facts
from inference_suite.runtime.watch import GPU_FAULT_GRACE_SEC, ServerWatch

IMPORT_ERROR_LOG = (
    "Traceback (most recent call last):\n  File \"x.py\", line 1\nModuleNotFoundError: No module named 'sglang_patch'\n"
)


#: The kind of the signature table, then the line of the log that states it.
IMPORT_ERROR_REASON = f"{failure_signature.IMPORT_ERROR}: ModuleNotFoundError: No module named 'sglang_patch'"


def test_the_hosted_return_codes_are_distinct_negative_and_clear_of_the_local_sentinels() -> None:
    codes = [v for k, v in vars(returncodes).items() if k.endswith("_RC") and isinstance(v, int)]
    assert len(codes) == len(set(codes)) == 5 and all(code < 0 for code in codes)
    mod = importlib.import_module("hyperloom.rounds.round_stops")
    local = {v for k, v in vars(mod).items() if k.endswith(("_RC", "_RETURNCODE")) and isinstance(v, int)}
    assert local, "no local sentinel found: the collection is stale"
    assert not local & set(codes)


def test_a_server_that_was_not_ready_in_time_is_the_candidates_failure_unless_its_log_names_another_cause() -> None:
    boot = returncodes.SERVER_BOOT_TIMEOUT_RC
    slow = classify_test_failure(
        returncode=boot,
        evidence=FailureEvidence(logs=("[aiter] TunableOp: tuning gemm 17/4096\n",), detail="not ready within 1800s"),
    )
    bare = classify_test_failure(returncode=boot)
    crashed = classify_test_failure(
        returncode=boot, evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG,), detail="not ready within 1800s")
    )
    bound = classify_test_failure(
        returncode=boot,
        evidence=FailureEvidence(logs=("[Errno 98] address already in use",), detail="not ready within 1800s"),
    )

    assert (slow.failure_class, slow.failure_reason) == (
        FailureClass.CANDIDATE,
        "server_boot_timeout: not ready within 1800s",
    )
    assert (bare.failure_class, bare.failure_reason) == (FailureClass.CANDIDATE, "server_boot_timeout")
    assert (crashed.failure_class, crashed.failure_reason) == (FailureClass.CANDIDATE, IMPORT_ERROR_REASON)
    assert (bound.failure_class, bound.failure_reason) == (FailureClass.INFRA, "port_in_use")


#: A full disk as sglang's Triton cache met it in the server's log, and as the runner's own stderr carries it.
QUOTA_IN_SERVER_LOG = (
    'Traceback (most recent call last):\n  File "triton/runtime/cache.py", line 88, in put\n'
    "OSError: [Errno 122] Disk quota exceeded: '/work/.cache/triton/k.json'\n"
)
NO_SPACE_IN_RUNNER_STDERR = "shutil.Error: [Errno 28] No space left on device: '/work/out/rounds.json'\n"


@pytest.mark.parametrize(
    ("logs", "line"),
    [
        (["", QUOTA_IN_SERVER_LOG], "OSError: [Errno 122] Disk quota exceeded: '/work/.cache/triton/k.json'"),
        ([NO_SPACE_IN_RUNNER_STDERR, ""], "shutil.Error: [Errno 28] No space left on device: '/work/out/rounds.json'"),
        (["write failed: Disk quota exceeded"], "write failed: Disk quota exceeded"),
        (["cc1plus: fatal error: No space left on device"], "cc1plus: fatal error: No space left on device"),
    ],
    ids=["edquot_server", "enospc_runner", "edquot_words", "enospc_words"],
)
def test_a_full_disk_in_the_runners_or_the_servers_output_is_an_infrastructure_failure(logs, line) -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=tuple(logs)))
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.INFRA, f"{failures.DISK_FULL}: {line}")


#: What a variant aborted in its AgentX dependency set-up records as its error: the git fetch of the replay client
#: timed out, before any server started.
GIT_FETCH_STALL = (
    "subprocess.TimeoutExpired: Command ['git', '-C', '/w/scratch/cache/InferenceX-e625d03f', 'submodule', 'update', "
    "'--init', '--recursive', '--', 'inferencex-e2e/utils/aiperf'] timed out after 300 seconds\n"
)


def test_a_git_fetch_of_the_benchmarks_own_dependencies_that_timed_out_is_an_infrastructure_failure() -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(GIT_FETCH_STALL,)))

    assert verdict.failure_class is FailureClass.INFRA
    assert verdict.failure_reason.startswith(f"{failures.GIT_FETCH_TIMEOUT}: subprocess.TimeoutExpired: Command ['git'")


#: What the replay client of an AgentX round prints when the Hub refuses its trace dataset, in the words
#: huggingface_hub raises once its retries are spent; the warning before each retry comes first.
HUB_REFUSAL = "429 Too Many Requests: you have reached your 'api' rate limit."
HUB_REFUSED_CLIENT_LOG = (
    "Loading traces via aiperf public-dataset: example_traces_000000 (example-org/example-traces)\n"
    "HTTP Error 429 thrown while requesting GET https://huggingface.co/api/datasets/example-org/example-traces"
    "/revision/main\n"
    "Error: Hugging Face Hub request failed.\n"
    f"{HUB_REFUSAL}\n"
    "Retry after 60 seconds (0/1000 requests remaining in current 300s window).\n"
    "Failed to load tokenizer example-org/example-model\n"
)


def test_a_download_the_hub_refused_for_its_rate_limit_is_an_infrastructure_failure() -> None:
    verdict = classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(
            logs=("AgentX benchmark client failed with exit code 1",), client_logs=(HUB_REFUSED_CLIENT_LOG,)
        ),
    )

    assert (verdict.failure_class, verdict.failure_reason) == (
        FailureClass.INFRA,
        f"{failures.HUB_RATE_LIMITED}: {HUB_REFUSAL}",
    )


def test_a_client_log_is_not_read_for_a_candidates_signature_nor_a_retried_429() -> None:
    retried = "HTTP Error 429 thrown while requesting HEAD https://huggingface.co/datasets/x/resolve/main/README.md\n"
    tokenizer = "Failed to load tokenizer example-org/example-model\n"

    verdict = classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(
            logs=("AgentX benchmark client failed with exit code 1",), client_logs=(retried + tokenizer,)
        ),
    )

    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.UNCLEAR, failures.NO_KNOWN_SIGNATURE_REASON)
    assert (
        classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(tokenizer,))).failure_class
        is FailureClass.CANDIDATE
    ), "the same line, from the server"


#: The staged client's warmup abort, as it logs a request the server refused for its length; the line that follows is
#: the abort the client always logs.
WARMUP_OVERFLOW_LINE = (
    "04:15:03.501 WARNING  Terminal warmup failure for trace 03e110ac; aborting run early (broadcasting "
    f'ProfileCancelCommand); {WARMUP_ERROR_PREFIX}code=400 type=\'Bad Request\' message=\'{{"error":{{"message":'
    "\"This model's maximum context length is 262144 tokens. However, your prompt contains 757918 tokens.\"}}' "
    "(callback_handler.py:310)"
)
WARMUP_ABORTED = "04:15:03.502 WARNING  Run aborted (warmup_failure): A root AgentX warmup request failed.\n"


def _client_failed(client_log: str) -> FailureClassification:
    return classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(
            logs=("AgentX benchmark client failed with exit code 1",),
            client_logs=(client_log,),
            step_failure=StepFailure(FailedStep.CLIENT_FAILED, "the AgentX client exited with code 1"),
        ),
    )


def test_a_warmup_request_refused_for_its_length_is_the_candidates_and_decides_the_test() -> None:
    verdict = _client_failed(f"{WARMUP_OVERFLOW_LINE}\n{WARMUP_ABORTED}")

    assert verdict.failure_class is FailureClass.CANDIDATE
    assert verdict.failure_reason.startswith(f"{failures.AGENTX_CONTEXT_OVERFLOW}: ")
    assert "maximum context length is 262144" in verdict.failure_reason
    assert decides_test(verdict)


@pytest.mark.parametrize(
    "client_log",
    [
        pytest.param(
            WARMUP_OVERFLOW_LINE.replace("maximum context length", "upstream connect error"), id="another-refusal"
        ),
        pytest.param(
            "Terminal warmup failure for trace 03e110ac; aborting run early (broadcasting ProfileCancelCommand).\n"
            "--max-model-len 262144 caps the context length\n",
            id="client-as-released",
        ),
    ],
)
def test_a_warmup_abort_the_server_did_not_refuse_for_its_length_stays_unclear(client_log: str) -> None:
    verdict = _client_failed(f"{client_log}\n{WARMUP_ABORTED}")

    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.UNCLEAR, failures.NO_KNOWN_SIGNATURE_REASON)


def test_a_timeout_of_any_other_command_stays_unclear() -> None:
    other = "subprocess.TimeoutExpired: Command ['python3', 'bench.py'] timed out after 300 seconds\n"

    assert (
        classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(other,))).failure_class
        is FailureClass.UNCLEAR
    )


def test_a_full_disk_beats_the_candidate_signature_and_the_boot_timeout_it_caused() -> None:
    with_import = classify_test_failure(
        returncode=1, evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG + QUOTA_IN_SERVER_LOG,))
    )
    slow = classify_test_failure(
        returncode=returncodes.SERVER_BOOT_TIMEOUT_RC,
        evidence=FailureEvidence(logs=(QUOTA_IN_SERVER_LOG,), detail="not ready within 1800s"),
    )

    assert with_import.failure_class is FailureClass.INFRA and with_import.failure_reason.startswith("disk_full: ")
    assert slow.failure_class is FailureClass.INFRA and slow.failure_reason.startswith("disk_full: ")


def test_a_full_disk_does_not_turn_a_class_the_runner_reported_or_another_errno_into_infra() -> None:
    rejected = classify_test_failure(
        returncode=0, error_class="spec_rejected", evidence=FailureEvidence(logs=(QUOTA_IN_SERVER_LOG,))
    )
    other = classify_test_failure(
        returncode=1, evidence=FailureEvidence(logs=("OSError: [Errno 13] Permission denied: '/x'\n",))
    )

    assert rejected.disposition is Disposition.PROGRAM_ERROR
    assert (other.failure_class, other.failure_reason) == (
        FailureClass.UNCLEAR,
        "python_exception: OSError: [Errno 13] Permission denied: '/x'",
    )


def test_a_runner_that_reports_a_full_disk_is_an_infrastructure_failure() -> None:
    verdict = classify_test_failure(returncode=0, error_class=failures.DISK_FULL)
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.INFRA, "disk_full")
    assert failures.is_disk_full(OSError(errno.EDQUOT, "Disk quota exceeded"))
    assert failures.is_disk_full(OSError(errno.ENOSPC, "No space left on device"))
    assert not failures.is_disk_full(OSError(errno.EACCES, "Permission denied"))
    assert not failures.is_disk_full(ValueError("Disk quota exceeded"))


def test_a_clean_exit_is_a_success() -> None:
    verdict = classify_test_failure(returncode=0)
    assert verdict.disposition is Disposition.SUCCEEDED and verdict.failure_class is None


def test_a_known_failure_signature_is_a_candidate_failure_named_by_the_signature() -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=("", IMPORT_ERROR_LOG)))
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.CANDIDATE, IMPORT_ERROR_REASON)


def test_a_non_zero_exit_without_a_known_signature_is_unclear() -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=("segfault somewhere\n",)))
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.UNCLEAR, "no_known_signature")


def test_a_timeout_is_unclear_even_when_the_log_carries_a_signature() -> None:
    verdict = classify_test_failure(returncode=-9, timed_out=True, evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG,)))
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.UNCLEAR, "timeout")


@pytest.mark.parametrize(
    "error_class",
    ["node_fault", "preflight_mismatch", "runner_start_failed", "runner_lost", "archive_failed", "no_spec"],
)
def test_runner_and_platform_error_classes_are_infrastructure_whatever_the_log_says(error_class: str) -> None:
    verdict = classify_test_failure(
        returncode=1, error_class=error_class, evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG,))
    )
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.INFRA, error_class)


# A runner refused its cards' list is not retried: another sandbox would be refused alike.
@pytest.mark.parametrize("error_class", ["spec_rejected", "result_rejected", CARDS_UNOBSERVABLE])
def test_a_rejected_spec_or_result_is_a_program_error_with_no_failure_class(error_class: str) -> None:
    verdict = classify_test_failure(
        returncode=1, error_class=error_class, evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG,))
    )
    assert verdict.disposition is Disposition.PROGRAM_ERROR
    assert verdict.failure_class is None and verdict.failure_reason == error_class


def test_an_error_class_nobody_handles_is_a_program_error_not_a_candidate_failure() -> None:
    verdict = classify_test_failure(
        returncode=1, error_class="brand_new_thing", evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG,))
    )
    assert verdict.disposition is Disposition.PROGRAM_ERROR
    assert verdict.failure_reason == "unknown_error_class:brand_new_thing"


def test_a_checkpoint_stop_reported_as_an_error_class_is_the_candidates_ruling_not_a_program_error() -> None:
    verdict = classify_test_failure(returncode=0, error_class="agentx_early_stop")
    assert (verdict.disposition, verdict.failure_class) == (Disposition.FAILED, FailureClass.CANDIDATE)


@pytest.mark.parametrize(
    ("returncode", "disposition", "failure_class", "reason"),
    [
        (returncodes.HOSTED_RUNNER_UNAVAILABLE_RC, Disposition.FAILED, FailureClass.INFRA, "runner_unavailable"),
        (returncodes.HOSTED_INFRA_FAILURE_RC, Disposition.FAILED, FailureClass.INFRA, "infra_failure"),
        (returncodes.HOSTED_SPEC_REJECTED_RC, Disposition.PROGRAM_ERROR, None, "spec_rejected"),
        (returncodes.HOSTED_RESULT_REJECTED_RC, Disposition.PROGRAM_ERROR, None, "result_rejected"),
        (-915, Disposition.STOPPED, None, "session_time_exhausted"),
        (-917, Disposition.STOPPED, None, "orchestrator_cancelled"),
        (-919, Disposition.FAILED, FailureClass.CANDIDATE, "agentx_early_stop"),
    ],
)
def test_the_sentinel_return_codes_classify_by_what_they_mean(returncode, disposition, failure_class, reason) -> None:
    verdict = classify_test_failure(returncode=returncode, evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG,)))
    assert (verdict.disposition, verdict.failure_class, verdict.failure_reason) == (disposition, failure_class, reason)


def test_the_same_log_gets_the_same_class_however_much_older_log_comes_before_it() -> None:
    short = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG,)))
    long = classify_test_failure(
        returncode=1, evidence=FailureEvidence(logs=("noise line\n" * (LOG_TAIL_CHARS // 4) + IMPORT_ERROR_LOG,))
    )
    assert short == long and short.failure_class is FailureClass.CANDIDATE


def test_a_signature_older_than_the_tail_is_not_read() -> None:
    padding = ("y" * 100 + "\n") * (LOG_TAIL_CHARS // 100)
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG + padding,)))
    assert verdict.failure_class is FailureClass.UNCLEAR


def test_one_enormous_line_cannot_stall_the_classifier() -> None:
    started = time.monotonic()
    verdict = classify_test_failure(
        returncode=1, evidence=FailureEvidence(logs=("x" * 1_000_000 + "\n" + IMPORT_ERROR_LOG,))
    )
    assert time.monotonic() - started < 5
    assert verdict.failure_class is FailureClass.CANDIDATE
    assert (
        classify_test_failure(returncode=1, evidence=FailureEvidence(logs=("x" * 1_000_000,))).failure_class
        is FailureClass.UNCLEAR
    )


def test_a_classification_cannot_be_built_incoherent() -> None:
    with pytest.raises(ValueError, match="exactly when"):
        FailureClassification(Disposition.FAILED)
    with pytest.raises(ValueError, match="exactly when"):
        FailureClassification(Disposition.PROGRAM_ERROR, FailureClass.INFRA, "x")
    with pytest.raises(ValueError, match="names its reason"):
        FailureClassification(Disposition.STOPPED)
    with pytest.raises(ValueError, match="no failure reason"):
        FailureClassification(Disposition.SUCCEEDED, failure_reason="x")


BIND_LOG = (
    "INFO launching server\n"
    "ERROR:    [Errno 98] error while attempting to bind on address ('0.0.0.0', 30000): address already in use\n"
)


def test_a_port_taken_between_choosing_and_binding_is_an_infrastructure_failure() -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(BIND_LOG,)))
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.INFRA, "port_in_use")


def test_either_phrase_of_the_bind_failure_is_enough_and_it_beats_a_candidate_signature() -> None:
    assert (
        classify_test_failure(
            returncode=1, evidence=FailureEvidence(logs=("OSError: Address Already In Use",))
        ).failure_class
        is FailureClass.INFRA
    )
    assert (
        classify_test_failure(returncode=1, evidence=FailureEvidence(logs=("OSError: [Errno 98]",))).failure_class
        is FailureClass.INFRA
    )
    both = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG + BIND_LOG,)))
    assert both.failure_class is FailureClass.INFRA


def test_a_successful_exit_is_not_changed_by_a_bind_message_in_its_log() -> None:
    assert (
        classify_test_failure(returncode=0, evidence=FailureEvidence(logs=(BIND_LOG,))).disposition
        is Disposition.SUCCEEDED
    )


TRACEBACK_LOG = 'Traceback (most recent call last):\n  File "x.py", line 1\nRuntimeError: boom\n'


@pytest.mark.parametrize(
    ("step", "failure_class", "reason"),
    [
        (FailedStep.PORT_IN_USE, FailureClass.INFRA, "port_in_use"),
        (FailedStep.GPUS_UNAVAILABLE, FailureClass.INFRA, "host_gpus_unavailable"),
        (FailedStep.SERVER_SILENT_BEFORE_READY, FailureClass.INFRA, "hung_before_ready"),
        (FailedStep.TEARDOWN_INCOMPLETE, FailureClass.INFRA, "teardown_incomplete"),
        (FailedStep.PROFILE_REFUSED, FailureClass.INFRA, "profile_refused"),
        (FailedStep.SERVER_STALLED, FailureClass.UNCLEAR, "server_stalled"),
        (FailedStep.SERVER_BOOT_TIMEOUT, FailureClass.CANDIDATE, "server_boot_timeout"),
    ],
)
def test_the_step_a_round_failed_at_names_a_cause_its_log_does_not(step, failure_class, reason) -> None:
    """``port_in_use`` is the suite's own refusal, which leaves no bind error in the log; a traceback is no cause."""
    for logs in ([], [TRACEBACK_LOG]):
        verdict = classify_test_failure(
            returncode=1, evidence=FailureEvidence(logs=tuple(logs), step_failure=StepFailure(step))
        )
        assert (verdict.failure_class, verdict.failure_reason) == (failure_class, reason)


@pytest.mark.parametrize(
    ("step", "detail"),
    [
        (FailedStep.FLAG_UNKNOWN, "the user layer: unrecognized arguments: --foo-bar 1"),
        (
            FailedStep.FLAG_UNKNOWN,
            "the user layer: argument --attention-backend: invalid choice: 'nonexistent' (choose from 'fa3', 'triton')",
        ),
        (
            FailedStep.GOLDEN_OWNED_TOUCHED,
            "the user layer sets golden-owned --speculative-config.method, --speculative-config.num_speculative_tokens",
        ),
    ],
    ids=["bad_flag", "bad_choice", "golden_owned"],
)
@pytest.mark.parametrize("logs", [[], [TRACEBACK_LOG]])
def test_a_command_line_the_suite_refused_before_boot_is_a_candidate_serve_flag_quoting_the_refusal(
    step, detail, logs
) -> None:
    """The suite checks the argv before the server starts, so no server log states the refusal; its report does."""
    verdict = classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(logs=tuple(logs), step_failure=StepFailure(step, detail)),
    )
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.CANDIDATE, f"serve_flag: {detail}")
    assert decides_test(verdict)


@pytest.mark.parametrize("step", [FailedStep.FLAG_UNKNOWN, FailedStep.GOLDEN_OWNED_TOUCHED])
def test_a_command_line_refusal_without_a_detail_is_still_a_candidate_serve_flag(step) -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(step_failure=StepFailure(step)))
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.CANDIDATE, "serve_flag")


def test_a_launch_the_suite_refused_for_breaking_a_pin_is_a_candidate_failure_quoting_the_pin() -> None:
    detail = "--max-model-len 131072 is pinned; the user layer sets --max-model-len 4096"
    verdict = classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(step_failure=StepFailure(FailedStep.PINNED_ARG_CHANGED, detail)),
    )
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.CANDIDATE, f"pinned_arg_changed: {detail}")
    assert decides_test(verdict)


def _unknown_framework(detail: str, framework_changed: bool, logs: tuple[str, ...] = ()) -> FailureClassification:
    return classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(
            logs=logs,
            step_failure=StepFailure(FailedStep.FRAMEWORK_VERSION_UNKNOWN, detail),
            framework_changed=framework_changed,
        ),
    )


def _bare_interpreter(tmp_path: Path) -> str:
    """An interpreter that sees the standard library only, so no framework package is importable from it."""
    script = tmp_path / "bare-python"
    script.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -I -S "$@"\n')
    script.chmod(0o755)
    return str(script)


#: A framework the serving interpreter cannot import is the image's unless the test laid a rebuilt framework.
_UNIMPORTABLE_VERDICTS = pytest.mark.parametrize(
    ("framework_changed", "failure_class", "reason", "decides"),
    [
        (False, FailureClass.INFRA, "framework_unimportable", False),
        (True, FailureClass.CANDIDATE, failure_signature.IMPORT_ERROR, True),
    ],
    ids=["image", "farm"],
)


@_UNIMPORTABLE_VERDICTS
def test_a_serving_interpreter_without_the_framework_is_the_image_unless_the_test_changed_the_framework(
    tmp_path: Path, framework_changed, failure_class, reason, decides
) -> None:
    """The suite probes the install before boot, so no server log says it; the probe's detail is quoted over the log's."""
    with pytest.raises(FrameworkProbeError) as refused:
        probe_install(_bare_interpreter(tmp_path), Framework.SGLANG, {}, cwd=tmp_path)
    detail = str(refused.value)
    verdict = _unknown_framework(detail, framework_changed, logs=(TRACEBACK_LOG,))
    assert detail.endswith("cannot import sglang")
    assert (verdict.failure_class, verdict.failure_reason) == (failure_class, f"{reason}: {detail}")
    assert decides_test(verdict) is decides


@_UNIMPORTABLE_VERDICTS
def test_a_framework_whose_import_raised_in_the_probe_is_classified_quoting_the_import_line(
    tmp_path: Path, framework_changed, failure_class, reason, decides
) -> None:
    with pytest.raises(FrameworkProbeError) as refused:
        run_probe(_bare_interpreter(tmp_path), "import sglang_patch", (), {}, cwd=tmp_path)
    verdict = _unknown_framework(str(refused.value), framework_changed)
    line = "ModuleNotFoundError: No module named 'sglang_patch'"
    assert (verdict.failure_class, verdict.failure_reason) == (failure_class, f"{reason}: {line}")
    assert decides_test(verdict) is decides


@pytest.mark.parametrize("framework_changed", [False, True], ids=["image", "farm"])
def test_a_probe_that_says_nothing_of_the_framework_leaves_the_verdict_to_the_log(
    tmp_path: Path, framework_changed: bool
) -> None:
    """A probe that could not start or that failed for another reason, or a version that cannot be read, says nothing
    of the install: it is left to the logs as if no step were named, so the test is run again."""
    details = [framework_version.check(None, recipe_image_facts("lmsysorg/sglang:v0.5.0-rocm700", None)).detail]  # type: ignore[union-attr]
    for python, program in ((str(tmp_path / "no-such-python"), "pass"), (_bare_interpreter(tmp_path), "1/0")):
        with pytest.raises(FrameworkProbeError) as refused:
            run_probe(python, program, (), {}, cwd=tmp_path)
        details.append(str(refused.value))
    for detail in details:
        verdict = _unknown_framework(detail, framework_changed)
        assert verdict == classify_test_failure(returncode=1, evidence=FailureEvidence()), detail


@pytest.mark.parametrize(
    ("detail", "unimportable"),
    [
        pytest.param("the probe ran\n/opt/py/bin/python cannot import sglang", True, id="last-line"),
        pytest.param("/opt/py/bin/python cannot import sglang\n", True, id="trailing-newline"),
        pytest.param("/opt/py/bin/python cannot import sglang\nthen the probe ran past 60 s", False, id="mid-line"),
    ],
)
def test_the_probe_answer_counts_only_at_the_end_of_the_detail(detail: str, unimportable: bool) -> None:
    """The probe says ``<python> cannot import <package>`` as the whole detail, so a line inside it that ends so is no
    answer of the probe."""
    verdict = _unknown_framework(detail, framework_changed=True)
    assert (verdict.failure_class is FailureClass.CANDIDATE) is unimportable


def test_a_stalled_server_is_unclear_and_does_not_settle_the_test_whatever_its_log_says() -> None:
    verdict = classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(
            logs=(TRACEBACK_LOG, IMPORT_ERROR_LOG), step_failure=StepFailure(FailedStep.SERVER_STALLED)
        ),
    )
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.UNCLEAR, "server_stalled")
    assert not decides_test(verdict)


@pytest.mark.parametrize(
    ("last_line", "reason"),
    [
        ("Async signal handler still waiting", "profiler_hung: Async signal handler still waiting"),
        ("", "profiler_hung"),
    ],
    ids=["quotes_the_log", "empty_log"],
)
def test_a_server_that_stalled_with_its_profile_window_open_is_an_infrastructure_failure_whatever_its_log_says(
    last_line: str, reason: str
) -> None:
    stall = StepFailure(FailedStep.SERVER_STALLED, profile_stall=last_line)

    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(TRACEBACK_LOG,), step_failure=stall))

    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.INFRA, reason)
    assert not decides_test(verdict)


_UNANSWERED_STOP = "/stop_profile: timed out"


def _client_failed_beside_an_unanswered_stop(*logs: str, client_log: str = "") -> FailureClassification:
    stall = StepFailure(FailedStep.CLIENT_FAILED, "the AgentX client exited with code 1", _UNANSWERED_STOP)
    evidence = FailureEvidence(logs=logs, client_logs=(client_log,), step_failure=stall)
    return classify_test_failure(returncode=1, evidence=evidence)


@pytest.mark.parametrize(
    "logs",
    [("AgentX benchmark client failed with exit code 1",), (TRACEBACK_LOG,)],
    ids=["no_signature", "a_python_exception"],
)
def test_a_client_that_failed_beside_a_stop_profile_its_server_never_answered_is_the_profilers_failure(
    logs: tuple[str, ...],
) -> None:
    """The server answered nothing for the control request's ten minutes, so the replay's failure is not the candidate's."""
    verdict = _client_failed_beside_an_unanswered_stop(*logs)

    assert verdict.failure_class is FailureClass.INFRA
    assert verdict.failure_reason == f"profiler_stop_timed_out: {_UNANSWERED_STOP}"
    assert not decides_test(verdict)


def test_a_failure_a_candidate_is_known_to_cause_stays_the_candidates_beside_an_unanswered_stop_profile() -> None:
    verdict = _client_failed_beside_an_unanswered_stop(IMPORT_ERROR_LOG)
    assert verdict.failure_class is FailureClass.CANDIDATE
    assert verdict.failure_reason.startswith("import_error")

    overflow = _client_failed_beside_an_unanswered_stop(client_log=f"{WARMUP_OVERFLOW_LINE}\n{WARMUP_ABORTED}")
    assert overflow.failure_class is FailureClass.CANDIDATE
    assert overflow.failure_reason.startswith(f"{failures.AGENTX_CONTEXT_OVERFLOW}: ")


def test_a_profile_stall_named_beside_another_step_does_not_turn_it_into_the_profilers_failure() -> None:
    stall = StepFailure(FailedStep.PORT_IN_USE, profile_stall="handler still waiting")

    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(step_failure=stall))

    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.INFRA, "port_in_use")


#: What vLLM's engine logs when a worker died under it: a Python exception, which alone reads as an unclear failure.
_ENGINE_DIED_LOG = (
    "ERROR [core.py:1586] EngineCore encountered a fatal error.\n"
    "ERROR [core.py:1586] RuntimeError: cancelled\n"
    "RuntimeError: Engine core process EngineCore died unexpectedly.\n"
)
_ENGINE_DIED_DETAIL = "EngineCore encountered a fatal error.\nRuntimeError: cancelled"


@pytest.mark.parametrize(
    ("detail", "reason"),
    [
        (_ENGINE_DIED_DETAIL, "profiler_died: EngineCore encountered a fatal error. RuntimeError: cancelled"),
        ("", "profiler_died"),
    ],
    ids=["quotes_the_detail", "no_detail"],
)
def test_a_server_that_died_with_its_profile_window_open_is_an_infrastructure_failure(detail: str, reason: str) -> None:
    death = StepFailure(FailedStep.SERVER_DIED, detail, profile_death=True)

    verdict = classify_test_failure(
        returncode=1, evidence=FailureEvidence(logs=(_ENGINE_DIED_LOG,), step_failure=death)
    )

    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.INFRA, reason)
    assert not decides_test(verdict)


def test_a_server_that_died_outside_its_profile_window_is_left_to_its_logs() -> None:
    death = StepFailure(FailedStep.SERVER_DIED, _ENGINE_DIED_DETAIL)

    verdict = classify_test_failure(
        returncode=1, evidence=FailureEvidence(logs=(_ENGINE_DIED_LOG,), step_failure=death)
    )

    assert verdict.failure_class is FailureClass.UNCLEAR
    assert verdict.failure_reason == "python_exception: RuntimeError: Engine core process EngineCore died unexpectedly."


def test_a_known_candidate_failure_in_the_profile_window_stays_the_candidates() -> None:
    death = StepFailure(FailedStep.SERVER_DIED, "worker died", profile_death=True)

    verdict = classify_test_failure(
        returncode=1, evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG,), step_failure=death)
    )

    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.CANDIDATE, IMPORT_ERROR_REASON)


def test_a_boot_timeout_step_yields_to_a_cause_its_log_names_as_its_return_code_does() -> None:
    verdict = classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(logs=(IMPORT_ERROR_LOG,), step_failure=StepFailure(FailedStep.SERVER_BOOT_TIMEOUT)),
    )
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.CANDIDATE, IMPORT_ERROR_REASON)


def test_a_boot_stopped_for_a_gpu_fault_is_named_by_the_line_that_reports_it() -> None:
    line = "Warning: Queue error - HSA_STATUS_ERROR_MEMORY_FAULT"
    verdict = classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(
            logs=(f"world_size=4 rank=3\n{line}\n",), step_failure=StepFailure(FailedStep.SERVER_GPU_FAULT)
        ),
    )
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.CANDIDATE, f"hip_runtime_error: {line}")
    assert decides_test(verdict)


@pytest.mark.parametrize("logs", [(), ("world_size=4 rank=3\nstill waiting for rank 3\n",)], ids=["none", "outgrown"])
def test_a_boot_stopped_for_a_gpu_fault_its_logs_no_longer_hold_is_named_by_the_stop(tmp_path, logs) -> None:
    status = "HSA_STATUS_ERROR_MEMORY_FAULT"
    log = tmp_path / "server.log"
    log.write_text(f"{'[rank 3] ' * 400}Warning: Queue error - {status}\n", encoding="utf-8")
    boot = ServerWatch(log, 0, Deadlines(boot_sec=3600, round_sec=7200, eval_sec=600, silence_sec=1800), now=0.0)
    boot.advance(0.0)
    stop = boot.faulted(GPU_FAULT_GRACE_SEC)

    verdict = classify_test_failure(
        returncode=1, evidence=FailureEvidence(logs=logs, step_failure=StepFailure(stop.step, stop.detail))
    )

    assert (verdict.failure_class, verdict.failure_reason) == (
        FailureClass.CANDIDATE,
        f"hip_runtime_error: {stop.detail}",
    )
    assert status in verdict.failure_reason and decides_test(verdict)


def test_a_hub_refusal_still_beats_the_step() -> None:
    verdict = classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(
            client_logs=(HUB_REFUSED_CLIENT_LOG,), step_failure=StepFailure(FailedStep.SERVER_STALLED)
        ),
    )
    assert verdict.failure_reason == f"{failures.HUB_RATE_LIMITED}: {HUB_REFUSAL}"


@pytest.mark.parametrize(
    "step", [FailedStep.SERVER_DIED, FailedStep.SERVER_EXITED_BEFORE_READY, FailedStep.CLIENT_FAILED]
)
@pytest.mark.parametrize("logs", [[], [TRACEBACK_LOG], [IMPORT_ERROR_LOG]])
def test_a_step_about_the_candidate_leaves_the_verdict_to_the_log(step, logs) -> None:
    assert classify_test_failure(
        returncode=1, evidence=FailureEvidence(logs=tuple(logs), step_failure=StepFailure(step))
    ) == classify_test_failure(returncode=1, evidence=FailureEvidence(logs=tuple(logs)))


@pytest.mark.parametrize(
    ("verdict", "decides"),
    [
        (FailureClassification(Disposition.FAILED, FailureClass.CANDIDATE, "hip_runtime_error: HIP error: x"), True),
        (FailureClassification(Disposition.FAILED, FailureClass.CANDIDATE, "import_error"), True),
        (FailureClassification(Disposition.FAILED, FailureClass.CANDIDATE, "serve_flag: bad flag"), True),
        (FailureClassification(Disposition.FAILED, FailureClass.CANDIDATE, "eval_runtime_failure"), True),
        (FailureClassification(Disposition.FAILED, FailureClass.CANDIDATE, "lm_eval_http_400: refused"), True),
        (FailureClassification(Disposition.FAILED, FailureClass.UNCLEAR, "lm_eval_http_400: refused"), True),
        (FailureClassification(Disposition.FAILED, FailureClass.UNCLEAR, "python_exception: ValueError: x"), True),
        (FailureClassification(Disposition.FAILED, FailureClass.CANDIDATE, "server_boot_timeout: 900s"), True),
        (FailureClassification(Disposition.FAILED, FailureClass.UNCLEAR, "no_known_signature"), False),
        (FailureClassification(Disposition.FAILED, FailureClass.UNCLEAR, "server_stalled"), False),
        (FailureClassification(Disposition.FAILED, FailureClass.INFRA, "port_in_use"), False),
        (FailureClassification(Disposition.STOPPED, failure_reason="session_time_exhausted"), False),
        (FailureClassification(Disposition.SUCCEEDED), False),
    ],
)
def test_only_a_crashed_or_refusing_server_or_a_failed_evaluation_settles_a_test(verdict, decides) -> None:
    assert decides_test(verdict) is decides


# --- a profile whose server died in the profiler's memory-snapshot dump ------------------------------------------------

#: The end of a CUDA-graph profile's server log whose rank died in the memory-snapshot dump after the capture wrote its
#: traces (a ROCm PyTorch's addr2line symbolizer refused a line number), shortened.
SNAPSHOT_LOG = """\
[2026-11-10 15:03:49 TP5 EP5] Saved trace for bs=1 to /out/profile/torch_trace/graph_capture_profile/DecodeCudaGraphRunner_bs_1_rank5.json.gz
[aiter] Registering 2820 cuda graph addresses
[2026-11-10 15:03:52 TP5 EP5] Scheduler hit an exception: Traceback (most recent call last):
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", line 513, in __init__
    self.capture()
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", line 1120, in capture
    self._post_process_after_profile(prof)
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", line 872, in _post_process_after_profile
    torch.cuda.memory._dump_snapshot("cuda_graph_runner_memory_usage.pickle")
  File "/opt/venv/lib/python3.10/site-packages/torch/cuda/memory.py", line 1059, in _dump_snapshot
    s = _snapshot()
  File "/opt/venv/lib/python3.10/site-packages/torch/cuda/memory.py", line 1043, in _snapshot
    return _C._cuda_memorySnapshot(None)
RuntimeError: stoi

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 5950, in run_scheduler_process
    scheduler = Scheduler(server_args, port_args)
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", line 515, in __init__
    raise Exception(
Exception: Capture cuda graph failed: stoi
Possible solutions:
1. set --mem-fraction-static to a smaller value (e.g., 0.8 or 0.7)
Open an issue on GitHub https://github.com/sgl-project/sglang/issues/new/choose


[2026-11-10 15:03:52] Received sigquit from a child process. It usually means the child failed.
"""
SNAPSHOT_REASON = f"{failures.PROFILER_SNAPSHOT_FAILED}: RuntimeError: stoi"


def test_a_profile_server_that_died_in_the_profilers_snapshot_dump_is_an_infrastructure_failure() -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(SNAPSHOT_LOG,)))

    assert verdict == FailureClassification(Disposition.FAILED, FailureClass.INFRA, SNAPSHOT_REASON)
    assert not decides_test(verdict)


def test_a_snapshot_dump_failure_found_by_the_line_the_dump_left_and_not_by_the_wrapper_the_server_raised() -> None:
    """The outer ``Capture cuda graph failed`` is what any capture failure raises; only the dump's frame says whose."""
    capture_only = "\n".join(
        line
        for line in SNAPSHOT_LOG.splitlines()
        if "snapshot" not in line.lower() and "_post_process_after" not in line
    )

    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(capture_only,)))

    assert verdict.failure_class is FailureClass.UNCLEAR
    assert verdict.failure_reason == "python_exception: Exception: Capture cuda graph failed: stoi"


def test_a_candidate_crash_in_a_profiles_log_stays_the_candidates() -> None:
    """A known candidate signature in the same log wins over the snapshot dump that failed after it."""
    crash = "torch.AcceleratorError: HIP error: an illegal memory access was encountered\nSearch for `hipErrorIllegalAddress'"

    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(SNAPSHOT_LOG + crash,)))

    assert verdict.failure_class is FailureClass.CANDIDATE
    assert verdict.failure_reason is not None and verdict.failure_reason.startswith(failure_signature.HIP_RUNTIME_ERROR)


def test_a_candidate_crash_without_the_snapshot_dump_is_not_an_infrastructure_failure() -> None:
    log = (
        "Traceback (most recent call last):\n"
        '  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", '
        "line 1120, in capture\n    self._capture_one_stream()\n"
        "RuntimeError: shape mismatch in the candidate's fused kernel\n"
    )

    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(log,)))

    assert verdict.failure_class is FailureClass.UNCLEAR
    assert verdict.failure_reason == "python_exception: RuntimeError: shape mismatch in the candidate's fused kernel"


#: A test's patch that lays a file the logs below are not about, and a frame of it under a library's.
_PATCHED = frozenset({"vllm/model_executor/layers/rotary_embedding.py"})
_PATCHED_FRAME = '  File "/work/farm/site/vllm/model_executor/layers/rotary_embedding.py", line 88, in forward_hip\n'
_LIBRARY_FRAME = '  File "/opt/venv/lib/python3.12/site-packages/torch/_ops.py", line 1243, in __call__\n'


def _traceback(*frames: str, raised: str) -> str:
    return "".join(("Traceback (most recent call last):\n", *frames, f"{raised}\n"))


@pytest.mark.parametrize(
    ("log", "source", "raised"),
    [
        (
            test_log_causes.IMPORT_NAME_ERROR_LOG,
            test_log_causes.IMPORT_NAME_ERROR_SOURCE,
            "NameError: name '_hl_triton' is not defined",
        ),
        (
            test_log_causes.STATIC_ASSERT_LOG,
            test_log_causes.STATIC_ASSERT_SOURCE,
            "triton.compiler.errors.CompileTimeAssertionFailure: at 281:4:",
        ),
        (
            test_log_causes.DYNAMO_LOG,
            test_log_causes.DYNAMO_SOURCE,
            "torch._dynamo.exc.Unsupported: logging.Logger method not supported for non-export cases",
        ),
        (test_log_causes.ASSERTION_LOG, test_log_causes.ASSERTION_SOURCE, "AssertionError"),
    ],
    ids=["name_at_import", "triton_static_assert", "dynamo_unsupported", "own_assertion"],
)
def test_an_error_the_candidates_code_raises_on_every_run_ends_its_test_as_the_candidates(
    log: str, source: str, raised: str
) -> None:
    patched = frozenset({source, "vllm/envs.py"})

    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(log,), patched_sources=patched))

    assert (verdict.failure_class, verdict.failure_reason) == (
        FailureClass.CANDIDATE,
        f"candidate_code_error: {raised}",
    )
    assert decides_test(verdict), "the next round's server fails on the same code"


@pytest.mark.parametrize(
    "raised",
    [
        "TypeError: unhashable type: 'list'",
        "AttributeError: 'RotaryEmbedding' object has no attribute 'cos_sin'",
        "triton.compiler.errors.CompilationError: at 71:10:",
    ],
    ids=["type", "attribute", "triton_compile"],
)
def test_an_error_raised_beneath_the_candidates_code_is_the_candidates(raised: str) -> None:
    log = _traceback(_PATCHED_FRAME, _LIBRARY_FRAME, raised=raised)

    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(log,), patched_sources=_PATCHED))

    assert (verdict.failure_class, verdict.failure_reason) == (
        FailureClass.CANDIDATE,
        f"candidate_code_error: {raised}",
    )


def test_the_same_error_from_a_test_that_laid_no_python_file_stays_unclear() -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(test_log_causes.STATIC_ASSERT_LOG,)))

    assert verdict.failure_class is FailureClass.UNCLEAR
    assert verdict.failure_reason == (
        "python_exception: RuntimeError: Engine core initialization failed. See root cause above. "
        "Failed core proc(s): {}"
    )


@pytest.mark.parametrize(
    "log",
    [
        test_log_causes.IMPORT_NAME_ERROR_LOG,
        _traceback(
            _PATCHED_FRAME, _LIBRARY_FRAME, raised="RuntimeError: shape mismatch in the candidate's fused kernel"
        ),
        _traceback(_PATCHED_FRAME, _LIBRARY_FRAME, raised="TimeoutError: [Errno 110] Connection timed out"),
        _traceback(_PATCHED_FRAME, _LIBRARY_FRAME, raised="KeyError: 'rope'"),
    ],
    ids=["not_through_a_patched_file", "runtime_error", "timeout", "key_error"],
)
def test_an_error_a_rerun_may_not_repeat_or_not_raised_through_the_patch_stays_unclear(log: str) -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(log,), patched_sources=_PATCHED))

    assert verdict.failure_class is FailureClass.UNCLEAR
    assert (verdict.failure_reason or "").startswith("python_exception: ")


_UNCOMPILED = "tiny: program/advance.loom:127:21: PARSE/006: unknown op 'scalar.add_i'"


def test_a_model_the_server_cannot_prepare_is_the_candidates_and_quotes_the_servers_error():
    verdict = classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(
            logs=("loom-serve listening\n",), step_failure=StepFailure(FailedStep.SERVER_MODEL_FAILED, _UNCOMPILED)
        ),
    )

    assert (verdict.failure_class, verdict.failure_reason) == (
        FailureClass.CANDIDATE,
        f"server_model_failed: {_UNCOMPILED}",
    )


def test_a_cause_the_logs_name_outranks_a_model_the_server_could_not_prepare():
    verdict = classify_test_failure(
        returncode=1,
        evidence=FailureEvidence(
            logs=("OSError: [Errno 28] No space left on device\n",),
            step_failure=StepFailure(FailedStep.SERVER_MODEL_FAILED, _UNCOMPILED),
        ),
    )

    assert (verdict.failure_class, verdict.failure_reason.split(":")[0]) == (FailureClass.INFRA, "disk_full")
