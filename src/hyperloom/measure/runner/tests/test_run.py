# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The runner's main flow with the measurement backend, the tool checkouts and the GPU queries stubbed."""

from __future__ import annotations

import errno
import gzip
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import dataclasses
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from hyperloom.contracts.power_settings import CardSettings, ObservedSettings
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.launch.server_pins import ServerPins
from hyperloom.measure import signing
from hyperloom.measure.bundle import BundleExpectation, verify_bundle
from hyperloom.measure.compile import EnvironmentCompiler, LocalBlobStore, PackageBase
from hyperloom.measure.manifest import ResultManifest
from hyperloom.measure.pins import IMAGE_DIGEST_VAR
from hyperloom.measure.points import default_canonical, generate_points
from hyperloom.measure.runner import datasets_cache
from hyperloom.measure.runner import run as runner
from hyperloom.measure.returncodes import SERVER_BOOT_TIMEOUT_RC
from hyperloom.measure.runner.hardware import EccCounts, GpuFacts, check_settings
from hyperloom.measure.runner.tests.test_hardware import answering, node_amd_smi
from hyperloom.measure.long_context.plan import LongContextPlan
from hyperloom.measure.socket import RoundOutcome, TestCall, TestOutcome
from hyperloom.measure.tests._recipes import IMAGE, clear_workload_env, recipe_with
from hyperloom.measure.runner import tools as runner_tools
from hyperloom.measure.runner.cache_layout import CACHE_ENV
from hyperloom.measure.tests.bundle_factory import (
    REQUEST_ID,
    STAGED_TRACE_LOADER,
    STAGING,
    base_launch,
    spec_document,
    stage_into,
)
from hyperloom.measure.tests.test_spec import _long_context
from hyperloom.contracts.measurement import SandboxFacts
from hyperloom.rounds.workload.workload_envs import (
    default_baseline_config,
    WorkloadShape,
)
from hyperloom.orchestrator.tests._fixtures import MI325X_CARD, MI355X_CARD
from inference_suite import staging_key
from inference_suite.telemetry.kv_poll import server_metrics_exports

SHEET_IMAGE = spec_document()["image"]["digest"]
POINT = {"benchmark": {"model": "/m", "framework": "sglang", "envs": {"TP": 1, "CONC": 4, "RUN_EVAL": "false"}}}


def _sheet(**changes) -> dict:
    document = spec_document()
    text = yaml.safe_dump(POINT)
    document["config"] = [{"yaml": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}]
    document["attachments"] = []
    document["environment"] = {"roots": [], "runtime": None, "blob_root": "/b"}
    document["model_hashes"] = {}
    document["unset_envs"] = ["STALE_PIN"]
    document["procedure"].update({"rounds": {"warmup": 1, "measure": 1}, "deadline_unix": 0})
    document["hardware"]["card"] = dataclasses.asdict(MI355X_CARD)
    document.update(changes)
    return document


class _Backend:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls: list[TestCall] = []

    def __call__(self):
        return self

    def run_test(self, call: TestCall) -> TestOutcome:
        self.calls.append(call)
        return self.behaviour(call)


def _ok(call: TestCall) -> TestOutcome:
    (call.output_dir / "server.log").write_text("log")
    rounds = (RoundOutcome(0, "measure", call.output_dir, 0),)
    return TestOutcome(0, "[]", "", rounds, SandboxFacts(sandbox_id="x"), request_id=call.task_id)


@pytest.fixture
def key():
    return signing.generate_private_key()


@pytest.fixture
def env(tmp_path, key, monkeypatch):
    key_file = tmp_path / "key.pem"
    key_file.write_bytes(signing.private_key_pem(key))
    environ = {
        "HYPERLOOM_SIGNING_KEY_FILE": str(key_file),
        "NODE_NAME": "node-1",
        "E2B_SANDBOX_ID": "sbx-1",
        "ROCR_VISIBLE_DEVICES": "0",
        "MASTER_ADDR": "x",
        "PET_RANK": "0",
        "NCCL_IB_SL": "9",
        IMAGE_DIGEST_VAR: SHEET_IMAGE,
        CACHE_ENV: str(stage_into(tmp_path / "runner-cache").parents[1]),
    }
    monkeypatch.setattr(runner, "ensure_inferencex", lambda commit, cache, store: tmp_path / "ix")
    # this interpreter's identity of the published staging; lm-eval is not installed in CI
    monkeypatch.setattr(runner_tools, "normalised_manifest", lambda tool_cache: STAGING)
    # a machine that answers every question: the sheet's card, no errors, nothing resident
    monkeypatch.setattr(
        runner.hardware, "read_gpu_facts", lambda visible: [GpuFacts(0, MI355X_CARD, 1400.0, "SPX/NPS1")]
    )
    monkeypatch.setattr(runner.hardware, "ecc_counts", lambda visible: {0: EccCounts(0, 0)})
    monkeypatch.setattr(runner.hardware, "busy_gpus", lambda visible: [])
    return environ


def _go(tmp_path, env, sheet: dict | bytes | None, backend=None, **kwargs) -> int:
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir(exist_ok=True)
    if sheet is not None:
        raw = sheet if isinstance(sheet, bytes) else json.dumps(sheet).encode()
        (in_dir / "spec.json").write_bytes(raw)
        (in_dir / "READY").write_text("")
    return runner.run(in_dir, out_dir, scratch=tmp_path / "scratch", environ=env, spec_wait_sec=0.05, **kwargs)


def _status(tmp_path) -> dict:
    return json.loads((tmp_path / "out" / "status.json").read_text())


def test_no_sheet_ends_with_no_spec_and_exit_zero(tmp_path, env):
    assert _go(tmp_path, env, None) == 0
    assert _status(tmp_path)["error_class"] == "no_spec"


def test_a_sheet_that_does_not_parse_is_spec_rejected(tmp_path, env):
    assert _go(tmp_path, env, b"{not json") == 3
    assert _status(tmp_path)["error_class"] == "spec_rejected"
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_a_sheet_whose_point_has_no_benchmark_block_is_spec_rejected(tmp_path, env):
    text = yaml.safe_dump({"model": "/m"})
    config = [{"yaml": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}]

    assert _go(tmp_path, env, _sheet(config=config)) == 3
    assert _status(tmp_path)["error_class"] == "spec_rejected"


def test_a_v2_sheet_hands_the_test_its_frozen_base_and_the_runners_own_staging_and_signs_a_v2_manifest(
    tmp_path, env, monkeypatch
):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    assert _go(tmp_path, env, _sheet()) == 0

    (call,) = backend.calls
    assert (call.session_facts.base_launch, call.session_facts.staging) == (base_launch(), STAGING)
    assert "HYPERLOOM_BENCHMARK_BACKEND" not in env
    tool_cache = tmp_path / "runner-cache" / "inference-suite" / staging_key()
    assert env["INFERENCE_SUITE_TOOL_CACHE"] == str(tool_cache)
    manifest = ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes())
    assert manifest.runner.inference_suite_staging == STAGING.sha256()


def test_a_sheet_carrying_the_sessions_server_pins_hands_them_to_the_test(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    sheet = _sheet()
    sheet["procedure"]["server_pins"] = {"args": ["--max-num-seqs", "128"], "unset": ["--max-model-len"]}

    assert _go(tmp_path, env, sheet) == 0

    (call,) = backend.calls
    assert call.session_facts.server_pins == ServerPins(("--max-num-seqs", "128"), ("--max-model-len",))


def test_a_v2_sheet_whose_staging_is_other_software_than_the_runners_is_a_preflight_mismatch_naming_it(
    tmp_path, env, monkeypatch
):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    theirs = replace(STAGING, interpreter_version="3.12.16")
    sheet = _sheet()
    sheet["tools"] = {
        **sheet["tools"],
        "inference_suite": {"staging": theirs.sha256(), "normalised": theirs.to_document()},
    }

    assert _go(tmp_path, env, sheet) != 0

    status = _status(tmp_path)
    assert status["error_class"] == "preflight_mismatch" and "interpreter 3.12.15" in status["message"], status
    assert backend.calls == []


@pytest.mark.parametrize(
    ("sheet", "named"),
    [
        (lambda: _sheet() | {"schema": "hyperloom.measurement-spec/v1"}, ("measurement-spec/v2",)),
        (
            lambda: _sheet() | {"procedure": {k: v for k, v in _sheet()["procedure"].items() if k != "base_launch"}},
            ("measurement-spec/v2", "hyperloom-base-launch/1"),
        ),
    ],
    ids=["another version", "without its base"],
)
def test_a_sheet_of_another_version_or_without_its_base_is_refused_naming_both_and_runs_nothing(
    tmp_path, env, monkeypatch, sheet, named
):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    assert _go(tmp_path, env, sheet()) == 3

    status = _status(tmp_path)
    assert status["error_class"] == "spec_rejected" and all(name in status["message"] for name in named)
    assert backend.calls == [] and not (tmp_path / "out" / "manifest.json").exists()


def _point_config(benchmark: dict) -> list[dict]:
    text = yaml.safe_dump({"benchmark": {**POINT["benchmark"], **benchmark}})
    return [{"yaml": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}]


def test_a_sheet_whose_point_inference_suite_does_not_run_is_refused(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    reason = "'nonesuch' is no framework a hyperloom.measurement-spec/v2 sheet's rounds run"

    assert _go(tmp_path, env, _sheet(config=_point_config({"framework": "nonesuch"}))) == 3

    status = _status(tmp_path)
    assert status["error_class"] == "spec_rejected" and reason in status["message"], status
    assert backend.calls == []


def test_a_missing_signing_key_stops_the_runner_at_start(tmp_path, env):
    del env["HYPERLOOM_SIGNING_KEY_FILE"]

    assert _go(tmp_path, env, _sheet()) == 2
    assert _status(tmp_path)["error_class"] == "runner_start_failed"


def test_a_base_build_the_runner_cannot_see_stops_it_at_start(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    gone = tmp_path / "base-builds" / "k" / "llamacpp" / "bin"
    env["HYPERLOOM_BASE_BINS"] = str(gone)

    assert _go(tmp_path, env, _sheet()) == 2
    status = _status(tmp_path)
    assert status["error_class"] == "runner_start_failed" and str(gone) in status["message"]
    assert backend.calls == []


def test_the_base_builds_the_session_laid_are_first_on_the_path_a_test_runs_with(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    bins = [tmp_path / "base-builds" / key / "llamacpp" / "bin" for key in ("k1", "k2")]
    for base in bins:
        base.mkdir(parents=True)
    env.update({"HYPERLOOM_BASE_BINS": os.pathsep.join(map(str, bins)), "PATH": "/opt/rocm/bin:/usr/bin"})

    assert _go(tmp_path, env, _sheet()) == 0
    assert len(backend.calls) == 1
    assert env["PATH"].split(os.pathsep) == [*map(str, bins), "/opt/rocm/bin", "/usr/bin"]


def test_a_successful_test_leaves_a_signed_manifest_and_status_last(tmp_path, env, key, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    assert _go(tmp_path, env, _sheet()) == 0

    out = tmp_path / "out"
    raw = (out / "manifest.json").read_bytes()
    staging = tmp_path / "staging"  # what the reader assembles: the result files with the manifest and signature
    shutil.copytree(out / "files", staging)
    shutil.copy(out / "manifest.json", staging)
    shutil.copy(out / "manifest.sig", staging)
    verify_bundle(
        staging,
        BundleExpectation(
            public_key_pem=signing.public_key_pem(key),
            request_id=REQUEST_ID,
            spec_fingerprint=ResultManifest.from_bytes(raw).spec_fingerprint,
            spec_sha256=None,
            sandbox_id="sbx-1",
        ),
    )
    assert signing.verify(raw, (out / "manifest.sig").read_text(), signing.public_key_pem(key))
    manifest = ResultManifest.from_bytes(raw)
    assert manifest.request_id == REQUEST_ID and manifest.outcome.returncode == 0
    assert sorted(f.path for f in manifest.files) == ["rounds.json", "server.log"]
    assert json.loads((out / "files" / "rounds.json").read_text()) == [
        {"point": 0, "phase": "measure", "dir": ".", "returncode": 0}
    ]
    assert manifest.runner.sandbox_id == "sbx-1" and manifest.runner.node_name == "node-1"
    assert manifest.platform_env_changed == ("NCCL_IB_SL",)
    assert _status(tmp_path) == {"state": "succeeded", "error_class": None, "message": ""}


def test_aiperfs_diagnostic_exports_are_signed_gzipped_after_the_round_read_them(tmp_path, env, key, monkeypatch):
    read_by_the_round = []

    def agentx_round(call):
        artifacts = call.output_dir / "client" / "aiperf_artifacts"
        (artifacts / "logs").mkdir(parents=True)
        for name in ("server_metrics_export.json", "profile_export_aiperf_timeslices.csv", "profile_export.jsonl"):
            (artifacts / name).write_text(name * 100)
        (artifacts / "logs" / "aiperf.log").write_text("log")
        # the round's KV telemetry reads aiperf's server-metrics export before the round ends
        read_by_the_round.extend(server_metrics_exports(call.output_dir / "client"))
        return _ok(call)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(agentx_round))

    assert _go(tmp_path, env, _sheet()) == 0

    assert [path.name for path in read_by_the_round] == ["server_metrics_export.json"]
    out = tmp_path / "out"
    raw = (out / "manifest.json").read_bytes()
    assert signing.verify(raw, (out / "manifest.sig").read_text(), signing.public_key_pem(key))
    listed = {f.path: f for f in ResultManifest.from_bytes(raw).files}
    artifacts = "client/aiperf_artifacts/"
    assert sorted(path for path in listed if path.startswith(artifacts)) == [
        artifacts + "logs/aiperf.log",
        artifacts + "profile_export.jsonl",
        artifacts + "profile_export_aiperf_timeslices.csv.gz",
        artifacts + "server_metrics_export.json.gz",
    ]
    gzipped = (out / "files" / artifacts / "server_metrics_export.json.gz").read_bytes()
    assert gzip.decompress(gzipped) == b"server_metrics_export.json" * 100
    assert listed[artifacts + "server_metrics_export.json.gz"].sha256 == hashlib.sha256(gzipped).hexdigest()


def test_the_call_is_built_from_the_sheet_and_the_environment_is_the_sandboxes(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    _go(tmp_path, env, _sheet())

    (call,) = backend.calls
    assert call.task_id == REQUEST_ID and call.prep == "grid" and call.kind == "test" and not call.accuracy
    assert call.rounds.warmup_rounds == 1
    assert call.unset_envs == ("STALE_PIN",) and dict(call.env_overrides) == {"AITER_LOG_LEVEL": "WARNING"}
    assert call.session_facts.inferencex_path == str(tmp_path / "ix")
    rewritten = yaml.safe_load(call.points[0].read_text())["benchmark"]
    assert rewritten["inferencex_path"] == str(tmp_path / "ix")
    assert rewritten["envs"]["ROCR_VISIBLE_DEVICES"] == "0"
    assert env["NCCL_IB_SL"] == "3" and "MASTER_ADDR" not in env and "PET_RANK" not in env
    assert "HYPERLOOM_SIGNING_KEY_FILE" not in env


def test_a_failed_test_is_a_signed_result_with_its_failure_class(tmp_path, env, monkeypatch):
    def failing(call):
        return TestOutcome(1, "", "CUDA out of memory: HIP out of memory", (), SandboxFacts(sandbox_id="x"))

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(failing))

    assert _go(tmp_path, env, _sheet()) == 0

    outcome = ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes()).outcome
    assert outcome.returncode == 1 and (outcome.failure_class or outcome.error_class)
    assert _status(tmp_path)["state"] == "succeeded"


@pytest.mark.parametrize("code", [errno.EDQUOT, errno.ENOSPC], ids=["edquot", "enospc"])
def test_a_runner_that_ran_out_of_disk_reports_disk_full_not_its_own_error(tmp_path, env, monkeypatch, code):
    def full(call):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(full))

    assert _go(tmp_path, env, _sheet()) == 1

    status = _status(tmp_path)
    assert (status["state"], status["error_class"]) == ("failed", "disk_full")
    assert f"[Errno {code}]" in status["message"]


def test_a_runner_that_failed_for_any_other_os_error_stays_a_runner_error(tmp_path, env, monkeypatch):
    def denied(call):
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(denied))

    assert _go(tmp_path, env, _sheet()) == 1
    assert _status(tmp_path)["error_class"] == "runner_error"


def test_a_runner_error_names_where_it_was_raised(tmp_path, env, monkeypatch):
    """A recursion names its looping frame: the status message is all the application gets of a runner that failed."""

    def descend(depth):
        return descend(depth + 1)

    def recursing(call):
        return descend(0)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(recursing))

    assert _go(tmp_path, env, _sheet()) == 1
    message = _status(tmp_path)["message"]
    assert message.startswith("RecursionError: maximum recursion depth exceeded")
    assert "(at test_run.py:" in message and " descend" in message
    assert message.count(" descend") == 1, "a frame repeated by the recursion is named once"


def test_the_cause_the_backend_read_in_the_logs_is_what_the_signed_result_records(tmp_path, env, monkeypatch):
    reason = (
        "serve_flag: launch_server.py: error: ambiguous option: --chunked-prefill could match --chunked-prefill-size"
    )

    def refused_flag(call):
        return TestOutcome(
            1, "[]", "", (), SandboxFacts(sandbox_id="x"), failure_class="candidate", failure_reason=reason
        )

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(refused_flag))

    assert _go(tmp_path, env, _sheet()) == 0

    outcome = ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes()).outcome
    assert (outcome.failure_class, outcome.failure_reason, outcome.error_class) == ("candidate", reason, None)


def test_a_boot_timeout_is_recorded_as_the_candidates_failure_with_its_return_code(tmp_path, env, monkeypatch):
    reason = "server_boot_timeout: the server was not ready within 1800s of the 3600s a round may take"

    def slow_boot(call):
        return TestOutcome(
            SERVER_BOOT_TIMEOUT_RC,
            "[]",
            "",
            (),
            SandboxFacts(sandbox_id="x"),
            failure_class="candidate",
            failure_reason=reason,
        )

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(slow_boot))

    assert _go(tmp_path, env, _sheet()) == 0

    outcome = ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes()).outcome
    assert (outcome.returncode, outcome.failure_class, outcome.failure_reason) == (
        SERVER_BOOT_TIMEOUT_RC,
        "candidate",
        reason,
    )


def test_a_timeout_is_recorded_as_timed_out(tmp_path, env, monkeypatch):
    def slow(call):
        raise subprocess.TimeoutExpired("t", 1)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(slow))

    _go(tmp_path, env, _sheet())

    outcome = ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes()).outcome
    assert outcome.timed_out and outcome.failure_class == "unclear" and outcome.failure_reason == "timeout"


def test_a_call_the_local_backend_refuses_is_spec_rejected(tmp_path, env, monkeypatch):
    def refuse(call):
        raise runner.TestCallRefused("RUN_EVAL contradicts the call")

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(refuse))

    assert _go(tmp_path, env, _sheet()) == 3
    assert "RUN_EVAL contradicts" in _status(tmp_path)["message"]


def test_hardware_that_differs_from_the_sheet_is_a_preflight_mismatch(tmp_path, env, monkeypatch):
    monkeypatch.setattr(runner.hardware, "read_gpu_facts", lambda visible: [GpuFacts(0, MI325X_CARD, 1400.0, None)])
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    assert _go(tmp_path, env, _sheet()) == 4
    status = _status(tmp_path)
    assert status["error_class"] == "preflight_mismatch" and backend.calls == []
    assert "GPU 0 is AMD Instinct MI325X" in status["message"]


def test_a_card_of_the_sheet_s_kind_under_another_name_runs_and_the_result_names_the_machine_s_card(
    tmp_path, env, monkeypatch
):
    oam = dataclasses.replace(MI355X_CARD, name="AMD Instinct MI355 OAM")
    monkeypatch.setattr(runner.hardware, "read_gpu_facts", lambda visible: [GpuFacts(0, oam, 1400.0, "SPX/NPS1")])
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 0

    manifest = ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes())
    assert manifest.runner.gpu_model == "AMD Instinct MI355 OAM"


def _settings_read_from(monkeypatch, printed: dict) -> None:
    """The runner reads its cards' settings itself, from an ``amd-smi`` that prints ``printed`` (``test_hardware``)."""
    monkeypatch.setattr(runner.hardware, "check_settings", check_settings)
    monkeypatch.setattr(subprocess, "run", answering(printed))


def test_cards_that_are_not_at_what_the_sheet_declares_are_a_preflight_mismatch_and_no_test_runs(
    tmp_path, env, monkeypatch
):
    _settings_read_from(monkeypatch, node_amd_smi())
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    sheet = _sheet()
    sheet["hardware"].update(power_cap_w=1000.0, partition_mode="SPX")

    assert _go(tmp_path, env, sheet) == 4
    status = _status(tmp_path)
    assert status["error_class"] == "preflight_mismatch" and backend.calls == []
    assert status["message"] == "GPU 0 power cap is 1400.0 W, declared 1000 W"
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_the_signed_result_states_what_the_test_s_cards_read_as_and_notes_what_could_not_be_read(
    tmp_path, env, monkeypatch
):
    printed = node_amd_smi()
    del printed["node --power-management"]
    _settings_read_from(monkeypatch, printed)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))
    sheet = _sheet()
    sheet["hardware"].update(power_cap_w=1400.0, partition_mode="SPX", perf_level="auto", sclk_max_mhz=2400)

    assert _go(tmp_path, env, sheet) == 0

    manifest = ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes())
    assert manifest.runner.power_settings == ObservedSettings((CardSettings(0, 1400.0, "auto", 2400.0, "SPX"),))
    unread = "undeclared settings that could not be read: the node power management settings"
    assert [note for note in manifest.notes if note.startswith(unread)] != [], manifest.notes


def test_a_runner_that_can_read_none_of_its_cards_settings_states_none_and_says_why(tmp_path, env, monkeypatch):
    _settings_read_from(monkeypatch, {})
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 0

    signed = json.loads((tmp_path / "out" / "manifest.json").read_bytes())
    assert "power_settings" not in signed["runner"]
    assert (
        "undeclared settings that could not be read: the settings of the test's cards" in _status(tmp_path)["message"]
    )


def test_new_uncorrectable_ecc_errors_are_a_node_fault_and_no_result(tmp_path, env, monkeypatch):
    counts = iter([{0: EccCounts(0, 0)}, {0: EccCounts(0, 2)}])
    monkeypatch.setattr(runner.hardware, "ecc_counts", lambda visible: next(counts))
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 5
    assert _status(tmp_path)["error_class"] == "node_fault"
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_a_symlink_in_the_output_is_refused_and_nothing_is_signed(tmp_path, env, monkeypatch):
    def planted(call):
        (call.output_dir / "link").symlink_to("/etc/passwd")
        return _ok(call)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(planted))

    assert _go(tmp_path, env, _sheet()) == 1
    assert _status(tmp_path)["error_class"] == "unsafe_output"
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_a_failed_test_over_the_size_cap_is_signed_with_its_own_verdict_and_its_largest_files_left_out(
    tmp_path, env, monkeypatch
):
    """A server that died after a GPU fault can leave more than the result may carry; the verdict it ended on stays."""
    reason = "python_exception: RuntimeError: HSA_STATUS_ERROR_EXCEPTION"

    def died(call):
        (call.output_dir / "server.log").write_text("RuntimeError: HSA_STATUS_ERROR_EXCEPTION\n")
        (call.output_dir / "corepipe.cuda.node.7").write_bytes(b"\0" * (1 << 20))
        failure = {"failure_class": "unclear", "failure_reason": reason}
        return TestOutcome(1, "[]", "", (), SandboxFacts(sandbox_id="x"), request_id=call.task_id, **failure)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(died))
    sheet = _sheet()
    sheet["outputs"]["max_total_bytes"] = 1 << 16

    assert _go(tmp_path, env, sheet) == 0

    assert _status(tmp_path)["state"] == "succeeded"
    manifest = ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes())
    assert (manifest.outcome.failure_class, manifest.outcome.failure_reason) == ("unclear", reason)
    assert "server.log" in {f.path for f in manifest.files}
    assert not (tmp_path / "out" / "files" / "corepipe.cuda.node.7").exists()
    assert any("corepipe.cuda.node.7" in note for note in manifest.notes), manifest.notes


def test_a_succeeded_test_over_the_size_cap_is_refused_as_too_large(tmp_path, env, monkeypatch):
    """A measurement's files are its result: none of them is left out to make it fit."""

    def large(call):
        (call.output_dir / "trace.bin").write_bytes(b"\0" * (1 << 20))
        return _ok(call)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(large))
    sheet = _sheet()
    sheet["outputs"]["max_total_bytes"] = 1 << 16

    assert _go(tmp_path, env, sheet) == 1
    assert _status(tmp_path)["error_class"] == "output_too_large"
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_the_replay_clients_installation_in_an_agentx_workspace_is_not_part_of_the_signed_output(
    tmp_path, env, monkeypatch
):
    def agentx(call):
        workspace = call.output_dir / "variant_00_test" / "benchmark_sglang_1"
        (workspace / ".agentx-runtime" / "venv" / "bin").mkdir(parents=True)
        (workspace / ".agentx-runtime" / "venv" / "bin" / "python").symlink_to("/usr/bin/python3")
        (workspace / "benchmark_report.json").write_text("{}")
        return _ok(call)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(agentx))

    assert _go(tmp_path, env, _sheet()) == 0

    files = sorted(f.path for f in ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes()).files)
    assert "variant_00_test/benchmark_sglang_1/benchmark_report.json" in files
    assert not any(".agentx-runtime" in path for path in files)
    assert not list((tmp_path / "out" / "files").rglob(".agentx-runtime"))


def test_the_per_request_export_of_an_agentx_round_stays_in_the_signed_output(tmp_path, env, monkeypatch):
    lines = b'{"metadata": {"benchmark_phase": "profiling"}, "metrics": {}}\n'

    def agentx(call):
        workspace = call.output_dir / "variant_00_test" / "benchmark_sglang_1"
        (workspace / ".agentx-runtime" / "venv").mkdir(parents=True)
        (workspace / "aiperf_artifacts").mkdir(parents=True)
        (workspace / "aiperf_artifacts" / "profile_export.jsonl").write_bytes(lines)
        (workspace / "benchmark_report.json").write_text("{}")
        return _ok(call)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(agentx))

    assert _go(tmp_path, env, _sheet()) == 0

    manifest = ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes())
    listed = {f.path: f for f in manifest.files}
    export = listed["variant_00_test/benchmark_sglang_1/aiperf_artifacts/profile_export.jsonl"]
    assert (export.size, export.sha256) == (len(lines), hashlib.sha256(lines).hexdigest())
    assert not any(".agentx-runtime" in path for path in listed), "the installation goes, the export stays"


def test_a_link_where_the_replay_clients_installation_belongs_is_still_refused(tmp_path, env, monkeypatch):
    def planted(call):
        (call.output_dir / ".agentx-runtime").symlink_to("/etc")
        return _ok(call)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(planted))

    assert _go(tmp_path, env, _sheet()) == 1
    assert _status(tmp_path)["error_class"] == "unsafe_output"


def _repro_sheet(tmp_path, kind: str) -> dict:
    from hyperloom.measure.tests.repro_fixtures import case_attachment

    class _Blobs:  # the sandbox's /in/blobs
        def put(self, data: bytes) -> str:
            import hashlib

            name = hashlib.sha256(data).hexdigest()
            (tmp_path / "in" / "blobs").mkdir(parents=True, exist_ok=True)
            (tmp_path / "in" / "blobs" / name).write_bytes(data)
            return name

    case = case_attachment(_Blobs(), "exit 0\n")
    attachment = {"id": case.id, "kind": "dir", "blob": f"sha256:{case.sha256}", "manifest_sha256": "1" * 64}
    return _sheet(kind=kind, attachments=[attachment])


def test_a_repro_call_carries_its_attachments_already_unpacked_under_the_work_directory(tmp_path, env, monkeypatch):
    seen: list[bool] = []

    def observing(call: TestCall) -> TestOutcome:
        seen.append((tmp_path / "scratch" / "test" / "attach" / "case-1" / "repro.sh").is_file())
        return _ok(call)

    backend = _Backend(observing)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    (tmp_path / "in").mkdir()

    _go(tmp_path, env, _repro_sheet(tmp_path, "repro"))

    (call,) = backend.calls
    assert call.kind == "repro" and [(a.id, a.kind) for a in call.attachments] == [("case-1", "dir")]
    assert call.cwd == str(tmp_path / "scratch" / "test") and seen == [True]


def test_only_a_repro_call_is_told_which_attachments_are_its_case(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    (tmp_path / "in").mkdir()

    _go(tmp_path, env, _repro_sheet(tmp_path, "test"))

    assert backend.calls[0].attachments == ()


def test_the_signing_key_file_is_gone_before_the_test_runs_and_the_result_is_still_signed(
    tmp_path, env, key, monkeypatch
):
    key_file = tmp_path / "key.pem"
    seen: list[bool] = []

    def observing(call: TestCall) -> TestOutcome:
        seen.append(key_file.exists())
        return _ok(call)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(observing))

    assert _go(tmp_path, env, _sheet()) == 0

    assert seen == [False], "what the test runs must not be able to read the key"
    out = tmp_path / "out"
    assert signing.verify(
        (out / "manifest.json").read_bytes(), (out / "manifest.sig").read_text(), signing.public_key_pem(key)
    )


def test_a_signing_key_file_that_cannot_be_removed_stops_the_runner_at_start(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    def refuse(self, missing_ok=False):
        raise PermissionError("read-only")

    monkeypatch.setattr(runner.Path, "unlink", refuse)

    assert _go(tmp_path, env, _sheet()) != 0

    assert _status(tmp_path)["error_class"] == "runner_start_failed" and backend.calls == []


# --- the start-up check of the cards, the image, and the node after the test ---------------------------------------


def test_a_visible_card_that_holds_memory_stops_the_runner_before_it_waits_for_a_sheet(tmp_path, env, monkeypatch):
    seen: list[list[int]] = []
    monkeypatch.setattr(runner.hardware, "busy_gpus", lambda visible: seen.append(visible) or [0])
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    assert _go(tmp_path, env, None) == 2

    status = _status(tmp_path)
    assert status["error_class"] == "runner_start_failed" and "GPU 0 already holds memory" in status["message"]
    assert seen and all(visible == [0] for visible in seen), "only the cards this sandbox may use are asked about"
    assert backend.calls == [] and not (tmp_path / "out" / "manifest.json").exists()


def test_a_card_whose_memory_is_released_while_it_is_read_again_lets_the_test_run(
    tmp_path, env, monkeypatch, settle_clock
):
    """The retry of a test whose server crashed starts on the same card while the crashed server is still torn down."""
    looks: list[float] = []

    def releasing(visible):
        looks.append(settle_clock.now)
        return [0] if settle_clock.now < 20.0 else []

    monkeypatch.setattr(runner.hardware, "busy_gpus", releasing)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 0

    assert _status(tmp_path)["state"] == "succeeded"
    assert looks[0] == 0.0 and looks[-1] == 20.0 and len(looks) == 21, "read every second until it was released"


def test_a_card_still_held_after_the_release_wait_fails_the_start_once_the_wait_is_over(
    tmp_path, env, monkeypatch, settle_clock
):
    monkeypatch.setattr(runner.hardware, "busy_gpus", lambda visible: [0])

    assert _go(tmp_path, env, None) == 2

    assert "GPU 0 already holds memory" in _status(tmp_path)["message"]
    assert settle_clock.now == runner.hardware.CARD_RELEASE_WAIT_SEC


def test_memory_use_that_cannot_be_read_is_not_a_refusal_but_is_written_down(tmp_path, env, monkeypatch):
    monkeypatch.setattr(runner.hardware, "busy_gpus", lambda visible: None)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 0

    assert "memory use could not be read" in _status(tmp_path)["message"]


def test_a_machine_on_another_image_is_a_preflight_mismatch(tmp_path, env, monkeypatch):
    other = "sha256:" + "99" * 32
    env[IMAGE_DIGEST_VAR] = other
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    assert _go(tmp_path, env, _sheet()) == 4

    status = _status(tmp_path)
    assert status["error_class"] == "preflight_mismatch" and backend.calls == []
    assert other in status["message"] and SHEET_IMAGE in status["message"]


def test_a_machine_that_does_not_state_its_image_is_not_refused_but_the_run_says_so(tmp_path, env, monkeypatch):
    del env[IMAGE_DIGEST_VAR]
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 0

    assert f"{IMAGE_DIGEST_VAR} is not set" in _status(tmp_path)["message"]


def test_fewer_gpus_visible_after_the_test_are_a_node_fault_and_no_result(tmp_path, env, monkeypatch):
    two = [GpuFacts(0, MI355X_CARD, 1400.0, "SPX/NPS1"), GpuFacts(1, MI355X_CARD, 1400.0, "SPX/NPS1")]
    reads = iter([two, two[:1]])
    env["ROCR_VISIBLE_DEVICES"] = "0,1"
    monkeypatch.setattr(runner.hardware, "read_gpu_facts", lambda visible: next(reads))
    monkeypatch.setattr(runner.hardware, "busy_gpus", lambda visible: [])
    monkeypatch.setattr(runner.hardware, "ecc_counts", lambda visible: {0: EccCounts(0, 0), 1: EccCounts(0, 0)})
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet(hardware={**_sheet()["hardware"], "gpu_count": 2})) == 5

    assert _status(tmp_path)["error_class"] == "node_fault" and "fewer GPUs" in _status(tmp_path)["message"]
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_gpus_that_answered_before_the_test_and_do_not_after_it_are_a_node_fault(tmp_path, env, monkeypatch):
    reads = iter([[GpuFacts(0, MI355X_CARD, 1400.0, "SPX/NPS1")], None])
    monkeypatch.setattr(runner.hardware, "read_gpu_facts", lambda visible: next(reads))
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 5

    assert _status(tmp_path)["error_class"] == "node_fault" and "cannot be read after" in _status(tmp_path)["message"]


@pytest.mark.parametrize(
    ("before", "after", "said"),
    [
        (None, None, "before and after the test"),
        ({0: EccCounts(0, 0)}, None, "after the test"),
        (None, {0: EccCounts(0, 0)}, "before the test"),
    ],
)
def test_ecc_counts_that_cannot_be_read_give_no_verdict_and_the_run_says_so(
    tmp_path, env, monkeypatch, before, after, said
):
    counts = iter([before, after])
    monkeypatch.setattr(runner.hardware, "ecc_counts", lambda visible: next(counts))
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 0

    message = _status(tmp_path)["message"]
    assert f"ECC counts could not be read {said}" in message and "no ECC verdict" in message


def test_gpu_facts_that_cannot_be_read_are_not_compared_and_the_run_says_so(tmp_path, env, monkeypatch):
    monkeypatch.setattr(runner.hardware, "read_gpu_facts", lambda visible: None)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 0

    assert "could not be read; it was not compared" in _status(tmp_path)["message"]


# --- what the runner refuses in the sheet before it runs anything --------------------------------------------------


def _blob(tmp_path, data: bytes, *, stored_as: bytes | None = None) -> str:
    """Put ``data`` into the sandbox's /in/blobs under the name of ``stored_as`` (default: its own hash)."""
    name = hashlib.sha256(data if stored_as is None else stored_as).hexdigest()
    (tmp_path / "in" / "blobs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "in" / "blobs" / name).write_bytes(data)
    return f"sha256:{name}"


def _refused(tmp_path, env, monkeypatch, sheet: dict, message: str) -> None:
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    assert _go(tmp_path, env, sheet) == 3

    status = _status(tmp_path)
    assert status["error_class"] == "spec_rejected" and message in status["message"], status
    assert backend.calls == [] and not (tmp_path / "out" / "manifest.json").exists()


def test_a_config_whose_hash_is_not_its_text_is_spec_rejected(tmp_path, env, monkeypatch):
    sheet = _sheet()
    sheet["config"][0]["sha256"] = "0" * 64

    _refused(tmp_path, env, monkeypatch, sheet, "does not match the YAML text")


def test_an_attachment_blob_that_is_not_its_address_is_spec_rejected(tmp_path, env, monkeypatch):
    address = _blob(tmp_path, b"tampered", stored_as=b"what the sheet names")
    attachment = {"id": "csv1", "kind": "file", "blob": address, "manifest_sha256": "44" * 32}

    _refused(tmp_path, env, monkeypatch, _sheet(attachments=[attachment]), "does not hash to")


def test_a_blob_that_is_not_in_the_sandbox_is_spec_rejected(tmp_path, env, monkeypatch):
    attachment = {"id": "csv1", "kind": "file", "blob": "sha256:" + "33" * 32, "manifest_sha256": "44" * 32}
    (tmp_path / "in").mkdir()

    _refused(tmp_path, env, monkeypatch, _sheet(attachments=[attachment]), "is not in /in/blobs")


def _framework_sheet(tmp_path, address: str, version: str) -> dict:
    """A sheet whose one root replaces ``yaml/__init__.py`` with ``address``, compiled against PyYAML ``version``."""
    point = yaml.safe_dump(
        {
            "benchmark": {
                **POINT["benchmark"],
                "envs": {**POINT["benchmark"]["envs"], "HYPERLOOM_FRAMEWORK_PYTHON": sys.executable},
            }
        }
    )
    entry = {"path": "__init__.py", "op": "upsert", "blob": address, "mode": "0644"}
    root = {
        "id": "yaml",
        "kind": "package",
        "import_name": "yaml",
        "dist": {"name": "PyYAML", "version": version},
        "entries": [entry],
    }
    return _sheet(
        config=[{"yaml": point, "sha256": hashlib.sha256(point.encode()).hexdigest()}],
        environment={"roots": [root], "runtime": None, "blob_root": "/b"},
    )


def test_a_framework_file_blob_that_is_not_its_address_is_spec_rejected(tmp_path, env, monkeypatch):
    address = _blob(tmp_path, b"MARKER = 1\n", stored_as=b"another file")
    sheet = _framework_sheet(tmp_path, address, importlib.metadata.version("PyYAML"))

    _refused(tmp_path, env, monkeypatch, sheet, "does not hash to")


def test_framework_files_compiled_against_another_version_are_refused_as_a_version_mismatch(tmp_path, env, monkeypatch):
    sheet = _framework_sheet(tmp_path, _blob(tmp_path, b"MARKER = 1\n"), "0.0.1")
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    assert _go(tmp_path, env, sheet) == 1

    status = _status(tmp_path)
    installed = importlib.metadata.version("PyYAML")
    assert status["error_class"] == "framework_version_mismatch", status
    assert "PyYAML 0.0.1" in status["message"] and f"has PyYAML {installed}" in status["message"], status
    assert backend.calls == [] and not (tmp_path / "out" / "manifest.json").exists()


# --- the measurement surface the runner signs --------------------------------------------------------


def _surface_run(tmp_path, env, key, name: str, config: dict) -> str | None:
    """Run the sheet for ``config`` in its own directory; the ``surface_sha256`` of the signed manifest."""
    root = tmp_path / name
    root.mkdir()
    key_file = root / "key.pem"
    key_file.write_bytes(signing.private_key_pem(key))
    text = yaml.safe_dump(config)
    sheet = _sheet(config=[{"yaml": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}])

    assert _go(root, {**env, "HYPERLOOM_SIGNING_KEY_FILE": str(key_file)}, sheet) == 0, _status(root)

    return ResultManifest.from_bytes((root / "out" / "manifest.json").read_bytes()).surface_sha256


def _surface_config(tmp_path, **envs) -> dict:
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text('{"hidden": 1}')
    scripts = tmp_path / "ix" / "benchmarks"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "run.sh").write_text("run --isl $ISL\n")
    values = {"TP": 1, "CONC": 4, "RUN_EVAL": "false", "ISL": 1024, "OSL": 1024, **envs}
    benchmark = {"model": str(model), "framework": "sglang", "benchmark_script": "run.sh", "envs": values}
    return {"benchmark": benchmark}


def test_the_runner_signs_the_surface_of_the_yaml_it_executes(tmp_path, env, key, monkeypatch):
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    first = _surface_run(tmp_path, env, key, "first", _surface_config(tmp_path))
    again = _surface_run(tmp_path, env, key, "again", _surface_config(tmp_path))
    other_request = _surface_run(tmp_path, env, key, "conc", _surface_config(tmp_path, CONC=64, RUN_EVAL="true"))

    assert first is not None and len(first) == 64
    assert again == first and other_request == first, "the request's own settings are not part of the surface"


def _rewrite(path_in_tmp: str, text: str):
    """A change that rewrites one of the surface's files and keeps the YAML."""

    def change(tmp_path, config):
        (tmp_path / path_in_tmp).write_text(text)
        return config

    return change


@pytest.mark.parametrize(
    "change",
    [
        lambda tmp_path, config: _surface_config(tmp_path, ISL=2048),
        lambda tmp_path, config: _surface_config(tmp_path, HYPERLOOM_EVAL_LIMIT=5),
        _rewrite("ix/benchmarks/run.sh", "run --other\n"),
        _rewrite("model/config.json", '{"hidden": 2}'),
    ],
    ids=["workload", "evaluation", "benchmark_script_content", "model_file"],
)
def test_a_changed_surface_input_changes_the_signed_hash(tmp_path, env, key, monkeypatch, change):
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))
    config = _surface_config(tmp_path)
    before = _surface_run(tmp_path, env, key, "before", config)

    after = _surface_run(tmp_path, env, key, "after", change(tmp_path, config))

    assert after != before


@pytest.fixture
def accepted(tmp_path, monkeypatch):
    """What acceptance makes of a request: the canonical surface and the YAML of its point, from the real renderer."""
    clear_workload_env(monkeypatch, tmp_path)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=default_baseline_config(),
        model_path=str(model),
        shape=WorkloadShape(),
    )
    base = PackageBase("sglang", tmp_path, None, None)
    environment = EnvironmentCompiler(
        blobs=LocalBlobStore(tmp_path / "blobs"), active_image_digest=IMAGE, locator=lambda _l: base
    ).compile(recipe_with(), RecipeDelta())
    (point,) = generate_points(environment, canonical, tmp_path / "points", concurrency=(8,))
    return canonical, point


def test_the_hash_the_runner_signs_is_the_one_acceptance_computed_for_the_same_request(
    tmp_path, env, key, monkeypatch, accepted
):
    canonical, point = accepted
    text = point.read_text()
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    signed = _surface_run(tmp_path, env, key, "run", yaml.safe_load(text))

    assert signed == canonical.surface.sha256

    (tmp_path / "model" / "config.json").write_text('{"changed": true}')
    assert _surface_run(tmp_path, env, key, "later", yaml.safe_load(text)) != canonical.surface.sha256


@pytest.mark.parametrize(("given", "carried"), [({"boot_budget_sec": 5400.0}, 5400.0), ({}, None)])
def test_the_boot_budget_of_the_sheet_is_the_one_the_call_carries(tmp_path, env, monkeypatch, given, carried):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    sheet = _sheet()
    sheet["procedure"].update(given)

    assert _go(tmp_path, env, sheet) == 0

    (call,) = backend.calls
    assert call.boot_budget_sec == carried


LONG_CONTEXT = _long_context()


def test_the_long_context_plan_of_the_sheet_is_the_one_the_call_carries(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    sheet = _sheet()
    sheet["procedure"]["long_context"] = LONG_CONTEXT

    assert _go(tmp_path, env, sheet) == 0

    (call,) = backend.calls
    assert call.long_context is not None and call.long_context.to_document() == LONG_CONTEXT


def test_a_long_context_set_the_sandbox_does_not_hold_is_spec_rejected_before_any_server_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("HYPERLOOM_RUNNER_CACHE", str(tmp_path / "empty-cache"))
    call = TestCall(
        points=(tmp_path / "p.yaml",),
        output_dir=tmp_path / "out",
        timeout_sec=60,
        cwd=str(tmp_path),
        task_id="t",
        long_context=LongContextPlan.parse(LONG_CONTEXT, "sheet"),
    )

    with pytest.raises(
        runner.RunnerFailure, match="long-context set long-context-0123456789abcdef cannot be used"
    ) as info:
        runner._execute(call)
    assert info.value.error_class == "spec_rejected"


@pytest.mark.parametrize("laid", [False, True], ids=["image", "farm"])
def test_the_runner_tells_the_rounds_verdict_whether_its_farm_changed_the_framework(tmp_path, monkeypatch, laid):
    """A serving interpreter that cannot import its framework is the image's fault unless the test rebuilt it."""
    from types import SimpleNamespace

    from hyperloom.measure.farm import Farm

    monkeypatch.setattr(runner, "own_aiter_jit", lambda *args: {})
    monkeypatch.setattr(runner, "raise_rebuild_watchdog", lambda *args: None)
    context = SimpleNamespace(environ={}, work=tmp_path, notes=[], compile=tmp_path / "compile")
    farm = Farm(site=tmp_path / "farm" / "site", packages=("sglang",)) if laid else None
    call = TestCall(points=(), output_dir=tmp_path, timeout_sec=1, cwd=str(tmp_path), task_id="t")

    assert runner._own_directories(context, call, None, farm, None).framework_changed is laid


def test_the_runner_tells_the_rounds_verdict_which_python_files_its_farm_laid(tmp_path, monkeypatch):
    """A traceback through one of them is the patch's (``failures.CANDIDATE_CODE_ERROR``)."""
    from types import SimpleNamespace

    from hyperloom.measure.farm import Farm
    from hyperloom.measure.spec import EnvEntry, EnvRoot

    monkeypatch.setattr(runner, "own_aiter_jit", lambda *args: {})
    monkeypatch.setattr(runner, "raise_rebuild_watchdog", lambda *args: None)
    context = SimpleNamespace(environ={}, work=tmp_path, notes=[], compile=tmp_path / "compile")
    entries = (
        EnvEntry("srt/layers/rotary_embedding.py", "upsert", blob="a" * 64),
        EnvEntry("srt/layers/gone.py", "delete"),
        EnvEntry("srt/configs/table.json", "upsert", blob="b" * 64),
    )
    root = EnvRoot("sglang", "package", "sglang", "sglang", "0", entries)
    farm = Farm(site=tmp_path / "farm" / "site", packages=("sglang",), roots=(root,))
    call = TestCall(points=(), output_dir=tmp_path, timeout_sec=1, cwd=str(tmp_path), task_id="t")

    laid = runner._own_directories(context, call, None, farm, None)

    assert laid.patched_sources == {"sglang/srt/layers/rotary_embedding.py"}


_LINKED = ("semianalysisai___cc-traces-weka-062126", "openai___gsm8k")


def _read_only_cache(tmp_path, env, monkeypatch) -> Path:
    """A datasets cache the runner cannot write, holding the trace corpus and the GSM8K dataset the staging's client
    registry and GSM8K task name (``bundle_factory``), and one nobody loads."""
    cache = tmp_path / "shared" / "hf-datasets"
    for name in (*_LINKED, "acme___unused"):
        (cache / name / "default" / "0.0.0" / "h").mkdir(parents=True)
        (cache / name / "default" / "0.0.0" / "h" / "data-train.arrow").write_bytes(b"rows")
        (cache / f"_shared_{name}_default_0.0.0_h.lock").touch()
    env[datasets_cache.DATASETS_CACHE_ENV] = str(cache)

    def refuse(**_):
        raise OSError(errno.EROFS, os.strerror(errno.EROFS))

    monkeypatch.setattr(datasets_cache, "tempfile", SimpleNamespace(mkstemp=refuse))
    return cache


def _agentx_accuracy_sheet() -> dict:
    """An AgentX test with accuracy whose trace corpus is named by its base's client env, as a recipe's base names it."""
    point = {"benchmark": {**POINT["benchmark"], "agentx": {"enabled": True}}}
    text = yaml.safe_dump(point)
    base = replace(
        base_launch(), client=replace(base_launch().client, env={"WEKA_LOADER_OVERRIDE": STAGED_TRACE_LOADER})
    )
    sheet = _sheet(config=[{"yaml": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}])
    sheet["procedure"].update({"accuracy": True, "base_launch": base.to_document()})
    return sheet


def test_a_test_whose_datasets_cache_is_read_only_runs_on_a_link_tree_of_the_datasets_it_loads(
    tmp_path, env, monkeypatch
):
    cache = _read_only_cache(tmp_path, env, monkeypatch)
    seen = {}

    def loads(call: TestCall) -> TestOutcome:
        tree = Path(env[datasets_cache.DATASETS_CACHE_ENV])
        seen["tree"] = tree
        seen["linked"] = {
            str(path.relative_to(tree)): os.readlink(path) for path in tree.rglob("*") if path.is_symlink()
        }
        return _ok(call)

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(loads))

    assert _go(tmp_path, env, _agentx_accuracy_sheet()) == 0

    assert seen["tree"] == tmp_path / "scratch" / "test" / datasets_cache.LOCAL_DATASETS_DIR
    assert seen["linked"] == {
        f"{name}/default/0.0.0/h/data-train.arrow": str(cache / name / "default/0.0.0/h/data-train.arrow")
        for name in _LINKED
    }
    assert env[datasets_cache.DATASETS_CACHE_ENV] == str(cache) and not seen["tree"].exists()
    assert "semianalysisai/cc-traces-weka-062126, openai/gsm8k (2 files)" in _status(tmp_path)["message"]


def test_the_link_tree_is_made_before_the_tests_timeout_is_fixed(tmp_path, env, monkeypatch):
    _read_only_cache(tmp_path, env, monkeypatch)
    made = datasets_cache._link_datasets

    def slow(*args):
        time.sleep(2.5)
        return made(*args)

    monkeypatch.setattr(datasets_cache, "_link_datasets", slow)
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    sheet = _agentx_accuracy_sheet()
    sheet["procedure"]["deadline_unix"] = 0

    assert _go(tmp_path, env, sheet) == 0
    (call,) = backend.calls
    assert call.timeout_sec <= sheet["procedure"]["timeout_sec"] - 2


def test_a_test_without_a_link_tree_keeps_its_sheets_timeout(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    sheet = _agentx_accuracy_sheet()
    sheet["procedure"]["deadline_unix"] = 0

    assert _go(tmp_path, env, sheet) == 0
    (call,) = backend.calls
    assert call.timeout_sec == sheet["procedure"]["timeout_sec"]


@pytest.mark.parametrize(("code", "error_class"), [(errno.ESTALE, "hf_cache_permission"), (errno.ENOSPC, "disk_full")])
def test_a_link_tree_that_cannot_be_made_ends_the_test_as_infrastructure(tmp_path, env, monkeypatch, code, error_class):
    cache = _read_only_cache(tmp_path, env, monkeypatch)

    def fails(*_):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(datasets_cache, "_link_tree", fails)
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    assert _go(tmp_path, env, _agentx_accuracy_sheet()) == 1
    assert _status(tmp_path)["error_class"] == error_class and backend.calls == []
    assert env[datasets_cache.DATASETS_CACHE_ENV] == str(cache)
