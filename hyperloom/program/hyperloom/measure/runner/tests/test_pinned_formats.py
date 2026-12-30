# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the runner writes for others to read, held to the whole document or to the byte.

The signed manifest, ``status.json`` and ``progress.json``, the list of rounds, the record of fitted traces, the gzip
of a diagnostic export, the watch a farm's processes load, the point YAML a sandbox runs, and what ``status.json``
says when the runner refuses: a reader outside the runner parses each, so none of them may move.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from hyperloom.common.image_names import IMAGE_DIGEST_VAR
from hyperloom.common.outside_facts.rule_pack import rule_pack_identity
from hyperloom.contracts.measurement import AccuracyValue, SandboxFacts
from hyperloom.measure import signing
from hyperloom.measure.farm import Farm
from hyperloom.measure.runner import __main__ as command_line
from hyperloom.measure.runner import import_origin_hook
from hyperloom.measure.runner import run as runner
from hyperloom.measure.runner.aiperf_gzip import gzip_in_place
from hyperloom.measure.runner.cache_layout import CACHE_ENV
from hyperloom.measure.runner.import_outcome import install_import_watch
from hyperloom.measure.runner.rewrite import Placement, rewrite_config
from hyperloom.measure.runner.rounds import write_rounds
from hyperloom.measure.runner.service import Progress, write_status
from hyperloom.measure.runner.tests.test_rewrite import AGENTX_SHEET, SHEET
from hyperloom.measure.runner.tests.test_run import (  # noqa: F401 - fixtures
    POINT,
    SHEET_IMAGE,
    STAGED_INFERENCEX,
    _Backend,
    _go,
    _ok,
    _point_config,
    _sheet,
    _status,
    env,
    key,
)
from hyperloom.measure.runner.trace_fit import TRACE_FIT_FILE, fit_traces
from hyperloom.measure.socket import RoundOutcome, TestCall, TestOutcome
from hyperloom.measure.spec import MeasurementSpec, fingerprint, spec_sha256
from hyperloom.measure.tests.bundle_factory import REQUEST_ID, STAGING
from inference_suite import staging_key

REVISION = "pinned-revision"
_PHASES = ["sheet_wait", "preflight", "env_rebuild", "result_signing"]
_SUCCEEDED = {
    "error_class": None,
    "failure_class": None,
    "failure_reason": None,
    "returncode": 0,
    "stderr_tail": "",
    "stdout_tail": "[]",
    "timed_out": False,
}


def _manifest(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "out" / "manifest.json").read_bytes())


def _files(tmp_path: Path) -> list[dict]:
    """The manifest's entry of each file the test left, as the inventory lists them: by path, with size and hash."""
    root = tmp_path / "out" / "files"
    return [
        {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size": path.stat().st_size}
        for path in sorted(root.iterdir())
    ]


def test_the_signed_manifest_of_a_test_that_succeeded_is_this_document(tmp_path, env, key, monkeypatch):
    monkeypatch.setenv("HYPERLOOM_CODE_REVISION", REVISION)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))
    sheet = _sheet()
    raw = json.dumps(sheet).encode()

    assert _go(tmp_path, env, sheet) == 0

    document = _manifest(tmp_path)
    phases = document["timing"].pop("phases")
    assert [phase["name"] for phase in phases] == _PHASES
    assert all(set(phase) == {"name", "point", "seconds", "started_unix"} for phase in phases)
    assert document == {
        "files": _files(tmp_path),
        "outcome": _SUCCEEDED,
        "platform_env_changed": ["NCCL_IB_SL"],
        "request_id": REQUEST_ID,
        "runner": {
            "card_occupancy": {"checks": 3, "method": "pid-match", "reason": None, "state": "clean"},
            "gpu_ids": [0],
            "gpu_model": "AMD Instinct MI355X",
            "hyperloom_version": REVISION,
            "image_digest": SHEET_IMAGE,
            "inference_suite_staging": STAGING.sha256(),
            "inferencex_commit": sheet["tools"]["inferencex"]["commit"],
            "node_name": "node-1",
            "partition_mode": "SPX/NPS1",
            "power_cap_w": 1400.0,
            "rule_pack": rule_pack_identity(),
            "sandbox_id": "sbx-1",
            "signing_key_fingerprint": signing.public_key_fingerprint(signing.public_key_pem(key)),
        },
        "schema": "hyperloom.measurement-result/v2",
        "spec_fingerprint": fingerprint(MeasurementSpec.from_bytes(raw), hyperloom_version=REVISION),
        "spec_sha256": spec_sha256(raw),
        "surface_sha256": document["surface_sha256"],
        "timing": {},
    }
    assert [entry["path"] for entry in document["files"]] == ["rounds.json", "server.log"]
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "files",
        "manifest.json",
        "manifest.sig",
        "progress.json",
        "status.json",
    ]


#: What a runner that could check nothing of its machine notes, in the order it met each check.
_UNCHECKED = [
    "ROCR_VISIBLE_DEVICES names no card; the cards were not checked for other processes",
    "GPU memory use could not be read; the visible GPUs were not checked for free memory",
    f"{IMAGE_DIGEST_VAR} is not set; the image digest was not compared with the sheet's",
    "the GPUs' card could not be read; it was not compared",
    "ECC counts could not be read before and after the test; there is no ECC verdict",
]


def test_a_runner_that_could_check_nothing_signs_no_facts_of_its_cards_and_notes_each_check_in_order(
    tmp_path, env, monkeypatch
):
    del env["ROCR_VISIBLE_DEVICES"], env[IMAGE_DIGEST_VAR], env["NODE_NAME"], env["E2B_SANDBOX_ID"]
    for reading in ("read_gpu_facts", "ecc_counts", "busy_gpus"):
        monkeypatch.setattr(runner.hardware, reading, lambda visible: None)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 0

    document = _manifest(tmp_path)
    facts = {name: document["runner"][name] for name in ("gpu_model", "power_cap_w", "partition_mode")}
    assert facts == {"gpu_model": None, "power_cap_w": None, "partition_mode": None}
    assert (document["runner"]["gpu_ids"], document["runner"]["card_occupancy"]) == ([], None)
    assert (document["runner"]["sandbox_id"], document["runner"]["node_name"]) == ("", None)
    assert "power_settings" not in document["runner"] and "jit_cache" not in document
    assert document["notes"] == _UNCHECKED
    assert _status(tmp_path) == {"state": "succeeded", "error_class": None, "message": "; ".join(_UNCHECKED)}


def _timing_out(call: TestCall) -> TestOutcome:
    raise subprocess.TimeoutExpired("t", 1)


def _failing_loudly(call: TestCall) -> TestOutcome:
    return TestOutcome(1, "o" * 3000 + "O" * 4000, "e" * 3000 + "E" * 4000, (), SandboxFacts(sandbox_id="x"))


@pytest.mark.parametrize(
    ("behaviour", "outcome"),
    [
        (
            _timing_out,
            {
                "error_class": None,
                "failure_class": "unclear",
                "failure_reason": "timeout",
                "returncode": 124,
                "stderr_tail": "the test exceeded its time limit",
                "stdout_tail": "",
                "timed_out": True,
            },
        ),
        (
            _failing_loudly,
            {
                "error_class": None,
                "failure_class": "unclear",
                "failure_reason": "no_known_signature",
                "returncode": 1,
                "stderr_tail": "E" * 4000,
                "stdout_tail": "O" * 4000,
                "timed_out": False,
            },
        ),
    ],
    ids=["timed out", "failed"],
)
def test_the_outcome_a_test_that_did_not_succeed_is_signed_with_is_this_document(
    tmp_path, env, monkeypatch, behaviour, outcome
):
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(behaviour))

    assert _go(tmp_path, env, _sheet()) == 0

    assert _manifest(tmp_path)["outcome"] == outcome
    assert (tmp_path / "out" / "files" / "rounds.json").read_bytes() == b"[]"
    assert _status(tmp_path) == {"state": "succeeded", "error_class": None, "message": ""}


def _plants(name: str):
    def planted(call: TestCall) -> TestOutcome:
        (call.output_dir / name).write_text("planted")
        return _ok(call)

    return planted


def _raising(error: Exception):
    def raises(call: TestCall) -> TestOutcome:
        raise error

    return raises


def _refusals() -> list:
    """What each refusal leaves in ``status.json``: ``(id, change of the environment, sheet, backend, exit code, error
    class, message)``; a sheet of ``None`` is no sheet."""
    other_image = "sha256:" + "99" * 32
    missing_blob = {"id": "csv1", "kind": "file", "blob": "sha256:" + "33" * 32, "manifest_sha256": "44" * 32}
    return [
        ("no sheet", {}, None, _ok, 0, "no_spec", "no instruction sheet arrived"),
        (
            "no key",
            {"HYPERLOOM_SIGNING_KEY_FILE": None},
            _sheet(),
            _ok,
            2,
            "runner_start_failed",
            "HYPERLOOM_SIGNING_KEY_FILE is not set",
        ),
        (
            "another image",
            {IMAGE_DIGEST_VAR: other_image},
            _sheet(),
            _ok,
            4,
            "preflight_mismatch",
            f"the machine runs image {other_image}, the sheet is for {SHEET_IMAGE}",
        ),
        (
            "unknown framework",
            {},
            _sheet(config=_point_config({"framework": "nonesuch"})),
            _ok,
            3,
            "spec_rejected",
            "point 0: 'nonesuch' is no framework a hyperloom.measurement-spec/v2 sheet's rounds run",
        ),
        (
            "blob not here",
            {},
            _sheet(attachments=[missing_blob]),
            _ok,
            3,
            "spec_rejected",
            f"blob {missing_blob['blob']} is not in /in/blobs",
        ),
        (
            "reserved name",
            {},
            _sheet(),
            _plants("manifest.json"),
            1,
            "unsafe_output",
            "manifest.json is a name the bundle owns",
        ),
        (
            "backend refuses",
            {},
            _sheet(),
            _raising(runner.TestCallRefused("RUN_EVAL contradicts the call")),
            3,
            "spec_rejected",
            "RUN_EVAL contradicts the call",
        ),
        (
            "rounds no test runs",
            {},
            _sheet(procedure={**_sheet()["procedure"], "rounds": {"warmup": 1, "measure": 3}}),
            _ok,
            3,
            "spec_rejected",
            "measure_rounds must be 1 (run_grid measures one round per variant), got 3",
        ),
    ]


@pytest.mark.parametrize(
    ("changed", "sheet", "behaviour", "code", "error_class", "message"),
    [row[1:] for row in _refusals()],
    ids=[row[0] for row in _refusals()],
)
def test_a_refusal_leaves_exactly_this_status(
    tmp_path, env, monkeypatch, changed, sheet, behaviour, code, error_class, message
):
    for name, value in changed.items():
        env.pop(name) if value is None else env.update({name: value})
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(behaviour))
    (tmp_path / "in").mkdir()

    assert _go(tmp_path, env, sheet) == code

    assert _status(tmp_path) == {"state": "failed", "error_class": error_class, "message": message}
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_a_key_that_cannot_be_read_stops_the_runner_at_start_and_is_left_where_it_is(tmp_path, env):
    (tmp_path / "key.pem").write_text("not a key")

    assert _go(tmp_path, env, _sheet()) == 2

    status = _status(tmp_path)
    assert status["error_class"] == "runner_start_failed" and status["message"].startswith("signing key unusable: ")
    assert (tmp_path / "key.pem").read_text() == "not a key"


@pytest.mark.parametrize("named", [True, False], ids=["the cache the runner is told", "the default cache"])
def test_a_runner_whose_cache_holds_no_staging_of_its_pins_cannot_start_the_test(tmp_path, env, monkeypatch, named):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    cache = tmp_path / "empty-cache" if named else Path("/runner-cache")
    env.pop(CACHE_ENV)
    if named:
        env[CACHE_ENV] = str(cache)

    assert _go(tmp_path, env, _sheet()) == 2

    assert _status(tmp_path) == {
        "state": "failed",
        "error_class": "runner_start_failed",
        "message": (
            f"inference_suite: no published staging at {cache / 'inference-suite' / staging_key()} that verifies; "
            "the session publishes it"
        ),
    }
    assert backend.calls == []


def test_the_command_line_runs_one_test_with_these_defaults_and_exits_with_the_runners_code(monkeypatch):
    asked = []

    def ran(in_dir: Path, out_dir: Path, *, scratch: Path, spec_wait_sec: float) -> int:
        asked.append((in_dir, out_dir, scratch, spec_wait_sec))
        return 4

    monkeypatch.setattr(command_line, "run", ran)

    assert command_line.main(["run"]) == 4
    assert command_line.main(["run", "--in", "/a", "--out", "/b", "--scratch", "/c", "--spec-wait-sec", "5"]) == 4

    assert asked == [
        (Path("/in"), Path("/out"), Path("/scratch"), 600.0),
        (Path("/a"), Path("/b"), Path("/c"), 5.0),
    ]
    with pytest.raises(SystemExit):
        command_line.main([])


def test_a_card_that_holds_memory_is_refused_in_these_words(tmp_path, env, monkeypatch):
    monkeypatch.setattr(runner.hardware, "busy_gpus", lambda visible: [0])

    assert _go(tmp_path, env, _sheet()) == 2

    assert _status(tmp_path) == {
        "state": "failed",
        "error_class": "runner_start_failed",
        "message": "GPU 0 already holds memory: the card is not free",
    }


def test_a_node_that_faults_is_refused_in_these_words(tmp_path, env, monkeypatch):
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))
    counts = iter([{0: runner.hardware.EccCounts(0, 0)}, {0: runner.hardware.EccCounts(0, 2)}])
    monkeypatch.setattr(runner.hardware, "ecc_counts", lambda visible: next(counts))

    assert _go(tmp_path, env, _sheet()) == 5

    assert _status(tmp_path) == {
        "state": "failed",
        "error_class": "node_fault",
        "message": "GPU 0 reported new uncorrectable ECC errors",
    }


def test_a_card_guard_the_runner_is_not_told_how_to_apply_stops_it_before_it_writes_any_progress(tmp_path, env):
    env["HYPERLOOM_CARD_GUARD"] = "sometimes"

    assert _go(tmp_path, env, _sheet()) == 2

    assert _status(tmp_path)["error_class"] == "runner_start_failed"
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["status.json"]
    assert (tmp_path / "key.pem").exists(), "the runner stopped before it took the key"


def test_a_runner_error_says_the_exception_and_where_it_was_raised_in_this_form(tmp_path, env, monkeypatch):
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_raising(OSError(errno.EACCES, "denied"))))

    assert _go(tmp_path, env, _sheet()) == 1

    status = _status(tmp_path)
    assert (status["state"], status["error_class"]) == ("failed", "runner_error")
    head, _, frames = status["message"].partition(" (at ")
    assert head == "PermissionError: [Errno 13] denied"
    assert frames.startswith("test_pinned_formats.py:") and frames.endswith(")")
    named = frames[:-1].split(" < ")
    assert named[0].endswith(" raises") and 2 <= len(named) <= 4 and all(":" in frame for frame in named)


def test_the_phases_the_application_reads_in_progress_are_these_in_this_order(tmp_path, env, monkeypatch):
    seen: list[str] = []
    flush = Progress.flush

    def noting(self: Progress) -> None:
        flush(self)
        phase = json.loads((tmp_path / "out" / "progress.json").read_text())["phase"]
        if not seen or seen[-1] != phase:
            seen.append(phase)

    monkeypatch.setattr(Progress, "flush", noting)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_ok))

    assert _go(tmp_path, env, _sheet()) == 0

    assert seen == ["starting", "waiting_spec", "preparing", "running", "collecting"]


def test_the_call_the_backend_is_handed_is_the_sheets_in_this_sandbox(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    sheet = _sheet()

    assert _go(tmp_path, env, sheet) == 0

    (call,) = backend.calls
    work = tmp_path / "scratch" / "test"
    assert (call.points, call.cwd) == ((work / "point_0.yaml",), str(work))
    assert call.output_dir == tmp_path / "out" / "files"
    assert call.timeout_sec == sheet["procedure"]["timeout_sec"]
    assert call.silence_timeout_sec == sheet["procedure"]["silence_timeout_sec"]
    assert (call.jit, dict(call.tables_patch), call.framework_changed, call.patched_sources) == (
        None,
        {},
        False,
        frozenset(),
    )
    assert call.checkpoint is None and call.cancel is not None and call.on_output is not None
    assert [timing.name for timing in call.phases.phases] == _PHASES
    assert call.session_facts.inferencex_path == str(tmp_path / STAGED_INFERENCEX)
    assert yaml.safe_load(call.points[0].read_text()) == {
        "benchmark": {
            **POINT["benchmark"],
            "envs": {**POINT["benchmark"]["envs"], "ROCR_VISIBLE_DEVICES": "0"},
            "inferencex_path": str(tmp_path / STAGED_INFERENCEX),
        }
    }


def test_a_sheet_that_names_no_staging_is_refused_before_anything_runs(tmp_path, env, monkeypatch):
    backend = _Backend(_ok)
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    sheet = _sheet()
    sheet["tools"]["inference_suite"] = None

    assert _go(tmp_path, env, sheet) == 3

    assert _status(tmp_path)["error_class"] == "spec_rejected" and backend.calls == []


# --- the files the runner and the application exchange --------------------------------------------------------------


def test_status_and_progress_are_one_line_of_json_with_these_keys(tmp_path):
    write_status(tmp_path, state="failed", error_class="spec_rejected", message="a \u20ac message")
    assert (tmp_path / "status.json").read_bytes() == (
        b'{"error_class": "spec_rejected", "message": "a \\u20ac message", "state": "failed"}'
    )
    files = tmp_path / "files"
    (files / "round").mkdir(parents=True)

    with Progress(tmp_path, refresh_sec=3600, files_dir=files) as progress:
        first = (tmp_path / "progress.json").read_text()
        (files / "round" / "server.log").write_text("booting\n")
        progress.touch()
        progress.phase("running")
        second = (tmp_path / "progress.json").read_text()

    assert "\n" not in first + second
    started = json.loads(first)
    assert list(started) == ["last_output_unix", "phase", "server_ready", "updated_unix"]
    assert (started["last_output_unix"], started["phase"], started["server_ready"]) == (None, "starting", False)
    running = json.loads(second)
    assert list(running) == [
        "last_line",
        "last_log_age_sec",
        "last_output_unix",
        "phase",
        "server_ready",
        "updated_unix",
    ]
    assert (running["last_line"], running["phase"], running["server_ready"]) == ("booting", "running", False)
    assert running["last_output_unix"] <= running["updated_unix"]


def test_the_list_of_rounds_is_written_in_these_bytes(tmp_path):
    files = tmp_path / "files"
    benchmark = "benchmark_sglang_1"
    value = AccuracyValue("gsm8k", "exact_match,flexible-extract", 0.64, "lm_eval=0.4.13;gsm8k=3")
    outcome = TestOutcome(
        0,
        "[]",
        "",
        (
            RoundOutcome(0, "warmup", files / "variant_00_warmup" / benchmark, 0),
            RoundOutcome(0, "measure", files / "variant_00_test" / benchmark, 0, (), ("warmup_round_seed:1",)),
            RoundOutcome(1, "accuracy", files / "variant_00_test" / benchmark, 3, (value,)),
        ),
        SandboxFacts(sandbox_id="x"),
        request_id="r",
    )

    write_rounds(files, outcome)

    assert (files / "rounds.json").read_bytes() == (
        b'[{"point": 0, "phase": "warmup", "dir": "variant_00_warmup/benchmark_sglang_1", "returncode": 0}, '
        b'{"point": 0, "phase": "measure", "dir": "variant_00_test/benchmark_sglang_1", "returncode": 0, '
        b'"nonfatal_warnings": ["warmup_round_seed:1"]}, '
        b'{"point": 1, "phase": "accuracy", "dir": "variant_00_test/benchmark_sglang_1", "returncode": 3, '
        b'"accuracy": [{"task": "gsm8k", "metric": "exact_match,flexible-extract", "score": 0.64, '
        b'"version": "lm_eval=0.4.13;gsm8k=3"}]}]'
    )


def test_the_record_of_fitted_traces_and_its_note_are_written_in_this_form(tmp_path):
    event = b'{"ph": "X", "name": "gemm", "ts": 1, "dur": 2},\n'
    for rank in range(2):
        path = tmp_path / "profile" / "torch_trace" / f"run-TP-{rank}.trace.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(event * 4000)
    before = 2 * 4000 * len(event)

    note = fit_traces(tmp_path, 100_000)

    after = sum(path.stat().st_size for path in (tmp_path / "profile").rglob("*.gz"))
    assert (tmp_path / TRACE_FIT_FILE).read_text(encoding="utf-8") == (
        "{\n"
        f' "bytes_after": {after},\n'
        f' "bytes_before": {before},\n'
        ' "compressed": [\n'
        '  "torch_trace/run-TP-0.trace.json",\n'
        '  "torch_trace/run-TP-1.trace.json"\n'
        " ],\n"
        ' "max_total_bytes": 100000\n'
        "}"
    )
    assert note == (
        f"the profile's output was {before} bytes, over the cap of 100000: 2 trace(s) compressed, 0 trace(s) of "
        f"secondary ranks dropped, {after} bytes now (fits; trace_fit.record)"
    )


def test_a_gzipped_export_carries_no_name_and_no_time_so_the_same_export_is_the_same_bytes(tmp_path):
    export = tmp_path / "server_metrics_export.json"
    export.write_bytes(b"metrics " * 100)

    assert gzip_in_place(export)

    gzipped = (tmp_path / "server_metrics_export.json.gz").read_bytes()
    assert gzipped[:10] == b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"


def test_the_watch_a_farm_installs_and_the_note_a_process_leaves_are_these_files(tmp_path):
    farm = Farm(tmp_path / "farm" / "site", ("aiter", "sglang"))

    install_import_watch(farm)
    import_origin_hook.note_import(str(tmp_path / "notes"), "aiter", "/image/aiter/__init__.py")

    assert sorted(path.name for path in farm.site.iterdir()) == ["hyperloom-import-watch.json", "sitecustomize.py"]
    assert (farm.site / "hyperloom-import-watch.json").read_text(encoding="utf-8") == (
        f'{{"packages": ["aiter", "sglang"], "notes": "{tmp_path}/farm/imports"}}'
    )
    assert (farm.site / "sitecustomize.py").read_bytes() == Path(import_origin_hook.__file__).read_bytes()
    (note,) = (tmp_path / "notes").iterdir()
    pid = os.getpid()
    assert note.name == f"{pid}-aiter.json"
    assert note.read_text() == f'{{"pid": {pid}, "package": "aiter", "origin": "/image/aiter/__init__.py"}}'


_PLAIN_POINT = """benchmark:
  framework: sglang
  inferencex_path: <TMP>/ix
  server_lifecycle:
    enabled: true
    pid_dir: <TMP>/pids
  envs:
    TP: 1
    PYTHONPATH: /rt/site
    AITER_CONFIG: <TMP>/attach/aiter
    ROCR_VISIBLE_DEVICES: 0,1
"""
_FARM_POINT = """benchmark:
  framework: sglang
  inferencex_path: <TMP>/ix
  server_lifecycle:
    enabled: true
    pid_dir: <TMP>/pids
  envs:
    TP: 1
    PYTHONPATH: <TMP>/farm/site:/rt/site
    AITER_CONFIG: <TMP>/attach/aiter
    ROCR_VISIBLE_DEVICES: 0,1
    AITER_META_DIR: <TMP>/image/aiter_meta
    PATH: <TMP>/farm/llamacpp/bin:/opt/venv/bin:/usr/bin
"""
_AGENTX_POINT = """benchmark:
  framework: sglang
  agentx:
    enabled: true
    mode: canonical
    launch_overrides:
      version: 1
      env:
        SGLANG_X: '1'
        PYTHONPATH: <TMP>/farm/site:/rt/site
        AITER_META_DIR: <TMP>/image/aiter_meta
        PATH: <TMP>/farm/llamacpp/bin:/opt/venv/bin:/usr/bin
      append_args: []
      replace_args: false
      remove_args: []
      unset_env: []
  envs:
    TP: 1
    ROCR_VISIBLE_DEVICES: 0,1
  inferencex_path: <TMP>/ix
"""


@pytest.mark.parametrize(
    ("sheet", "with_farm", "written"),
    [(SHEET, False, _PLAIN_POINT), (SHEET, True, _FARM_POINT), (AGENTX_SHEET, True, _AGENTX_POINT)],
    ids=["no farm", "farm", "agentx farm"],
)
def test_the_point_yaml_a_sandbox_runs_is_written_in_these_bytes(tmp_path, sheet, with_farm, written):
    (tmp_path / "farm" / "site").mkdir(parents=True)
    farm = Farm(
        tmp_path / "farm" / "site",
        ("aiter",),
        aiter_meta=tmp_path / "image" / "aiter_meta",
        bin=(tmp_path / "farm" / "llamacpp" / "bin",),
    )
    placement = Placement(
        placed={"aiter": tmp_path / "attach" / "aiter"},
        pid_dir=tmp_path / "pids",
        inferencex_path=tmp_path / "ix",
        visible_devices="0,1",
        farm=farm if with_farm else None,
        inherited={"PATH": "/opt/venv/bin:/usr/bin"},
        path="/opt/venv/bin:/usr/bin",
        quality_reference=tmp_path / "out" / "reference.png",
    )

    out = rewrite_config(sheet, tmp_path / "point.yaml", placement)

    assert out.read_text(encoding="utf-8") == written.replace("<TMP>", str(tmp_path))
