# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of a fixed round whose workload names a client command: the command measures the round in place of the
staged InferenceX client, refused before the server starts when it is not an executable file, with the ``SUITE_*``
names as its env, and its result read back into ``report.json`` as InferenceX's is; asked to evaluate, the score it
writes beside that result is the round's accuracy."""

from __future__ import annotations

import json
import sys
import textwrap
from dataclasses import replace
from pathlib import Path

import pytest

from inference_suite import run
from inference_suite.contracts import ClientAccuracy, ClientCommand, Deadlines, FailedStep, RunLayout, RunStatus
from inference_suite.contracts.launch import Launch
from inference_suite.runtime.phases import Phase
from inference_suite.tests.test_run import _FIXED, _FIXED_WINDOW, _Rig, _fast, _marks  # noqa: F401

pytestmark = pytest.mark.skipif(not Path("/proc/net/tcp").exists(), reason="needs Linux procfs")

_COMMAND = textwrap.dedent(
    """
    import json, os, sys, time
    env = {name: value for name, value in os.environ.items() if name.startswith("SUITE_")}
    env.update({name: os.environ[name] for name in ("HF_DATASETS_CACHE",) if name in os.environ})
    with open(os.path.join(os.environ["SUITE_SCRATCH_DIR"], "datasets.lock"), "w") as scratch:
        scratch.write("written")
    with open(os.environ["FAKE_CLIENT_CALLS"], "a") as calls:
        calls.write(json.dumps({"command": sys.argv[1:], "env": env, "pythonpath": "PYTHONPATH" in os.environ}) + "\\n")
    start, began = time.time(), time.perf_counter()
    for _ in range(4):
        print("batch done", flush=True)
        time.sleep(0.1)
    time.sleep(float(os.environ.get("FAKE_COMMAND_SLEEP", "0")))
    duration, end = time.perf_counter() - began, time.time()
    if os.environ.get("FAKE_COMMAND_RESULT") == "directory":
        os.mkdir(os.environ["SUITE_RESULT_FILE"])
    if os.environ.get("FAKE_COMMAND_RESULT", "1") == "1":
        result = {"output_throughput": float(os.environ.get("FAKE_COMMAND_THROUGHPUT", "640.25")),
                  "completed": 80, "num_prompts": 80, "duration": duration,
                  "benchmark_start_time_unix": start, "benchmark_end_time_unix": end}
        with open(os.environ["SUITE_RESULT_FILE"], "w") as fh:
            json.dump(result, fh)
    if os.environ["SUITE_RUN_EVAL"] == "1" and os.environ.get("FAKE_COMMAND_ACCURACY"):
        result_dir = os.path.dirname(os.environ["SUITE_RESULT_FILE"])
        with open(os.path.join(result_dir, "client_command_accuracy.json"), "w") as fh:
            fh.write(os.environ["FAKE_COMMAND_ACCURACY"])
    if os.environ.get("FAKE_COMMAND_REASON"):
        print("x" * 10000, os.environ["FAKE_COMMAND_REASON"], "", sep="\\n", file=sys.stderr)
    sys.exit(int(os.environ.get("FAKE_COMMAND_EXIT", "0")))
    """
)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return _Rig(tmp_path, monkeypatch)


@pytest.fixture
def client(tmp_path) -> ClientCommand:
    program = tmp_path / "client_command"
    program.write_text(f"#!{sys.executable}\n{_COMMAND}")
    program.chmod(0o755)
    return ClientCommand(str(program), ("--suite", "smoke"))


def _calls(rig: _Rig) -> list[dict[str, object]]:
    return [json.loads(line) for line in rig.calls.read_text().splitlines()]


def _command_round(rig: _Rig, client: ClientCommand, **changes):
    return rig.config("r1", fixed=replace(_FIXED, num_warmups=0, client=client), **changes)


def test_a_client_command_measures_the_round_in_place_of_the_staged_client(rig, client, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/host/path")

    result = run.run_round(_command_round(rig, client))

    report, layout = result.report, result.layout
    assert report.run_status is RunStatus.COMPLETED, report.failure_detail
    assert report.fixed is not None and report.fixed.values["output_throughput"] == 640.25
    assert report.fixed.values["completed_requests"] == 80 and report.codes.client == 0
    (call,) = _calls(rig)
    assert call["command"] == ["--suite", "smoke"] and call["pythonpath"] is False
    assert call["env"] == {
        "SUITE_BASE_URL": f"http://127.0.0.1:{rig.port}",
        "SUITE_CONCURRENCY": "4",
        "SUITE_ISL": "128",
        "SUITE_MODEL_PATH": "/models/GLM-5.3",
        "SUITE_NUM_PROMPTS": "8",
        "SUITE_OSL": "64",
        "SUITE_RESULT_FILE": str(layout.inferencex_result),
        "SUITE_RUN_EVAL": "0",
        "SUITE_SCRATCH_DIR": str(layout.client_scratch),
        "SUITE_SEED": "0",
        "SUITE_SERVED_MODEL_NAME": "glm",
        "SUITE_TRUST_REMOTE_CODE": "0",
    }
    assert not layout.client_scratch.exists(), "the scratch it wrote is removed with the round"
    launch = Launch.from_document(json.loads(layout.launch.read_text()))
    assert launch.client is not None and launch.client.argv == client.argv
    assert dict(launch.client.env) == call["env"]
    assert Phase.WARMUP.value not in _marks(layout)
    assert report.power is not None and report.power.power_valid == 1


def _scoring_round(rig: _Rig, client: ClientCommand, monkeypatch, accuracy: str | None):
    if accuracy is not None:
        monkeypatch.setenv("FAKE_COMMAND_ACCURACY", accuracy)
    config = _command_round(rig, replace(client, evaluate=True))
    inherit = (*config.server.env_inherit, "FAKE_COMMAND_ACCURACY")
    return replace(config, server=replace(config.server, env_inherit=inherit))


def test_a_client_command_asked_to_evaluate_puts_its_score_in_the_report(rig, client, monkeypatch):
    written = {"task": "suite", "metric": "exact_match,strict-match", "score": 0.91, "samples": 1319}

    result = run.run_round(_scoring_round(rig, client, monkeypatch, json.dumps(written)))

    report, layout = result.report, result.layout
    assert report.run_status is RunStatus.COMPLETED, report.failure_detail
    assert (report.codes.client, report.codes.eval) == (0, 0)
    assert report.client_accuracy == ClientAccuracy("suite", "exact_match,strict-match", 0.91)
    assert report.eval is None
    assert json.loads(layout.report.read_text())["client_accuracy"]["score"] == 0.91
    (call,) = _calls(rig)
    assert call["env"]["SUITE_RUN_EVAL"] == "1"
    assert layout.client_accuracy == layout.inferencex_result.with_name("client_command_accuracy.json")


def test_a_client_command_not_asked_to_evaluate_leaves_the_report_without_its_score(rig, client, monkeypatch):
    monkeypatch.setenv("FAKE_COMMAND_ACCURACY", json.dumps({"task": "suite", "metric": "acc,none", "score": 0.5}))

    report = run.run_round(_command_round(rig, client)).report

    assert report.run_status is RunStatus.COMPLETED, report.failure_detail
    assert report.client_accuracy is None and report.codes.eval is None


@pytest.mark.parametrize(
    ("accuracy", "detail"),
    [
        (None, "was asked to evaluate and wrote no"),
        ("{not json", "is unreadable"),
        (json.dumps({"task": "suite", "metric": "exact_match,strict-match", "score": 91.0}), "must lie in [0, 1]"),
        (json.dumps({"task": "suite", "metric": None, "score": None, "error": "the eval timed out"}), "timed out"),
    ],
)
def test_a_client_command_that_scores_nothing_fails_the_rounds_accuracy_not_its_load(
    rig, client, monkeypatch, accuracy, detail
):
    report = run.run_round(_scoring_round(rig, client, monkeypatch, accuracy)).report

    assert (report.run_status, report.failed_step) == (RunStatus.PARTIAL, FailedStep.EVAL_FAILED)
    assert detail in report.failure_detail
    assert (report.codes.client, report.codes.eval) == (0, 1)
    assert report.fixed is not None and report.fixed.values["output_throughput"] == 640.25


def test_a_client_command_keeps_the_datasets_cache_the_round_inherits(rig, client, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    config = _command_round(rig, client)
    config = replace(
        config, server=replace(config.server, env_inherit=(*config.server.env_inherit, "HF_DATASETS_CACHE"))
    )

    result = run.run_round(config)

    assert result.report.run_status is RunStatus.COMPLETED, result.report.failure_detail
    (call,) = _calls(rig)
    assert call["env"]["HF_DATASETS_CACHE"] == str(tmp_path / "datasets")
    assert call["env"]["SUITE_SCRATCH_DIR"] == str(result.layout.client_scratch)


def test_a_client_command_runs_inside_a_profile_rounds_window(rig, client):
    result = run.run_round(_command_round(rig, client, profile=_FIXED_WINDOW))

    assert result.report.run_status is RunStatus.COMPLETED, result.report.failure_detail
    calls = _calls(rig)
    assert [call.get("path") for call in calls] == ["/start_profile", None, "/stop_profile"]
    assert calls[1]["env"]["SUITE_NUM_PROMPTS"] == "16"


@pytest.mark.parametrize(
    ("env", "step"),
    [
        ({"FAKE_COMMAND_EXIT": "3"}, FailedStep.CLIENT_FAILED),
        ({"FAKE_COMMAND_RESULT": "0"}, FailedStep.CLIENT_OUTPUT_MISSING),
        ({"FAKE_COMMAND_RESULT": "directory"}, FailedStep.CLIENT_OUTPUT_MISSING),
    ],
)
def test_a_client_command_that_fails_or_writes_no_result_fails_the_round(rig, client, monkeypatch, env, step):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    config = _command_round(rig, client)
    config = replace(config, server=replace(config.server, env_inherit=(*config.server.env_inherit, *env)))

    report = run.run_round(config).report

    assert (report.run_status, report.failed_step) == (RunStatus.FAILED, step), report.failure_detail


@pytest.mark.parametrize("wrote", [{"FAKE_COMMAND_RESULT": "0"}, {"FAKE_COMMAND_THROUGHPUT": "nan"}])
def test_a_failed_client_commands_error_ends_in_the_last_line_it_wrote_to_stderr(rig, client, monkeypatch, wrote):
    env = {"FAKE_COMMAND_EXIT": "2", "FAKE_COMMAND_REASON": "refused: unsupported model", **wrote}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    config = _command_round(rig, client)
    config = replace(config, server=replace(config.server, env_inherit=(*config.server.env_inherit, *env)))

    report = run.run_round(config).report

    stderr = RunLayout(Path(config.paths.run_dir)).client_stderr
    assert report.failed_step is FailedStep.CLIENT_FAILED
    assert report.failure_detail.endswith(f"exited with code 2; see {stderr}: refused: unsupported model")


@pytest.mark.parametrize("first_line", ["", "#!/no/such/interpreter\n"])
def test_a_client_command_the_kernel_cannot_start_fails_the_round_with_a_report(rig, client, first_line):
    Path(client.program).write_text(f"{first_line}exit 0\n")
    config = _command_round(rig, client)

    result = run.run_round(config)

    report = result.report
    assert (report.run_status, report.failed_step) == (RunStatus.FAILED, FailedStep.CLIENT_FAILED), (
        report.failure_detail
    )
    assert "could not be started" in report.failure_detail and client.program in report.failure_detail
    assert result.layout.report.is_file()


@pytest.mark.parametrize("change", ["missing", "not_executable"])
def test_a_client_command_that_is_not_an_executable_file_is_refused_before_the_server_starts(rig, client, change):
    program = Path(client.program)
    if change == "missing":
        program.unlink()
    else:
        program.chmod(0o644)
    config = _command_round(rig, client)

    report = run.run_round(config).report

    assert (report.run_status, report.failed_step) == (RunStatus.FAILED, FailedStep.CONFIG_INVALID), (
        report.failure_detail
    )
    assert report.server is None and not RunLayout(Path(config.paths.run_dir)).server_log.exists()


def test_a_client_command_that_outlives_the_round_budget_stops_the_round_with_no_result(rig, client, monkeypatch):
    # The command's bench and its eval both run inside ``round_sec``; past it the round stops and reads nothing.
    monkeypatch.setenv("FAKE_COMMAND_SLEEP", "60")
    config = _command_round(rig, client, deadlines=Deadlines(boot_sec=60, round_sec=3, eval_sec=60, silence_sec=60))
    config = replace(
        config, server=replace(config.server, env_inherit=(*config.server.env_inherit, "FAKE_COMMAND_SLEEP"))
    )

    report = run.run_round(config).report

    assert (report.run_status, report.failed_step) == (RunStatus.FAILED, FailedStep.ROUND_TIMEOUT), (
        report.failure_detail
    )
    assert "of a 3s budget" in report.failure_detail and report.fixed is None
