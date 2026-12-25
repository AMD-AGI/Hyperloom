# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The jobs of a flow that are Hyperloom commands, held to the commands they run: what each command leaves, by the
command's own names, the command lines the commands' own parsers take, and the jobs as steps of a flow."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hyperloom.agents.quantization import cli as quantization_cli
from hyperloom.cli.options import LEG_OPTIONS, build_parser, refuse_options_beside_resume
from hyperloom.cli.workflow import fixed, kinds
from hyperloom.common.launch_info import LaunchInfo, emit_launch_info
from hyperloom.enablement import handover, rebuild
from hyperloom.enablement.bringup import launch
from hyperloom.enablement.verdict import Origin, StopReason, Verdict
from hyperloom.launch.frozen_base import BASE_LAUNCH_FILE
from hyperloom.scheduling.conc_sweep import report as sweep_report
from hyperloom.session import layout
from hyperloom.workflow import driver, steps
from hyperloom.workflow.tests import toy_job
from hyperloom.workflow.tests.inline import inline


@pytest.fixture
def use_command(monkeypatch):
    def install(command):
        monkeypatch.setattr(kinds, "run_command", command)
        return command

    return install


def _result(out: Path) -> dict:
    return json.loads((out / "result.json").read_text(encoding="utf-8"))


class _Enablement:
    """Stands in for ``hyperloom enablement``: writes what the command hands over, as the command names it."""

    def __init__(self, verdict: Verdict | None, code: int, *, base: bool = True, left: bool = False) -> None:
        self.verdict, self.code, self.base, self.left = verdict, code, base, left
        self.argv: list[str] = []

    def __call__(self, argv, *, stdout=None) -> int:
        self.argv = list(argv)
        directory = Path(argv[argv.index("--out") + 1]) / launch.HANDOVER_DIR
        if self.verdict is not None:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / handover.VERDICT_FILE).write_text(json.dumps(self.verdict.to_document()), encoding="utf-8")
            if self.verdict.enabled and self.base:
                (directory / BASE_LAUNCH_FILE).write_text("{}", encoding="utf-8")
            if self.left:
                (directory / rebuild.REBUILD_FILE).write_text("#!/bin/bash\n", encoding="utf-8")
        return self.code


def test_an_enabled_combo_leaves_the_record_a_session_starts_from(tmp_path, use_command):
    ran = use_command(_Enablement(Verdict(enabled=True, origin=Origin.NONE, rounds=0), 0))
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/models/m"]}, out) == 0
    result = _result(out)
    given = out / "enablement"
    assert result["enabled"] is True and result["exit_code"] == 0 and result["status"] == kinds.ENABLED
    assert result["reference_script"] == str(given / launch.HANDOVER_DIR / BASE_LAUNCH_FILE)
    assert result["left_in_place"] == [] and result["rebuild"] is None
    assert result["verdict"]["schema"] == Verdict(enabled=True, origin=Origin.NONE, rounds=0).to_document()["schema"]
    # The command line is one the command's own parser takes.
    words = ran.argv[ran.argv.index("enablement") :]
    args = build_parser().parse_args(words)
    assert args.out == given and ran.argv[:3] == [sys.executable, "-m", "hyperloom"]


def test_a_directory_of_its_own_is_named_in_the_config_and_never_in_argv(tmp_path, use_command):
    use_command(_Enablement(Verdict(enabled=True, origin=Origin.BOOT, rounds=2), 0))
    out, given = tmp_path / "job", tmp_path / "elsewhere"
    assert kinds.enablement({"argv": ["--model", "/m"], "enablement_out": str(given)}, out) == 0
    assert _result(out)["reference_script"] == str(given / launch.HANDOVER_DIR / BASE_LAUNCH_FILE)
    for option in (["--out", str(given)], [f"--ou={given}"]):
        with pytest.raises(ValueError, match="gives --out itself"):
            kinds.check("enablement", {"argv": ["--model", "/m", *option]}, needs=False)


def test_a_verdict_an_earlier_run_left_in_the_directory_says_nothing_of_this_run(tmp_path, use_command):
    """A refused enablement writes no verdict, and the one the last run left stays in the directory: the step
    reads only one this run wrote, and its status is the exit code's meaning."""
    given = tmp_path / "repair"
    config = {"argv": ["--model", "/m"], "enablement_out": str(given)}
    verdict = Verdict(enabled=False, origin=Origin.BOOT, rounds=8, stop_reason=StopReason.TIME_EXHAUSTED)
    use_command(_Enablement(verdict, 1, left=True))
    assert kinds.enablement(config, tmp_path / "first") == 1
    assert _result(tmp_path / "first")["status"] == StopReason.TIME_EXHAUSTED.value

    use_command(_Enablement(None, 2))
    assert kinds.enablement(config, tmp_path / "again") == 2
    result = _result(tmp_path / "again")
    assert result["status"] == "refused" and result["verdict"] is None and result["rebuild"] is None
    assert result["enabled"] is False and result["reference_script"] is None


def test_a_combo_left_not_enabled_fails_the_job_and_names_no_record(tmp_path, use_command):
    verdict = Verdict(enabled=False, origin=Origin.BOOT, rounds=8, stop_reason=StopReason.ATTEMPTS_EXHAUSTED)
    use_command(_Enablement(verdict, 1))
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/m"]}, out) == 1
    result = _result(out)
    assert result["enabled"] is False and result["reference_script"] is None
    assert result["verdict"]["stop_reason"] == StopReason.ATTEMPTS_EXHAUSTED.value
    assert result["status"] == StopReason.ATTEMPTS_EXHAUSTED.value


@pytest.mark.parametrize("code", [2, 3])
def test_a_refused_or_busy_enablement_keeps_its_exit_code(tmp_path, code, use_command):
    use_command(_Enablement(None, code))
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/m"]}, out) == code
    result = _result(out)
    assert result["exit_code"] == code and result["verdict"] is None and result["handover"] is None
    assert result["status"] == {2: "refused", 3: "busy"}[code]


def test_what_was_left_in_place_is_named_with_the_rebuild(tmp_path, use_command):
    verdict = Verdict(enabled=True, origin=Origin.BOOT, rounds=1, left_in_place=("environment_closure",))
    use_command(_Enablement(verdict, 0, left=True))
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/m"]}, out) == 0
    result = _result(out)
    assert result["left_in_place"] == ["environment_closure"]
    assert result["rebuild"] == str(out / "enablement" / launch.HANDOVER_DIR / rebuild.REBUILD_FILE)


def test_an_exit_of_0_with_no_enabled_verdict_fails_the_job(tmp_path, capsys, use_command):
    use_command(_Enablement(None, 0))
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/m"]}, out) == 1
    assert _result(out)["enabled"] is False and "no verdict" in capsys.readouterr().err


class _Quantize:
    """Stands in for ``hyperloom quantize``: answers on its output as the command does."""

    def __init__(self, status: str, code: int, *, model: Path | None, before: str = "") -> None:
        self.status, self.code, self.model, self.before = status, code, model, before
        self.argv: list[str] = []

    def __call__(self, argv, *, stdout=None) -> int:
        self.argv = list(argv)
        summary = {
            "status": self.status,
            "quantized_model_dir": str(self.model) if self.model else None,
            "run_dir": str(self.model.parent) if self.model else None,
            "assessment": {"final": None, "attempts": [None], "eval_gap": 0.01},
        }
        stdout.write_text(self.before + json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return self.code


def _model(tmp_path: Path) -> Path:
    model = tmp_path / "workspace" / "runs" / "r1" / "quantized"
    model.mkdir(parents=True)
    return model


def _config(tmp_path: Path, **more) -> dict:
    return {"prompt": "fp8 global scheme", "workspace": str(tmp_path / "workspace"), **more}


def test_a_quantization_leaves_the_model_and_a_link_the_next_step_names(tmp_path, use_command):
    model, out, link = _model(tmp_path), tmp_path / "job", tmp_path / "flow" / "model"
    ran = use_command(_Quantize("success", 0, model=model))
    config = _config(tmp_path, quark_root="/opt/quark", acceptable_eval_gap=0.05, model_link=str(link))
    assert kinds.quantize(config, out) == 0
    result = _result(out)
    assert result["status"] == "success" and result["partial"] is False
    assert result["quantized_model_dir"] == str(model) and result["model_link"] == str(link)
    assert link.is_symlink() and link.resolve() == model.resolve()
    assert result["assessment"]["eval_gap"] == 0.01 and (out / "quantize.json").is_file()
    # The command line is one the command's own parser takes, unattended.
    words = ran.argv[ran.argv.index("quantize") + 1 :]
    args = quantization_cli._parse_args(words)
    assert args.prompt == "fp8 global scheme" and args.interactive is False and args.acceptable_eval_gap == 0.05
    assert args.quark_root == "/opt/quark" and ran.argv[:3] == [sys.executable, "-m", "hyperloom"]


def test_a_link_left_by_an_earlier_run_is_replaced(tmp_path, use_command):
    model, link = _model(tmp_path), tmp_path / "model"
    older = tmp_path / "older"
    older.mkdir()
    link.symlink_to(older, target_is_directory=True)
    use_command(_Quantize("success", 0, model=model))
    assert kinds.quantize(_config(tmp_path, model_link=str(link)), tmp_path / "job") == 0
    assert link.resolve() == model.resolve()


def test_a_partial_quantization_goes_on_unless_the_config_says_otherwise(tmp_path, capsys, use_command):
    model = _model(tmp_path)
    use_command(_Quantize("partial", 0, model=model))
    assert kinds.quantize(_config(tmp_path), tmp_path / "a") == 0
    assert _result(tmp_path / "a")["partial"] is True and "partial" in capsys.readouterr().err
    config = _config(tmp_path, allow_partial=False)
    assert kinds.quantize(config, tmp_path / "b") == 1
    assert _result(tmp_path / "b")["quantized_model_dir"] == str(model)


def test_a_failed_quantization_names_no_model_and_leaves_no_link(tmp_path, use_command):
    out, link = tmp_path / "job", tmp_path / "model"
    use_command(_Quantize("failed", 1, model=None))
    assert kinds.quantize(_config(tmp_path, model_link=str(link)), out) == 1
    result = _result(out)
    assert result["status"] == "failed" and result["quantized_model_dir"] is None and result["model_link"] is None
    assert not link.exists()


def test_the_answer_is_the_last_object_of_the_output_whatever_came_before(tmp_path, use_command):
    model, out = _model(tmp_path), tmp_path / "job"
    before = 'a line the command printed first\n{"not": "the summary"}\n'
    use_command(_Quantize("success", 0, model=model, before=before))
    assert kinds.quantize(_config(tmp_path), out) == 0
    assert _result(out)["quantized_model_dir"] == str(model)


def test_an_exit_of_0_that_names_no_model_fails_the_job(tmp_path, capsys, use_command):
    out = tmp_path / "job"
    gone = tmp_path / "workspace" / "runs" / "r1" / "quantized"
    use_command(_Quantize("success", 0, model=None))
    assert kinds.quantize(_config(tmp_path), out) == 1
    assert "named no model" in capsys.readouterr().err
    use_command(_Quantize("success", 0, model=gone))
    assert kinds.quantize(_config(tmp_path), tmp_path / "other") == 1


def test_a_quantization_s_config_names_its_request_and_its_workspace(tmp_path):
    with pytest.raises(ValueError, match="`prompt`"):
        kinds.check("quantize", {"workspace": str(tmp_path)}, needs=False)
    with pytest.raises(ValueError, match="`workspace`"):
        kinds.check("quantize", {"prompt": "fp8"}, needs=False)


@pytest.mark.parametrize(
    ("kind", "config", "why"),
    [
        ("conc-sweep", {}, "`kind` is one of enablement, quantize, session, sweep, not 'conc-sweep'"),
        ("sweep", {"session_dir": "/s", "concs": "16"}, "`concs` in the config of a sweep step is a non-empty list"),
        ("sweep", {"session_dir": "/s", "concs": [16, 0]}, "`concs`"),
        ("sweep", {"session_dir": "/s", "concs": [16, True]}, "`concs`"),
        ("sweep", {"session_dir": "/s", "concs": []}, "`concs`"),
        ("sweep", {"concs": [16]}, "names its session (`session_dir`), or the step needs one"),
        ("sweep", {"session": "/s"}, "takes session_dir, concs, and not 'session'"),
        ("session", {"argv": ["--model", "/m", "--max-hours", 2]}, "`argv` in the config of a session step is a list"),
        ("session", {"argv": "--model /m"}, "`argv`"),
        ("enablement", {"argv": ["--model", "/m"], "enablement_out": ""}, "`enablement_out`"),
        ("quantize", {"prompt": "fp8", "workspace": "/w", "allow_partial": "no"}, "`allow_partial`"),
        ("quantize", {"prompt": "fp8", "workspace": "/w", "max_requantize_attempts": 1.5}, "a whole number"),
        ("quantize", {"prompt": "fp8", "workspace": "/w", "acceptable_eval_gap": "3%"}, "is a number"),
    ],
)
def test_a_config_the_job_could_not_run_is_refused_with_why(kind, config, why):
    with pytest.raises(ValueError) as refused:
        kinds.check(kind, config, needs=False)
    assert why in str(refused.value)


def test_a_config_as_its_tables_say_passes_and_a_sweep_may_take_the_session_of_the_step_it_needs():
    kinds.check("enablement", {"argv": ["--model", "/m"], "enablement_out": "/data/repair"}, needs=False)
    kinds.check("session", {"argv": ["--model", "/m", "-v"]}, needs=True)
    kinds.check("sweep", {"concs": [16, 64]}, needs=True)
    kinds.check("sweep", {"session_dir": "/s"}, needs=False)
    every = {"quark_root": "/q", "acceptable_eval_gap": 0.03, "max_requantize_attempts": 0, "allow_partial": False}
    kinds.check("quantize", {"prompt": "fp8", "workspace": "/w", "model_link": "/l", **every}, needs=False)
    kinds.check("sweep", {"_needs": "/run/s1-session"}, needs=True)  # what the planner adds to a step that needs one


def test_a_job_stopped_with_its_command_waits_for_the_command_and_gives_the_command_s_code(tmp_path):
    """A stop goes to the step's whole process group. The job waits for its command to end in its own way, so that
    the step's ``rc`` is written only once the command is gone, and gives the command's code, not the signal's."""
    command = [sys.executable, "-c", toy_job.COMMAND, str(tmp_path), "1.0"]
    script = f"import sys\nfrom hyperloom.cli.workflow import kinds\nsys.exit(kinds.run_command({command!r}))\n"
    for number in (signal.SIGTERM, signal.SIGINT):
        for left in ("ready", "stopped"):
            (tmp_path / left).unlink(missing_ok=True)
        job = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
        try:
            deadline = time.monotonic() + 30.0
            while not (tmp_path / "ready").exists():  # the command handles the stop only from then on
                assert job.poll() is None and time.monotonic() < deadline, "the command did not get ready"
                time.sleep(0.01)
            os.killpg(job.pid, number)
            assert job.wait(timeout=30) == 5, number
            assert (tmp_path / "stopped").exists(), "the job ended before its command did"
        finally:
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGKILL)


def test_the_command_reads_a_config_and_runs_its_kind(tmp_path, monkeypatch):
    seen = {}

    def ran(config, out):
        seen.update(config=config, out=out)
        return 0

    monkeypatch.setitem(kinds.KINDS, "quantize", ran)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"prompt": "fp8", "workspace": "/w"}), encoding="utf-8")
    assert kinds.main(["quantize", "--config", str(config), "--out", str(tmp_path / "job")]) == 0
    assert seen == {"config": {"prompt": "fp8", "workspace": "/w"}, "out": tmp_path / "job"}
    config.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="JSON object"):
        kinds.main(["enablement", "--config", str(config), "--out", str(tmp_path / "job")])


class _Commands:
    """Stands in for both commands in one process, by the command's name in the line a job runs."""

    def __init__(self, **by_name) -> None:
        self.by_name = by_name
        self.ran: list[str] = []

    def __call__(self, argv, *, stdout=None) -> int:
        name = argv[3]
        self.ran.append(name)
        return self.by_name[name](argv, stdout=stdout)


def _flow(tmp_path: Path, model_link: Path) -> steps.Flow:
    """A flow of two fixed steps whose job is this module: an enablement, and a quantization that needs it."""
    quantize = {"id": "quantize", "kind": "quantize", "config": _config(tmp_path, model_link=str(model_link))}
    spec = {
        "workdir": "run",
        "nodes": ["here"],
        "launch": "{command}",
        "job": kinds.__name__,
        "keep": ["status", "reference_script", "model_link"],
        "steps": [
            {"id": "repair", "kind": "enablement", "config": {"argv": ["--model", "/m"]}},
            {**quantize, "needs": "repair"},
        ],
    }
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return steps.load(path, fixed)


def test_a_flow_of_fixed_steps_runs_both_jobs_and_keeps_what_the_next_step_reads(tmp_path, use_command):
    link = tmp_path / "model"
    commands = _Commands(
        enablement=_Enablement(Verdict(enabled=True, origin=Origin.NONE, rounds=0), 0),
        quantize=_Quantize("success", 0, model=_model(tmp_path)),
    )
    use_command(commands)
    flow = _flow(tmp_path, link)
    assert driver.run(flow, 0.02, spawn_fn=inline) == 0
    booked = steps.latest_state(flow)[1]["steps"]
    assert commands.ran == ["enablement", "quantize"]
    assert booked["repair"]["rc"] == 0 and booked["repair"]["status"] == kinds.ENABLED
    assert Path(booked["repair"]["reference_script"]).name == BASE_LAUNCH_FILE
    assert booked["quantize"]["rc"] == 0 and booked["quantize"]["status"] == "success"
    assert booked["quantize"]["model_link"] == str(link) and link.is_symlink()


def test_in_a_flow_a_step_that_needs_a_failed_enablement_never_runs_its_command(tmp_path, use_command):
    verdict = Verdict(enabled=False, origin=Origin.BOOT, rounds=8, stop_reason=StopReason.ATTEMPTS_EXHAUSTED)
    commands = _Commands(enablement=_Enablement(verdict, 1), quantize=_Quantize("success", 0, model=_model(tmp_path)))
    use_command(commands)
    flow = _flow(tmp_path, tmp_path / "model")
    assert driver.run(flow, 0.02, spawn_fn=inline) == 0
    booked = steps.latest_state(flow)[1]["steps"]
    assert commands.ran == ["enablement"]
    assert booked["repair"]["rc"] == 1 and booked["quantize"]["rc"] == 1
    left = json.loads((Path(booked["quantize"]["out"]) / "result.json").read_text(encoding="utf-8"))
    assert "ended with 1" in left["not_run"] and not (tmp_path / "model").exists()


class _Session:
    """Stands in for ``hyperloom run``: makes a session's directory, writes the command's own launch record where
    it was told to, and the session's report."""

    def __init__(self, root: Path, code: int, *, starts: bool = True) -> None:
        self.root, self.code, self.starts = root, code, starts
        self.argv: list[list[str]] = []

    def __call__(self, argv, *, stdout=None) -> int:
        self.argv.append(list(argv))
        if not self.starts:
            return self.code
        resumed = "--resume" in argv
        session_dir = Path(argv[argv.index("--resume") + 1]) if resumed else self.root / "MB-session"
        (session_dir / layout.REPORTS_DIR).mkdir(parents=True, exist_ok=True)
        info = LaunchInfo(
            pid=1,
            session_dir=session_dir,
            session_id="s",
            run_log="log",
            manifest=session_dir / "MB-manifest.json",
            gpu_type="g",
            framework="vllm",
            model="m",
        )
        emit_launch_info(info, launch_info_file=argv[argv.index("--launch-info-file") + 1])
        report = {"stop_reason": "deadline" if self.code == 0 else "handed_over", "final": {"commit": "abc"}}
        (session_dir / layout.REPORTS_DIR / layout.REPORT_FILE).write_text(json.dumps(report), encoding="utf-8")
        return self.code


class _Recorded:
    """Stands in for a command that leaves nothing the job reads: it notes its line and ends with a code."""

    def __init__(self, code: int) -> None:
        self.code = code
        self.argv: list[str] = []

    def __call__(self, argv, *, stdout=None) -> int:
        self.argv = list(argv)
        return self.code


def test_a_session_step_runs_the_session_and_leaves_where_it_is_and_how_it_ended(tmp_path, use_command):
    ran, out = use_command(_Session(tmp_path, 0)), tmp_path / "job"
    assert kinds.session({"argv": ["--model", "/m"]}, out) == 0
    result = _result(out)
    assert result["session_dir"] == str(tmp_path / "MB-session") and result["status"] == "deadline"
    assert result["final"] == {"commit": "abc"} and result["exit_code"] == 0
    # The command line is one the command's own parser takes.
    args = build_parser().parse_args(ran.argv[0][ran.argv[0].index("run") :])
    assert args.launch_info_file == out / kinds.LAUNCH_INFO and args.resume is None


def test_a_session_step_launched_again_carries_its_session_on_and_starts_no_second_one(tmp_path, use_command):
    ran, out = use_command(_Session(tmp_path, 75)), tmp_path / "job"
    assert kinds.session({"argv": ["--model", "/m"]}, out) == 75
    assert _result(out)["status"] == "handed_over"
    ran.code = 0
    assert kinds.session({"argv": ["--model", "/m"]}, out) == 0
    again = ran.argv[1][ran.argv[1].index("run") :]
    assert again[:3] == ["run", "--resume", str(tmp_path / "MB-session")] and "--model" not in again
    args = build_parser().parse_args(again)
    assert args.resume == tmp_path / "MB-session" and args.launch_info_file == out / kinds.LAUNCH_INFO
    assert _result(out)["session_dir"] == str(tmp_path / "MB-session") and _result(out)["status"] == "deadline"


def test_a_recorded_session_is_resumed_even_when_its_directory_is_not_visible(tmp_path, use_command):
    recorded = tmp_path / "unavailable"
    (tmp_path / kinds.LAUNCH_INFO).write_text(json.dumps({"session_dir": str(recorded)}))
    ran = use_command(_Recorded(1))

    assert kinds.session({"argv": ["--model", "/m"]}, tmp_path) == 1
    assert ran.argv[ran.argv.index("run") + 1 : -2] == ["--resume", str(recorded)]
    assert _result(tmp_path)["session_dir"] == str(recorded)


@pytest.mark.parametrize("record", ["{", "{}"])
def test_a_broken_launch_record_never_starts_another_session(tmp_path, record, use_command):
    (tmp_path / kinds.LAUNCH_INFO).write_text(record)
    ran = use_command(_Recorded(0))
    with pytest.raises(SystemExit, match=kinds.LAUNCH_INFO):
        kinds.session({"argv": ["--model", "/m"]}, tmp_path)
    assert not ran.argv


def test_a_session_step_launched_again_gives_the_switches_that_hold_for_one_run_again(tmp_path, use_command):
    """A session keeps none of them: a step that dropped ``--degraded-kb`` at its second launch ran the rest of its
    session with the Recipe KB of its environment."""
    switches = ["--degraded-kb", "--apply-gpu-power-settings", "-v"]
    config = {"argv": ["--model", "/m", *switches, "--tp", "2"]}
    ran, out = use_command(_Session(tmp_path, 75)), tmp_path / "job"
    assert kinds.session(config, out) == 75
    ran.code = 0

    assert kinds.session(config, out) == 0

    again = ran.argv[1][ran.argv[1].index("run") :]
    assert again[:3] == ["run", "--resume", str(tmp_path / "MB-session")]
    assert again[3:6] == switches and "--model" not in again and "--tp" not in again
    args = build_parser().parse_args(again)
    refuse_options_beside_resume(args)  # the command takes the line: nothing of the session's own is beside --resume
    assert (args.degraded_kb, args.apply_gpu_power_settings, args.verbose) == (True, True, True)


def test_the_switches_a_step_gives_again_are_the_command_s_own_for_one_run():
    """Each is a switch the command takes beside ``--resume``, and the command has no other: its remaining option
    for one run names a file, which the step gives itself."""
    args = build_parser().parse_args(["run", "--resume", "/s", *dict.fromkeys(kinds.PER_RUN_SWITCHES)])
    refuse_options_beside_resume(args)
    set_by_them = {name for name in LEG_OPTIONS if getattr(args, name) is True}
    assert set_by_them == set(LEG_OPTIONS) - {"launch_info_file"}


def test_a_session_that_was_refused_leaves_no_directory(tmp_path, use_command):
    out = tmp_path / "job"
    use_command(_Session(tmp_path, 2, starts=False))
    assert kinds.session({"argv": ["--model", "/m"]}, out) == 2
    result = _result(out)
    assert result["session_dir"] is None and result["status"] == "no report" and result["final"] is None


@pytest.mark.parametrize("argv", [["--resume", "/s"], ["--resu=/s"], ["--launch-info-file=/x"], ["--launch-i", "/x"]])
def test_a_session_s_config_does_not_give_what_the_step_gives(argv):
    with pytest.raises(ValueError, match="itself, and `argv` of a session step does not"):
        kinds.check("session", {"argv": argv}, needs=False)


def test_a_session_s_config_names_a_switch_of_one_run_in_full(tmp_path, use_command):
    """The command's parser takes a long name cut short, and a step gives a switch again only by its name: a config
    that said ``--degraded`` would run its first leg with no Recipe KB and every later one with the environment's.
    So the flow is refused before any session exists, and for ``-v`` given more than once in one word."""
    parser, taken = build_parser(), []
    for name in (name for name in kinds.PER_RUN_SWITCHES if name.startswith("--")):
        for word in (name[:length] for length in range(3, len(name))):
            try:
                args = parser.parse_args(["run", "--resume", "/s", word])
            except SystemExit:
                continue  # the command does not take it: it names no option, or more than one
            # What the command takes, it takes as that switch: the step refuses no other option of the command.
            assert getattr(args, name[2:].replace("-", "_")) is True, word
            taken.append(word)
    assert {"--degraded", "--apply-gpu", "--verb"} <= set(taken)

    for word in (*taken, "-vv", "-vvv"):
        with pytest.raises(ValueError, match=f"in full, not as {word}:"):
            kinds.check("session", {"argv": ["--model", "/m", word]}, needs=False)
    # A full name, another option, a negative number and the end of the options are none of them.
    full = ["--model", "/m", "-v", "--verbose", "--degraded-kb", "--apply-gpu-power-settings", "--tp", "-1", "--"]
    kinds.check("session", {"argv": full}, needs=False)
    ran = use_command(_Session(tmp_path, 0))
    assert kinds.session({"argv": full}, tmp_path / "full") == 0
    assert ran.argv[0][ran.argv[0].index("run") + 1 : -2] == full


class _Sweep:
    """Stands in for ``hyperloom conc-sweep``: writes the sweep's summary with ``status`` as the command does, a new
    file in place of the one an earlier sweep left, unless ``status`` is ``None``; and ends with ``code``."""

    def __init__(self, status: str | None, code: int) -> None:
        self.status, self.code = status, code
        self.argv: list[str] = []

    def __call__(self, argv, *, stdout=None) -> int:
        self.argv = list(argv)
        if self.status is not None:
            reports = Path(argv[argv.index("conc-sweep") + 1]) / layout.REPORTS_DIR
            reports.mkdir(parents=True, exist_ok=True)
            written = reports / "summary.tmp"
            written.write_text(json.dumps({"status": self.status}), encoding="utf-8")
            os.replace(written, reports / sweep_report.SUMMARY_FILE)
        return self.code


def test_a_sweep_takes_its_session_from_its_config_or_from_the_step_it_needs(tmp_path, use_command):
    session_dir = tmp_path / "MB-session"
    summary = session_dir / layout.REPORTS_DIR / sweep_report.SUMMARY_FILE
    ran, out = use_command(_Sweep("succeeded", 0)), tmp_path / "job"
    assert kinds.sweep({"session_dir": str(session_dir), "concs": [16, 8]}, out) == 0
    words = ran.argv[ran.argv.index("conc-sweep") :]
    assert words == ["conc-sweep", str(session_dir), "--conc-sweep-concs", "16,8"]
    args = build_parser().parse_args(words)
    assert args.session_dir == session_dir and args.conc_sweep_concs == (8, 16)
    assert _result(out)["summary"] == str(summary) and _result(out)["status"] == "succeeded"
    # Without a session of its own, the one the step it needs left.
    needed = tmp_path / "needed"
    needed.mkdir()
    (needed / "result.json").write_text(json.dumps({"session_dir": str(session_dir)}), encoding="utf-8")
    assert kinds.sweep({"_needs": str(needed)}, tmp_path / "other") == 0
    assert _result(tmp_path / "other")["session_dir"] == str(session_dir)
    with pytest.raises(SystemExit, match="session"):
        kinds.sweep({}, tmp_path / "none")


@pytest.mark.parametrize(("status", "code"), [("skipped", 0), ("partial", 0), ("failed", 1), ("cancelled", 1)])
def test_a_sweep_is_listed_by_the_status_of_the_summary_it_wrote(tmp_path, use_command, status, code):
    """The command ends with 0 for a sweep that measured nothing, or not every point: the exit code alone does not
    say that the session was swept."""
    use_command(_Sweep(status, code))
    assert kinds.sweep({"session_dir": str(tmp_path / "MB-session")}, tmp_path / "job") == code
    assert _result(tmp_path / "job")["status"] == status


def test_a_summary_an_earlier_sweep_left_says_nothing_of_this_one(tmp_path, use_command):
    config = {"session_dir": str(tmp_path / "MB-session")}
    use_command(_Sweep("succeeded", 0))
    assert kinds.sweep(config, tmp_path / "first") == 0
    use_command(_Sweep(None, 1))
    assert kinds.sweep(config, tmp_path / "again") == 1
    result = _result(tmp_path / "again")
    assert result["status"] == "not swept" and result["summary"] is None


def _session_flow(tmp_path: Path) -> steps.Flow:
    """A flow of two fixed steps: a session, and the sweep that needs it."""
    spec = {
        "workdir": "run",
        "nodes": ["here"],
        "launch": "{command}",
        "job": kinds.__name__,
        "keep": ["status", "session_dir"],
        "steps": [
            {"id": "session", "kind": "session", "config": {"argv": ["--model", "/m"]}},
            {"id": "sweep", "kind": "sweep", "config": {"concs": [8]}, "needs": "session"},
        ],
    }
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return steps.load(path, fixed)


def test_in_a_flow_a_sweep_reads_the_session_of_the_step_it_needs(tmp_path, use_command):
    commands = _Commands(**{"run": _Session(tmp_path, 0), "conc-sweep": _Sweep("succeeded", 0)})
    use_command(commands)
    flow = _session_flow(tmp_path)
    assert driver.run(flow, 0.02, spawn_fn=inline) == 0
    booked = steps.latest_state(flow)[1]["steps"]
    assert commands.ran == ["run", "conc-sweep"]
    assert booked["session"]["rc"] == 0 and booked["sweep"]["rc"] == 0 and booked["sweep"]["status"] == "succeeded"
    assert booked["sweep"]["session_dir"] == booked["session"]["session_dir"] == str(tmp_path / "MB-session")


def test_in_a_flow_a_session_that_failed_is_not_swept(tmp_path, use_command):
    commands = _Commands(**{"run": _Session(tmp_path, 1), "conc-sweep": _Recorded(0)})
    use_command(commands)
    flow = _session_flow(tmp_path)
    assert driver.run(flow, 0.02, spawn_fn=inline) == 0
    booked = steps.latest_state(flow)[1]["steps"]
    assert commands.ran == ["run"] and booked["session"]["rc"] == 1 and booked["sweep"]["rc"] == 1


class _HandsOver(_Session):
    """A session that hands itself over at its first launch, and runs its course once it is carried on."""

    def __call__(self, argv, *, stdout=None) -> int:
        self.code = 0 if self.argv else steps.HANDED_OVER
        return super().__call__(argv, stdout=stdout)


def test_in_a_flow_a_session_that_handed_itself_over_is_carried_on_and_then_swept(tmp_path, use_command):
    session = _HandsOver(tmp_path, 0)
    commands = _Commands(**{"run": session, "conc-sweep": _Recorded(0)})
    use_command(commands)
    flow = _session_flow(tmp_path)
    # A run ends where the session hands itself over, with 75, and the step that needs it has not run.
    assert driver.run(flow, 0.02, spawn_fn=inline) == steps.HANDED_OVER and commands.ran == ["run"]
    assert driver.run(flow, 0.02, spawn_fn=inline) == 0
    # The next run launched the step a second time, and that launch carried the same session on: no second one.
    assert commands.ran == ["run", "run", "conc-sweep"]
    first, again = (line[line.index("run") :] for line in session.argv)
    assert "--resume" not in first and again[:3] == ["run", "--resume", str(tmp_path / "MB-session")]
    booked = steps.latest_state(flow)[1]["steps"]
    assert booked["session"]["rc"] == 0 and booked["session"]["status"] == "deadline"
    assert booked["sweep"]["rc"] == 0 and booked["sweep"]["session_dir"] == str(tmp_path / "MB-session")
