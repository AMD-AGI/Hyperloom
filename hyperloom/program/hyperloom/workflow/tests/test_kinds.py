# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The jobs of a flow that are Hyperloom commands, held to the commands they run: what each command leaves, by the
command's own names, the command lines the commands' own parsers take, and the jobs as steps of a flow."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from hyperloom.agents.quantization import cli as quantization_cli
from hyperloom.cli.options import LEG_OPTIONS, build_parser, refuse_options_beside_resume
from hyperloom.common.launch_info import LaunchInfo, emit_launch_info
from hyperloom.enablement import handover, rebuild
from hyperloom.enablement.bringup import launch
from hyperloom.enablement.verdict import Origin, StopReason, Verdict
from hyperloom.launch.frozen_base import BASE_LAUNCH_FILE
from hyperloom.scheduling.conc_sweep import report as sweep_report
from hyperloom.session import layout
from hyperloom.workflow import driver, fixed, kinds, steps
from hyperloom.workflow.tests.inline import inline


def _result(out: Path) -> dict:
    return json.loads((out / "result.json").read_text(encoding="utf-8"))


class _Enablement:
    """Stands in for ``hyperloom enablement``: writes what the command hands over, as the command names it."""

    def __init__(self, verdict: Verdict | None, code: int, *, base: bool = True, left: bool = False) -> None:
        self.verdict, self.code, self.base, self.left = verdict, code, base, left
        self.argv: list[str] = []

    def __call__(self, argv, *, stdout=None, environ=None) -> int:
        self.argv = list(argv)
        directory = Path(argv[argv.index("--out") + 1]) / launch.HANDOVER_DIR
        if self.verdict is not None:
            directory.mkdir(parents=True)
            (directory / handover.VERDICT_FILE).write_text(json.dumps(self.verdict.to_document()), encoding="utf-8")
            if self.verdict.enabled and self.base:
                (directory / BASE_LAUNCH_FILE).write_text("{}", encoding="utf-8")
            if self.left:
                (directory / rebuild.REBUILD_FILE).write_text("#!/bin/bash\n", encoding="utf-8")
        return self.code


def test_the_names_are_the_command_s_own():
    assert kinds.HANDOVER_DIR == launch.HANDOVER_DIR
    assert kinds.BASE_LAUNCH_FILE == BASE_LAUNCH_FILE
    assert kinds.VERDICT_FILE == handover.VERDICT_FILE
    assert kinds.REBUILD_FILE == rebuild.REBUILD_FILE


def test_an_enabled_combo_leaves_the_record_a_session_starts_from(tmp_path):
    ran = _Enablement(Verdict(enabled=True, origin=Origin.NONE, rounds=0), 0)
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/models/m"]}, out, run=ran) == 0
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


def test_a_directory_of_its_own_is_named_in_the_config_and_never_in_argv(tmp_path):
    ran = _Enablement(Verdict(enabled=True, origin=Origin.BOOT, rounds=2), 0)
    out, given = tmp_path / "job", tmp_path / "elsewhere"
    assert kinds.enablement({"argv": ["--model", "/m"], "enablement_out": str(given)}, out, run=ran) == 0
    assert _result(out)["reference_script"] == str(given / launch.HANDOVER_DIR / BASE_LAUNCH_FILE)
    for option in (["--out", str(given)], [f"--ou={given}"]):
        with pytest.raises(SystemExit, match="enablement_out"):
            kinds.enablement({"argv": ["--model", "/m", *option]}, out, run=_Recorded(0))


def test_a_combo_left_not_enabled_fails_the_job_and_names_no_record(tmp_path):
    verdict = Verdict(enabled=False, origin=Origin.BOOT, rounds=8, stop_reason=StopReason.ATTEMPTS_EXHAUSTED)
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/m"]}, out, run=_Enablement(verdict, 1)) == 1
    result = _result(out)
    assert result["enabled"] is False and result["reference_script"] is None
    assert result["verdict"]["stop_reason"] == StopReason.ATTEMPTS_EXHAUSTED.value
    assert result["status"] == StopReason.ATTEMPTS_EXHAUSTED.value


@pytest.mark.parametrize("code", [2, 3])
def test_a_refused_or_busy_enablement_keeps_its_exit_code(tmp_path, code):
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/m"]}, out, run=_Enablement(None, code)) == code
    result = _result(out)
    assert result["exit_code"] == code and result["verdict"] is None and result["handover"] is None
    assert result["status"] == {2: "refused", 3: "busy"}[code]


def test_what_was_left_in_place_is_named_with_the_rebuild(tmp_path):
    verdict = Verdict(enabled=True, origin=Origin.BOOT, rounds=1, left_in_place=("environment_closure",))
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/m"]}, out, run=_Enablement(verdict, 0, left=True)) == 0
    result = _result(out)
    assert result["left_in_place"] == ["environment_closure"]
    assert result["rebuild"] == str(out / "enablement" / launch.HANDOVER_DIR / rebuild.REBUILD_FILE)


def test_an_exit_of_0_with_no_enabled_verdict_fails_the_job(tmp_path, capsys):
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/m"]}, out, run=_Enablement(None, 0)) == 1
    assert _result(out)["enabled"] is False and "no verdict" in capsys.readouterr().err


class _Quantize:
    """Stands in for ``hyperloom quantize``: answers on its output as the command does."""

    def __init__(self, status: str, code: int, *, model: Path | None, before: str = "") -> None:
        self.status, self.code, self.model, self.before = status, code, model, before
        self.argv: list[str] = []

    def __call__(self, argv, *, stdout=None, environ=None) -> int:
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


def test_a_quantization_leaves_the_model_and_a_link_the_next_step_names(tmp_path):
    model, out, link = _model(tmp_path), tmp_path / "job", tmp_path / "flow" / "model"
    ran = _Quantize("success", 0, model=model)
    config = _config(tmp_path, quark_root="/opt/quark", acceptable_eval_gap=0.05, model_link=str(link))
    assert kinds.quantize(config, out, run=ran) == 0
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


def test_a_link_left_by_an_earlier_run_is_replaced(tmp_path):
    model, link = _model(tmp_path), tmp_path / "model"
    older = tmp_path / "older"
    older.mkdir()
    link.symlink_to(older, target_is_directory=True)
    assert (
        kinds.quantize(
            _config(tmp_path, model_link=str(link)), tmp_path / "job", run=_Quantize("success", 0, model=model)
        )
        == 0
    )
    assert link.resolve() == model.resolve()


def test_a_partial_quantization_goes_on_unless_the_config_says_otherwise(tmp_path, capsys):
    model = _model(tmp_path)
    assert kinds.quantize(_config(tmp_path), tmp_path / "a", run=_Quantize("partial", 0, model=model)) == 0
    assert _result(tmp_path / "a")["partial"] is True and "partial" in capsys.readouterr().err
    config = _config(tmp_path, allow_partial=False)
    assert kinds.quantize(config, tmp_path / "b", run=_Quantize("partial", 0, model=model)) == 1
    assert _result(tmp_path / "b")["quantized_model_dir"] == str(model)


def test_a_failed_quantization_names_no_model_and_leaves_no_link(tmp_path):
    out, link = tmp_path / "job", tmp_path / "model"
    assert kinds.quantize(_config(tmp_path, model_link=str(link)), out, run=_Quantize("failed", 1, model=None)) == 1
    result = _result(out)
    assert result["status"] == "failed" and result["quantized_model_dir"] is None and result["model_link"] is None
    assert not link.exists()


def test_the_answer_is_the_last_object_of_the_output_whatever_came_before(tmp_path):
    model, out = _model(tmp_path), tmp_path / "job"
    before = 'a line the command printed first\n{"not": "the summary"}\n'
    assert kinds.quantize(_config(tmp_path), out, run=_Quantize("success", 0, model=model, before=before)) == 0
    assert _result(out)["quantized_model_dir"] == str(model)


def test_an_exit_of_0_that_names_no_model_fails_the_job(tmp_path, capsys):
    out = tmp_path / "job"
    gone = tmp_path / "workspace" / "runs" / "r1" / "quantized"
    assert kinds.quantize(_config(tmp_path), out, run=_Quantize("success", 0, model=None)) == 1
    assert "named no model" in capsys.readouterr().err
    assert kinds.quantize(_config(tmp_path), tmp_path / "other", run=_Quantize("success", 0, model=gone)) == 1


def test_a_quantization_s_config_names_its_request_and_its_workspace(tmp_path):
    with pytest.raises(SystemExit, match="prompt"):
        kinds.quantize({"workspace": str(tmp_path)}, tmp_path / "job")
    with pytest.raises(SystemExit, match="workspace"):
        kinds.quantize({"prompt": "fp8"}, tmp_path / "job")


def test_the_command_reads_a_config_and_runs_its_kind(tmp_path, monkeypatch):
    seen = {}

    def ran(config, out, **_):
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

    def __call__(self, argv, *, stdout=None, environ=None) -> int:
        name = argv[3]
        self.ran.append(name)
        return self.by_name[name](argv, stdout=stdout, environ=environ)


def _flow(tmp_path: Path, model_link: Path) -> steps.Flow:
    """A flow of two fixed steps whose job is this module: an enablement, and a quantization that needs it."""
    quantize = {"id": "quantize", "kind": "quantize", "config": _config(tmp_path, model_link=str(model_link))}
    spec = {
        "workdir": "run",
        "nodes": ["here"],
        "launch": "{command}",
        "job": "hyperloom.workflow.kinds",
        "keep": ["status", "reference_script", "model_link"],
        "steps": [
            {"id": "repair", "kind": "enablement", "config": {"argv": ["--model", "/m"]}},
            {**quantize, "needs": "repair"},
        ],
    }
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return steps.load(path, fixed)


def test_a_flow_of_fixed_steps_runs_both_jobs_and_keeps_what_the_next_step_reads(tmp_path, monkeypatch):
    link = tmp_path / "model"
    commands = _Commands(
        enablement=_Enablement(Verdict(enabled=True, origin=Origin.NONE, rounds=0), 0),
        quantize=_Quantize("success", 0, model=_model(tmp_path)),
    )
    monkeypatch.setattr(kinds, "run_command", commands)
    flow = _flow(tmp_path, link)
    assert driver.run(flow, 0.02, spawn_fn=inline) == 0
    booked = steps.latest_state(flow)[1]["steps"]
    assert commands.ran == ["enablement", "quantize"]
    assert booked["repair"]["rc"] == 0 and booked["repair"]["status"] == kinds.ENABLED
    assert Path(booked["repair"]["reference_script"]).name == BASE_LAUNCH_FILE
    assert booked["quantize"]["rc"] == 0 and booked["quantize"]["status"] == "success"
    assert booked["quantize"]["model_link"] == str(link) and link.is_symlink()


def test_in_a_flow_a_step_that_needs_a_failed_enablement_never_runs_its_command(tmp_path, monkeypatch):
    verdict = Verdict(enabled=False, origin=Origin.BOOT, rounds=8, stop_reason=StopReason.ATTEMPTS_EXHAUSTED)
    commands = _Commands(enablement=_Enablement(verdict, 1), quantize=_Quantize("success", 0, model=_model(tmp_path)))
    monkeypatch.setattr(kinds, "run_command", commands)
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

    def __call__(self, argv, *, stdout=None, environ=None) -> int:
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

    def __call__(self, argv, *, stdout=None, environ=None) -> int:
        self.argv = list(argv)
        return self.code


def test_the_session_s_names_are_the_session_s_own():
    assert kinds.REPORTS_DIR == layout.REPORTS_DIR and kinds.REPORT_FILE == layout.REPORT_FILE
    assert kinds.SWEEP_SUMMARY_FILE == sweep_report.SUMMARY_FILE


def test_a_session_step_runs_the_session_and_leaves_where_it_is_and_how_it_ended(tmp_path):
    ran, out = _Session(tmp_path, 0), tmp_path / "job"
    assert kinds.session({"argv": ["--model", "/m"]}, out, run=ran) == 0
    result = _result(out)
    assert result["session_dir"] == str(tmp_path / "MB-session") and result["status"] == "deadline"
    assert result["final"] == {"commit": "abc"} and result["exit_code"] == 0
    # The command line is one the command's own parser takes.
    args = build_parser().parse_args(ran.argv[0][ran.argv[0].index("run") :])
    assert args.launch_info_file == out / kinds.LAUNCH_INFO and args.resume is None


def test_a_session_step_launched_again_carries_its_session_on_and_starts_no_second_one(tmp_path):
    ran, out = _Session(tmp_path, 75), tmp_path / "job"
    assert kinds.session({"argv": ["--model", "/m"]}, out, run=ran) == 75
    assert _result(out)["status"] == "handed_over"
    ran.code = 0
    assert kinds.session({"argv": ["--model", "/m"]}, out, run=ran) == 0
    again = ran.argv[1][ran.argv[1].index("run") :]
    assert again[:3] == ["run", "--resume", str(tmp_path / "MB-session")] and "--model" not in again
    args = build_parser().parse_args(again)
    assert args.resume == tmp_path / "MB-session" and args.launch_info_file == out / kinds.LAUNCH_INFO
    assert _result(out)["session_dir"] == str(tmp_path / "MB-session") and _result(out)["status"] == "deadline"


def test_a_recorded_session_is_resumed_even_when_its_directory_is_not_visible(tmp_path):
    recorded = tmp_path / "unavailable"
    (tmp_path / kinds.LAUNCH_INFO).write_text(json.dumps({"session_dir": str(recorded)}))
    ran = _Recorded(1)

    assert kinds.session({"argv": ["--model", "/m"]}, tmp_path, run=ran) == 1
    assert ran.argv[ran.argv.index("run") + 1 : -2] == ["--resume", str(recorded)]
    assert _result(tmp_path)["session_dir"] == str(recorded)


@pytest.mark.parametrize("record", ["{", "{}"])
def test_a_broken_launch_record_never_starts_another_session(tmp_path, record):
    (tmp_path / kinds.LAUNCH_INFO).write_text(record)
    ran = _Recorded(0)
    with pytest.raises(SystemExit, match=kinds.LAUNCH_INFO):
        kinds.session({"argv": ["--model", "/m"]}, tmp_path, run=ran)
    assert not ran.argv


def test_a_session_step_launched_again_gives_the_switches_that_hold_for_one_run_again(tmp_path):
    """A session keeps none of them: a step that dropped ``--degraded-kb`` at its second launch ran the rest of its
    session with the Recipe KB of its environment."""
    switches = ["--degraded-kb", "--apply-gpu-power-settings", "-v"]
    config = {"argv": ["--model", "/m", *switches, "--tp", "2"]}
    ran, out = _Session(tmp_path, 75), tmp_path / "job"
    assert kinds.session(config, out, run=ran) == 75
    ran.code = 0

    assert kinds.session(config, out, run=ran) == 0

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


def test_a_session_that_was_refused_leaves_no_directory(tmp_path):
    out = tmp_path / "job"
    assert kinds.session({"argv": ["--model", "/m"]}, out, run=_Session(tmp_path, 2, starts=False)) == 2
    result = _result(out)
    assert result["session_dir"] is None and result["status"] == "no report" and result["final"] is None


@pytest.mark.parametrize("argv", [["--resume", "/s"], ["--resu=/s"], ["--launch-info-file=/x"], ["--launch-i", "/x"]])
def test_a_session_s_config_does_not_give_what_the_step_gives(tmp_path, argv):
    with pytest.raises(SystemExit, match="the step gives it"):
        kinds.session({"argv": argv}, tmp_path / "job", run=_Recorded(0))


def test_a_session_s_config_names_a_switch_of_one_run_in_full(tmp_path):
    """The command's parser takes a long name cut short, and a step gives a switch again only by its name: a config
    that said ``--degraded`` would run its first leg with no Recipe KB and every later one with the environment's.
    So the step refuses it before any session exists, and ``-v`` given more than once in one word with it."""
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

    ran = _Session(tmp_path, 0)
    for word in (*taken, "-vv", "-vvv"):
        with pytest.raises(SystemExit, match=f"in full, not as {word}:"):
            kinds.session({"argv": ["--model", "/m", word]}, tmp_path / "job", run=ran)
    assert not ran.argv, "no command was run for a config the step refused"
    # A full name, another option, a negative number and the end of the options are none of them.
    full = ["--model", "/m", "-v", "--verbose", "--degraded-kb", "--apply-gpu-power-settings", "--tp", "-1", "--"]
    assert kinds.session({"argv": full}, tmp_path / "full", run=ran) == 0
    assert ran.argv[0][ran.argv[0].index("run") + 1 : -2] == full


def test_a_sweep_takes_its_session_from_its_config_or_from_the_step_it_needs(tmp_path):
    session_dir = tmp_path / "MB-session"
    (session_dir / layout.REPORTS_DIR).mkdir(parents=True)
    ran, out = _Recorded(0), tmp_path / "job"
    assert kinds.sweep({"session_dir": str(session_dir), "concs": [16, 8]}, out, run=ran) == 0
    words = ran.argv[ran.argv.index("conc-sweep") :]
    assert words == ["conc-sweep", str(session_dir), "--conc-sweep-concs", "16,8"]
    args = build_parser().parse_args(words)
    assert args.session_dir == session_dir and args.conc_sweep_concs == (8, 16)
    assert _result(out)["summary"] is None and _result(out)["status"] == "swept"
    # Without a session of its own, the one the step it needs left; and the summary the sweep wrote there.
    needed = tmp_path / "needed"
    needed.mkdir()
    (needed / "result.json").write_text(json.dumps({"session_dir": str(session_dir)}), encoding="utf-8")
    (session_dir / layout.REPORTS_DIR / sweep_report.SUMMARY_FILE).write_text("{}", encoding="utf-8")
    assert kinds.sweep({"_needs": str(needed)}, tmp_path / "other", run=ran) == 0
    result = _result(tmp_path / "other")
    assert result["session_dir"] == str(session_dir)
    assert result["summary"] == str(session_dir / layout.REPORTS_DIR / sweep_report.SUMMARY_FILE)
    with pytest.raises(SystemExit, match="session"):
        kinds.sweep({}, tmp_path / "none", run=ran)
    assert kinds.sweep({"session_dir": str(session_dir)}, tmp_path / "failed", run=_Recorded(1)) == 1
    assert _result(tmp_path / "failed")["status"] == "not swept"


def _session_flow(tmp_path: Path) -> steps.Flow:
    """A flow of two fixed steps: a session, and the sweep that needs it."""
    spec = {
        "workdir": "run",
        "nodes": ["here"],
        "launch": "{command}",
        "job": "hyperloom.workflow.kinds",
        "keep": ["status", "session_dir"],
        "steps": [
            {"id": "session", "kind": "session", "config": {"argv": ["--model", "/m"]}},
            {"id": "sweep", "kind": "sweep", "config": {"concs": [8]}, "needs": "session"},
        ],
    }
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return steps.load(path, fixed)


def test_in_a_flow_a_sweep_reads_the_session_of_the_step_it_needs(tmp_path, monkeypatch):
    commands = _Commands(**{"run": _Session(tmp_path, 0), "conc-sweep": _Recorded(0)})
    monkeypatch.setattr(kinds, "run_command", commands)
    flow = _session_flow(tmp_path)
    assert driver.run(flow, 0.02, spawn_fn=inline) == 0
    booked = steps.latest_state(flow)[1]["steps"]
    assert commands.ran == ["run", "conc-sweep"]
    assert booked["session"]["rc"] == 0 and booked["sweep"]["rc"] == 0 and booked["sweep"]["status"] == "swept"
    assert booked["sweep"]["session_dir"] == booked["session"]["session_dir"] == str(tmp_path / "MB-session")


def test_in_a_flow_a_session_that_failed_is_not_swept(tmp_path, monkeypatch):
    commands = _Commands(**{"run": _Session(tmp_path, 1), "conc-sweep": _Recorded(0)})
    monkeypatch.setattr(kinds, "run_command", commands)
    flow = _session_flow(tmp_path)
    assert driver.run(flow, 0.02, spawn_fn=inline) == 0
    booked = steps.latest_state(flow)[1]["steps"]
    assert commands.ran == ["run"] and booked["session"]["rc"] == 1 and booked["sweep"]["rc"] == 1


class _HandsOver(_Session):
    """A session that hands itself over at its first launch, and runs its course once it is carried on."""

    def __call__(self, argv, *, stdout=None, environ=None) -> int:
        self.code = 0 if self.argv else steps.HANDED_OVER
        return super().__call__(argv, stdout=stdout, environ=environ)


def test_in_a_flow_a_session_that_handed_itself_over_is_carried_on_and_then_swept(tmp_path, monkeypatch):
    session = _HandsOver(tmp_path, 0)
    commands = _Commands(**{"run": session, "conc-sweep": _Recorded(0)})
    monkeypatch.setattr(kinds, "run_command", commands)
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
