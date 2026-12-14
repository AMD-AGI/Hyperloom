# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The two jobs a flow runs before a session, held to the commands they run: what each command leaves, by the
command's own names, and the command lines the commands' own parsers take."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from hyperloom.agents.quantization import cli as quantization_cli
from hyperloom.cli.options import build_parser
from hyperloom.enablement import handover, rebuild
from hyperloom.enablement.bringup import launch
from hyperloom.enablement.verdict import Origin, StopReason, Verdict
from hyperloom.workflow import driver, fixed, kinds, steps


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
                (directory / launch.BASE_LAUNCH_FILE).write_text("{}", encoding="utf-8")
            if self.left:
                (directory / rebuild.REBUILD_FILE).write_text("#!/bin/bash\n", encoding="utf-8")
        return self.code


def test_the_names_are_the_command_s_own():
    assert kinds.HANDOVER_DIR == launch.HANDOVER_DIR
    assert kinds.BASE_LAUNCH_FILE == launch.BASE_LAUNCH_FILE
    assert kinds.VERDICT_FILE == handover.VERDICT_FILE
    assert kinds.REBUILD_FILE == rebuild.REBUILD_FILE


def test_an_enabled_combo_leaves_the_record_a_session_starts_from(tmp_path):
    ran = _Enablement(Verdict(enabled=True, origin=Origin.NONE, rounds=0), 0)
    out = tmp_path / "job"
    assert kinds.enablement({"argv": ["--model", "/models/m"]}, out, run=ran) == 0
    result = _result(out)
    given = out / "enablement"
    assert result["enabled"] is True and result["exit_code"] == 0 and result["status"] == kinds.ENABLED
    assert result["reference_script"] == str(given / launch.HANDOVER_DIR / launch.BASE_LAUNCH_FILE)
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
    assert _result(out)["reference_script"] == str(given / launch.HANDOVER_DIR / launch.BASE_LAUNCH_FILE)
    with pytest.raises(SystemExit, match="enablement_out"):
        kinds.enablement({"argv": ["--model", "/m", "--out", str(given)]}, out, run=ran)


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
    assert driver.run(flow, 0.02, spawn_fn=fixed.inline) == 0
    booked = steps.latest_state(flow)[1]["steps"]
    assert commands.ran == ["enablement", "quantize"]
    assert booked["repair"]["rc"] == 0 and booked["repair"]["status"] == kinds.ENABLED
    assert Path(booked["repair"]["reference_script"]).name == launch.BASE_LAUNCH_FILE
    assert booked["quantize"]["rc"] == 0 and booked["quantize"]["status"] == "success"
    assert booked["quantize"]["model_link"] == str(link) and link.is_symlink()


def test_in_a_flow_a_step_that_needs_a_failed_enablement_never_runs_its_command(tmp_path, monkeypatch):
    verdict = Verdict(enabled=False, origin=Origin.BOOT, rounds=8, stop_reason=StopReason.ATTEMPTS_EXHAUSTED)
    commands = _Commands(enablement=_Enablement(verdict, 1), quantize=_Quantize("success", 0, model=_model(tmp_path)))
    monkeypatch.setattr(kinds, "run_command", commands)
    flow = _flow(tmp_path, tmp_path / "model")
    assert driver.run(flow, 0.02, spawn_fn=fixed.inline) == 0
    booked = steps.latest_state(flow)[1]["steps"]
    assert commands.ran == ["enablement"]
    assert booked["repair"]["rc"] == 1 and booked["quantize"]["rc"] == 1
    left = json.loads((Path(booked["quantize"]["out"]) / "result.json").read_text(encoding="utf-8"))
    assert "ended with 1" in left["not_run"] and not (tmp_path / "model").exists()
