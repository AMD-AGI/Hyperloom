# Copyright Advanced Micro Devices, Inc. All rights reserved.

"""How the ceiling reaches a campaign, and the one place it must never reach."""

from __future__ import annotations


import importlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from kernelforge import cli as cli_module
from kernelforge.evaluation.scoring import CaseAggregate
from kernelforge.workflows.forge_loop.bootstrap.errors import InvalidOptionValue
from kernelforge.workflows.forge_loop.bootstrap.request import validate_roofline_target
from kernelforge.roofline_ceiling import standalone
from kernelforge.roofline_ceiling.standalone import CeilingError
from kernelforge.roofline_ceiling.contract import load_report
from kernelforge.roofline_ceiling.report import REPORT_FILENAME
from kernelforge.workflows.forge_loop.campaign.run_state import RunState
from kernelforge.workflows.forge_loop.iteration.runner import IterationConfig, IterationLoop


def _report(cases=(("decode-t1", 12.8),)):
    return load_report({"cases": dict(cases)})


def _publish(report, directory) -> Path:
    """Write what the analyst would have written, so a consumer can read it."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / REPORT_FILENAME
    path.write_text(
        json.dumps({"cases": report.ideal_ms(), "mean_ideal_ms": report.mean_ideal_ms()}),
        encoding="utf-8",
    )
    return path


def _loop(
    path: str = "",
    *,
    target: float = 0.0,
    case_times: dict[str, float] | None = None,
    estimator=None,
    resume: bool = False,
    run_state: RunState | None = None,
) -> IterationLoop:
    loop = IterationLoop(
        IterationConfig(
            kernel_file="kernel.py",
            driver_script="driver.py",
            roofline_target=target,
        ),
        tracker=object(),
        config=object(),
        resume=resume,
        ceiling_estimator=estimator,
    )
    # Stands in for a ceiling ``_establish_ceiling`` already published.
    loop._ceiling_report_path = path
    loop._baseline_case_times = dict({"decode-t1": 40.0} if case_times is None else case_times)
    loop._best_case_times = dict(loop._baseline_case_times)
    # ``_run_locked`` loads both before it reaches the ceiling; these stand in for it.
    loop.run_state = run_state or RunState()
    loop.saved_states = []
    loop.state_store = SimpleNamespace(save=lambda state: loop.saved_states.append(state.ceiling_report_path))
    return loop


def test_the_ceiling_never_reaches_the_keep_decision():
    """The one invariant: a derived estimate cannot gate a measured decision.

    Matched on the identifiers rather than the word, because ``scoring`` uses
    "ceiling" in its own unrelated sense for the variance-share cap.
    """
    from kernelforge.evaluation import scoring

    forbidden = ("kernelforge.roofline_ceiling", "ceiling_report", "_render_ceiling_advisory")
    decision_sites = (
        inspect.getsource(scoring),
        inspect.getsource(IterationLoop.run_one_iteration),
        inspect.getsource(IterationLoop._resolve_keep_sigma),
    )
    for source in decision_sites:
        assert not any(name in source for name in forbidden)


def test_one_reader_loads_the_ceiling_for_the_whole_loop():
    """One loader means one thing to audit if the invariant above ever bends."""
    import importlib

    from kernelforge.workflows.forge_loop import iteration

    loaders = sum(
        inspect.getsource(importlib.import_module(f"kernelforge.workflows.forge_loop.iteration.{name}")).count(
            "from kernelforge.roofline_ceiling.report import read_report"
        )
        for name in iteration.ITERATION_MODULES
    )
    assert loaders == 1, "the loop reads the ceiling through one loader"
    assert "read_report" in inspect.getsource(IterationLoop._ceiling)
    # Every other user goes through that loader rather than the filesystem.
    for method in (
        IterationLoop._roofline_attainment,
        IterationLoop._render_ceiling_advisory,
        IterationLoop._with_ceiling_standing,
    ):
        assert "self._ceiling()" in inspect.getsource(method)
        assert "read_report" not in inspect.getsource(method)


def _planning_context(*case_ids):
    from kernelforge.workflows.forge_loop.roles.contracts import CaseEvidence, EvidenceContext

    return EvidenceContext(
        analysis_commit="abc123",
        workspace="/w",
        gpu_target="gfx950",
        objective="minimize latency",
        program_context="one GEMM",
        source_map_path="/w/map.json",
        cases=tuple(CaseEvidence(case_id=case_id, latency_ms=40.0) for case_id in case_ids),
    )


def _supervisor_payload(loop, context):
    loop._build_evidence_context = lambda: context
    loop._analysis_bundle = None
    loop._active_analysis_context = None
    loop.lessons = None
    return json.loads(loop._build_supervisor_evidence_context(3))


def test_the_supervisor_reviews_a_stall_with_the_same_standing_as_the_planner(tmp_path):
    path = _publish(_report((("a", 9.0), ("b", 4.0))), tmp_path)
    loop = _loop(str(path), target=0.86, case_times={"a": 10.0, "b": 8.0})

    payload = _supervisor_payload(loop, _planning_context("a", "b"))["evidence_context"]

    assert payload["roofline"]["mean_attainment"] == pytest.approx(0.7)
    assert {case["case_id"]: case["roofline"]["attainment"] for case in payload["cases"]} == {
        "a": pytest.approx(0.9),
        "b": pytest.approx(0.5),
    }


def test_the_ceiling_is_off_unless_an_operator_turns_it_on():
    """An estimate costs a profiler pass and an analyst session, so nobody pays for one by default."""
    option = next(param for param in cli_module.forge_loop.params if param.name == "roofline_ceiling")

    assert option.opts == ["--roofline-ceiling"]
    assert option.default == "off"
    assert list(option.type.choices) == ["on", "off"]
    assert option.type.convert("ON", option, None) == "on"


def test_the_attainment_target_is_off_unless_an_operator_asks_for_it():
    option = next(param for param in cli_module.forge_loop.params if param.name == "roofline_target")

    assert option.opts == ["--roofline-target"]
    assert option.default == 0.0


def test_a_target_above_one_is_refused_because_attainment_cannot_exceed_the_ceiling():
    with pytest.raises(InvalidOptionValue, match="cannot exceed 1.0") as refused:
        validate_roofline_target(86.0, True)
    assert refused.value.param_hint == "--roofline-target"


def test_a_target_without_a_ceiling_is_refused_rather_than_never_firing():
    with pytest.raises(InvalidOptionValue, match="pass --roofline-ceiling on") as refused:
        validate_roofline_target(0.86, False)
    assert refused.value.param_hint == "--roofline-target"


@pytest.mark.parametrize(("deployment", "analyst"), [("bypass", "bypass"), ("read-only", "workspace-write")])
def test_the_analyst_runs_in_the_deployments_sandbox_widened_only_to_write(monkeypatch, deployment, analyst):
    """Every session honours the deployment's sandbox; the analyst writes its answer, so read-only is widened once."""
    from kernelforge.roofline_ceiling import standalone as command_module

    built = {}
    monkeypatch.setattr(command_module, "create_registered_backend", lambda runtime: built.setdefault("rt", runtime))

    command_module.resolve_analyst_backend(command_module.AnalystAgent("claude", "", 600, deployment))

    assert built["rt"].provider == "claude"
    assert built["rt"].sandbox_mode == analyst


def test_a_geometric_campaign_is_stopped_by_the_mean_it_is_scored_under(tmp_path):
    """100% and 25%: the arithmetic mean is past a 60% target and the geometric one is not."""
    path = _publish(_report((("a", 5.0), ("b", 5.0))), tmp_path)
    case_times = {"a": 5.0, "b": 20.0}
    arithmetic = _loop(str(path), target=0.6, case_times=case_times)
    geometric = _loop(str(path), target=0.6, case_times=case_times)
    geometric.ic.case_aggregate = CaseAggregate.GEOMETRIC

    assert arithmetic._is_roofline_target_met()
    assert geometric._roofline_attainment().mean == pytest.approx(0.5)
    assert not geometric._is_roofline_target_met()
    assert "(equal-weight geometric mean across scored cases)" in geometric._render_ceiling_advisory()
    assert "(equal-weight arithmetic mean across scored cases)" in arithmetic._render_ceiling_advisory()


def test_the_ceiling_command_announces_the_collection_before_it_starts(monkeypatch, tmp_path):
    """Collecting evidence takes minutes, so its announcement has to be out before it, not after."""
    # ``kernelforge.cli`` exports the command under its module's name, so the module is imported by path.
    ceiling_command = importlib.import_module("kernelforge.cli.roofline_ceiling_command")
    monkeypatch.setattr(ceiling_command, "prepare_workspace_ceiling", lambda request: request)

    def estimate(_prepared):
        raise CeilingError("estimate reached")

    monkeypatch.setattr(ceiling_command, "estimate_workspace_ceiling", estimate)

    result = CliRunner().invoke(cli_module.main, ["roofline-ceiling", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert result.output.index("[ceiling] collecting evidence") < result.output.index("estimate reached")


def test_inputs_that_do_not_resolve_are_refused_before_the_collection_is_announced(tmp_path):
    result = CliRunner().invoke(cli_module.main, ["roofline-ceiling", "--workspace", str(tmp_path / "absent")])

    assert result.exit_code == 1
    assert "workspace is not a directory" in result.output
    assert "collecting evidence" not in result.output


def test_the_library_estimate_writes_nothing_to_stdout(monkeypatch, capsys, tmp_path):
    """What the run prints is the command's to decide; the library only returns the outcome."""

    async def fake_estimate(*_args):
        return "outcome"

    monkeypatch.setattr(standalone, "estimate_ceiling", fake_estimate)
    monkeypatch.setattr(standalone, "resolve_analyst_backend", lambda _agent: object())
    request = standalone.CeilingRequest(
        inputs=standalone.CeilingInputs(str(tmp_path), (), "driver.py", "", ""),
        output_dir="",
        arch="gfx942",
        analyst=standalone.AnalystOptions("claude", "", 60, None),
        run_timeout_sec=60,
    )
    prepared = standalone.PreparedCeiling(request, tmp_path, {}, ["true"], [], "workspace-write")

    assert standalone.estimate_workspace_ceiling(prepared) == "outcome"
    assert capsys.readouterr().out == ""
