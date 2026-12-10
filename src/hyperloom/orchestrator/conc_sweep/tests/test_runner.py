# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.orchestrator.conc_sweep import points, runner
from hyperloom.rounds.cancel_channel import CancelScope, use_cancel_scope
from hyperloom.rounds.grid.grid_runner import GridVariant, VariantResult
from hyperloom.rounds.workload.workload_envs import MaterializeOptions, WorkloadShape
from hyperloom.orchestrator.state import base_launch as state_base_launch
from hyperloom.orchestrator.state.shared_state import SharedState
from inference_suite.contracts.base_launch import SourceKind, SourcePointLaunch


def _state(session_dir: Path, **fields: Any) -> SharedState:
    state = SharedState()
    state.framework = "sglang"
    state.isl, state.osl, state.tp, state.conc = 1024, 1024, 8, 16
    state.baseline_tput = 100.0
    state.baseline_runtime_sec = 600.0
    state.cumulative_gain_validated = 12.0
    state.current_best = {"extra_server_args": "--enable-torch-compile", "extra_envs": {}}
    base_yaml = session_dir / "baseline.yaml"
    base_yaml.write_text("benchmark:\n  benchmark_script: bench.sh\n")
    state.baseline_config_path = str(base_yaml)
    for name, value in fields.items():
        setattr(state, name, value)
    state.save(session_dir)
    return state


def _base(
    kind: SourceKind, concs: tuple[int, ...], launches: tuple[SourcePointLaunch, ...] = (), args: str = ""
) -> SimpleNamespace:
    source = SimpleNamespace(kind=kind, repo="InferenceX", commit="c22b4b2", entry="entry", locator="recipe.yaml:c16")
    image = SimpleNamespace(run="vllm/vllm-openai-rocm:v0.32.0", recipe=None)
    launches = launches or tuple(SourcePointLaunch(conc, tuple(args.split()), {}) for conc in concs)
    point = SimpleNamespace(source_concs=concs, source_launches=launches)
    return SimpleNamespace(
        source=source, point=point, image=image, args=tuple(args.split()), env={}, golden_al=None, cards=2
    )


def _result(variant: GridVariant, *, status: str = "succeeded") -> VariantResult:
    conc = int(variant.extra_envs["CONC"])
    tput = conc * (130.0 if variant.name.startswith("optimized") else 100.0)
    return VariantResult(
        name=variant.name,
        extra_server_args=variant.extra_server_args,
        extra_envs=dict(variant.extra_envs),
        status=status,
        output_throughput=tput if status == "succeeded" else None,
        total_token_throughput=tput if status == "succeeded" else None,
        duration_seconds=10.0,
    )


@pytest.fixture
def session_dir(tmp_path: Path) -> Path:
    path = tmp_path / "session"
    (path / "reports").mkdir(parents=True)
    return path


@pytest.fixture
def grid(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The rounds the sweep runs and the rounds told to fail, with its base and a held-server framework patched in."""
    calls: list[dict[str, Any]] = []
    failing: set[str] = set()
    shapes: list[WorkloadShape] = []

    async def run_grid(
        *, grid: SimpleNamespace[GridVariant], launch: Any, recipe: Any = None, **_: Any
    ) -> list[VariantResult]:
        (variant,) = grid
        calls.append(
            {
                "name": variant.name,
                "lifecycle": launch.server_lifecycle,
                "ready": launch.server_already_ready,
                "args": variant.extra_server_args,
                "remove": variant.remove_args,
                "mode": variant.args_mode,
                "model": None if recipe is None else recipe.target.model_path,
            }
        )
        return [_result(variant, status="failed" if variant.name in failing else "succeeded")]

    def materialize(src: Path, out_dir: Path, *, options: MaterializeOptions, **_: Any) -> Path:
        shapes.append(options.shape)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "conc_sweep_base.with_envs.yaml"
        out.write_text(Path(src).read_text())
        return out

    # The sweep serves ``$MODEL_PATH`` over the session's model path.
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setattr(runner, "run_grid", run_grid)
    monkeypatch.setattr(runner, "prepare_grid_benchmark_config", materialize)
    monkeypatch.setattr(runner, "resolve_lifecycle_params", lambda _: {"eligible": True, "port": 9000})
    monkeypatch.setattr(runner, "teardown_variant_server", lambda _: [])
    frozen = SimpleNamespace(launch=_base(SourceKind.INFERENCEX, (4, 8, 32)))
    monkeypatch.setattr(runner, "frozen_base", lambda _: frozen)
    monkeypatch.setattr(state_base_launch, "frozen_base", lambda _: frozen)
    return SimpleNamespace(calls=calls, failing=failing, shapes=shapes)


def _summary(session_dir: Path) -> dict[str, Any]:
    return json.loads((session_dir / "reports" / "conc_sweep_summary.json").read_text())


def test_an_inferencex_base_sweeps_its_arm_with_the_session_conc():
    swept = points.sweep_points(_base(SourceKind.INFERENCEX, (4, 8, 32)), 16, [])

    assert swept == points.SweepPoints((4, 8, 16, 32), points.SOURCE_INFERENCEX)


def test_the_operators_points_replace_the_recipes():
    swept = points.sweep_points(_base(SourceKind.INFERENCEX, (4, 8, 32)), 16, [2, 64])

    assert swept == points.SweepPoints((2, 16, 64), points.SOURCE_OPERATOR)


def test_a_base_no_inferencex_arm_gave_sweeps_the_operators_points_or_none():
    user_file = _base(SourceKind.USER_FILE, ())

    assert points.sweep_points(user_file, 16, [64, 4]) == points.SweepPoints((4, 16, 64), points.SOURCE_OPERATOR)
    assert points.sweep_points(user_file, 16, []) is None


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"framework": "xdit"}, "non_serving_workload"),
        ({"framework": "llamacpp"}, "checkout_built_server"),
        ({"benchmark_mode": "agentx", "agentx_backend": "mlperf"}, "mlperf_backend"),
    ],
)
def test_a_workload_the_sweep_does_not_serve_is_declined(fields: dict[str, Any], reason: str):
    state = SharedState(framework="sglang")
    for name, value in fields.items():
        setattr(state, name, value)

    assert runner.decline_reason(state) == reason


def test_a_session_without_a_validated_gain_records_a_skip_and_runs_nothing(session_dir: Path, grid: SimpleNamespace):
    _state(session_dir, cumulative_gain_validated=0.0)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert (payload["status"], payload["skip_reason"]) == ("skipped", "no_optimization")
    assert _summary(session_dir)["status"] == "skipped" and grid.calls == []


def _git(root: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t"}
    env["GIT_COMMITTER_EMAIL"] = "t@t"
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True, env=env).stdout


def _loom_package(tmp_path: Path) -> tuple[Path, str, str]:
    """A Loom package checkout with its weights git-ignored: its base commit, then one KEEP raising its rows."""
    root = tmp_path / "Qwen3.5-9B-loom"
    (root / "parameter").mkdir(parents=True)
    (root / "parameter" / "weights.gguf").write_text("weights")
    (root / ".gitignore").write_text("parameter/\n")
    (root / "model.json").write_text(json.dumps({"rows": 4}))
    (root / "tokenizer.json").write_text("baseline tokenizer")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "package")
    base = _git(root, "rev-parse", "HEAD").strip()
    (root / "model.json").write_text(json.dumps({"rows": 16}))
    _git(root, "commit", "-q", "-am", "hyperloom KEEP rows16 (+40.00%)")
    return root, base, _git(root, "rev-parse", "HEAD").strip()


def _loom_state(session_dir: Path, root: Path, keep: str) -> SharedState:
    stack = [{"lever_kind": "source_patch", "framework_root": str(root), "base_sha": keep}]
    return _state(
        session_dir,
        framework="loom",
        model_path=str(root),
        framework_repo_path=str(root),
        current_best={"extra_server_args": "", "extra_envs": {}},
        optimization_stack=stack,
    )


@pytest.mark.parametrize("suffix", ["", "/"])
def test_a_loom_session_sweeps_its_kept_package_against_the_package_at_its_base(
    session_dir: Path, grid: SimpleNamespace, tmp_path: Path, suffix: str
):
    root, base, keep = _loom_package(tmp_path)
    state = _loom_state(session_dir, root, keep)
    state.framework_repo_path = f"{root}{suffix}"
    state.save(session_dir)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    baseline = {call["model"] for call in grid.calls if call["name"].startswith("baseline")}
    optimized = {call["model"] for call in grid.calls if call["name"].startswith("optimized")}
    (checkout,) = (Path(model) for model in baseline)
    assert payload["status"] == "succeeded" and optimized == {str(root)}
    assert checkout.name == "baseline_source" and _git(checkout, "rev-parse", "HEAD").strip() == base
    assert json.loads((checkout / "model.json").read_text()) == {"rows": 4}
    assert (checkout / "parameter" / "weights.gguf").read_text() == "weights"
    assert _git(root, "rev-parse", "HEAD").strip() == keep


def test_a_loom_baseline_has_untracked_hf_assets_but_no_optimized_source(
    session_dir: Path, grid: SimpleNamespace, tmp_path: Path
):
    root, _base, _keep = _loom_package(tmp_path)
    (root / "tokenizer.json").write_text("optimized tokenizer")
    (root / "merges.txt").write_text("optimized tokenizer merges")
    (root / "deployment.json").write_text("optimized deployment")
    _git(root, "add", "tokenizer.json", "merges.txt", "deployment.json")
    _git(root, "commit", "-qm", "KEEP tokenizer and deployment")
    keep = _git(root, "rev-parse", "HEAD").strip()
    extra = {"config.json": "HF config", "tokenizer_config.json": "HF tokenizer config", "vocab.json": "HF vocabulary"}
    for name, value in extra.items():
        (root / name).write_text(value)
    (root / "untracked_notes.txt").write_text("not a package asset")
    _loom_state(session_dir, root, keep)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert payload["status"] == "succeeded"
    checkout = Path(grid.calls[0]["model"])
    assert checkout.name == "baseline_source"
    for name, value in extra.items():
        assert (checkout / name).read_text() == value
    assert (checkout / "tokenizer.json").read_text() == "baseline tokenizer"
    assert not (checkout / "merges.txt").exists()
    assert not (checkout / "deployment.json").exists()
    assert not (checkout / "untracked_notes.txt").exists()


def test_ignored_weights_have_a_parent_even_when_their_tracked_sibling_is_only_in_the_keep(
    session_dir: Path, grid: SimpleNamespace, tmp_path: Path
):
    root, _base, _keep = _loom_package(tmp_path)
    (root / "assets" / "weights").mkdir(parents=True)
    (root / "assets" / "weights" / "weights.bin").write_text("weights")
    (root / "assets" / "layout.json").write_text("KEEP layout")
    (root / ".git" / "info" / "exclude").write_text("assets/weights/\n")
    _git(root, "add", "assets/layout.json")
    _git(root, "commit", "-qm", "KEEP package layout")
    _loom_state(session_dir, root, _git(root, "rev-parse", "HEAD").strip())

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert payload["status"] == "succeeded"
    checkout = Path(grid.calls[0]["model"])
    assert (checkout / "assets" / "weights" / "weights.bin").read_text() == "weights"
    assert not (checkout / "assets" / "layout.json").exists()


def test_failed_asset_link_skips_the_sweep_and_removes_the_incomplete_worktree(
    session_dir: Path, grid: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root, _base, keep = _loom_package(tmp_path)
    (root / "config.json").write_text("config")
    _loom_state(session_dir, root, keep)
    monkeypatch.setattr(runner, "utc_now_compact", lambda: "20261205T000001Z")
    symlink_to = Path.symlink_to

    def deny_config_link(path: Path, source: Path) -> None:
        if path.name == "config.json":
            assert (path.parent / "parameter" / "weights.gguf").is_file()
            raise PermissionError("could not link config")
        symlink_to(path, source)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "symlink_to", deny_config_link)
        skipped = asyncio.run(runner.run_conc_sweep(session_dir))

    assert (skipped["status"], skipped["skip_reason"]) == ("skipped", "baseline_source_unavailable")
    assert grid.calls == []
    assert "baseline_source" not in _git(root, "worktree", "list", "--porcelain")
    assert not list(session_dir.rglob("baseline_source"))
    assert asyncio.run(runner.run_conc_sweep(session_dir))["status"] == "succeeded"


@pytest.mark.parametrize("earlier_schema", [runner.SCHEMA_VERSION, "2.0"])
def test_another_source_only_keep_remeasures_both_loom_arms_with_unchanged_launch_layers(
    session_dir: Path, grid: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, earlier_schema: str
):
    timestamps = iter(("20261205T000001Z", "20261205T000002Z"))
    monkeypatch.setattr(runner, "utc_now_compact", lambda: next(timestamps))
    root, _base, keep = _loom_package(tmp_path)
    state = _loom_state(session_dir, root, keep)
    earlier = asyncio.run(runner.run_conc_sweep(session_dir))
    summaries = session_dir / "reports"
    summary = summaries / "conc_sweep_summary.json"
    if earlier_schema != runner.SCHEMA_VERSION:
        summary.write_text(json.dumps({**_summary(session_dir), "schema_version": earlier_schema}))
    old_calls = grid.calls[:]
    grid.calls.clear()
    (root / "model.json").write_text(json.dumps({"rows": 32}))
    _git(root, "commit", "-qam", "KEEP rows32")
    state.optimization_stack.append(
        {"lever_kind": "source_patch", "framework_root": str(root), "base_sha": _git(root, "rev-parse", "HEAD").strip()}
    )
    state.save(session_dir)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert payload["status"] == earlier["status"] == "succeeded"
    assert [call["name"] for call in grid.calls] == [call["name"] for call in old_calls]
    if earlier_schema != runner.SCHEMA_VERSION:
        assert (summaries / f"conc_sweep_summary.{earlier_schema}.json").is_file()


def test_a_loom_session_whose_base_git_cannot_give_skips_without_running(
    session_dir: Path, grid: SimpleNamespace, tmp_path: Path
):
    root, _base, _keep = _loom_package(tmp_path)
    _loom_state(session_dir, root, "0" * 40)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert (payload["status"], payload["skip_reason"]) == ("skipped", "baseline_source_unavailable")
    assert grid.calls == []


def test_each_arm_runs_the_session_conc_first_then_low_to_high_on_one_held_server(
    session_dir: Path, grid: SimpleNamespace
):
    _state(session_dir)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert [call["name"] for call in grid.calls] == [
        *(f"baseline_conc{conc}" for conc in (16, 4, 8, 32)),
        *(f"optimized_conc{conc}" for conc in (16, 4, 8, 32)),
    ]
    arm = grid.calls[:4]
    assert [call["ready"] for call in arm] == [False, True, True, True]
    assert [call["lifecycle"]["cleanup"] for call in arm] == [False, False, False, True]
    assert payload["status"] == "succeeded" and payload["summary"]["successful_pairs"] == 4
    assert payload["concs_source"] == points.SOURCE_INFERENCEX
    rows = (session_dir / "reports" / "conc_sweep_raw.csv").read_text().splitlines()
    assert len(rows) == 1 + 8


def test_the_sweep_renders_its_base_at_the_shape_the_session_recorded(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(session_dir))
    _state(session_dir)

    asyncio.run(runner.run_conc_sweep(session_dir))

    assert set(grid.shapes) == {WorkloadShape(tp=8, conc=16, isl=1024, osl=1024)}


@pytest.mark.parametrize("workload", ["agentx", "dataset"])
def test_a_workload_whose_points_send_the_same_requests_boots_a_cold_server_for_every_point(
    session_dir: Path, grid: SimpleNamespace, workload: str
):
    if workload == "agentx":
        _state(session_dir, benchmark_mode="agentx")
    else:
        dataset = session_dir / "prompts.jsonl"
        dataset.write_text('{"prompt": "question"}\n')
        _state(session_dir, prompt_dataset=str(dataset))

    asyncio.run(runner.run_conc_sweep(session_dir))

    assert grid.calls and all(call["lifecycle"] is None for call in grid.calls)


def test_a_point_that_failed_leaves_the_sweep_partial(session_dir: Path, grid: SimpleNamespace):
    _state(session_dir)
    grid.failing.add("optimized_conc32")

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert payload["status"] == "partial" and payload["summary"]["successful_pairs"] == 3


def test_an_optimized_overlay_that_cannot_load_skips_the_sweep(session_dir: Path, grid: SimpleNamespace):
    missing = session_dir / "overlay-gone"
    _state(session_dir, current_best={"extra_server_args": "", "extra_envs": {}, "final_overlay": str(missing)})

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert (payload["status"], payload["skip_reason"]) == ("skipped", "optimized_overlay_unavailable")
    assert grid.calls == []


def test_a_later_run_measures_only_the_points_not_yet_measured(session_dir: Path, grid: SimpleNamespace):
    _state(session_dir)
    grid.failing.add("optimized_conc32")
    asyncio.run(runner.run_conc_sweep(session_dir))
    grid.failing.clear()
    grid.calls.clear()

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert [call["name"] for call in grid.calls] == ["optimized_conc32"]
    assert payload["status"] == "succeeded"


def test_a_later_run_measures_again_the_arm_whose_launch_changed(session_dir: Path, grid: SimpleNamespace):
    _state(session_dir)
    asyncio.run(runner.run_conc_sweep(session_dir))
    grid.calls.clear()
    _state(session_dir, current_best={"extra_server_args": "--max-num-seqs 64", "extra_envs": {}})

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert [call["name"] for call in grid.calls] == [
        "optimized_conc16",
        "optimized_conc4",
        "optimized_conc8",
        "optimized_conc32",
    ]
    assert [point["conc"] for point in payload["baseline"]["points"]] == [4, 8, 16, 32]


def test_a_later_run_measures_again_the_arm_whose_launch_controls_changed(session_dir: Path, grid: SimpleNamespace):
    best = {"extra_server_args": "--enable-torch-compile", "extra_envs": {}}
    _state(session_dir, current_best=best)
    asyncio.run(runner.run_conc_sweep(session_dir))
    grid.calls.clear()
    _state(session_dir, current_best={**best, "remove_args": ["--max-running-requests"]})

    asyncio.run(runner.run_conc_sweep(session_dir))

    assert [call["name"] for call in grid.calls] == [
        "optimized_conc16",
        "optimized_conc4",
        "optimized_conc8",
        "optimized_conc32",
    ]


def test_a_cancel_keeps_the_points_measured_before_it(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    _state(session_dir)
    scope = CancelScope()
    measured = runner._Sweep.record

    def record_then_cancel(self: Any, arm: Any, result: VariantResult) -> None:
        measured(self, arm, result)
        scope.cancel(reason="SIGTERM")

    monkeypatch.setattr(runner._Sweep, "record", record_then_cancel)

    with use_cancel_scope(scope):
        payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert [call["name"] for call in grid.calls] == ["baseline_conc16"]
    assert (payload["status"], payload["cancel_reason"]) == ("cancelled", "SIGTERM")
    assert [point["conc"] for point in _summary(session_dir)["baseline"]["points"]] == [16]


def _breakdown(session_dir: Path) -> dict[str, Any]:
    return json.loads((session_dir / "session_breakdown.json").read_text())


def test_the_session_breakdown_carries_the_sweep_as_each_point_lands(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    _state(session_dir)
    (session_dir / "session_breakdown.json").write_text(json.dumps({"schema_version": "v6.1", "outcome": {}}))
    carried: list[int] = []
    measured = runner._Sweep.record

    def record_then_read(self: Any, arm: Any, result: VariantResult) -> None:
        measured(self, arm, result)
        carried.append(len(_breakdown(session_dir)["conc_sweep_summary"][arm.name]["points"]))

    monkeypatch.setattr(runner._Sweep, "record", record_then_read)

    asyncio.run(runner.run_conc_sweep(session_dir))

    breakdown = _breakdown(session_dir)
    assert carried == [1, 2, 3, 4, 1, 2, 3, 4]
    assert breakdown["conc_sweep_summary"] == _summary(session_dir)
    assert breakdown["conc_sweep_summary"]["status"] == "succeeded"
    assert (breakdown["schema_version"], breakdown["outcome"]) == ("v6.1", {})


def test_a_skipped_sweep_is_carried_in_the_breakdown_too(session_dir: Path, grid: SimpleNamespace):
    _state(session_dir, cumulative_gain_validated=0.0)
    (session_dir / "session_breakdown.json").write_text(json.dumps({"schema_version": "v6.1"}))

    asyncio.run(runner.run_conc_sweep(session_dir))

    carried = _breakdown(session_dir)["conc_sweep_summary"]
    assert (carried["status"], carried["skip_reason"]) == ("skipped", "no_optimization")


@pytest.mark.parametrize("content", ["{truncated", "[]"], ids=["unparseable", "not_an_object"])
def test_a_breakdown_the_sweep_cannot_carry_its_report_in_does_not_stop_the_sweep(
    session_dir: Path, grid: SimpleNamespace, content: str
):
    _state(session_dir)
    (session_dir / "session_breakdown.json").write_text(content)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert payload["status"] == "succeeded" and len(grid.calls) == 8
    assert _summary(session_dir)["status"] == "succeeded"
    assert (session_dir / "session_breakdown.json").read_text() == content


def test_a_breakdown_that_cannot_be_replaced_does_not_stop_the_sweep(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    from hyperloom.inference_optimizer.breakdown import exporter

    _state(session_dir)
    (session_dir / "session_breakdown.json").write_text(json.dumps({"schema_version": "v6.1"}))

    def refuse(path: Path, _text: str) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(exporter, "atomic_write_text", refuse)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert payload["status"] == "succeeded" and _summary(session_dir)["status"] == "succeeded"
    assert _breakdown(session_dir) == {"schema_version": "v6.1"}


_REPORT_LOGGER = "hyperloom.orchestrator.conc_sweep.report"


def test_a_session_without_a_breakdown_still_gets_its_report(
    session_dir: Path, grid: SimpleNamespace, caplog: pytest.LogCaptureFixture
):
    _state(session_dir)

    with caplog.at_level(logging.WARNING, logger=_REPORT_LOGGER):
        asyncio.run(runner.run_conc_sweep(session_dir))

    assert _summary(session_dir)["status"] == "succeeded"
    assert not (session_dir / "session_breakdown.json").exists()
    missing = [r for r in caplog.records if r.name == _REPORT_LOGGER]
    assert missing and all("no breakdown at" in r.getMessage() and r.exc_info is None for r in missing)


def test_the_session_report_points_at_the_sweep(session_dir: Path, grid: SimpleNamespace):
    _state(session_dir)
    final = session_dir / "reports" / "final.json"
    final.write_text(json.dumps({"stop_reason": "cycle_end_done"}))

    asyncio.run(runner.run_conc_sweep(session_dir))

    pointer = json.loads(final.read_text())["conc_sweep_summary"]
    assert pointer["report_path"] == "reports/conc_sweep_summary.json" and pointer["status"] == "succeeded"


def test_the_operators_points_are_swept_in_place_of_the_recipes(session_dir: Path, grid: SimpleNamespace):
    _state(session_dir, conc_sweep_concs=[2])

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert (payload["concs"], payload["concs_source"]) == ([2, 16], points.SOURCE_OPERATOR)
    assert [call["name"] for call in grid.calls][:2] == ["baseline_conc16", "baseline_conc2"]


def test_the_report_names_the_hardware_the_image_and_the_recipe_and_who_wrote_it(
    session_dir: Path, grid: SimpleNamespace
):
    _state(session_dir, precision="fp8", gpu_type="mi355x", ep=1)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert {k: payload[k] for k in ("framework", "precision", "gpu_type", "gpu_count", "tp", "ep")} == {
        "framework": "sglang",
        "precision": "fp8",
        "gpu_type": "mi355x",
        "gpu_count": 2,
        "tp": 8,
        "ep": 1,
    }
    assert payload["base_image"] == "vllm/vllm-openai-rocm:v0.32.0"
    assert payload["recipe"]["commit"] == "c22b4b2" and payload["recipe"]["locator"] == "recipe.yaml:c16"
    assert payload["pid"] == os.getpid() and payload["host"] and payload["updated_at"]
    header = (session_dir / "reports" / "conc_sweep_raw.csv").read_text().splitlines()[0].split(",")
    assert "e2e_norm_intvty_p50" in header


def _per_conc_base(monkeypatch: pytest.MonkeyPatch, base_args: str, by_conc: dict[int, str]) -> None:
    """A base whose arm launches each concurrency with its own args, the session's CONC (16) with ``base_args``."""
    launches = tuple(SourcePointLaunch(conc, tuple(args.split()), {}) for conc, args in by_conc.items())
    frozen = SimpleNamespace(launch=_base(SourceKind.INFERENCEX, tuple(by_conc), launches, base_args))
    monkeypatch.setattr(runner, "frozen_base", lambda _: frozen)
    monkeypatch.setattr(state_base_launch, "frozen_base", lambda _: frozen)


_SLOTS = {4: "--max-running-requests 8", 16: "--max-running-requests 32", 32: "--max-running-requests 64"}


def test_each_point_launches_the_recipes_own_args_at_its_concurrency_under_the_optimization(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    _state(session_dir)
    _per_conc_base(monkeypatch, _SLOTS[16], _SLOTS)

    asyncio.run(runner.run_conc_sweep(session_dir))

    args = {call["name"]: call["args"] for call in grid.calls}
    assert args["baseline_conc16"] == "" and args["optimized_conc16"] == "--enable-torch-compile"
    assert args["baseline_conc4"] == "--max-running-requests 8"
    assert args["optimized_conc32"] == "--max-running-requests 64 --enable-torch-compile"


def test_what_the_optimization_removes_stays_removed_at_every_concurrency(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    best = {"extra_server_args": "--enable-torch-compile", "extra_envs": {}, "remove_args": ["--max-running-requests"]}
    _state(session_dir, current_best=best)
    _per_conc_base(monkeypatch, _SLOTS[16], _SLOTS)

    asyncio.run(runner.run_conc_sweep(session_dir))

    optimized = {call["name"]: call for call in grid.calls if call["name"].startswith("optimized")}
    assert optimized["optimized_conc32"]["args"] == "--enable-torch-compile"
    assert "--max-running-requests" in optimized["optimized_conc32"]["remove"]


def test_a_flag_the_recipe_drops_at_a_concurrency_stays_where_the_optimization_sets_it(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    _state(session_dir, current_best={"extra_server_args": "--cuda-graph-max-bs 512", "extra_envs": {}})
    _per_conc_base(monkeypatch, "--cuda-graph-max-bs 128", {4: "", 16: "--cuda-graph-max-bs 128"})

    asyncio.run(runner.run_conc_sweep(session_dir))

    calls = {call["name"]: call for call in grid.calls}
    assert calls["optimized_conc4"]["args"] == "--cuda-graph-max-bs 512"
    assert "--cuda-graph-max-bs" not in calls["optimized_conc4"]["remove"]
    assert "--cuda-graph-max-bs" in calls["baseline_conc4"]["remove"]


def test_an_appended_flag_restating_the_sessions_value_leaves_each_point_the_recipes_own(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    """The optimization restated the session's cap (32 at 16) beside its change; at 32 the recipe's 64 runs."""
    _state(session_dir, current_best={"extra_server_args": "--max-running-requests 32 --enable-x", "extra_envs": {}})
    _per_conc_base(monkeypatch, _SLOTS[16], _SLOTS)

    asyncio.run(runner.run_conc_sweep(session_dir))

    calls = {call["name"]: call for call in grid.calls}
    assert calls["optimized_conc32"]["args"] == "--max-running-requests 64 --enable-x"
    assert calls["optimized_conc16"]["args"] == "--enable-x"


def test_a_held_server_is_booted_again_where_the_next_point_launches_otherwise(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    _state(session_dir)
    _per_conc_base(monkeypatch, _SLOTS[16], {4: "--a 1", 8: "--a 1", 16: _SLOTS[16], 32: "--a 2"})

    asyncio.run(runner.run_conc_sweep(session_dir))

    baseline = [call for call in grid.calls if call["name"].startswith("baseline")]
    assert [call["name"] for call in baseline] == [f"baseline_conc{c}" for c in (16, 4, 8, 32)]
    assert [call["ready"] for call in baseline] == [False, False, True, False]


def test_a_held_arm_runs_the_points_of_one_launch_together_so_each_launch_boots_once(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    _state(session_dir)
    _per_conc_base(monkeypatch, "--a 2", {4: "--a 1", 8: "--a 1", 16: "--a 2", 32: "--a 2"})

    asyncio.run(runner.run_conc_sweep(session_dir))

    baseline = [call for call in grid.calls if call["name"].startswith("baseline")]
    assert [call["name"] for call in baseline] == [f"baseline_conc{c}" for c in (16, 32, 4, 8)]
    assert [call["ready"] for call in baseline] == [False, True, False, True]


def test_a_replacing_argv_keeps_its_changes_and_takes_the_recipes_values_at_each_concurrency(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    """The optimization replaced the argv: it dropped ``--a`` and added ``--enable-x``, and left the cap as it was."""
    _state(session_dir, current_best={"extra_server_args": "--max-num-seqs 64 --enable-x", "args_mode": "replace"})
    by_conc = {16: "--max-num-seqs 64 --a 1", 32: "--max-num-seqs 256 --a 1"}
    _per_conc_base(monkeypatch, by_conc[16], by_conc)

    asyncio.run(runner.run_conc_sweep(session_dir))

    calls = {call["name"]: call for call in grid.calls}
    assert (calls["optimized_conc16"]["args"], calls["optimized_conc16"]["mode"]) == (
        "--max-num-seqs 64 --enable-x",
        "replace",
    )
    assert (calls["optimized_conc32"]["args"], calls["optimized_conc32"]["mode"]) == (
        "--max-num-seqs 256 --enable-x",
        "replace",
    )
    assert (calls["baseline_conc32"]["args"], calls["baseline_conc32"]["mode"]) == ("--max-num-seqs 256", "append")


def test_a_later_run_measures_again_a_report_an_earlier_schema_wrote(session_dir: Path, grid: SimpleNamespace):
    """A report before per-concurrency launches measured every point on the session's own launch."""
    _state(session_dir)
    asyncio.run(runner.run_conc_sweep(session_dir))
    summary = session_dir / "reports" / "conc_sweep_summary.json"
    summary.write_text(json.dumps({**json.loads(summary.read_text()), "schema_version": "2.0"}))
    grid.calls.clear()

    asyncio.run(runner.run_conc_sweep(session_dir))

    assert len(grid.calls) == 8
    kept = json.loads((session_dir / "reports" / "conc_sweep_summary.2.0.json").read_text())
    assert kept["schema_version"] == "2.0", "the earlier schema's report is set aside, not written over"


def test_cold_points_run_a_concurrencys_two_arms_together(session_dir: Path, grid: SimpleNamespace):
    """Each point boots its own server, so a stop leaves pairs measured rather than one arm."""
    _state(session_dir, benchmark_mode="agentx")

    asyncio.run(runner.run_conc_sweep(session_dir))

    assert [call["name"] for call in grid.calls] == [
        f"{arm}_conc{conc}" for conc in (16, 4, 8, 32) for arm in ("baseline", "optimized")
    ]


def test_an_inferencex_base_frozen_before_it_recorded_its_launches_is_skipped_until_backfilled(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    _state(session_dir)
    frozen = SimpleNamespace(launch=_base(SourceKind.INFERENCEX, (4, 8, 32)))
    frozen.launch.point.source_launches = ()
    monkeypatch.setattr(runner, "frozen_base", lambda _: frozen)
    monkeypatch.setattr(state_base_launch, "frozen_base", lambda _: frozen)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert (payload["status"], payload["skip_reason"]) == ("skipped", points.NO_SOURCE_LAUNCHES)
    assert grid.calls == [] and payload["point_launches"] == points.LAUNCHES_SESSION


def test_the_report_says_its_points_take_the_sources_launch_at_each_concurrency(
    session_dir: Path, grid: SimpleNamespace
):
    _state(session_dir)

    payload = asyncio.run(runner.run_conc_sweep(session_dir))

    assert payload["point_launches"] == points.LAUNCHES_SOURCE


def test_a_skip_sets_aside_an_earlier_report_that_measured_points_and_the_session_report_follows(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    _state(session_dir)
    final = session_dir / "reports" / "final.json"
    final.write_text(json.dumps({"stop_reason": "cycle_end_done"}))
    asyncio.run(runner.run_conc_sweep(session_dir))
    frozen = SimpleNamespace(launch=_base(SourceKind.INFERENCEX, (4, 8, 32)))
    frozen.launch.point.source_launches = ()
    monkeypatch.setattr(runner, "frozen_base", lambda _: frozen)
    monkeypatch.setattr(state_base_launch, "frozen_base", lambda _: frozen)

    asyncio.run(runner.run_conc_sweep(session_dir))

    kept = json.loads((session_dir / "reports" / f"conc_sweep_summary.{points.SCHEMA_VERSION}.json").read_text())
    assert kept["status"] == "succeeded" and len(kept["baseline"]["points"]) == 4
    assert _summary(session_dir)["skip_reason"] == points.NO_SOURCE_LAUNCHES
    assert json.loads(final.read_text())["conc_sweep_summary"]["status"] == "skipped"


def test_a_flag_the_optimization_removes_and_sets_again_at_the_sessions_value_stays(
    session_dir: Path, grid: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    best = {
        "extra_server_args": "--max-running-requests 32",
        "extra_envs": {},
        "remove_args": ["--max-running-requests"],
    }
    _state(session_dir, current_best=best)
    _per_conc_base(monkeypatch, _SLOTS[16], _SLOTS)

    asyncio.run(runner.run_conc_sweep(session_dir))

    optimized = {call["name"]: call for call in grid.calls if call["name"].startswith("optimized")}
    assert optimized["optimized_conc32"]["args"] == "--max-running-requests 32"
