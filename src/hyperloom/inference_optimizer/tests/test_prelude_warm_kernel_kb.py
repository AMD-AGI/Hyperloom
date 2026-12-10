# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PRELUDE preparation of the inference Recipe's kernel section."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.orchestrator.actions.executors.benchmark_run.warm_patches import (
    restore_warm_kernel_snapshots,
    revert_warm_kernel_patches,
)
from hyperloom.orchestrator.knowledge.agent_kb import KernelAgentKB
from hyperloom.orchestrator.knowledge.remote_recipe.sections import KnowledgeSections
from hyperloom.orchestrator.phases import prelude_warm_kernel as prelude_warm_kernel_mod
from hyperloom.orchestrator.phases.prelude import PreludePhase


class _StubPrelude:
    """Minimal carrier binding the prelude warm-kernel methods to a stub state."""

    _collect_warm_kernel_plan = PreludePhase._collect_warm_kernel_plan
    _parse_diff_target = staticmethod(PreludePhase._parse_diff_target)
    _warm_kernel_extra_envs = staticmethod(PreludePhase._warm_kernel_extra_envs)
    _snapshot_warm_kernel_target = PreludePhase._snapshot_warm_kernel_target
    _set_warm_kernel_outcome = PreludePhase._set_warm_kernel_outcome
    _prepare_warm_kernel_kb = PreludePhase._prepare_warm_kernel_kb
    _apply_warm_kernel_plan = PreludePhase._apply_warm_kernel_plan
    _kernel_launch_overlay = PreludePhase._kernel_launch_overlay
    _land_warm_kernel_entry = PreludePhase._land_warm_kernel_entry
    _settle_warm_kernel_preparation = PreludePhase._settle_warm_kernel_preparation
    _unwind_prepared_warm_kernel = PreludePhase._unwind_prepared_warm_kernel
    _warm_kernel_persist_failure = PreludePhase._warm_kernel_persist_failure

    def _warm_kernel_gate_reason(self) -> str:
        """Stubbed gate: these tests exercise the replay itself."""
        return self.gate_reason

    def _resolve_kernel_target_paths(self, entry: dict) -> list[str]:
        """Resolve fixture Patch headers under the fixture's framework root."""
        from hyperloom.inference_optimizer.framework_paths import (
            resolve_session_framework_root,
        )
        from hyperloom.orchestrator.specialists.patch_safety import (
            parse_patch_targets,
        )

        patch = Path(str(entry.get("patch_path") or ""))
        try:
            parsed = parse_patch_targets(patch.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        root = Path(resolve_session_framework_root() or self.session_dir)
        resolved = [root / target for target in parsed.all]
        if any(
            not candidate.is_file()
            for target, candidate in zip(parsed.all, resolved, strict=True)
            if target in parsed.existing
        ):
            return []
        return [str(candidate) for candidate in resolved]

    def __init__(self, session_dir: Path, reader: object | None = None) -> None:
        self.session_dir = session_dir
        self.shared_state = SimpleNamespace(
            warm_kernel_kb_attempted=False,
            warm_kernel_kb_plan=[],
            warm_replay_outcome={},
            warm_replay_pending={},
            save=lambda *_a, **_k: None,
        )
        self._reader = reader
        self.gate_reason = ""
        self.applied: list[str] = []
        self.booked: list[dict] = []
        self.validations: list[dict] = []
        self.reverted: list[dict] = []

    def _open_warm_kernel_section(self) -> object | None:
        """Return the preloaded inference Recipe section facade."""
        return self._reader

    async def _record_warm_kernel_keep(self, result, pending, envs, args, applied) -> None:
        self.booked.append({"result": result, "pending": pending, "envs": envs, "args": args})

    def _apply_warm_kernel_patch(self, entry: dict, target: str) -> dict:
        self.applied.append(target)
        return {"status": "ok", "manifest_path": f"{target}.manifest"}


def _kernel_record(tmp_path: Path, value: dict, files: dict[str, str]) -> Path:
    """Write one downloaded inference Recipe with nested kernel content."""
    record = tmp_path / "remote_recipe"
    (record / "files").mkdir(parents=True, exist_ok=True)
    (record / "recipe.json").write_text(
        json.dumps({"value": {"kernel": value}}),
        encoding="utf-8",
    )
    patch_targets = {}
    for column in ("fusion", "rewrite"):
        patch_targets.update(
            {
                str(item.get("patch") or ""): str(item.get("target_path") or "")
                for item in ((value.get(column) or {}).get("items") or [])
                if isinstance(item, dict)
            }
        )
    for rel, text in files.items():
        target = record / "files" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        patch_target = patch_targets.get(rel, "")
        if patch_target and not text.startswith("diff --git "):
            relative = Path(patch_target).relative_to(tmp_path).as_posix()
            text = (
                f"diff --git a/{relative} b/{relative}\n"
                f"--- a/{relative}\n"
                f"+++ b/{relative}\n"
                "@@ -1 +1 @@\n"
                "-old\n"
                f"+{text}\n"
            )
        target.write_text(text, encoding="utf-8")
    return record


def _kernel_reader(record: Path) -> KernelAgentKB:
    return KernelAgentKB(KnowledgeSections(record / "draft", warm_start_dir=record))


def _rewrite_item(target: Path, name: str = "k1") -> dict:
    return {
        "kernel_name": name,
        "patch": f"kernel/rewrite/{name}.py",
        "source_files": [f"kernel/rewrite/{name}.py"],
        "target_path": str(target),
    }


def _grading(stub: _StubPrelude, decision: str, gain: float = 5.0):
    async def _validate(extra_envs: dict, extra_server_args: str) -> dict:
        stub.validations.append({"extra_envs": extra_envs, "extra_server_args": extra_server_args})
        return {"status": "ok", "decision": decision, "gain_pct": gain}

    return _validate


def test_parse_diff_target_reads_plus_header(tmp_path: Path) -> None:
    patch = tmp_path / "k.diff"
    patch.write_text(
        "diff --git a/pkg/foo.py b/pkg/foo.py\n--- a/pkg/foo.py\n+++ b/pkg/foo.py\n@@\n-x\n+y\n",
        encoding="utf-8",
    )
    assert PreludePhase._parse_diff_target(str(patch)) == "pkg/foo.py"


def test_warm_kernel_envs_point_the_recorded_var_at_the_local_file(tmp_path: Path) -> None:
    local = tmp_path / "tunableop_results.csv"
    local.write_text("Validator,PT_VERSION,2.0.0\n", encoding="utf-8")
    entry = {
        "column": "gemm",
        "source_paths": [str(local)],
        "meta": {
            "recommended_env": {"PYTORCH_TUNABLEOP_ENABLED": "1"},
            "e2e_results": {"kept": [{"env_var": "PYTORCH_TUNABLEOP_FILENAME"}]},
        },
    }

    envs = PreludePhase._warm_kernel_extra_envs(entry)

    assert envs["PYTORCH_TUNABLEOP_FILENAME"] == str(local)
    assert envs["PYTORCH_TUNABLEOP_ENABLED"] == "1"


def test_warm_kernel_envs_empty_without_a_recorded_env_var() -> None:
    entry = {"column": "gemm", "source_paths": ["/local/dl/t.csv"], "meta": {}}

    assert PreludePhase._warm_kernel_extra_envs(entry) == {}


def test_warm_kernel_envs_reground_a_config_list_onto_this_runs_downloads(tmp_path: Path) -> None:
    """A champion's config list names tables per session; only this run's downloads of them are readable here."""
    local = tmp_path / "dl" / "bf16.csv"
    local.parent.mkdir()
    local.write_text("M,N,K\n16,512,7168\n", encoding="utf-8")
    entry = {
        "column": "gemm",
        "source_paths": [str(local)],
        "meta": {"extra_envs": {"AITER_CONFIG_GEMM_BF16": "/gone/donor/bf16.csv:/gone/donor/fp8.csv"}},
    }

    envs = PreludePhase._warm_kernel_extra_envs(entry)

    # The element this run downloaded is kept and pointed at the local copy; the one it cannot read is dropped,
    # which is what the serving stack does with it anyway.
    assert envs["AITER_CONFIG_GEMM_BF16"] == str(local)


def test_warm_kernel_envs_unset_a_config_list_with_nothing_readable(tmp_path: Path) -> None:
    other = tmp_path / "dl" / "tunableop_results.csv"
    other.parent.mkdir()
    other.write_text("M,N,K\n", encoding="utf-8")
    entry = {
        "column": "gemm",
        "source_paths": [str(other)],
        "meta": {"extra_envs": {"AITER_CONFIG_GEMM_BF16": "/gone/donor/bf16.csv:/gone/donor/fp8.csv"}},
    }

    # No element survives, so the var is unset and the stack loads its own default config table.
    assert PreludePhase._warm_kernel_extra_envs(entry) == {}


def test_warm_kernel_plan_downloads_every_config_table_the_env_names(tmp_path: Path) -> None:
    record = _kernel_record(
        tmp_path,
        {
            "gemm": {
                "optimizations": [
                    {
                        "tuned_file": "kernel/gemm/bf16.csv",
                        "extra_envs": {
                            "AITER_CONFIG_GEMM_BF16": "kernel/gemm/bf16.csv:kernel/gemm/fp8.csv",
                        },
                    }
                ]
            }
        },
        {"kernel/gemm/bf16.csv": "M,N,K\n16,512,7168\n", "kernel/gemm/fp8.csv": "M,N,K\n32,512,7168\n"},
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))

    plan = stub._collect_warm_kernel_plan(stub._open_warm_kernel_section())

    paths = [Path(path) for path in plan[0]["source_paths"]]
    assert [path.name for path in paths] == ["bf16.csv", "fp8.csv"]
    assert all(path.is_file() for path in paths)
    envs = PreludePhase._warm_kernel_extra_envs(plan[0])
    assert envs["AITER_CONFIG_GEMM_BF16"] == ":".join(str(path) for path in paths)


def _tunableop_candidate_env(monkeypatch, tmp_path: Path, table: bytes) -> dict[str, str]:
    """The env the TunableOp tuner hands the gemm lane for a results file holding ``table``."""
    from kernelforge.workflows.gemm_tune.candidates import per_tuner_candidates
    from kernelforge.workflows.gemm_tune.model_analyzer import ModelProfile
    from kernelforge.workflows.gemm_tune.tuners import vllm_dense_tunableop
    from kernelforge.workflows.gemm_tune.tuners.base import TuneContext

    untuned = tmp_path / "untuned.csv"
    untuned.write_text("GemmTunableOp_BFloat16_TN,tn_1024_64_1024_ld_1024_1024_1024\n", encoding="utf-8")
    tuner = vllm_dense_tunableop.VllmDenseTunableopTuner(
        TuneContext(
            profile=ModelProfile(model_path="/models/Qwen3-8B", hidden_size=4096),
            framework="vllm",
            precision="bf16",
            quant_type="none",
            gpu_type="mi355x",
            tp=1,
            conc=8,
            tokens=[8],
            mp=1,
            output_dir=tmp_path / "forge",
            iters=20,
            warmup=5,
            min_improvement_pct=1.0,
            timeout_s=3600,
            tunableop_input=untuned,
        )
    )

    def _tuning_script(_cmd, *, timeout_s, log_file):
        (tuner.work_dir / "tunableop_results.csv").write_bytes(table)
        return 0, '{"status": "ok", "tuned_shapes": 3}', ""

    monkeypatch.setattr(vllm_dense_tunableop, "run_subprocess", _tuning_script)
    (candidate,) = per_tuner_candidates([tuner.run()])
    return candidate.env


def test_a_published_tunableop_keep_replays_with_its_table_loaded(monkeypatch, tmp_path: Path) -> None:
    """Persist, publish and replay a TunableOp KEEP: the replay launches with TunableOp on, tuning off, and the
    results file this run downloaded under the name every device ordinal reads it by."""
    import importlib.util
    import shutil
    import types

    from hyperloom.common.outside_facts import TUNABLEOP_ENABLED_ENV, TUNABLEOP_TABLE_ENV, TUNABLEOP_TUNING_ENV
    from hyperloom.measure.tests.tunableop_table import NODE_CARDS, TUNABLEOP_TABLE, tunableop_reads
    from hyperloom.orchestrator.kernel._forge_gemm_tuning import _persist_forge_gemm_csv_durably
    from hyperloom.orchestrator.knowledge.agent_kb import DraftArtifactSink
    from hyperloom.orchestrator.knowledge.remote_recipe.sanitize import sanitize_shared_knowledge
    from hyperloom.orchestrator.knowledge.remote_recipe.values import build_kernel_gemm_value

    env = _tunableop_candidate_env(monkeypatch, tmp_path, TUNABLEOP_TABLE)
    aiter_pkg = tmp_path / "aiter"
    aiter_pkg.mkdir()
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: types.SimpleNamespace(origin=str(aiter_pkg / "__init__.py")) if name == "aiter" else None,
    )
    durable, _snapshot = _persist_forge_gemm_csv_durably(env, model_path="/models/Qwen3-8B", session_dir=tmp_path)
    shutil.rmtree(tmp_path / "forge")  # the tuner's workspace is not kept for the publish
    keep = {"action": "gemm_tuning", "extra_envs": durable, "tuned_file": durable[TUNABLEOP_TABLE_ENV]}
    sink = DraftArtifactSink()
    published = sanitize_shared_knowledge(
        {"gemm": build_kernel_gemm_value(SimpleNamespace(optimization_stack=[keep], last_gemm_tuning={}), sink)}
    )
    record = _kernel_record(tmp_path / "replay", published, {ref: content.decode() for ref, content in sink.members})
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))

    (entry,) = stub._collect_warm_kernel_plan(stub._open_warm_kernel_section())
    envs = PreludePhase._warm_kernel_extra_envs(entry)

    assert envs.keys() == {TUNABLEOP_ENABLED_ENV, TUNABLEOP_TUNING_ENV, TUNABLEOP_TABLE_ENV}
    assert (envs[TUNABLEOP_ENABLED_ENV], envs[TUNABLEOP_TUNING_ENV]) == ("1", "0")
    table = Path(envs[TUNABLEOP_TABLE_ENV])
    assert table.is_relative_to(record), "the variable names this run's download, not the publishing host's file"
    for ordinal in range(NODE_CARDS):
        assert tunableop_reads(str(table), ordinal).read_bytes() == TUNABLEOP_TABLE, f"device {ordinal}"


def test_warm_kernel_apply_prefers_deploy_patch_over_source_snapshot(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Authoring source context must never overwrite the deploy patch target."""
    captured: dict = {}
    materialized: dict = {}

    def _apply(payload, *, session_dir, kernel_id):
        captured.update(payload)
        captured["session_dir"] = session_dir
        captured["kernel_id_arg"] = kernel_id
        return {"status": "ok"}

    def _materialize(*, patch_path, repo_root, snapshot_dir):
        materialized.update(
            {
                "patch_path": Path(patch_path),
                "repo_root": Path(repo_root),
                "snapshot_dir": Path(snapshot_dir),
            }
        )
        return str(snapshot_dir)

    monkeypatch.setattr(
        "hyperloom.orchestrator.actions.executors._kernel_agent_tool._maybe_apply_kernel_patch",
        _apply,
    )
    monkeypatch.setattr(
        "hyperloom.orchestrator.actions.executors._kernel_agent_tool.materialize_unified_patch_snapshot",
        _materialize,
    )
    session_dir = tmp_path / "session"
    framework_root = tmp_path / "framework"
    relative_target = Path("vllm/v1/attention/ops/prefix_prefill.py")
    target = framework_root / relative_target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("original\n", encoding="utf-8")
    deploy_patch = session_dir / "deploy.patch"
    deploy_patch.parent.mkdir(parents=True, exist_ok=True)
    deploy_patch.write_text(
        "\n".join(
            [
                f"diff --git a/{relative_target} b/{relative_target}",
                f"--- a/{relative_target}",
                f"+++ b/{relative_target}",
                "@@ -1 +1 @@",
                "-original",
                "+patched",
                "",
            ]
        ),
        encoding="utf-8",
    )
    source_snapshot = tmp_path / "attention.py"

    PreludePhase._apply_warm_kernel_patch(
        SimpleNamespace(
            session_dir=session_dir,
            _parse_diff_target=PreludePhase._parse_diff_target,
        ),
        {
            "patch_path": str(deploy_patch),
            "source_paths": [str(source_snapshot)],
            "meta": {"kernel_name": "k008"},
        },
        str(target),
    )

    assert captured["patch_path"] == str(deploy_patch)
    assert captured["patch_path"] != str(source_snapshot)
    assert captured["target_file"] == str(target)
    assert captured["snapshot_dir"] == str(materialized["snapshot_dir"])
    assert captured["kernel_repo"] == str(framework_root)
    assert materialized["patch_path"] == deploy_patch
    assert materialized["repo_root"] == framework_root


def test_warm_kernel_materialization_fault_is_recorded_by_the_landing_step(
    monkeypatch,
    tmp_path: Path,
) -> None:
    def _materialize(*, patch_path, repo_root, snapshot_dir):
        raise RuntimeError("could not materialize patch snapshot: corrupt hunk")

    monkeypatch.setattr(
        "hyperloom.orchestrator.actions.executors._kernel_agent_tool.materialize_unified_patch_snapshot",
        _materialize,
    )
    relative_target = Path("pkg/kernel.py")
    target = tmp_path / "framework" / relative_target
    target.parent.mkdir(parents=True)
    target.write_text("original\n", encoding="utf-8")
    deploy_patch = tmp_path / "deploy.patch"
    deploy_patch.write_text(
        f"diff --git a/{relative_target} b/{relative_target}\n"
        f"--- a/{relative_target}\n"
        f"+++ b/{relative_target}\n"
        "@@ -1 +1 @@\n"
        "-original\n"
        "+patched\n",
        encoding="utf-8",
    )

    class _MaterializingPrelude(_StubPrelude):
        _apply_warm_kernel_patch = PreludePhase._apply_warm_kernel_patch

    stub = _MaterializingPrelude(tmp_path / "session")
    entry = {"patch_path": str(deploy_patch), "meta": {"kernel_name": "k1"}}

    landed = stub._land_warm_kernel_entry(entry, [str(target)], [], [])

    assert landed is False
    assert entry["decision"] == "ERROR"
    assert entry["apply_result"] == {"exception": "RuntimeError: could not materialize patch snapshot: corrupt hunk"}


@pytest.mark.asyncio
async def test_unpersistable_pending_kernel_state_reaches_the_replay_recorder(
    tmp_path: Path,
) -> None:
    target = tmp_path / "serving" / "kernel.py"
    target.parent.mkdir(parents=True)
    target.write_text("old")
    record = _kernel_record(
        tmp_path,
        {"rewrite": {"items": [_rewrite_item(target)]}},
        {"kernel/rewrite/k1.py": "new"},
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))
    saves: list[int] = []

    def _save(*_args, **_kwargs) -> None:
        saves.append(len(saves))
        if len(saves) > 1:
            raise OSError("No space left on device")

    stub.shared_state.save = _save

    with pytest.raises(OSError, match="No space left on device"):
        await stub._prepare_warm_kernel_kb()


def test_multi_file_manifest_and_target_snapshot_both_roll_back(
    tmp_path: Path,
) -> None:
    from hyperloom.orchestrator.actions.executors._kernel_agent_tool import (
        _maybe_apply_kernel_patch,
    )

    live = tmp_path / "framework"
    materialized = tmp_path / "materialized"
    for root, prefix in ((live, "old"), (materialized, "new")):
        (root / "pkg").mkdir(parents=True)
        (root / "pkg/a.py").write_text(f"{prefix}-a\n", encoding="utf-8")
        (root / "pkg/b.py").write_text(f"{prefix}-b\n", encoding="utf-8")
    patch = tmp_path / "multi.patch"
    patch.write_text(
        "\n".join(
            [
                "diff --git a/pkg/a.py b/pkg/a.py",
                "--- a/pkg/a.py",
                "+++ b/pkg/a.py",
                "@@ -1 +1 @@",
                "-old-a",
                "+new-a",
                "diff --git a/pkg/b.py b/pkg/b.py",
                "--- a/pkg/b.py",
                "+++ b/pkg/b.py",
                "@@ -1 +1 @@",
                "-old-b",
                "+new-b",
                "",
            ]
        ),
        encoding="utf-8",
    )
    session_dir = tmp_path / "session"
    target = live / "pkg/a.py"
    snapshot = PreludePhase._snapshot_warm_kernel_target(
        SimpleNamespace(session_dir=session_dir),
        str(target),
        0,
    )
    applied = _maybe_apply_kernel_patch(
        {
            "patch_path": str(patch),
            "target_file": str(target),
            "snapshot_dir": str(materialized),
            "kernel_repo": str(live),
        },
        session_dir=session_dir,
        kernel_id="multi",
    )

    assert applied["status"] == "ok"
    assert (live / "pkg/a.py").read_text(encoding="utf-8") == "new-a\n"
    assert (live / "pkg/b.py").read_text(encoding="utf-8") == "new-b\n"

    rollback = revert_warm_kernel_patches(
        [applied],
        [snapshot],
    )

    assert rollback == {"ok": True, "errors": []}
    assert (live / "pkg/a.py").read_text(encoding="utf-8") == "old-a\n"
    assert (live / "pkg/b.py").read_text(encoding="utf-8") == "old-b\n"

    # The same apply reverted again owes nothing: its files are already back.
    assert revert_warm_kernel_patches([applied], [snapshot]) == {"ok": True, "errors": []}
    assert (live / "pkg/a.py").read_text(encoding="utf-8") == "old-a\n"


def test_a_kernel_revert_that_fails_is_still_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.orchestrator.actions.executors import _kernel_agent_tool

    monkeypatch.setattr(
        _kernel_agent_tool,
        "_maybe_revert_kernel_patch",
        lambda _applied: {"status": "skipped", "reason": "no applied patch manifest"},
    )

    rollback = revert_warm_kernel_patches([{"manifest_path": "/session/kernel/manifest.json"}])

    assert rollback == {"ok": False, "errors": ["RuntimeError:no applied patch manifest"]}


@pytest.mark.asyncio
async def test_inactive_without_record(tmp_path: Path) -> None:
    # No inference Recipe section is available (cold start / KB not configured).
    stub = _StubPrelude(tmp_path, reader=None)

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome == {"status": "skipped", "reason": "no_kernel_section"}


@pytest.mark.asyncio
async def test_a_raising_section_open_is_not_read_as_an_unavailable_section(tmp_path: Path) -> None:
    # Opening the section handles its own store and file errors, so anything else is a fault, not a cold start.
    stub = _StubPrelude(tmp_path)

    def _broken_open() -> None:
        raise AttributeError("'NoneType' object has no attribute 'files_dir'")

    stub._open_warm_kernel_section = _broken_open

    with pytest.raises(AttributeError, match="has no attribute 'files_dir'"):
        await stub._prepare_warm_kernel_kb()


@pytest.mark.asyncio
async def test_one_shot_save_failure_stops_before_kernel_apply(
    tmp_path: Path,
) -> None:
    target = tmp_path / "serving/kernel.py"
    target.parent.mkdir(parents=True)
    target.write_text("old", encoding="utf-8")
    record = _kernel_record(
        tmp_path,
        {"rewrite": {"items": [_rewrite_item(target)]}},
        {"kernel/rewrite/k1.py": "new"},
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))

    def _fail_save(*_args, **_kwargs):
        raise OSError("state unavailable")

    stub.shared_state.save = _fail_save

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome["status"] == "error"
    assert outcome["reason"] == ("kernel_attempt_state_persist_failed:OSError")
    assert stub.applied == []
    assert target.read_text(encoding="utf-8") == "old"


@pytest.mark.asyncio
async def test_prepared_state_save_failure_rolls_back_kernel_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "serving/kernel.py"
    target.parent.mkdir(parents=True)
    target.write_text("old", encoding="utf-8")
    record = _kernel_record(
        tmp_path,
        {"rewrite": {"items": [_rewrite_item(target)]}},
        {"kernel/rewrite/k1.py": "new"},
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))
    save_calls = 0
    rollbacks: list[tuple[list[dict], list[dict]]] = []

    def _save(*_args, **_kwargs):
        nonlocal save_calls
        save_calls += 1
        if save_calls >= 4:
            raise OSError("state unavailable")

    stub.shared_state.save = _save
    monkeypatch.setattr(
        prelude_warm_kernel_mod,
        "revert_warm_kernel_patches",
        lambda applied, snapshots=None: (
            rollbacks.append((list(applied), list(snapshots or []))) or {"ok": True, "errors": []}
        ),
    )

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome["status"] == "error"
    assert outcome["reason"] == ("kernel_prepared_state_persist_failed:OSError")
    assert len(rollbacks) == 1
    assert len(rollbacks[0][0]) == 1
    assert len(rollbacks[0][1]) == 1
    assert outcome["pending"] == []
    assert outcome["applied"] == []
    assert stub.shared_state.warm_replay_pending == {}


@pytest.mark.asyncio
async def test_unresolvable_target_defers(tmp_path: Path) -> None:
    record = _kernel_record(
        tmp_path,
        {
            "rewrite": {
                "items": [
                    {
                        "kernel_name": "k1",
                        "patch": "kernel/rewrite/k.diff",
                        "source_files": ["kernel/rewrite/k.py"],
                    }
                ]
            },
            "gemm": {"optimizations": [{"tuned_file": "kernel/gemm/t.json"}]},
        },
        {
            # No diff header -> target cannot be resolved.
            "kernel/rewrite/k.diff": "no header here",
            "kernel/rewrite/k.py": "print(1)",
            "kernel/gemm/t.json": "{}",
        },
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))
    stub._validate_warm_kernel_set = _grading(stub, "KEEP")  # type: ignore[method-assign]

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome["status"] == "loaded"
    assert outcome["pending"] == []
    assert outcome["deferred"] == outcome["total"]
    # Nothing was staged, so nothing was measured.
    assert stub.validations == []


@pytest.mark.asyncio
async def test_set_is_staged_without_a_separate_rebaseline(tmp_path: Path) -> None:
    # Three champions are prepared for the combined Recipe replay task.
    targets = []
    items = []
    for name in ("k1", "k2"):
        target = tmp_path / "serving" / f"{name}.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("old", encoding="utf-8")
        targets.append(str(target))
        items.append(_rewrite_item(target, name))
    record = _kernel_record(
        tmp_path,
        {
            "rewrite": {"items": items},
            "gemm": {
                "optimizations": [
                    {
                        "tuned_file": "kernel/gemm/t.csv",
                        "e2e_results": {"kept": [{"env_var": "AITER_CONFIG"}]},
                    }
                ]
            },
        },
        {
            "kernel/rewrite/k1.py": "print('k1')",
            "kernel/rewrite/k2.py": "print('k2')",
            "kernel/gemm/t.csv": "M,N,K\n",
        },
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))
    stub._validate_warm_kernel_set = _grading(stub, "KEEP", gain=7.5)  # type: ignore[method-assign]

    outcome = await stub._prepare_warm_kernel_kb()

    assert sorted(stub.applied) == sorted(targets)
    assert stub.validations == []
    assert stub.booked == []
    assert outcome["status"] == "prepared"
    assert len(outcome["pending"]) == 3
    assert outcome["extra_envs"]["AITER_CONFIG"].endswith("kernel/gemm/t.csv")


@pytest.mark.asyncio
async def test_prepared_set_waits_for_combined_verdict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "serving" / "kernel.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("old", encoding="utf-8")
    record = _kernel_record(
        tmp_path,
        {"rewrite": {"items": [_rewrite_item(target)]}},
        {"kernel/rewrite/k1.py": "print('new')"},
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))
    reverted: list[list[dict]] = []
    monkeypatch.setattr(
        prelude_warm_kernel_mod,
        "revert_warm_kernel_patches",
        lambda applied, snapshots=None: {
            "ok": not bool(reverted.append(applied)),
            "errors": [],
        },
    )

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome["status"] == "prepared"
    assert len(outcome["pending"]) == 1
    assert stub.validations == []
    assert reverted == []


@pytest.mark.asyncio
async def test_kernel_snapshot_is_durable_before_first_mutation(
    tmp_path: Path,
) -> None:
    target = tmp_path / "serving" / "kernel.py"
    target.parent.mkdir(parents=True)
    target.write_text("old")
    record = _kernel_record(
        tmp_path,
        {"rewrite": {"items": [_rewrite_item(target)]}},
        {"kernel/rewrite/k1.py": "new"},
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))

    def _crash(_entry: dict, live_target: str) -> dict:
        pending = stub.shared_state.warm_replay_pending
        assert pending["kernel_snapshots"][0]["target"] == live_target
        Path(live_target).write_text("partially mutated")
        raise SystemExit("crash window")

    stub._apply_warm_kernel_patch = _crash  # type: ignore[method-assign]
    with pytest.raises(SystemExit, match="crash window"):
        await stub._prepare_warm_kernel_kb()

    restored = restore_warm_kernel_snapshots(stub.shared_state.warm_replay_pending["kernel_snapshots"])
    assert restored["ok"] is True
    assert target.read_text() == "old"


@pytest.mark.asyncio
async def test_symlink_kernel_target_is_rejected_and_prior_mutation_rolls_back(
    tmp_path: Path,
) -> None:
    first = tmp_path / "serving" / "first.py"
    real = tmp_path / "serving" / "real.py"
    link = tmp_path / "serving" / "link.py"
    first.parent.mkdir(parents=True)
    first.write_text("first-old")
    real.write_text("real-old")
    link.symlink_to(real)
    record = _kernel_record(
        tmp_path,
        {
            "rewrite": {
                "items": [
                    _rewrite_item(first, "k1"),
                    _rewrite_item(link, "k2"),
                ]
            }
        },
        {
            "kernel/rewrite/k1.py": "first-new",
            "kernel/rewrite/k2.py": "link-new",
        },
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))

    def _apply(_entry: dict, target: str) -> dict:
        Path(target).write_text("mutated")
        stub.applied.append(target)
        return {"status": "ok", "target_file": target}

    stub._apply_warm_kernel_patch = _apply  # type: ignore[method-assign]

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome["status"] == "error"
    assert outcome["rollback"]["ok"] is True
    assert stub.applied == [str(first)]
    assert first.read_text() == "first-old"
    assert link.is_symlink()
    assert real.read_text() == "real-old"
    assert stub.shared_state.warm_replay_pending == {}


@pytest.mark.asyncio
async def test_empty_kernel_plan_clears_stale_warm_pending(
    tmp_path: Path,
) -> None:
    record = _kernel_record(tmp_path, {"rewrite": {"items": []}}, {})
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))
    stub.shared_state.warm_replay_pending = {"status": "preparing_kernel"}

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome["status"] == "empty"
    assert stub.shared_state.warm_replay_pending == {}


@pytest.mark.asyncio
async def test_loaded_zero_mutation_plan_clears_warm_pending(
    tmp_path: Path,
) -> None:
    missing_target = tmp_path / "missing" / "kernel.py"
    record = _kernel_record(
        tmp_path,
        {"rewrite": {"items": [_rewrite_item(missing_target)]}},
        {"kernel/rewrite/k1.py": "replacement"},
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))
    stub.shared_state.warm_replay_pending = {"status": "old"}

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome["status"] == "loaded"
    assert outcome["pending"] == []
    assert outcome["applied"] == []
    assert stub.shared_state.warm_replay_pending == {}


@pytest.mark.asyncio
async def test_fusion_env_switches_reach_the_measurement(tmp_path: Path) -> None:
    # A fusion patch only takes effect with its recorded env switches; applying the file alone re-measures the unfused
    # path and reverts a good champion.
    target = tmp_path / "serving" / "model.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("old", encoding="utf-8")
    record = _kernel_record(
        tmp_path,
        {
            "fusion": {
                "items": [
                    {
                        "kernel_name": "f1",
                        "patch": "kernel/fusion/f.py",
                        "source_file": "kernel/fusion/f.py",
                        "target_path": str(target),
                        "extra_envs": {"SGLANG_USE_AITER": "1"},
                        "env_flags": {"ZAYA_FUSED_HYBRID_RESIDUAL": "1"},
                    }
                ]
            }
        },
        {"kernel/fusion/f.py": "print('fused')"},
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))
    stub._validate_warm_kernel_set = _grading(stub, "KEEP", gain=4.0)  # type: ignore[method-assign]

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome["status"] == "prepared"
    assert outcome["extra_envs"] == {
        "SGLANG_USE_AITER": "1",
        "ZAYA_FUSED_HYBRID_RESIDUAL": "1",
    }


@pytest.mark.asyncio
async def test_gemm_without_env_var_is_deferred(tmp_path: Path) -> None:
    # Nothing names the env var that should carry the tuned table, so there is no safe way to re-apply it: defer
    # rather than guess.
    record = _kernel_record(
        tmp_path,
        {"gemm": {"optimizations": [{"tuned_file": "kernel/gemm/t.csv"}]}},
        {"kernel/gemm/t.csv": "M,N,K\n16,512,7168\n"},
    )
    stub = _StubPrelude(tmp_path, reader=_kernel_reader(record))
    stub._validate_warm_kernel_set = _grading(stub, "KEEP")  # type: ignore[method-assign]

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome["status"] == "loaded"
    assert outcome["deferred"] == 1 and outcome["pending"] == []
    assert stub.validations == []


@pytest.mark.asyncio
async def test_one_shot_guard(tmp_path: Path) -> None:
    stub = _StubPrelude(
        tmp_path,
        reader=_kernel_reader(_kernel_record(tmp_path, {}, {})),
    )
    stub.shared_state.warm_kernel_kb_attempted = True

    outcome = await stub._prepare_warm_kernel_kb()

    assert outcome == {"status": "skipped", "reason": "already_attempted"}
