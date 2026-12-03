#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the forge-fusion runner."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from hyperloom.orchestrator.kernel import forge_fusion
from hyperloom.orchestrator.kernel.nomination_result import parse_outcome
from kernelforge.agent_backends import watchdog_timeout_sec
from kernelforge.workflows.forge_fusion.shadow_repo import SHADOW_GIT_DIRNAME, ensure_git_workspace


@pytest.fixture(autouse=True)
def _isolate_environ():
    """Restore ``os.environ`` after every test."""
    saved = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _payload(output_dir: Path) -> dict:
    return {
        "trace_path": "/tmp/decode.trace.json.gz",
        "model_path": "/models/zaya",
        "framework": "sglang",
        "output_dir": str(output_dir),
        "discover_mode": "llm",
        "agent_backend": "claude",
        "llm_model": "claude-opus-4-6",
        "agent_sandbox_mode": "workspace-write",
        "max_turns": 7,
        "gpu": "0",
        "timeout": 9,
    }


def _run(monkeypatch, payload: dict, fake_run_subprocess) -> dict:
    monkeypatch.setattr(forge_fusion, "_run_subprocess", fake_run_subprocess)
    return asyncio.run(forge_fusion.run_forge_fusion(payload))


def _timing_out(output="", stderr=""):
    async def fake(cmd, *, timeout_sec, env, label):
        raise subprocess.TimeoutExpired(cmd, timeout_sec, output=output, stderr=stderr)

    return fake


def test_build_cmd_maps_core_options(tmp_path):
    cmd = forge_fusion._build_cmd(_payload(tmp_path))

    assert cmd[:3] == [forge_fusion.sys.executable, "-m", "kernelforge.cli"]
    assert cmd[3] == "forge-fuse"
    assert cmd[cmd.index("--trace") + 1] == "/tmp/decode.trace.json.gz"
    assert cmd[cmd.index("--model-path") + 1] == "/models/zaya"
    assert cmd[cmd.index("--framework") + 1] == "sglang"
    assert cmd[cmd.index("--output-dir") + 1] == str(tmp_path)
    assert cmd[cmd.index("--agent-backend") + 1] == "claude"
    # The model flag is spelled the way forge-loop spells it; forge-fuse rejects the old --llm-model outright rather
    # than ignoring it.
    assert cmd[cmd.index("--model") + 1] == "claude-opus-4-6"
    assert "--llm-model" not in cmd
    assert cmd[cmd.index("--agent-sandbox-mode") + 1] == "workspace-write"
    assert cmd[cmd.index("--max-turns") + 1] == "7"
    assert "--tp" not in cmd
    assert "--block-size" not in cmd


def test_build_cmd_forwards_session_serve_args(tmp_path):
    payload = _payload(tmp_path)
    payload.update({"tp": 8, "block_size": 128, "max_model_len": 13312})
    cmd = forge_fusion._build_cmd(payload)
    assert cmd[cmd.index("--tp") + 1] == "8"
    assert cmd[cmd.index("--block-size") + 1] == "128"
    assert cmd[cmd.index("--max-model-len") + 1] == "13312"


def test_build_cmd_forwards_fusion_hints_only_when_written(tmp_path):
    payload = _payload(tmp_path)
    assert "--fusion-hints" not in forge_fusion._build_cmd(payload)

    payload["fusion_hints"] = str(tmp_path / "fusion_hints.json")
    cmd = forge_fusion._build_cmd(payload)
    assert cmd[cmd.index("--fusion-hints") + 1] == str(tmp_path / "fusion_hints.json")
    assert cmd[cmd.index("--discover") + 1] == "llm"


def test_author_env_adds_stability_defaults(monkeypatch):
    for name in (
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "IS_SANDBOX",
        "API_TIMEOUT_MS",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
        "DISABLE_AUTOUPDATER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example/api/v1/llm-proxy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-token")
    # IS_SANDBOX is only set when running as root (SWSPLAT-42390): simulate root so the sandbox default is exercised.
    monkeypatch.setattr(forge_fusion.os, "geteuid", lambda: 0, raising=False)
    before = dict(os.environ)

    env = forge_fusion._author_env("claude")

    assert env["ANTHROPIC_BASE_URL"] == "https://gateway.example/api/v1/llm-proxy"
    assert env["ANTHROPIC_API_KEY"] == "anthropic-token"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "anthropic-token"
    assert env["IS_SANDBOX"] == "1"
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert env["DISABLE_AUTOUPDATER"] == "1"
    assert "API_TIMEOUT_MS" not in env
    # The orchestrator's own environment is the parent of every later child; the author env stays a copy.
    assert dict(os.environ) == before


def test_author_env_leaves_codex_environment_untouched(monkeypatch):
    """Codex must not inherit Claude auth aliases, sandboxing, or stability knobs."""
    for name in (
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "IS_SANDBOX",
        "API_TIMEOUT_MS",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
        "DISABLE_AUTOUPDATER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/Unified/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-token")
    monkeypatch.setattr(forge_fusion.os, "geteuid", lambda: 0, raising=False)
    assert forge_fusion._author_env("codex") == dict(os.environ)


def test_run_passes_timeout_and_author_env_to_the_subprocess(tmp_path, monkeypatch):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    manifest = {
        "fusion_loop": {
            "kept": False,
            "best": {},
        },
        "validation": {},
        "artifacts": {},
    }
    captured: dict[str, object] = {}

    async def fake_run(cmd, *, timeout_sec, env, label):
        # forge-fuse writes its manifest during the run; the runner clears stale ones before starting it.
        (output_dir / "fusion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        captured.update(cmd=cmd, timeout=timeout_sec, env=env, label=label)
        return 0, "OUT\n", "ERR\n"

    before = time.time()
    result = _run(monkeypatch, _payload(output_dir), fake_run)

    cmd = captured["cmd"]
    deadline = float(cmd[cmd.index("--deadline-unix") + 1])
    assert before + 9 <= deadline <= time.time() + 9
    assert captured["timeout"] == int(watchdog_timeout_sec(9)), "the kill backstops the deadline instead of racing it"
    assert captured["label"] == "forge_fusion"
    assert captured["cmd"][3] == "forge-fuse"
    assert captured["env"]["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert result["decision"] == "REVERT"
    assert result["kept"] is False


def test_run_timeout_salvages_micro_keep_and_patch(tmp_path, monkeypatch):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    patch = output_dir / "fusion_llm_qwen.patch"

    async def fake_run(cmd, *, timeout_sec, env, label):
        patch.write_text("diff --git a/model.py b/model.py\n", encoding="utf-8")
        (output_dir / "forge_loop_llm_qwen.json").write_text(
            json.dumps(_campaign_loop_result(total_speedup=2.69)), encoding="utf-8"
        )
        _campaign_driver(output_dir, "llm_qwen", "QWEN_FUSED")
        raise subprocess.TimeoutExpired(cmd, timeout_sec, output="", stderr="")

    result = _run(monkeypatch, _payload(output_dir), fake_run)

    assert result["kept"] is True
    assert result["decision"] == "KEEP"
    assert result["requires_e2e_validation"] is True
    assert result["salvaged"] is True
    assert result["patch"] == str(patch)
    assert result["kernel_speedup"] == 2.69
    assert result["env_flags"] == {"QWEN_FUSED": "1"}


def test_a_killed_run_hands_the_framework_tree_back_as_it_found_it(tmp_path, monkeypatch):
    """The kill skips forge-fuse's own reset, and the next server and rewrite seal read this tree."""
    framework = tmp_path / "sglang"
    model = framework / "python" / "sglang" / "glm4_moe.py"
    model.parent.mkdir(parents=True)
    model.write_text("def gate(x):\n    return x\n", encoding="utf-8")
    hook_module = model.parent / "glm4_moe_fused_gate.py"
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    async def killed_mid_candidate(cmd, *, timeout_sec, env, label):
        ensure_git_workspace(str(framework), str(model), git_dir=str(output_dir / SHADOW_GIT_DIRNAME))
        model.write_text("from .glm4_moe_fused_gate import gate\n", encoding="utf-8")
        hook_module.write_text("def gate(x):\n    return x\n", encoding="utf-8")
        raise subprocess.TimeoutExpired(cmd, timeout_sec, output="", stderr="")

    _run(monkeypatch, _payload(output_dir), killed_mid_candidate)

    assert model.read_text(encoding="utf-8") == "def gate(x):\n    return x\n"
    assert not hook_module.exists()


def test_run_timeout_does_not_salvage_a_stale_campaign_patch(tmp_path, monkeypatch):
    """The output dir is keyed on the task, so the previous run's per-campaign work is still there.

    The stale sweep predates the per-campaign fallback and only names the aggregate
    artifacts, so a run that times out before writing anything of its own reports the last
    run's keeper as its result.
    """
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "fusion_llm_stale.patch").write_text("diff --git a/stale.py b/stale.py\n", encoding="utf-8")
    (output_dir / "forge_loop_llm_stale.json").write_text(
        json.dumps(_campaign_loop_result(total_speedup=9.99)), encoding="utf-8"
    )

    result = _run(monkeypatch, _payload(output_dir), _timing_out())

    assert result["kept"] is False, "a stale campaign patch is not this run's result"
    assert result["decision"] == "REVERT"


def _patch_file(output_dir) -> str:
    """A real patch file, which is what KernelForge's manifest actually names."""
    path = Path(output_dir) / "fusion.patch"
    path.write_text("diff --git a/foo.py b/foo.py\n", encoding="utf-8")
    return str(path)


def test_normalize_manifest_kept_writes_keep_result(tmp_path):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    manifest = {
        "fusion_loop": {
            "kept": True,
            "best": {"kernel_speedup": 1.12},
            "best_env_flag": "VLLM_FUSE=1",
            "best_pattern": "decode_fuse",
        },
        "validation": {"kept": True, "kernel_speedup": 1.12},
        "artifacts": {
            "patch": _patch_file(output_dir),
            "changes": [{"path": "foo.py"}],
            # KernelForge sets repo_root exactly when it sets a patch.
            "repo_root": "/repo/root",
        },
        "fusion": {"source_file": str(output_dir / "foo.py")},
        "verdict": "keep",
    }
    (output_dir / "fusion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = forge_fusion._normalize_manifest(str(output_dir), rc=0)

    assert result["status"] == "ok"
    assert result["decision"] == "KEEP"
    assert result["kept"] is True
    assert result["requires_e2e_validation"] is True
    assert result["env_flags"] == {"VLLM_FUSE=1": "1"}
    assert result["kernel_repo"] == "/repo/root"
    assert result["artifact_files"] == ["foo.py"]


def test_normalize_manifest_refuses_a_keep_integrate_cannot_apply(tmp_path):
    """Integrate needs a patch and a target file, and returns without them."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    manifest = {
        "fusion_loop": {
            "kept": True,
            "best": {"kernel_speedup": 1.12},
            "best_env_flag": "VLLM_FUSE=1",
        },
        "artifacts": {"patch": None, "changes": []},
        "fusion": {"source_file": str(output_dir / "foo.py")},
        "verdict": "keep",
    }
    (output_dir / "fusion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = forge_fusion._normalize_manifest(str(output_dir), rc=0)

    assert result["status"] == "failed"
    assert result["decision"] == "REVERT"
    assert result["kept"] is False
    assert result["error_class"] == "fusion_artifact_missing"
    # Anything the gate accepts would stop the session from trying again.
    assert result["status"] not in ("ok", "complete", "kept")


def _multi_patch_manifest(output_dir, *, patches: list) -> dict:
    """A multi-patch run: a top-level ``patches[]`` list is the source of truth."""
    strongest = patches[0] if patches else {}
    return {
        "schema_version": 2,
        "verdict": "candidate" if patches else "no_improvement",
        "fusion_loop": {
            "kept": bool(patches),
            "best": {"kernel_speedup": strongest.get("micro_speedup")},
            "best_env_flag": "",
        },
        "patches": patches,
        "nomination": {
            "candidates_seen": 3,
            "resolved": len(patches),
            "selected": len(patches),
        },
        "artifacts": {
            "patch": strongest.get("patch_path"),
            "changes": [],
            "repo_root": strongest.get("kernel_repo", ""),
        },
        # Names the top RECIPE, which on this path can differ from the strongest sibling's target file -- the
        # normalizer realigns it.
        "fusion": {"source_file": str(output_dir / "top_recipe.py")},
    }


def test_normalize_manifest_carries_every_sibling(tmp_path):
    """A multi-patch run hands the consumer each independent sibling."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    a = Path(output_dir) / "fusion_a.patch"
    a.write_text("diff --git a/a.py b/a.py\n", encoding="utf-8")
    b = Path(output_dir) / "fusion_b.patch"
    b.write_text("diff --git a/b.py b/b.py\n", encoding="utf-8")
    patches = [
        {
            "kernel_name": "fuse_a",
            "patch_path": str(a),
            "target_file": "/fw/a.py",
            "kernel_repo": "/venv/site-packages",
            "snapshot_dir": "/snap/a",
            "base_commit": "abc",
            "micro_speedup": 1.4,
            "kind": "fusion",
        },
        {
            "kernel_name": "fuse_b",
            "patch_path": str(b),
            "target_file": "/fw/b.py",
            "kernel_repo": "/venv/site-packages",
            "snapshot_dir": "/snap/b",
            "base_commit": "abc",
            "micro_speedup": 1.2,
            "kind": "fusion",
        },
    ]
    manifest = _multi_patch_manifest(output_dir, patches=patches)
    (output_dir / "fusion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = forge_fusion._normalize_manifest(str(output_dir), rc=0)

    assert result["kept"] is True
    assert result["requires_e2e_validation"] is True
    assert [p["kernel_name"] for p in result["patches"]] == ["fuse_a", "fuse_b"]
    assert [p["target_file"] for p in result["patches"]] == ["/fw/a.py", "/fw/b.py"]
    assert result["nomination"]["selected"] == 2
    # Singular fallback realigns to the strongest sibling: patch AND target agree.
    assert result["patch"] == str(a)
    assert result["source_file"] == "/fw/a.py"
    assert result["kernel_repo"] == "/venv/site-packages"


def test_salvage_carries_every_sibling_the_manifest_recorded(tmp_path):
    """A killed wrapper salvages all N nominated siblings, not one singular patch."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    a = Path(output_dir) / "fusion_0.patch"
    a.write_text("diff --git a/a.py b/a.py\n", encoding="utf-8")
    b = Path(output_dir) / "fusion_1.patch"
    b.write_text("diff --git a/b.py b/b.py\n", encoding="utf-8")
    (output_dir / "fusion.patch").write_text("diff --git a/a.py b/a.py\n", encoding="utf-8")
    patches = [
        {
            "kernel_name": "fuse_a",
            "patch_path": str(a),
            "target_file": "/fw/a.py",
            "kernel_repo": "/venv/site-packages",
            "micro_speedup": 1.4,
            "kind": "fusion",
        },
        {
            "kernel_name": "fuse_b",
            "patch_path": str(b),
            "target_file": "/fw/b.py",
            "kernel_repo": "/venv/site-packages",
            "micro_speedup": 1.2,
            "kind": "fusion",
        },
    ]
    manifest = _multi_patch_manifest(output_dir, patches=patches)
    (output_dir / "fusion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = forge_fusion.salvage_forge_fusion_from_workspace(str(output_dir))

    assert result["patches"] == patches
    # The consumer routes salvage through the nomination contract, so an absent ``patches`` key would queue nothing at
    # all.
    outcome = parse_outcome(result)
    assert outcome.schema_error == ""
    assert [p.kernel_name for p in outcome.patches] == ["fuse_a", "fuse_b"]
    # Singular slots stay as they were for callers that only read them.
    assert result["patch"] == str(output_dir / "fusion.patch")
    assert result["source_file"] == str(output_dir / "top_recipe.py")
    assert result["kernel_repo"] == "/venv/site-packages"


def _compile_pass_manifest(output_dir, *, kept: bool) -> dict:
    """A claimed framework compile pass: no authoring loop, no validation block."""
    return {
        "schema_version": 2,
        "verdict": "candidate",
        "fusion_loop": None,
        "validation": None,
        "compile_pass": {
            "flag": "VLLM_FUSE_RMSNORM",
            "config_file": "vllm/config.py",
            "baseline_tok_s": 1000.0,
            "enabled_tok_s": 1090.0 if kept else 1005.0,
            "speedup": 1.09 if kept else 1.005,
            "pass_activated": True,
            "validated": kept,
            "kept": kept,
        },
        "artifacts": {
            "patch": _patch_file(output_dir),
            "changes": [{"path": "vllm/config.py"}],
            "repo_root": "/venv/site-packages",
        }
        if kept
        else None,
        "fusion": {"source_file": str(output_dir / "config.py")},
    }


def test_normalize_manifest_reverts_a_compile_pass_that_did_not_pay(tmp_path):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "fusion_manifest.json").write_text(
        json.dumps(_compile_pass_manifest(output_dir, kept=False)), encoding="utf-8"
    )

    result = forge_fusion._normalize_manifest(str(output_dir), rc=0)

    assert result["kept"] is False
    assert result["decision"] == "REVERT"
    assert result["status"] == "complete"
    assert result["micro_decision"] == "no_improvement"
    assert result["patch"] is None
    assert result["requires_e2e_validation"] is False


def test_normalize_manifest_reports_an_llm_outage_as_infrastructure(tmp_path):
    """`llm_unavailable` means the model was never reached, so it is not a verdict."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    manifest = {
        "schema_version": 2,
        "verdict": "llm_unavailable",
        "diagnosis": {"is_candidate": True},
        "fusion": None,
        "fusion_candidates": [],
        "fusion_loop": None,
        "validation": None,
        "artifacts": None,
        "error": {
            "stage": "discovery",
            "class": "llm_unavailable",
            "kind": "api_error",
            "attempts": 4,
            "message": "Error code: 400 - Bad Request",
        },
    }
    (output_dir / "fusion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = forge_fusion._normalize_manifest(str(output_dir), rc=3)

    # Shaped like the timeout result: infrastructure failed, nothing was judged.
    assert result["status"] == "failed"
    assert result["micro_decision"] == "failed"
    assert result["decision"] == "REVERT"
    assert result["kept"] is False
    assert result["requires_e2e_validation"] is False
    assert result["error_class"] == "llm_unavailable"
    assert result["verdict"] == "llm_unavailable"
    assert "api_error" in result["error"]
    assert "4 attempt(s)" in result["error"]
    assert "Error code: 400" in result["error"]


def _aborted_manifest(reason, **loop_extra):
    """A manifest for a run that located a recipe, then died before attempting it."""
    loop = {"termination_reason": reason, "attempts": 0, "best": None, "best_env_flag": None}
    loop.update(loop_extra)
    return {
        "schema_version": 2,
        "verdict": "candidate",
        "diagnosis": {"is_candidate": True},
        "fusion": {
            "env_flag": "DEEPSEEK_V4_FUSED_ATTN_REDUCE_INV_ROPE",
            "source_file": "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py",
        },
        "fusion_loop": loop,
        "validation": None,
        "artifacts": None,
    }


def test_normalize_manifest_reports_a_harness_author_abort_as_infrastructure(tmp_path):
    """``harness_author_failed`` means the loop never ran, so it is not a verdict."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "fusion_manifest.json").write_text(
        json.dumps(_aborted_manifest("harness_author_failed")), encoding="utf-8"
    )

    result = forge_fusion._normalize_manifest(str(output_dir), rc=0)

    assert result["status"] == "failed"
    assert result["micro_decision"] == "failed"
    assert result["decision"] == "REVERT"
    assert result["kept"] is False
    assert result["requires_e2e_validation"] is False
    assert result["error_class"] == "harness_author_failed"
    assert "harness_author_failed" in result["error"]
    # The located recipe is named for the operator, but never as a confirmed flag: nothing measured it, and
    # ``env_flags`` means "flags this run confirmed".
    assert "DEEPSEEK_V4_FUSED_ATTN_REDUCE_INV_ROPE" in result["error"]
    assert result["env_flags"] == {}
    assert result["baseline_env_flags"] == {}


def test_a_loop_that_ran_still_reports_no_improvement(tmp_path):
    """Regression guard: only a loop that never attempted is an abort."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    manifest = _aborted_manifest("exhausted", attempts=1, best_env_flag="QWEN3_FUSED_QK_NORM_ROPE_KVCACHE")
    (output_dir / "fusion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = forge_fusion._normalize_manifest(str(output_dir), rc=0)

    assert result["status"] == "complete"
    assert result["micro_decision"] == "no_improvement"
    assert result["env_flags"] == {"QWEN3_FUSED_QK_NORM_ROPE_KVCACHE": "1"}
    assert "error_class" not in result


@pytest.mark.parametrize("attempts", ["0", None, "", "not-a-number"])
def test_a_non_numeric_attempt_count_does_not_fail_open(tmp_path, attempts):
    """``attempts`` crosses a repo boundary, so its type is not guaranteed."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    manifest = _aborted_manifest("harness_author_failed", attempts=attempts)
    (output_dir / "fusion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = forge_fusion._normalize_manifest(str(output_dir), rc=0)

    assert result["status"] == "failed"
    assert result["error_class"] == "harness_author_failed"


def test_normalize_manifest_parse_error_reports_error(tmp_path):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "fusion_manifest.json").write_text("{not-json", encoding="utf-8")

    result = forge_fusion._normalize_manifest(str(output_dir), rc=0)

    assert result["decision"] == "REVERT"
    assert "parse error" in result["error"]


def test_run_does_not_report_a_previous_runs_manifest(tmp_path, monkeypatch):
    """The output dir is keyed on the task, so the file outlives the run."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "fusion_manifest.json").write_text(
        json.dumps(
            {
                "fusion_loop": {"kept": True, "best": {"kernel_speedup": 1.4}},
                "artifacts": {"patch": _patch_file(output_dir), "changes": []},
                "fusion": {"source_file": "/fw/foo.py"},
            }
        ),
        encoding="utf-8",
    )

    async def fake_run(cmd, *, timeout_sec, env, label):
        return 1, "", ""

    result = _run(monkeypatch, _payload(output_dir), fake_run)

    assert result["kept"] is False
    assert result["decision"] == "REVERT"
    assert "no fusion_manifest.json" in result["error"]


def test_run_missing_required_field_fails_without_starting_forge(tmp_path, monkeypatch):
    async def fake_run(cmd, *, timeout_sec, env, label):
        raise AssertionError("forge-fuse must not start without its required inputs")

    payload = {"model_path": "/m", "framework": "sglang", "output_dir": str(tmp_path)}
    result = _run(monkeypatch, payload, fake_run)

    assert result["status"] == "failed"
    assert result["decision"] == "REVERT"
    assert result["error_class"] == "ValueError"


def test_build_cmd_optional_and_disabled_flags(tmp_path):
    payload = _payload(tmp_path)
    payload.update(
        {
            "decode_batch": 8,
            "ab_isl": 64,
            "ab_osl": 128,
            "framework_root": "/fw",
        }
    )

    cmd = forge_fusion._build_cmd(payload)

    assert "--decode-batch" in cmd
    assert "--ab-isl" in cmd
    assert "--ab-osl" in cmd
    assert "--framework-root" in cmd


def test_build_cmd_forwards_the_recipe_ceiling(tmp_path):
    """The lane's target count reaches forge-fuse as --max-recipes."""
    payload = _payload(tmp_path)
    payload["max_recipes"] = 3

    cmd = forge_fusion._build_cmd(payload)

    assert cmd[cmd.index("--max-recipes") + 1] == "3"


def test_a_campaign_whose_flag_cannot_be_read_is_not_salvaged(tmp_path):
    """Queuing it un-gated loses the same win one stage later, after ~25 min of integrate."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "fusion_llm_qkvgate_split_qknorm_rope.patch").write_text(
        "diff --git a/qk.py b/qk.py\n", encoding="utf-8"
    )
    (output_dir / "forge_loop_llm_qkvgate_split_qknorm_rope.json").write_text(
        json.dumps(_campaign_loop_result(total_speedup=5.011)), encoding="utf-8"
    )
    # No driver_<stem>.py beside it.

    assert forge_fusion.salvage_forge_fusion_from_workspace(str(output_dir)) is None


def _campaign_driver(output_dir, stem: str, env_flag: str = "SGLANG_FUSED_QKVGATE") -> None:
    """What ``run_campaign`` writes beside the loop result, rendered by ``driver_shim``.

    It is the only artifact a killed run leaves that still names the flag the fused path is
    gated behind, and without that flag the salvaged patch is re-baselined un-gated.
    """
    flags = tuple(f for f in env_flag.split() if f)
    (output_dir / f"driver_{stem}.py").write_text(
        f"HARNESS = '/w/harness.py'\nENV_FLAGS = {flags!r}\nCASE_ID = {stem!r}\n",
        encoding="utf-8",
    )


def _campaign_loop_result(*, total_speedup: float, improved: bool = True) -> dict:
    """What ``kernelforge.cli`` writes to ``forge_loop_<stem>.json`` per campaign."""
    return {
        "baseline_ms": 0.0741,
        "pristine_baseline_ms": 0.0741,
        "best_ms": 0.0741 / total_speedup,
        "mean_case_speedup": total_speedup,
        "total_speedup": total_speedup,
        "aggregate_regression": False,
        "improved": improved,
        "total_improved": improved,
        "best_commit": "b3999b41eb67",
        "remote_publication": {"status": "published", "state": "published"},
    }


def test_salvage_recovers_campaign_artifacts_when_the_run_dies_before_the_manifest(tmp_path):
    """A kill between the campaigns and the manifest still has per-recipe results on disk.

    ``export_artifacts`` writes ``fusion_<pattern_id>.patch`` as each recipe is kept and
    ``run_campaign`` writes ``forge_loop_<stem>.json`` beside it, but the aggregate
    ``fusion_manifest.json`` only lands once every campaign has returned. A wrapper killed
    in between leaves proven, already-published work that the aggregate-only lookup cannot
    see, and the lane reports REVERT.
    """
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    strong = output_dir / "fusion_llm_qkgate_split_qknorm_rope.patch"
    strong.write_text("diff --git a/qk.py b/qk.py\n", encoding="utf-8")
    (output_dir / "forge_loop_llm_qkgate_split_qknorm_rope.json").write_text(
        json.dumps(_campaign_loop_result(total_speedup=11.99)), encoding="utf-8"
    )
    _campaign_driver(output_dir, "llm_qkgate_split_qknorm_rope", "SGLANG_FUSED_QKGATE")
    weak = output_dir / "fusion_llm_qk_gemma_norm_rope_gate.patch"
    weak.write_text("diff --git a/gate.py b/gate.py\n", encoding="utf-8")
    (output_dir / "forge_loop_llm_qk_gemma_norm_rope_gate.json").write_text(
        json.dumps(_campaign_loop_result(total_speedup=5.53)), encoding="utf-8"
    )
    _campaign_driver(output_dir, "llm_qk_gemma_norm_rope_gate", "SGLANG_FUSED_GEMMA_GATE")

    result = forge_fusion.salvage_forge_fusion_from_workspace(str(output_dir))

    assert result is not None, "campaign artifacts on disk must not be thrown away"
    assert result["kept"] is True
    assert result["decision"] == "KEEP"
    assert result["requires_e2e_validation"] is True
    # The strongest campaign fills the singular slots the older consumers read.
    assert result["patch"] == str(strong)
    assert result["kernel_speedup"] == 11.99
    # Both keepers travel, so integrate queues the pair rather than one of them.
    outcome = parse_outcome(result)
    assert outcome.schema_error == ""
    assert sorted(p.patch_path for p in outcome.patches) == sorted([str(strong), str(weak)])


def test_salvage_ignores_campaigns_that_did_not_improve(tmp_path):
    """A campaign patch is only worth e2e time when its own loop result says it won."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "fusion_llm_slower.patch").write_text("diff --git a/s.py b/s.py\n", encoding="utf-8")
    (output_dir / "forge_loop_llm_slower.json").write_text(
        json.dumps(_campaign_loop_result(total_speedup=0.92, improved=False)), encoding="utf-8"
    )

    assert forge_fusion.salvage_forge_fusion_from_workspace(str(output_dir)) is None


def _published_best_manifest(repo_root, *, speedup, patch_body):
    """Publish an iteration the way ``run_campaign`` does, and return its manifest path."""
    best = repo_root / "forge_experiments" / "best"
    (best / "iter_001").mkdir(parents=True)
    (best / "iter_001" / "forge.patch").write_text(patch_body, encoding="utf-8")
    manifest = best / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "artifact_dir": "best/iter_001",
                "patch_path": "best/iter_001/forge.patch",
                "changed_files": ["python/sglang/srt/models/qwen3_next.py"],
                "commit_hash": "14b9048b4a48",
                "correctness_passed": True,
                "speedup": speedup,
                "total_speedup": speedup,
            }
        ),
        encoding="utf-8",
    )
    return manifest


def test_salvage_reads_the_published_best_when_the_campaign_never_returned(tmp_path):
    """A campaign killed mid-search never runs ``on_keep``, so no patch reaches the workspace.

    ``run_campaign`` publishes each winning iteration to the shadow repo's
    ``forge_experiments/best/`` and points ``forge_loop_<stem>.json`` at that manifest, but
    ``fusion_<pattern_id>.patch`` is only exported once the campaign returns and the loop
    gates the keeper. A wrapper that times out while the campaign is still iterating leaves
    a proven, already-published win with nothing in the workspace pointing at a patch file.
    Session 20260916T050331Z-94ee8477 lost a 5.011x fusion of qkvgate split + QK norm + RoPE
    this way, its experiment still ``running`` when the 5400s wrapper timeout fired.
    """
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    repo_root = tmp_path / "sgl-workspace" / "sglang"
    manifest = _published_best_manifest(
        repo_root,
        speedup=5.011,
        patch_body="diff --git a/python/sglang/srt/models/qwen3_next.py b/python/sglang/srt/models/qwen3_next.py\n",
    )
    loop = _campaign_loop_result(total_speedup=5.011)
    loop["best_manifest"] = str(manifest)
    (output_dir / "forge_loop_llm_qkvgate_split_qknorm_rope.json").write_text(json.dumps(loop), encoding="utf-8")
    _campaign_driver(output_dir, "llm_qkvgate_split_qknorm_rope")

    result = forge_fusion.salvage_forge_fusion_from_workspace(str(output_dir))

    assert result is not None, "a published best must not be thrown away for lack of an exported patch"
    assert result["kept"] is True
    assert result["decision"] == "KEEP"
    assert result["requires_e2e_validation"] is True
    assert result["kernel_speedup"] == 5.011
    assert result["kernel_repo"] == str(repo_root)
    outcome = parse_outcome(result)
    assert outcome.schema_error == ""
    exported = output_dir / "fusion_llm_qkvgate_split_qknorm_rope.patch"
    assert [p.patch_path for p in outcome.patches] == [str(exported)]
    assert exported.read_text(encoding="utf-8") == (
        repo_root / "forge_experiments" / "best" / "iter_001" / "forge.patch"
    ).read_text(encoding="utf-8")
    assert [p.target_file for p in outcome.patches] == ["python/sglang/srt/models/qwen3_next.py"]


def test_salvage_ignores_a_published_best_whose_patch_is_gone(tmp_path):
    """A manifest pointing at a patch the shadow repo no longer has is not salvageable."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    repo_root = tmp_path / "shadow"
    manifest = _published_best_manifest(repo_root, speedup=5.011, patch_body="diff --git a/q.py b/q.py\n")
    (repo_root / "forge_experiments" / "best" / "iter_001" / "forge.patch").unlink()
    loop = _campaign_loop_result(total_speedup=5.011)
    loop["best_manifest"] = str(manifest)
    (output_dir / "forge_loop_llm_gone.json").write_text(json.dumps(loop), encoding="utf-8")

    assert forge_fusion.salvage_forge_fusion_from_workspace(str(output_dir)) is None
