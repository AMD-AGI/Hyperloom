# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for framework source-file resolution and the CLI end-to-end."""

from __future__ import annotations

import gzip
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from kernelforge.agent_backends.base import (
    AgentCapabilities,
    AgentProviderUnavailableError,
    AgentRunResult,
    AgentRuntimeConfig,
)
from kernelforge.agent_backends.registry import get_agent_provider, register_agent_provider
from kernelforge.agent_backends.workspace_guard import WorkspaceSafetyError

from kernelforge.workflows.forge_fusion.discover import DiscoveryRetry, DiscoverySession
from kernelforge.workflows.forge_fusion import discover as discover_module
from kernelforge.workflows.forge_fusion import author as author_module
from kernelforge.workflows.forge_fusion import agent_selection
from kernelforge.workflows.forge_fusion import discovery_stage
from kernelforge.workflows.forge_fusion import pipeline as cli_module
from kernelforge.workflows.forge_fusion import harness_authoring
from kernelforge.workflows.forge_fusion.agent_selection import _resolve_agent_choice
from kernelforge.workflows.forge_fusion.campaign import CLOSING_RESERVE_SEC, _failed_campaign
from kernelforge.workflows.forge_fusion.locate import _framework_repo_root
from kernelforge.cli.forge_fuse_command import forge_fuse as main
from kernelforge.workflows.forge_fusion.errors import FuseUsageError
from kernelforge.workflows.forge_fusion.llm_failure import AUTH, LlmUnavailableError


_AGENT_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_MODEL",
    "CODEX_MODEL",
    "FORGE_API_KEY",
    "FORGE_AGENT_SANDBOX_MODE",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "SAFE_API_KEY",
)


@pytest.fixture
def clean_agent_env(monkeypatch):
    for name in _AGENT_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def installed_sdks():
    """Pin which optional Agent SDKs the registry reports as installed."""
    originals = {name: get_agent_provider(name) for name in ("claude", "codex")}

    def _pin(*, claude: bool, codex: bool) -> None:
        for name, installed in (("claude", claude), ("codex", codex)):
            register_agent_provider(
                replace(originals[name], availability=lambda installed=installed: installed),
                replace_existing=True,
            )

    yield _pin
    for provider in originals.values():
        register_agent_provider(provider, replace_existing=True)


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (
            {
                "OPENAI_BASE_URL": "https://openai.example/v1",
                "OPENAI_API_KEY": "openai-key",
            },
            "codex",
        ),
        (
            {
                "ANTHROPIC_BASE_URL": "https://anthropic.example",
                "ANTHROPIC_API_KEY": "anthropic-key",
            },
            "claude",
        ),
        (
            {
                "OPENAI_BASE_URL": "https://openai.example/v1",
                "OPENAI_API_KEY": "openai-key",
                "ANTHROPIC_BASE_URL": "https://anthropic.example",
                "ANTHROPIC_API_KEY": "anthropic-key",
            },
            "claude",
        ),
    ],
)
def test_auto_agent_backend_uses_credential_shape(
    clean_agent_env,
    installed_sdks,
    monkeypatch,
    env,
    expected,
):
    # Both extras present, so the credential shape is the only key left to decide.
    installed_sdks(claude=True, codex=True)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    provider, _model = _resolve_agent_choice("auto", None)
    assert provider == expected


def test_auto_agent_backend_rejects_neither_credentials_nor_sdk(clean_agent_env, installed_sdks):
    installed_sdks(claude=False, codex=False)
    with pytest.raises(AgentProviderUnavailableError, match="no Agent provider is configured or installed"):
        _resolve_agent_choice("auto", None)


def test_sandbox_mode_explicit_value_wins_over_environment(clean_agent_env, monkeypatch):
    monkeypatch.setenv("FORGE_AGENT_SANDBOX_MODE", "read-only")
    assert agent_selection._resolve_agent_sandbox_mode(None) == "read-only"
    assert agent_selection._resolve_agent_sandbox_mode("workspace-write") == "workspace-write"


def test_invalid_sandbox_mode_is_rejected(clean_agent_env):
    with pytest.raises(FuseUsageError, match="unsupported agent sandbox mode"):
        agent_selection._resolve_agent_sandbox_mode("unconfined")


def test_author_harness_is_staged_inside_worktree_then_published(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out = tmp_path / "out"
    staging = harness_authoring._author_harness_target(str(repo), out)
    assert Path(staging).resolve().is_relative_to(repo.resolve())

    ready, reason, _deterministic = harness_authoring._prepare_author_harness(staging)
    assert ready, reason
    Path(staging).write_text("print('validated')\n", encoding="utf-8")
    ok, reason = harness_authoring._finish_author_harness(staging, str(out / "kernel_harness.py"), author_ok=True)

    assert ok, reason
    assert (out / "kernel_harness.py").read_text(encoding="utf-8") == "print('validated')\n"
    assert not Path(staging).exists()


def test_author_harness_staging_survives_running_the_harness(tmp_path):
    """Let the interpreter's own bytecode cache go with the staging directory."""
    repo = tmp_path / "repo"
    repo.mkdir()
    out = tmp_path / "out"
    staging = harness_authoring._author_harness_target(str(repo), out)
    ready, reason, _deterministic = harness_authoring._prepare_author_harness(staging)
    assert ready, reason
    Path(staging).write_text("print('validated')\n", encoding="utf-8")
    cache = Path(staging).parent / "__pycache__"
    cache.mkdir()
    (cache / "kernel_harness.cpython-310.pyc").write_bytes(b"\x00bytecode")

    ok, reason = harness_authoring._finish_author_harness(staging, str(out / "kernel_harness.py"), author_ok=True)

    assert ok, reason
    assert (out / "kernel_harness.py").read_text(encoding="utf-8") == "print('validated')\n"
    assert not Path(staging).parent.exists()


def test_author_harness_staging_tolerates_another_harness(tmp_path):
    """Share the staging directory without one harness failing another's run."""
    repo = tmp_path / "repo"
    repo.mkdir()
    out = tmp_path / "out"
    staging = harness_authoring._author_harness_target(str(repo), out)
    ready, reason, _deterministic = harness_authoring._prepare_author_harness(staging)
    assert ready, reason
    Path(staging).write_text("print('validated')\n", encoding="utf-8")
    sibling = Path(staging).parent / "kernel_harness_c262b47917a2.py"
    sibling.write_text("print('other run')\n", encoding="utf-8")

    ok, reason = harness_authoring._finish_author_harness(staging, str(out / "kernel_harness.py"), author_ok=True)

    assert ok, reason
    assert (out / "kernel_harness.py").read_text(encoding="utf-8") == "print('validated')\n"
    assert not Path(staging).exists()
    assert sibling.is_file()


def test_author_harness_staging_still_reports_foreign_leftovers(tmp_path):
    """Name anything else left in staging instead of deleting it broadly."""
    repo = tmp_path / "repo"
    repo.mkdir()
    out = tmp_path / "out"
    staging = harness_authoring._author_harness_target(str(repo), out)
    ready, reason, _deterministic = harness_authoring._prepare_author_harness(staging)
    assert ready, reason
    Path(staging).write_text("print('validated')\n", encoding="utf-8")
    (Path(staging).parent / "stray.py").write_text("STRAY = True\n", encoding="utf-8")

    ok, reason = harness_authoring._finish_author_harness(staging, str(out / "kernel_harness.py"), author_ok=True)

    assert ok is False
    assert "stray.py" in reason
    assert Path(staging).parent.exists()


def test_registered_discovery_rejects_and_restores_source_edits(tmp_path):
    source = tmp_path / "model.py"
    original = "def forward(x):\n    return x\n"
    source.write_text(original, encoding="utf-8")

    class Backend:
        name = "codex"
        capabilities = AgentCapabilities(sandbox=True, requires_workspace_cwd=True)
        runtime = AgentRuntimeConfig(
            provider="codex",
            model="gpt-test",
            sandbox_mode="bypass",
        )

        async def run(self, spec, usage=None):
            source.write_text("MUTATED\n", encoding="utf-8")
            return AgentRunResult(text="[]")

    fn = discover_module.registered_agent_llm_fn(
        Backend(),
        DiscoverySession(model="gpt-test", timeout_s=10, workdir=str(tmp_path), protected_files=[str(source)]),
    )

    with pytest.raises(discover_module.DiscoverySafetyError, match="modified protected source"):
        fn("DISCOVERY PROMPT")
    assert source.read_text(encoding="utf-8") == original


def test_registered_discovery_does_not_retry_auth_failure(tmp_path):
    calls = {"count": 0}

    class Backend:
        name = "claude"
        capabilities = AgentCapabilities()
        runtime = AgentRuntimeConfig(provider="claude", model="claude-test")

        async def run(self, spec, usage=None):
            calls["count"] += 1
            raise RuntimeError("401 unauthorized")

    fn = discover_module.registered_agent_llm_fn(
        Backend(),
        DiscoverySession(timeout_s=10, workdir=str(tmp_path)),
        DiscoveryRetry(attempts=3, sleep=lambda _delay: None),
    )

    with pytest.raises(LlmUnavailableError) as exc_info:
        fn("DISCOVERY PROMPT")
    assert exc_info.value.kind == AUTH
    assert calls["count"] == 1


def test_registered_discovery_does_not_retry_safety_violation(tmp_path):
    calls = {"count": 0}

    class Backend:
        name = "codex"
        capabilities = AgentCapabilities(sandbox=True, requires_workspace_cwd=True)
        runtime = AgentRuntimeConfig(
            provider="codex",
            model="gpt-test",
            sandbox_mode="bypass",
        )

        async def run(self, spec, usage=None):
            calls["count"] += 1
            raise WorkspaceSafetyError("the read-only session changed the workspace")

    fn = discover_module.registered_agent_llm_fn(
        Backend(),
        DiscoverySession(timeout_s=10, workdir=str(tmp_path)),
        DiscoveryRetry(attempts=5, sleep=lambda _delay: None),
    )

    with pytest.raises(
        discover_module.DiscoverySafetyError,
        match="the read-only session changed the workspace",
    ):
        fn("DISCOVERY PROMPT")
    assert calls["count"] == 1


def _autoloop_recipe(source: Path):
    """The one recipe the autoloop tests drive a campaign for."""
    from kernelforge.workflows.forge_fusion.models import Recipe

    return Recipe(
        pattern_id="residual_add_rmsnorm",
        description="Fuse residual add into RMSNorm",
        env_flag="QWEN3_FUSED",
        source_file=str(source),
        source_hints=["+ residual"],
        fusion_math="y = rmsnorm(x + residual)",
        eager_reference_hint="import RMSNorm",
        shapes={},
        matched_categories=["add", "rmsnorm"],
        trigger_share=0.34,
    )


def _autoloop_result(tmp_path, monkeypatch, *, source: Path, author: bool = True):
    """Run ``_run_fusion_autoloop`` end to end and return its LoopResult."""
    monkeypatch.setattr(cli_module, "_author_baseline_harness", lambda *a, **k: (True, ""))
    return _run_autoloop(tmp_path, source, author=author)


def _run_autoloop(tmp_path: Path, source: Path, *, author: bool):
    """Drive ``_run_fusion_autoloop`` for the one recipe on ``source`` with the defaults a run would pass."""
    return cli_module._run_fusion_autoloop(
        [_autoloop_recipe(source)],
        cli_module._FusionRun(
            out=tmp_path,
            repo_root=str(source.parent),
            pristine_dir="",
            framework_root="",
            repo_scope=False,
            session=cli_module.ServingSession("vllm", "", "0", 512, 64),
            author=cli_module.AuthorAgent(backend=object, gpu="0", model="m", max_turns=1),
            gpu_arch="",
            target_speedup=1.03,
        ),
        cli_module._LoopPlan(author=author),
        cli_module.CampaignRuntime(gpu="0", model="m"),
    )


def _autoloop_campaign_fn(tmp_path, monkeypatch, *, source: Path, author: bool = True, experience: str = ""):
    """Drive ``_run_fusion_autoloop`` for one recipe and report what it did."""
    captured: dict[str, object] = {}

    def fake_run_fusion_loop(recipes, *, framework, campaign_fn, config, on_keep=None):
        captured["config"] = config
        captured["verdict"] = campaign_fn(recipes[0], experience)
        return cli_module.LoopResult(kept=False, best=None, best_recipe=None)

    monkeypatch.setattr(cli_module, "run_fusion_loop", fake_run_fusion_loop)

    recipe = _autoloop_recipe(source)
    _autoloop_result(tmp_path, monkeypatch, source=source, author=author)
    return recipe, captured


def test_autoloop_runs_one_forge_loop_campaign_per_recipe(tmp_path, monkeypatch):
    """Repeated authoring belongs to the campaign, not to a second loop here."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    source = model_dir / "qwen3.py"
    source.write_text("SOURCE = 'baseline'\n", encoding="utf-8")

    seen: list[dict] = []

    def fake_campaign(recipe, workspace, brief, runtime, target_speedup):
        seen.append({"workspace": workspace, "brief": brief, "target_speedup": target_speedup})
        return SimpleNamespace(
            result=SimpleNamespace(kept=True, kernel_speedup=1.2),
            experiment_id="exp-1",
        )

    monkeypatch.setattr(cli_module, "run_recipe_campaign", fake_campaign)
    _autoloop_campaign_fn(tmp_path, monkeypatch, source=source, experience="prior experience")

    assert len(seen) == 1
    # Harness path is now per-recipe: kernel_harness_{stem}.py
    assert "kernel_harness_" in seen[0]["brief"].harness_path
    assert seen[0]["brief"].harness_path.endswith(".py")
    assert seen[0]["brief"].experience == "prior experience"
    assert seen[0]["target_speedup"] == 1.03
    # The shadow repository is visible through the .git pointer file in the tree, so shadow_env may be empty (pointer
    # case) or carry GIT_DIR (env fallback).
    shadow_env = seen[0]["workspace"].git_env
    assert isinstance(shadow_env, dict)
    # The author is given a module that is already tracked, not left to create one that ``git add -u`` could never
    # commit.
    assert seen[0]["brief"].fused_module.endswith("qwen3_fused_residual_add_rmsnorm.py")


def test_each_campaign_is_dealt_its_share_of_the_runs_deadline(tmp_path, monkeypatch):
    """Recipes run one after another, so one deadline handed to all lets the first spend every recipe's time."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    source = model_dir / "qwen3.py"
    source.write_text("SOURCE = 'baseline'\n", encoding="utf-8")
    recipes = [replace(_autoloop_recipe(source), pattern_id=f"chain_{index}") for index in range(3)]
    run_end = time.time() + 1800.0
    deadlines: list[float] = []

    def fake_campaign(recipe, workspace, brief, runtime, target_speedup):
        deadlines.append(runtime.deadline_unix)
        return _failed_campaign("not kept")

    monkeypatch.setattr(cli_module, "_author_baseline_harness", lambda *a, **k: (True, ""))
    monkeypatch.setattr(cli_module, "run_recipe_campaign", fake_campaign)
    cli_module._run_fusion_autoloop(
        recipes,
        cli_module._FusionRun(
            out=tmp_path,
            repo_root=str(model_dir),
            pristine_dir="",
            framework_root="",
            repo_scope=False,
            session=cli_module.ServingSession("vllm", "", "0", 512, 64),
            author=cli_module.AuthorAgent(backend=object, gpu="0", model="m", max_turns=1),
            gpu_arch="",
            target_speedup=1.03,
            deadline_unix=run_end,
        ),
        cli_module._LoopPlan(author=True),
        cli_module.CampaignRuntime(gpu="0", model="m"),
    )

    assert len(deadlines) == 3
    assert time.time() < deadlines[0] < deadlines[1] < deadlines[2] <= run_end - CLOSING_RESERVE_SEC
    assert deadlines[0] <= time.time() + 1800.0 / 3


def test_autoloop_gives_the_loop_a_git_workspace(tmp_path, monkeypatch):
    """forge-loop keeps and reverts with git, which a pip install does not have."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    source = model_dir / "qwen3.py"
    source.write_text("SOURCE = 'baseline'\n", encoding="utf-8")

    monkeypatch.setattr(
        cli_module,
        "run_recipe_campaign",
        lambda *a, **k: SimpleNamespace(result=SimpleNamespace(kept=False, kernel_speedup=None), experiment_id=""),
    )
    _recipe, captured = _autoloop_campaign_fn(tmp_path, monkeypatch, source=source)

    assert "verdict" in captured, "the loop must have been reached"
    # The repository lives under the run's output directory, never in the framework tree, and is disposed of once the
    # loop returns.
    assert not (model_dir / ".git").exists()
    assert not (model_dir / ".gitignore").exists()
    assert not (tmp_path / "shadow.git").exists()
    # Nor is the loop's own campaign state left in the framework install.
    assert not (model_dir / "forge_experiments").exists()


def test_autoloop_refuses_to_run_without_the_harness_the_loop_benches(tmp_path, monkeypatch):
    """The harness anchors the speedup benchmark; failure aborts the whole run."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    source = model_dir / "qwen3.py"
    source.write_text("SOURCE = 'baseline'\n", encoding="utf-8")

    started: list[str] = []
    monkeypatch.setattr(cli_module, "run_recipe_campaign", lambda *a, **k: started.append("campaign"))
    monkeypatch.setattr(cli_module, "_author_baseline_harness", lambda *a, **k: (False, "author exited 3"))

    result = _run_autoloop(tmp_path, source, author=True)

    assert started == []
    assert result.kept is False
    assert result.termination_reason == "harness_author_failed"
    # The shadow is disposed of on this path too, not left in the framework.
    assert not (tmp_path / "shadow.git").exists()


def test_autoloop_records_which_forge_loop_run_answered_each_recipe(tmp_path, monkeypatch):
    """A manifest entry with no experiment id cannot be investigated."""
    from kernelforge.workflows.forge_fusion.loop import LoopIteration

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    source = model_dir / "qwen3.py"
    source.write_text("SOURCE = 'baseline'\n", encoding="utf-8")

    def fake_campaign(recipe, *_args, **_kwargs):
        return SimpleNamespace(
            result=SimpleNamespace(kept=True, kernel_speedup=1.2),
            experiment_id="exp-42",
        )

    def fake_run_fusion_loop(recipes, *, framework, campaign_fn, config, on_keep=None):
        recipe = recipes[0]
        campaign_fn(recipe, "")
        return cli_module.LoopResult(
            kept=True,
            best=None,
            best_recipe=recipe,
            history=[
                LoopIteration(
                    recipe_index=0,
                    attempt=1,
                    pattern_id=recipe.pattern_id,
                    env_flag=recipe.env_flag,
                    kept=True,
                    correctness_passed=True,
                    kernel_speedup=1.2,
                    max_abs_err=None,
                    note="",
                )
            ],
        )

    monkeypatch.setattr(cli_module, "run_recipe_campaign", fake_campaign)
    monkeypatch.setattr(cli_module, "run_fusion_loop", fake_run_fusion_loop)
    monkeypatch.setattr(cli_module, "apply_serving_gate", lambda *a, **k: None)

    result = _autoloop_result(tmp_path, monkeypatch, source=source)

    assert result.history[0].experiment_id == "exp-42"
    assert result.to_dict()["best_experiment_id"] == "exp-42"


def test_prepare_author_harness_marks_an_occupied_staging_target_deterministic(
    tmp_path,
):
    """The discriminator has to come from the function that knows the reason."""
    repo = tmp_path / "repo"
    repo.mkdir()
    out = tmp_path / "out"
    staging = harness_authoring._author_harness_target(str(repo), out)
    Path(staging).parent.mkdir(parents=True, exist_ok=True)
    Path(staging).write_text("print('left behind')\n", encoding="utf-8")

    ready, reason, deterministic = harness_authoring._prepare_author_harness(staging)

    assert ready is False
    assert "already exists" in reason
    assert deterministic is True


class TestAgentTimeoutSetting:
    def test_default_is_two_hours(self, monkeypatch):
        monkeypatch.delenv("FORGE_FUSION_AGENT_TIMEOUT_SEC", raising=False)
        assert agent_selection._agent_timeout_sec() == 7200

    def test_override_is_honoured(self, monkeypatch):
        monkeypatch.setenv("FORGE_FUSION_AGENT_TIMEOUT_SEC", "900")
        assert agent_selection._agent_timeout_sec() == 900

    @pytest.mark.parametrize("value", ["not-a-number", "0", "-1"])
    def test_unusable_override_fails_loudly(self, monkeypatch, value):
        """A silently ignored budget would leave the two-hour default in place."""
        monkeypatch.setenv("FORGE_FUSION_AGENT_TIMEOUT_SEC", value)
        with pytest.raises(FuseUsageError, match="FORGE_FUSION_AGENT_TIMEOUT_SEC"):
            agent_selection._agent_timeout_sec()


class TestNonGitRepoRoot:
    def test_framework_repo_root_venv_inside_git_uses_package_root(self, tmp_path):
        """Repro: a pip framework under a git project's .venv is UNTRACKED."""
        import subprocess

        project = tmp_path / "myproj"
        site = project / ".venv" / "lib" / "python3.11" / "site-packages"
        d = site / "vllm" / "model_executor" / "models"
        d.mkdir(parents=True)
        for p in (site / "vllm", site / "vllm" / "model_executor", d):
            (p / "__init__.py").write_text("", encoding="utf-8")
        src = d / "qwen3.py"
        src.write_text("x = 1\n", encoding="utf-8")
        # git project that does NOT track the venv
        subprocess.run(["git", "-C", str(project), "init", "-q"], check=True, capture_output=True, text=True)
        (project / ".gitignore").write_text(".venv/\n", encoding="utf-8")
        subprocess.run(
            ["git", "-C", str(project), "add", ".gitignore"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(project),
                "-c",
                "user.email=a@b.c",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "base",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        root = _framework_repo_root(str(src), "")
        assert root == str(site.resolve()), "venv-in-git must use the package root, not the git project toplevel"


def _write_trace(path, events, gz=False):
    payload = {"traceEvents": events}
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")


def _launch_bound_events():
    return [
        {"cat": "kernel", "name": "Cijk_gemm", "ts": 0, "dur": 40},
        {"cat": "kernel", "name": "add_rmsnorm_quant_kernel", "ts": 200, "dur": 12},
        {"cat": "kernel", "name": "vectorized_elementwise CUDAFunctor_add", "ts": 400, "dur": 10},
        {"cat": "kernel", "name": "vectorized_elementwise silu", "ts": 600, "dur": 8},
    ]


class TestCliDryRun:
    def test_unreachable_llm_is_not_written_as_no_opportunity(self, tmp_path, monkeypatch):
        """The incident, end to end: launch-bound trace + a dead gateway."""
        from kernelforge.workflows.forge_fusion import pipeline as cli_module
        from kernelforge.workflows.forge_fusion.llm_failure import API_ERROR, LlmUnavailableError

        def dead_agent(_backend, *_args):
            def _fn(_prompt):
                raise LlmUnavailableError(
                    "discovery LLM unreachable after 5 attempts: BadRequestError: Error code: 400",
                    kind=API_ERROR,
                    attempts=5,
                )

            return _fn

        source = tmp_path / "toylm.py"
        source.write_text("def forward(x):\n    return x\n", encoding="utf-8")
        backend = SimpleNamespace(
            name="codex",
            runtime=SimpleNamespace(model="gpt-test", sandbox_mode="workspace-write"),
        )
        monkeypatch.setattr(cli_module, "_create_agent_backend", lambda *_args: backend)
        monkeypatch.setattr(discovery_stage, "registered_agent_llm_fn", dead_agent)
        monkeypatch.setattr(
            discovery_stage, "resolve_framework_source_file", lambda *a, **k: (str(source), "path convention")
        )
        trace = tmp_path / "decode.trace.json"
        _write_trace(trace, _launch_bound_events())
        model = tmp_path / "model"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps({"model_type": "toylm", "hidden_size": 2048, "num_attention_heads": 16}),
            encoding="utf-8",
        )
        out = tmp_path / "out"

        res = CliRunner().invoke(
            main,
            [
                "--trace",
                str(trace),
                "--model-path",
                str(model),
                "--framework",
                "sglang",
                "--output-dir",
                str(out),
                "--dry-run",
                "--discover",
                "llm",
            ],
        )

        assert res.exit_code == cli_module.EXIT_LLM_UNAVAILABLE, res.output
        manifest = json.loads((out / "fusion_manifest.json").read_text())
        assert manifest["diagnosis"]["is_candidate"] is True
        assert manifest["verdict"] == "llm_unavailable"
        assert manifest["error"]["kind"] == API_ERROR
        assert manifest["error"]["attempts"] == 5

    def test_explicit_codex_discovery_uses_one_registered_backend(
        self,
        tmp_path,
        monkeypatch,
    ):
        captured = {"runs": 0}

        class Backend:
            name = "codex"
            capabilities = AgentCapabilities(
                sandbox=True,
                requires_workspace_cwd=True,
            )
            runtime = AgentRuntimeConfig(
                provider="codex",
                model="gpt-explicit",
                sandbox_mode="workspace-write",
            )

            async def run(self, spec, usage=None):
                captured["runs"] += 1
                captured["spec"] = spec
                return AgentRunResult(
                    text=json.dumps(
                        [
                            {
                                "name": "residual_norm",
                                "env_flag": "FUSED_RESIDUAL",
                                "op_chain": "residual add + rmsnorm",
                                "source_anchors": ["forward"],
                                "fusion_math": "Fuse residual add and RMSNorm.",
                                "eager_reference": "Import the eager RMSNorm.",
                                "candidate_kind": "new_fusion",
                                "existing_operator": "",
                                "priority": 0.9,
                                "rationale": "The trace shows tiny add and norm kernels.",
                            }
                        ]
                    )
                )

        def fake_create(provider, model, sandbox_mode):
            captured["provider"] = provider
            captured["model"] = model
            captured["sandbox_mode"] = sandbox_mode
            return Backend()

        source = tmp_path / "toylm.py"
        source.write_text(
            "def forward(x, residual):\n    return rmsnorm(x + residual)\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(cli_module, "_create_agent_backend", fake_create)
        monkeypatch.setattr(
            discovery_stage,
            "resolve_framework_source_file",
            lambda *_args, **_kwargs: (str(source), "path convention"),
        )
        trace = tmp_path / "decode.trace.json"
        _write_trace(trace, _launch_bound_events())
        model = tmp_path / "model"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "toylm",
                    "hidden_size": 2048,
                    "num_attention_heads": 16,
                }
            ),
            encoding="utf-8",
        )
        out = tmp_path / "out"

        res = CliRunner().invoke(
            main,
            [
                "--trace",
                str(trace),
                "--model-path",
                str(model),
                "--framework",
                "sglang",
                "--output-dir",
                str(out),
                "--dry-run",
                "--discover",
                "llm",
                "--agent-backend",
                "codex",
                "--model",
                "gpt-explicit",
            ],
        )

        assert res.exit_code == 0, res.output
        assert captured["provider"] == "codex"
        assert captured["model"] == "gpt-explicit"
        assert captured["sandbox_mode"] == "workspace-write"
        assert captured["runs"] == 1
        manifest = json.loads((out / "fusion_manifest.json").read_text())
        assert manifest["agent_backend"] == "codex"
        assert manifest["agent_model"] == "gpt-explicit"
        assert manifest["agent_sandbox_mode"] == "workspace-write"


@pytest.mark.parametrize(
    ("rc", "expected"),
    [
        (author_module.AUTHOR_RC_OK, author_module.AUTHOR_RC_FAILED),
        (author_module.AUTHOR_RC_TIMEOUT, author_module.AUTHOR_RC_FAILED),
        (author_module.AUTHOR_RC_FAILED, author_module.AUTHOR_RC_FAILED),
        (author_module.AUTHOR_RC_SAFETY, author_module.AUTHOR_RC_SAFETY),
    ],
)
def test_a_failed_harness_finalization_keeps_a_safety_verdict(rc, expected):
    """Fold a harness failure into the code without erasing a verdict."""
    assert cli_module._author_rc_after_harness(rc, harness_ok=False) == expected


@pytest.mark.parametrize(
    "rc",
    [
        author_module.AUTHOR_RC_OK,
        author_module.AUTHOR_RC_TIMEOUT,
        author_module.AUTHOR_RC_SAFETY,
    ],
)
def test_a_successful_harness_finalization_changes_nothing(rc):
    """Leave the author's own code alone when the harness published cleanly."""
    assert cli_module._author_rc_after_harness(rc, harness_ok=True) == rc


def test_the_fuse_cli_names_its_model_and_target_as_the_loop_does():
    """Two spellings of one concept per pipeline is a support cost, not a feature."""
    help_text = CliRunner().invoke(main, ["--help"]).output

    assert "--model TEXT" in help_text
    assert "--gpu-target TEXT" in help_text
    assert "--llm-model" not in help_text
    assert "--gpu-arch" not in help_text


@pytest.mark.parametrize(("argv", "deadline"), [(["--deadline-unix", "1792893600.5"], 1792893600.5), ([], 0.0)])
def test_the_fuse_cli_hands_its_deadline_to_the_run(monkeypatch, argv, deadline):
    """The run's end is what every campaign's share is dealt from; 0 leaves each loop its default budget."""
    seen: list[float] = []

    def fake_fuse(request):
        seen.append(request.deadline_unix)
        return SimpleNamespace(summary={}, exit_code=0)

    monkeypatch.setattr("kernelforge.cli.forge_fuse_command.fuse", fake_fuse)
    result = CliRunner().invoke(main, argv)

    assert result.exit_code == 0, result.output
    assert seen == [deadline]
