"""Local/remote experience-store configuration and integration tests."""

from __future__ import annotations


import pytest
from click.testing import CliRunner

from kernelforge.cli import main
from kernelforge.config import Config
from kernelforge.knowledge.kb_store.reader import read_best_solution
from kernelforge.knowledge.kb_store.writer import RunOutcome, write_run_experience
from kernelforge.knowledge.kb_store.identity.run import LoopKernel
from kernelforge.config import KnowledgeConfig, KnowledgeStoreMode
from kernelforge.knowledge.kb_store.config import knowledge_config_from_runtime


def test_default_mode_is_local_and_root_uses_user_data_path(tmp_path):
    config = KnowledgeConfig.from_env({"USER_DATA_PATH": str(tmp_path)})

    assert config.mode is KnowledgeStoreMode.LOCAL
    assert config.local_root == tmp_path / "knowledge"
    assert config.kb_store_url == ""
    assert config.kb_store_token == ""


def test_default_root_without_user_data_path_uses_hyperloom_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))

    config = KnowledgeConfig.from_env({})

    assert config.local_root == tmp_path / ".cache" / "hyperloom" / "knowledge"


def test_explicit_local_ignores_ambient_remote_credentials(tmp_path):
    config = KnowledgeConfig.from_env(
        {
            "KNOWLEDGE_STORE_MODE": "local",
            "KNOWLEDGE_LOCAL_ROOT": str(tmp_path),
            "KB_STORE_URL": "https://ambient.invalid",
            "KB_STORE_TOKEN": "ambient-secret",
        }
    )

    # Blanked, not merely unused: a later reader of this config cannot reach the network with credentials that are not
    # there.
    assert config.mode is KnowledgeStoreMode.LOCAL
    assert config.kb_store_url == ""
    assert config.kb_store_token == ""


@pytest.mark.parametrize("mode", ["hybrid", "LOCAL_REMOTE"])
def test_unknown_mode_fails_strict_validation(mode):
    with pytest.raises(ValueError, match="KNOWLEDGE_STORE_MODE"):
        KnowledgeConfig.from_env({"KNOWLEDGE_STORE_MODE": mode})


@pytest.mark.parametrize(
    "env",
    [
        {"KNOWLEDGE_STORE_MODE": "remote"},
        {"KNOWLEDGE_STORE_MODE": "remote", "KB_STORE_URL": "https://kb"},
        {"KNOWLEDGE_STORE_MODE": "remote", "KB_STORE_TOKEN": "token"},
    ],
)
def test_remote_requires_both_kb_store_values(env):
    with pytest.raises(ValueError, match="requires"):
        KnowledgeConfig.from_env(env)


def test_gbrain_credentials_do_not_satisfy_remote_mode():
    """GBrain stays configured for the Framework PR client; it must not pass for a store that was never built."""
    with pytest.raises(ValueError, match="KB_STORE_URL and KB_STORE_TOKEN") as excinfo:
        KnowledgeConfig.from_env(
            {"KNOWLEDGE_STORE_MODE": "remote", "GBRAIN_BASE_URL": "https://gbrain", "GBRAIN_TOKEN": "token"}
        )
    assert "GBRAIN_BASE_URL/GBRAIN_TOKEN do not configure it" in str(excinfo.value)


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_local_root_in_dotenv_leaves_a_forge_controller_on_the_default_root(monkeypatch, tmp_path, blank):
    monkeypatch.setenv("KNOWLEDGE_LOCAL_ROOT", blank)
    monkeypatch.setenv("KNOWLEDGE_STORE_MODE", " LOCAL ")
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))

    knowledge = Config.from_env().knowledge_config

    assert knowledge.mode is KnowledgeStoreMode.LOCAL
    assert knowledge.local_root == tmp_path / "knowledge"


def test_a_runtime_config_without_knowledge_falls_back_to_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("KNOWLEDGE_STORE_MODE", raising=False)
    monkeypatch.setenv("KNOWLEDGE_LOCAL_ROOT", str(tmp_path))

    config = knowledge_config_from_runtime(object())

    assert config.mode is KnowledgeStoreMode.LOCAL
    assert config.local_root == tmp_path


def test_sink_reader_end_to_end_local_warm_start(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    kernel = workspace / "vllm" / "ops" / "local_kernel.py"
    kernel.parent.mkdir(parents=True)
    source = "@triton.jit\ndef local_kernel(x):\n    return x\n"
    kernel.write_text(source)
    knowledge = KnowledgeConfig.from_env(
        {},
        mode="local",
        local_root=tmp_path / "knowledge",
    )
    producer_config = Config(workspace=str(workspace), knowledge_config=knowledge, gpu_type="mi355x")

    written = write_run_experience(
        config=producer_config,
        kernel=LoopKernel(
            kernel_path=str(kernel),
            kernel_backend="triton",
            kernel_source=source,
            framework="vllm",
            workspace=str(workspace),
        ),
        outcome=RunOutcome(
            experiment_id="local-run",
            gpu_target="gfx950",
            baseline_wall_ms=10.0,
            best_wall_ms=5.0,
            cumulative_diff="diff --git a/vllm/ops/local_kernel.py b/vllm/ops/local_kernel.py\n"
            "--- a/vllm/ops/local_kernel.py\n"
            "+++ b/vllm/ops/local_kernel.py\n"
            "@@ -1 +1 @@\n-old\n+new\n",
            digest="local warm start",
            mean_case_speedup=2.0,
        ),
        summary_override={
            "category": "others",
            "strategy": "use local tiles",
            "recipe": "Increase the tile.",
            "lessons": "Persist the winner.",
        },
    )

    consumer_config = Config(workspace=str(workspace), knowledge_config=knowledge, gpu_type="mi355x")
    solution = read_best_solution(
        config=consumer_config,
        kernel=LoopKernel(
            kernel_path=str(kernel),
            kernel_backend="triton",
            kernel_source=source,
            framework="vllm",
            workspace=str(workspace),
        ),
    )

    assert written["written"] is True
    assert solution is not None
    assert solution["solution_slug"] == written["solution"]
    assert solution["strategy"] == "use local tiles"
    assert solution["speedup"] == 2.0
    # The GPU is part of the address: a run on another card resolves elsewhere rather than reading this record and
    # filtering it out afterwards.
    assert written["kernel"].startswith("kernel:forge-loop:local:vllm:")
    assert written["kernel"].endswith(":triton:mi355x")
    assert solution["patch_content"].endswith("@@ -1 +1 @@\n-old\n+new\n")


def test_forge_loop_rejects_invalid_remote_config_before_workspace(monkeypatch, tmp_path):
    workspace = tmp_path / "must-not-be-created"
    monkeypatch.setenv("KNOWLEDGE_STORE_MODE", "remote")
    monkeypatch.delenv("KB_STORE_URL", raising=False)
    monkeypatch.delenv("KB_STORE_TOKEN", raising=False)

    result = CliRunner().invoke(
        main,
        [
            "forge-loop",
            "--kernel",
            "k.py",
            "--driver",
            "d.py",
            "--workspace",
            str(workspace),
        ],
    )

    assert result.exit_code != 0
    assert "KNOWLEDGE_STORE_MODE=remote requires" in result.output
    assert not workspace.exists()
