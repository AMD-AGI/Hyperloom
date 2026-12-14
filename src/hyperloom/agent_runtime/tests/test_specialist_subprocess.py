# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A specialist's launch: the environment it is given, and the files and worktrees it prepares, which a planted link
or a forged gitfile cannot redirect."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from unittest import mock

from hyperloom.common.env_safety import resolve_run_as
from hyperloom.common.isolation.agent_isolation import AccountIsolation
from hyperloom.agent_runtime.launch_env import LaunchPlace, prepare_launch
from hyperloom.agent_runtime.agent_cli_config import build_specialist_env


def init_git_repo(path: Path) -> None:
    """Initialise a minimal git repo with one commit under ``path``."""
    path.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["GIT_AUTHOR_NAME"] = env["GIT_COMMITTER_NAME"] = "Hyperloom Test"
    env["GIT_AUTHOR_EMAIL"] = env["GIT_COMMITTER_EMAIL"] = "hyperloom@test.local"
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True, env=env)
    (path / "src.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(path), "commit", "-m", "init"], check=True, capture_output=True, env=env)


def test_a_specialist_s_rebench_resolves_the_session_s_baseline_from_its_environment(monkeypatch):
    """The rebench helper a GPU specialist runs renders the session's framework from the env the specialist gets."""
    from hyperloom.rounds.workload.workload_envs import default_baseline_config

    monkeypatch.setenv("FRAMEWORK", "vllm")
    monkeypatch.delenv("INFERENCE_OPTIMIZER_BENCHMARK_CONFIG", raising=False)
    specialist = build_specialist_env()

    with mock.patch.dict(os.environ, specialist, clear=True):
        assert default_baseline_config().name == "baseline_vllm.yaml"


def test_build_specialist_env_inherits_provider_secrets_by_default(monkeypatch):
    monkeypatch.delenv("HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-api-value")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Ocp-Apim-Subscription-Key: anthropic-api-value")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "aws-access-key-value")
    monkeypatch.setenv("GITHUB_TOKEN", "github-token-value")
    monkeypatch.setenv("KB_SERVICE_TOKEN", "kb-token-value")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", "/tmp/session")
    monkeypatch.setenv("LD_PRELOAD", "/tmp/evil.so")
    monkeypatch.setenv("PATH", "/usr/bin")
    env = build_specialist_env()
    assert env["PATH"] == "/usr/bin"
    assert env["ANTHROPIC_API_KEY"] == "anthropic-api-value"
    assert env["ANTHROPIC_CUSTOM_HEADERS"] == "Ocp-Apim-Subscription-Key: anthropic-api-value"
    assert env["AWS_ACCESS_KEY_ID"] == "aws-access-key-value"
    assert "GITHUB_TOKEN" not in env
    assert "KB_SERVICE_TOKEN" not in env
    assert "INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR" not in env
    assert "LD_PRELOAD" not in env


def test_build_specialist_env_forwards_hub_settings_but_not_the_hub_token(monkeypatch):
    hub = {
        "HF_ENDPOINT": "https://hf-mirror.example",
        "HF_HOME": "/shared/hf",
        "HF_HUB_CACHE": "/shared/hf/hub",
        "HF_HUB_OFFLINE": "1",
    }
    for name, value in hub.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HF_TOKEN", "hf-token-value")
    env = build_specialist_env()
    assert {name: env.get(name) for name in hub} == hub
    assert "HF_TOKEN" not in env


def test_build_specialist_env_forwards_a_proxy_the_host_sets_only_in_lower_case(monkeypatch):
    for name in ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("https_proxy", "http://proxy.example:3128")
    monkeypatch.setenv("no_proxy", "localhost")
    env = build_specialist_env()
    assert (env.get("https_proxy"), env.get("no_proxy")) == ("http://proxy.example:3128", "localhost")
    assert "HTTPS_PROXY" not in env


def test_build_specialist_env_forwards_the_session_card(monkeypatch):
    from hyperloom_common import gpu_card
    from hyperloom.tests.session_fixtures import MI325X_CARD, publish_card

    publish_card(monkeypatch, MI325X_CARD)
    assert gpu_card.session_card(build_specialist_env()) == MI325X_CARD


def test_build_specialist_env_forwards_the_claude_config_dir(monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/tmp/claude-config")
    assert build_specialist_env()["CLAUDE_CONFIG_DIR"] == "/tmp/claude-config"


def test_build_specialist_env_forwards_the_prompt_cache_ttl(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_PROMPT_CACHE_TTL", "1h")
    monkeypatch.setenv("CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL", "5m")
    env = build_specialist_env()
    assert (env["CLAUDE_CODE_PROMPT_CACHE_TTL"], env["CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL"]) == ("1h", "5m")


def test_build_specialist_env_forwards_oauth_token_without_mirroring_it(monkeypatch):
    """A subscription-only parent must hand the token down untouched."""
    oauth_env = "_".join(("CLAUDE", "CODE", "OAUTH", "TOKEN"))
    monkeypatch.delenv("HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv(oauth_env, "sk-ant-oat01-fake")
    env = build_specialist_env()
    assert env[oauth_env] == "sk-ant-oat01-fake"
    assert "ANTHROPIC_API_KEY" not in env
    assert "ANTHROPIC_AUTH_TOKEN" not in env


def test_build_specialist_env_secret_inheritance_can_be_disabled(monkeypatch):
    monkeypatch.setenv("HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV", "0")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-api-value")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Ocp-Apim-Subscription-Key: anthropic-api-value")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "aws-access-key-value")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret-value")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("GITHUB_TOKEN", "github-token-value")
    env = build_specialist_env()
    assert "ANTHROPIC_API_KEY" not in env
    assert "ANTHROPIC_CUSTOM_HEADERS" not in env
    assert "AWS_ACCESS_KEY_ID" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "AWS_REGION" in env
    assert "GITHUB_TOKEN" not in env


_DEMOTE_USER = "nobody"


def prepare_demote(run_as, workspace, worktree, env, private_files):
    """The account tier's share of one launch, as the dispatcher prepares it; returns its ``Popen`` kwargs."""
    place = LaunchPlace(workspace, worktree, tuple(private_files))
    return prepare_launch(AccountIsolation(run_as), place, ["specialist"], env).popen_kwargs


@pytest.fixture
def restore_umask():
    """Naming a specialist user sets the app's umask; do not leak that into other tests."""
    saved = os.umask(0o022)
    yield
    os.umask(saved)


def _account_exists(name: str) -> bool:
    import pwd

    try:
        pwd.getpwnam(name)
    except KeyError:
        return False
    return True


_demote_skip = pytest.mark.skipif(
    os.geteuid() != 0 or not _account_exists(_DEMOTE_USER),
    reason=f"demoting needs root and an existing {_DEMOTE_USER!r} account; the test creates no users",
)


def test_the_codex_config_is_not_written_through_a_planted_link(tmp_path: Path):
    from hyperloom.agent_runtime.agent_cli_config import write_private_codex_config

    home = tmp_path / ".codex"
    home.mkdir()
    victim = tmp_path / "victim"
    victim.write_text("keep", encoding="utf-8")
    (home / "config.toml.tmp").symlink_to(victim)
    write_private_codex_config(codex_home=home, developer_instructions="d", mcp_lines=[])
    assert victim.read_text(encoding="utf-8") == "keep"
    assert "developer_instructions" in (home / "config.toml").read_text(encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(elsewhere)
    with pytest.raises(OSError):
        write_private_codex_config(codex_home=linked, developer_instructions="d", mcp_lines=[])


def test_the_capability_mask_names_what_is_missing():
    from hyperloom.common.env_safety import missing_capabilities

    assert missing_capabilities(0xFFFFFFFFFF) == []
    assert missing_capabilities(0xFFFFFFFFFF & ~(1 << 5)) == ["CAP_KILL"]
    assert missing_capabilities(0) == ["CAP_KILL", "CAP_SETGID", "CAP_SETUID"]


def test_a_forged_gitfile_is_refused_not_shared(tmp_path: Path):
    from hyperloom.common.env_safety import RunAs

    run_as = RunAs(user="u", uid=1, gid=1, groups=(1,), home="/h")
    target = tmp_path / "private"
    target.mkdir()
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {target}\n", encoding="utf-8")
    with pytest.raises(OSError):
        run_as.share_worktree_git(wt)
    (target / "gitdir").write_text(str(wt / ".git"), encoding="utf-8")  # points back, but is not under worktrees/
    with pytest.raises(OSError):
        run_as.share_worktree_git(wt)


@_demote_skip
def test_a_worktree_made_under_umask_007_is_readable_to_git_once_prepared(tmp_path, restore_umask):
    import shutil
    import tempfile

    base = Path(tempfile.mkdtemp(prefix="d16c."))
    try:
        base.chmod(0o755)
        repo = base / "framework"
        init_git_repo(repo)
        os.umask(0o007)
        worktree = base / "ws" / "worktree"
        worktree.parent.mkdir(parents=True)
        worktree.parent.chmod(0o755)
        # The shape the review reproduced: the app's own git, under its own umask, makes the worktree.
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b", "sp", str(worktree)], check=True)
        assert (worktree / ".git").stat().st_mode & 0o004 == 0
        run_as = resolve_run_as(_DEMOTE_USER)
        kwargs = prepare_demote(run_as, worktree.parent, worktree, {}, ())
        for args in (["status", "--porcelain"], ["diff"]):
            done = subprocess.run(
                ["git", *args],
                cwd=worktree,
                capture_output=True,
                text=True,
                check=False,
                env={
                    "PATH": os.environ["PATH"],
                    "HOME": run_as.home,
                    "GIT_CONFIG_COUNT": "1",
                    "GIT_CONFIG_KEY_0": "safe.directory",
                    "GIT_CONFIG_VALUE_0": str(worktree),
                },
                **kwargs,
            )
            assert done.returncode == 0, (args, done.stderr)
        # Read-only: the child cannot write the admin dir it was shown.
        admin = Path((worktree / ".git").read_text(encoding="utf-8").split(":", 1)[1].strip())
        # ... nor rename or add siblings in the directory above it.
        for move in (f"mv {admin} {admin}.moved", f"touch {admin.parent}/planted"):
            blocked = subprocess.run(["/bin/sh", "-c", move], capture_output=True, check=False, **kwargs)
            assert blocked.returncode != 0, move
        for victim in (admin / "planted", admin / "HEAD"):
            blocked = subprocess.run(
                ["/bin/sh", "-c", f"echo x >> {victim}"], capture_output=True, check=False, **kwargs
            )
            assert blocked.returncode != 0, victim
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_dsh_profiles_are_not_removed_through_a_linked_home(tmp_path):
    from hyperloom.agent_runtime import dsh_launch

    victim_dir = tmp_path / "elsewhere"
    (victim_dir / "profiles").mkdir(parents=True)
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / ".dsh").symlink_to(victim_dir)
    dsh_launch.remove_dsh_profiles(tmp_path / "ws")
    assert (victim_dir / "profiles").is_dir()
