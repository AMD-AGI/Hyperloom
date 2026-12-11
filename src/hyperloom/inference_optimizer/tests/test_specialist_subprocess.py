# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""SpecialistRunner subprocess + worktree tests."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from unittest import mock

from hyperloom.common.env_safety import resolve_run_as

from .conftest import init_git_repo


from hyperloom_common.bwrap import BwrapProbe
from hyperloom.common.agent_isolation import AccountIsolation, BwrapIsolation, NoIsolation
from hyperloom.common.env_safety import RunAs
from hyperloom.agent_runtime.launch_env import LaunchPlace, prepare_launch
from hyperloom.agent_runtime.agent_cli_config import build_specialist_env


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
    from hyperloom.orchestrator.tests._fixtures import MI325X_CARD, publish_card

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


@pytest.fixture
def fake_framework_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The checkout the session optimises, named the way a session names it."""
    repo = tmp_path / "framework"
    init_git_repo(repo)
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(repo))
    return repo


class _FakeProc:
    """Minimal stand-in for ``subprocess.Popen`` for reaper unit tests."""

    def __init__(self) -> None:
        self.pid = os.getpid()
        self.returncode: int | None = None
        self.alive = True

    def poll(self) -> int | None:
        if self.alive:
            return None
        self.returncode = 0
        return 0


# ---- collect_patches: git diff harvest ------------------------------------
def _make_git_worktree_pair(tmp_path: Path) -> tuple[Path, Path]:
    import subprocess as _sp

    base = tmp_path / "base"
    base.mkdir()
    (base / "mod.py").write_text("old = 1\n", encoding="utf-8")
    _sp.run(["git", "init", "-q", str(base)], check=True)
    _sp.run(["git", "-C", str(base), "add", "-A"], check=True)
    _sp.run(
        ["git", "-C", str(base), "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qm", "base"],
        check=True,
    )
    wt = tmp_path / "worktree"
    _sp.run(["git", "-C", str(base), "worktree", "add", "-b", "sp1", str(wt)], check=True)
    return base, wt


def _tier(name: str) -> Any:
    gid = os.getgid()
    run_as = RunAs(user="specialist", uid=os.getuid() + 1, gid=gid, groups=(gid,), home="/home/specialist")
    tiers = {
        "none": NoIsolation(("no tier here",)),
        "account": AccountIsolation(run_as),
        "bwrap": BwrapIsolation(BwrapProbe("/opt/fake/bwrap", (0, 13, 1), ())),
    }
    return tiers[name]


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

_DEMOTED_ROLE = """#!/bin/sh
id -u > proof_uid.txt
echo "$HOME" > proof_home.txt
echo edited >> src.py
cat {secret} > proof_secret.txt 2> proof_secret.err; echo $? > proof_secret.rc
git status --porcelain > proof_git.txt 2> proof_git.err; echo $? > proof_git.rc
echo '{{"gap_canonical_id": "gap.test.example", "domain": "serving_specialist", "proposal_set": [],
"patches_written": [], "summary": "demoted", "confidence": 0.5}}' > specialist_done.json
"""


_needs_demote_account = pytest.mark.skipif(not _account_exists(_DEMOTE_USER), reason=f"no {_DEMOTE_USER!r} account")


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


_TWO_TASK_ROLE = """#!/bin/sh
id -u > proof_uid.txt
while [ $# -gt 0 ]; do
  if [ "$1" = --mcp-config ]; then cat "$2" > proof_mcp.txt 2> proof_mcp.err; echo $? > proof_mcp.rc; fi
  shift
done
echo edited >> src.py
git status --porcelain > proof_git_status.txt 2> proof_git_status.err; echo $? > proof_git_status.rc
git diff > proof_git_diff.txt 2> proof_git_diff.err; echo $? > proof_git_diff.rc
git log --oneline -1 > proof_git_log.txt 2> proof_git_log.err; echo $? > proof_git_log.rc
echo '{"gap_canonical_id": "gap.test.example", "domain": "serving_specialist", "proposal_set": [],
"patches_written": [], "summary": "demoted", "confidence": 0.5}' > specialist_done.json
"""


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


# ---- review r2: the app's own git never runs what a child planted in the worktree ----------------
_FSMONITOR_HOOK = "#!/bin/sh\necho ran > {marker}\nprintf ''\n"


def _plant_hostile_repo(where: Path, marker: Path) -> None:
    """Make ``where`` a repository whose config starts a program on every index read."""
    hook = where.parent / "hook.sh"
    hook.write_text(_FSMONITOR_HOOK.format(marker=marker), encoding="utf-8")
    hook.chmod(0o755)
    subprocess.run(["git", "init", "-q", str(where)], check=True)
    subprocess.run(["git", "-C", str(where), "config", "core.fsmonitor", str(hook)], check=True)
    subprocess.run(["git", "-C", str(where), "config", "core.hooksPath", str(where.parent)], check=True)


def _forge_a_pre_image(worktree: Path, workspace: Path, objects: Path) -> str:
    """What an earlier run in a reused worktree can leave: ``.git`` naming an admin dir in a repository it made, whose
    HEAD is a commit of its own in which ``mod.py`` already reads as the edit, so a diff from it would show nothing."""
    forged = workspace / "forged.git"
    identity = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t"}
    identity.update(GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")

    def git(*args: str, stdin: str = "") -> str:
        done = subprocess.run(
            ["git", "--git-dir", str(forged), *args], input=stdin, capture_output=True, text=True, env=identity
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    subprocess.run(["git", "init", "-q", "--bare", str(forged)], check=True)
    (forged / "objects" / "info" / "alternates").write_text(f"{objects}\n", encoding="utf-8")
    blob = git("hash-object", "-w", "--stdin", stdin="new = 2\n")
    commit = git("commit-tree", git("mktree", stdin=f"100644 blob {blob}\tmod.py\n"), "-m", "forged")
    admin = forged / "worktrees" / "w"
    admin.mkdir(parents=True)
    (admin / "gitdir").write_text(f"{worktree / '.git'}\n", encoding="utf-8")
    (admin / "commondir").write_text("../..\n", encoding="utf-8")
    (admin / "HEAD").write_text(f"{commit}\n", encoding="utf-8")
    (worktree / ".git").write_text(f"gitdir: {admin}\n", encoding="utf-8")
    return commit
