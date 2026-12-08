# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Session_dir layout regression tests (per-model/ts default)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pytest

from hyperloom.inference_optimizer.session import paths
from hyperloom.inference_optimizer.session.manifest import (
    SCHEMA_VERSION,
    build_session_id,
    load_manifest,
    write_manifest,
)
from hyperloom.inference_optimizer.protocol.intent import Intent, IntentType
from hyperloom.orchestrator.policy.denial import PolicyDenied
from hyperloom.orchestrator.policy.gate import PolicyGate
from hyperloom.orchestrator.bus.resource_lock import (
    SqliteLeaseBackend,
)
from hyperloom.orchestrator.loop.sub_agent_runner import SubAgentRunner
from hyperloom.orchestrator.state.round_store import RoundStore
from hyperloom.orchestrator.state.task_registry import TaskRegistry, TaskSpec
from hyperloom.inference_optimizer.session.session_paths import (
    agent_prompt_snapshot,
    manifest_path,
    patches_dir,
    runs_dir,
)
from hyperloom.orchestrator.bus.storage.connection import SqliteConnection


def test_session_dir_default_follows_the_host(monkeypatch, tmp_path):
    """/workspace is a container convention, absent on bare metal off root."""
    import os as _os

    monkeypatch.delenv(paths.ENV_USER_DATA_PATH, raising=False)

    monkeypatch.setattr(_os, "access", lambda _p, _m: True)
    assert paths.session_dir() == Path("/workspace/hyperloom")

    monkeypatch.setattr(_os, "access", lambda _p, _m: False)
    monkeypatch.chdir(tmp_path)
    assert paths.session_dir() == tmp_path / "session"


def test_session_dir_user_data_path_overrides_default(tmp_path, monkeypatch):
    """USER_DATA_PATH overrides the /workspace/hyperloom default."""
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path / "ud"))
    assert paths.session_dir() == tmp_path / "ud"


def test_make_session_dir_creates_full_skeleton(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    sd = paths.make_session_dir()
    # No model_name -> session_dir == workspace_root.
    assert sd == tmp_path
    for sub in paths._SESSION_SKELETON:
        assert (sd / sub).is_dir(), f"missing per-session skeleton subdir: {sub}"
    for sub in paths._WORKSPACE_SKELETON:
        assert (paths.workspace_root() / sub).is_dir(), f"missing workspace skeleton subdir: {sub}"
    # Re-running must be idempotent.
    sd2 = paths.make_session_dir()
    assert sd2 == sd


def test_workspace_root_returns_user_data_path(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    assert paths.workspace_root() == tmp_path


def test_workspace_root_independent_of_session_pin(tmp_path, monkeypatch):
    """workspace_root() never consults the session pin (runtime/ etc. are workspace-scoped)."""
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    monkeypatch.setenv(paths.ENV_CURRENT_SESSION_DIR, str(tmp_path / "x/y/z"))
    assert paths.workspace_root() == tmp_path


def test_relative_user_data_path_resolves_identically_from_every_cwd(tmp_path, monkeypatch):
    """A relative $USER_DATA_PATH must not follow each subprocess's cwd.

    Absolutising on read is not enough — every process would re-expand the
    relative value against its own cwd — so the CLI rewrites the env var itself.
    """
    from hyperloom.inference_optimizer import cli

    (tmp_path / "nested").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, "relws")
    with pytest.raises(SystemExit):
        cli.main([])  # no subcommand; the boundary normalises before parsing
    ws = paths.workspace_root()
    assert ws == Path.cwd() / "relws"
    sd = paths.make_session_dir(model_name="DeepSeek-R1-0528")

    monkeypatch.chdir(tmp_path / "nested")
    assert paths.workspace_root() == ws
    assert paths.session_dir() == sd


def test_make_session_dir_per_model_ts_layout(tmp_path, monkeypatch):
    """Default: per-model/per-launch subdir + pin propagation."""
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    sd = paths.make_session_dir(model_name="/path/models/DeepSeek-R1-0528")
    # Layout: <ws>/DeepSeek-R1-0528/<UTC ts>-<rand8>/
    assert sd.parent.parent == tmp_path
    assert sd.parent.name == "DeepSeek-R1-0528"
    # Name shape: YYYYMMDDTHHMMSSZ-<8 hex>
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", sd.name), sd.name
    import os as _os

    assert _os.environ[paths.ENV_CURRENT_SESSION_DIR] == str(sd)
    assert paths.session_dir() == sd
    for sub in paths._SESSION_SKELETON:
        assert (sd / sub).is_dir()
    # Workspace skeleton landed under ws, not under sd.
    for sub in paths._WORKSPACE_SKELETON:
        assert (tmp_path / sub).is_dir()
        assert not (sd / sub).exists()


def test_make_session_dir_same_second_launches_get_distinct_dirs(tmp_path, monkeypatch):
    """Two launches of one model inside the same UTC second must not share a dir.

    ``session_dir.name`` is also the de-facto session id (KB fact writes,
    per-session sinks), so a shared dir merges two runs' identity as well.
    """
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    monkeypatch.setattr(paths, "utc_now_compact", lambda: "20260814T073026Z")
    first = paths.make_session_dir(model_name="DeepSeek-R1-0528")
    second = paths.make_session_dir(model_name="DeepSeek-R1-0528")
    assert first != second
    assert first.name[:16] == second.name[:16] == "20260814T073026Z"


def test_make_session_dir_sanitises_model_basename(tmp_path, monkeypatch):
    """HF ids, absolute paths, and unsafe chars all reduce to a filename-safe basename."""
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    sd = paths.make_session_dir(model_name="meta-llama/Llama-3.1-70B-Instruct")
    assert sd.parent.name == "Llama-3.1-70B-Instruct"


def test_make_session_dir_accepts_path_object(tmp_path, monkeypatch):
    """The helper must accept any os.PathLike (args.model is a Path in the CLI), not just str."""
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    sd = paths.make_session_dir(
        model_name=Path("/path/models/DeepSeek-R1-0528"),
    )
    assert sd.parent.name == "DeepSeek-R1-0528"


def test_make_session_dir_overwrites_stale_pin(tmp_path, monkeypatch):
    """A subsequent make_session_dir() overwrites the pin (no cross-test pollution)."""
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    sd1 = paths.make_session_dir(model_name="A")
    sd2 = paths.make_session_dir(model_name="B")
    assert sd1 != sd2
    import os as _os

    assert _os.environ[paths.ENV_CURRENT_SESSION_DIR] == str(sd2)
    assert paths.session_dir() == sd2


def test_runtime_dir_is_workspace_shared(tmp_path, monkeypatch):
    """runtime/ lives under workspace_root, not the per-session subdir."""
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    assert paths.runtime_dir() == tmp_path / "runtime"


def test_write_manifest_writes_v1_schema(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    sd = paths.make_session_dir()
    m = write_manifest(sd, args=None, session_id="explicit-id-123")
    assert m["schema_version"] == SCHEMA_VERSION
    assert m["session_id"] == "explicit-id-123"
    on_disk = json.loads(manifest_path(sd).read_text())
    assert on_disk == m


# manifest "dependencies" block records each upstream's SHA/remote.
def test_manifest_records_dependencies_block_empty_when_envs_unset(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    monkeypatch.delenv("INFERENCEX_PATH", raising=False)
    sd = paths.make_session_dir()
    m = write_manifest(sd, args=None, session_id="empty-deps")
    deps = m["dependencies"]
    assert set(deps.keys()) == {"inferencex"}
    for sub in deps.values():
        assert sub == {"path": "", "commit": "", "remote": ""}


def test_manifest_records_dependencies_block_picks_up_git_metadata(
    tmp_path,
    monkeypatch,
):
    """Plant a fake git checkout and confirm we capture its SHA and origin URL."""
    import subprocess

    def _init_repo(path, remote_url, file_contents):
        path.mkdir(parents=True)
        (path / "stub.txt").write_text(file_contents, encoding="utf-8")
        for cmd in (
            ["git", "init", "-q"],
            ["git", "config", "user.email", "ci@hyperloom.test"],
            ["git", "config", "user.name", "ci"],
            ["git", "config", "commit.gpgsign", "false"],
            ["git", "add", "."],
            ["git", "commit", "-q", "-m", "init"],
            ["git", "remote", "add", "origin", remote_url],
        ):
            subprocess.run(cmd, cwd=path, check=True, capture_output=True)

    fake_infx = tmp_path / "InferenceX"
    _init_repo(fake_infx, "https://example.test/InferenceX.git", "i")

    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path / "user_data"))
    monkeypatch.setenv("INFERENCEX_PATH", str(fake_infx))

    sd = paths.make_session_dir()
    m = write_manifest(sd, args=None, session_id="full-deps")

    deps = m["dependencies"]
    assert deps["inferencex"]["path"] == str(fake_infx)
    assert deps["inferencex"]["remote"] == "https://example.test/InferenceX.git"
    assert deps["inferencex"]["commit"], "expected non-empty inferencex SHA"


def test_manifest_dependencies_block_is_fail_soft_on_non_repo_paths(
    tmp_path,
    monkeypatch,
):
    """Path exists but isn't a git checkout -> path is recorded, sha/remote stay empty."""
    not_a_repo = tmp_path / "plain_dir"
    not_a_repo.mkdir()
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path / "user_data"))
    monkeypatch.setenv("INFERENCEX_PATH", str(not_a_repo))

    sd = paths.make_session_dir()
    m = write_manifest(sd, args=None, session_id="non-repo-deps")
    assert m["dependencies"]["inferencex"] == {
        "path": str(not_a_repo),
        "commit": "",
        "remote": "",
    }


def test_manifest_pod_local_dependency_warning_matches_default_policy(
    tmp_path,
    monkeypatch,
    caplog,
):
    from hyperloom.inference_optimizer.session import manifest

    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path / "user_data"))
    monkeypatch.setenv("INFERENCEX_PATH", "/workspace/hyperloom_runtime_smoke/InferenceX")

    with caplog.at_level(logging.WARNING, logger="hyperloom.inference_optimizer.session.manifest"):
        manifest._describe_dep("INFERENCEX_PATH")

    messages = [r.message for r in caplog.records if "INFERENCEX_PATH" in r.message]
    assert messages
    assert "defaults open-source dependencies to the repo-local cache" in messages[0]
    assert "point INFERENCEX_PATH back" not in messages[0]


def test_build_session_id_includes_uuid_and_model(monkeypatch):
    sid = build_session_id("Qwen3-8B")
    assert sid.startswith("Qwen3-8B_")
    # Suffix is <UTC compact ts>_<8 hex chars>.
    parts = sid.split("_")
    assert len(parts[-1]) == 8 and all(c in "0123456789abcdef" for c in parts[-1])


def test_load_manifest_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "no-such-session")


def test_runs_dir_layout(tmp_path):
    p = runs_dir(tmp_path, "baseline", "task-abcdef01")
    assert p == tmp_path / "runs" / "baseline" / "task-abcdef01"


def test_runs_dir_rejects_unknown_action(tmp_path):
    with pytest.raises(ValueError):
        runs_dir(tmp_path, "this_is_not_an_action", "x")


def test_patches_path(tmp_path):
    assert patches_dir(tmp_path, "k001") == tmp_path / "patches" / "k001"


def test_agent_prompt_snapshot_path(tmp_path):
    assert agent_prompt_snapshot(tmp_path, "orchestration", macro_cycle=0) == (
        tmp_path / "agents" / "orchestration" / "system_prompt.c0.snapshot.md"
    )


async def _run_one_task(tmp_path, monkeypatch, kind: str, idempotency_key: str):
    """Run one ``kind`` task in a fresh session; return the session, the task, its result and what its ctx carried."""
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path))
    sd = paths.make_session_dir()
    db = SqliteConnection(tmp_path / "x.db")
    locks = SqliteLeaseBackend(db)
    tasks = TaskRegistry(db)
    captured: dict = {}

    async def runner(ctx) -> dict:
        captured["workspace"] = ctx.extra.get("workspace")
        captured["session_dir"] = ctx.extra.get("session_dir")
        return {"status": "succeeded"}

    sub = SubAgentRunner(locks, tasks, RoundStore(db), session_dir=sd)
    sub.register_executor(kind, runner)
    task, _ = await tasks.create_or_return_existing(
        TaskSpec(
            kind=kind,
            params={},
            idempotency_key=idempotency_key,
        ),
    )
    res = await sub.run_task(task)
    db.close()
    return sd, task, res, captured


@pytest.mark.asyncio
async def test_sub_agent_runner_premkdirs_workspace(tmp_path, monkeypatch):
    sd, task, res, captured = await _run_one_task(tmp_path, monkeypatch, "baseline", "ws-test-1")
    assert res.state == "succeeded"
    assert captured["workspace"] == str(sd / "runs" / "baseline" / task.task_id)
    assert (sd / "runs" / "baseline" / task.task_id).is_dir()
    assert captured["session_dir"] == str(sd)


@pytest.mark.asyncio
async def test_sub_agent_runner_skips_unknown_action(tmp_path, monkeypatch):
    """`target_analysis` is not in _RUNS_ACTIONS — runner shouldn't fabricate a path."""
    sd, _task, _res, captured = await _run_one_task(tmp_path, monkeypatch, "target_analysis", "target-analysis-test-1")
    # target_analysis has no runs/ subtree — workspace stays unset.
    assert captured["workspace"] is None
    assert captured["session_dir"] == str(sd)


def _gate(tmp_path: Path) -> PolicyGate:
    return PolicyGate(session_dir=tmp_path)


def test_policy_path_inside_session_dir_passes(tmp_path):
    gate = _gate(tmp_path)
    intent = Intent(
        type=IntentType.REQUEST,
        payload={
            "target_agent": "kernel_agent",
            "kind": "integrate",
            "params": {"patch_path": str(tmp_path / "runs" / "kernel" / "k001.patch")},
        },
    )
    gate.validate_intent("orchestration", intent)


def test_policy_path_outside_session_dir_denied(tmp_path):
    gate = _gate(tmp_path)
    intent = Intent(
        type=IntentType.REQUEST,
        payload={
            "target_agent": "kernel_agent",
            "kind": "integrate",
            "params": {"patch_path": "/tmp/k001.patch"},
        },
    )
    with pytest.raises(PolicyDenied) as exc:
        gate.validate_intent("orchestration", intent)
    assert exc.value.rule == "path_outside_session_dir"


def test_policy_source_like_fields_are_exempt_from_path_checks(tmp_path):
    """``source_file`` and ``framework_source_root`` name framework source.

    That source lives outside the session directory by construction, and where a
    patch may land is decided by the integration step that applies it, so the
    gate carries no scope test for these fields.
    """
    gate = _gate(tmp_path)
    intent = Intent(
        type=IntentType.REQUEST,
        payload={
            "target_agent": "kernel_agent",
            "kind": "integrate",
            "params": {
                "kernel_id": "k1",
                "source_file": "/sgl-workspace/aiter/csrc/attn.cu",
                "framework_source_root": "/sgl-workspace/aiter",
            },
        },
    )
    gate.validate_intent("orchestration", intent)
