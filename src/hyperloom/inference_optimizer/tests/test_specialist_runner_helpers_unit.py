# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Coverage for SpecialistRunner pure helpers + workspace file protocol:
failure classification, empty-done synthesis, redaction, path resolution, and
the prompt/transcript/heartbeat/done writers."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from hyperloom.inference_optimizer.trace.agent_trace import AgentTrace
from hyperloom.orchestrator.loop.sub_agent_runner import RunnerContext
from hyperloom.orchestrator.specialists import patch_claims, workspace_files
from hyperloom.orchestrator.specialists import runner as sr
from hyperloom.orchestrator.specialists import worktrees
from hyperloom.orchestrator.specialists.failure_class import SpecialistFailureType, classify_specialist_failure
from hyperloom.orchestrator.specialists.runner import (
    SpecialistRunner,
    build_empty_specialist_done,
)
from hyperloom.orchestrator.specialists.subprocess_types import SpecialistSubprocessResult
from hyperloom.orchestrator.state.task_registry import Task

from .conftest import init_git_repo, make_fake_claude


def _runner(**over):
    kwargs = dict(subprocess_config=sr.SpecialistSubprocessConfig())
    kwargs.update(over)
    return SpecialistRunner(**kwargs)


def _checkout(path, *files):
    """A git checkout tracking ``files``."""
    import subprocess

    subprocess.run(["git", "init", "-q", str(path)], check=True)
    for rel in files:
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(path), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base"], check=True
    )
    return path


def test_safe_redact():
    line = "export ANTHROPIC_API_KEY=redact_me and GITHUB_TOKEN=redact_me_too"
    out = workspace_files._safe_redact(line)
    assert "ANTHROPIC_API_KEY=[REDACTED]" in out
    assert "GITHUB_TOKEN=[REDACTED]" in out
    assert "redact_me" not in out
    assert "redact_me_too" not in out
    assert "[REDACTED]]" not in out
    assert workspace_files._safe_redact("plain line") == "plain line"


def test_safe_redact_headers():
    line = "Authorization: Bearer redactable-header-value"
    out = workspace_files._safe_redact(line)
    assert "Authorization: Bearer [REDACTED]" in out
    assert "redactable-header-value" not in out


def test_safe_redact_bare_gateway_token_shapes():
    """ak-/pk- shaped tokens are masked even without their env-var name."""
    line = "curl --header x ak-abc123def456 and pk-lf-98765 and sk-zyx987"
    out = workspace_files._safe_redact(line)
    assert "ak-abc123def456" not in out
    assert "pk-lf-98765" not in out
    assert "sk-zyx987" not in out
    assert out.count("[REDACTED]") == 3


def test_safe_redact_aws_and_custom_headers():
    line = (
        "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY "
        "AWS_SESSION_TOKEN=FwoGZXIvYXdzEHsaDNEXAMPLETOKEN "
        "ANTHROPIC_CUSTOM_HEADERS=Ocp-Apim-Subscription-Key: deadbeefsecret"
    )
    out = workspace_files._safe_redact(line)
    assert "wJalrXUtnFEMI" not in out
    assert "FwoGZXIvYXdzEHsaDNEXAMPLETOKEN" not in out
    assert "deadbeefsecret" not in out
    assert "[REDACTED]" in out


@pytest.mark.asyncio
async def test_a_dispatch_tag_beyond_the_primary_domain_adds_that_domains_focus(tmp_path):
    task = Task(
        task_id="t1",
        kind="specialist",
        state="queued",
        params={
            "domain": "research_scout_specialist",
            "tags": ["research_scout_specialist", "static_recon_specialist"],
            "mode": "research",
        },
        idempotency_key="t1",
        requires_lanes=tuple(),
    )
    prep = await _runner(session_dir=tmp_path)._prepare(RunnerContext(task=task, lease=None, extra={}))
    assert prep.system_prompt.count("### Domain focus — research_scout_specialist") == 1
    assert "### Domain focus — static_recon_specialist" in prep.system_prompt


@pytest.mark.asyncio
async def test_a_dispatch_warmed_with_pinned_args_tells_the_specialist_in_its_mandate(tmp_path):
    task = Task(
        task_id="t1",
        kind="specialist",
        state="queued",
        params={
            "domain": "serving_specialist",
            "gap_canonical_id": "gap.x",
            "framework": "sglang",
            "operator_pinned_args": "--max-model-len 131072 --enable-prefix-caching",
            "operator_pinned_unset": "--max-num-seqs",
        },
        idempotency_key="t1",
        requires_lanes=tuple(),
    )
    prep = await _runner(session_dir=tmp_path)._prepare(RunnerContext(task=task, lease=None, extra={}))
    assert "- operator_pinned_args: --max-model-len 131072 --enable-prefix-caching" in prep.user_prompt
    assert "- operator_pinned_unset: --max-num-seqs" in prep.user_prompt


def test_classify_succeeded():
    assert classify_specialist_failure("succeeded", "") == (SpecialistFailureType.NONE, False)


def test_classify_stale_variants():
    assert classify_specialist_failure("stale", "request timeout")[0] == SpecialistFailureType.TIMEOUT
    assert classify_specialist_failure("stale", "stale_heartbeat 200s")[0] == SpecialistFailureType.STALE_HEARTBEAT
    ftype, retry = classify_specialist_failure("stale", "subprocess_error")
    assert ftype == SpecialistFailureType.CRASH and retry is True


def test_classify_empty_synthesised():
    assert classify_specialist_failure("empty_synthesised", "unknown_domain")[0] == SpecialistFailureType.CONFIG
    assert classify_specialist_failure("empty_synthesised", "no_workspace")[0] == SpecialistFailureType.CONFIG
    assert classify_specialist_failure("empty_synthesised", "ran out")[0] == SpecialistFailureType.NO_OUTPUT


def test_classify_unknown():
    assert classify_specialist_failure("weird_status", "")[0] == SpecialistFailureType.UNKNOWN


def test_build_empty_specialist_done():
    out = build_empty_specialist_done(gap_canonical_id="g1", domain="kernel_agent", reason="no idea", confidence=2.0)
    assert out["gap_canonical_id"] == "g1"
    assert out["domain"] == "kernel_agent"
    assert out["proposal_set"] == []
    assert out["confidence"] == 1.0
    assert out["summary"] == "no idea"


def test_path_helpers_with_workspace(tmp_path):
    assert workspace_files.transcript_path(tmp_path).name == "transcript.jsonl"
    assert workspace_files.heartbeat_path(tmp_path).name == "heartbeat.json"
    assert workspace_files.done_path(tmp_path).name == "specialist_done.json"


def test_resolve_workspace_from_extra(tmp_path):
    r = _runner()
    ws = tmp_path / "explicit"
    ctx = SimpleNamespace(extra={"workspace": str(ws)}, task=SimpleNamespace(task_id="t1"))
    out = r._resolve_workspace(ctx)
    assert out == ws and out.exists()


def test_resolve_workspace_no_session_dir():
    r = _runner()
    ctx = SimpleNamespace(extra={}, task=SimpleNamespace(task_id="t1"))
    assert r._resolve_workspace(ctx) is None


def test_resolve_workspace_session_dir(tmp_path):
    r = _runner(session_dir=tmp_path)
    ctx = SimpleNamespace(extra=None, task=SimpleNamespace(task_id="task-9"))
    out = r._resolve_workspace(ctx)
    assert out is not None and out.exists()
    assert "task-9" in str(out)


def test_write_helpers_noop_none_workspace():
    workspace_files.append_transcript(None, 0, {"k": "v"})
    workspace_files.write_heartbeat(None, turn=0, status="x")
    workspace_files.write_specialist_done(None, {"a": 1})


def test_append_transcript(tmp_path):
    workspace_files.append_transcript(tmp_path, 1, {"event": "turn"})
    workspace_files.append_transcript(tmp_path, 2, {"event": "turn2"})
    lines = (tmp_path / "transcript.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["turn"] == 1


def test_append_transcript_redacts_nested_metadata(tmp_path):
    workspace_files.append_transcript(
        tmp_path,
        1,
        {
            "metadata": {
                "prompt": "OPENAI_API_KEY=redact_me",
                "headers": ["Authorization: Bearer redactable-header-value"],
            }
        },
    )

    text = (tmp_path / "transcript.jsonl").read_text(encoding="utf-8")
    assert "redact_me" not in text
    assert "redactable-header-value" not in text
    assert "[REDACTED]" in text


def test_write_heartbeat(tmp_path):
    workspace_files.write_heartbeat(tmp_path, turn=3, status="working")
    payload = json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))
    assert payload["turn"] == 3 and payload["status"] == "working"


def test_write_specialist_done(tmp_path):
    workspace_files.write_specialist_done(tmp_path, {"proposal_set": []})
    payload = json.loads((tmp_path / "specialist_done.json").read_text(encoding="utf-8"))
    assert payload["proposal_set"] == [] and "ts" in payload


def test_write_specialist_done_scrubs_credentials(tmp_path):
    reason = "clone failed: Authorization: Bearer abcdefgh12345678 ghp_abcdef123456"
    workspace_files.write_specialist_done(tmp_path, {"reason": reason, "n": 2})
    text = (tmp_path / "specialist_done.json").read_text(encoding="utf-8")
    assert "abcdefgh12345678" not in text and "ghp_abcdef123456" not in text
    assert json.loads(text)["n"] == 2


def test_write_specialist_done_atomic_leaves_no_tmp(tmp_path):
    # Final write goes through temp + os.replace; no .tmp residue, valid JSON.
    workspace_files.write_specialist_done(tmp_path, {"proposal_set": []})
    assert not list(tmp_path.glob("*.tmp"))
    assert json.loads((tmp_path / "specialist_done.json").read_text(encoding="utf-8"))["proposal_set"] == []


def _finalize(r, tmp_path, payload, params=None):
    """Drive ``_finalize`` far enough to inspect the artifact it writes."""
    prep = sr._PreparedRun(
        domain=SimpleNamespace(key="serving_specialist"),
        gap="gap-1",
        workspace=tmp_path,
    )
    ctx = SimpleNamespace(task=SimpleNamespace(task_id="t1", params=dict(params or {})), extra={})
    result = r._finalize(ctx=ctx, prep=prep, sub_result=SpecialistSubprocessResult(done_payload=payload))
    return result, json.loads((tmp_path / "specialist_done.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("params", "kept"),
    [
        ({"no_source_changes": True}, False),
        ({}, True),
        # An enablement round is no exception: the rows it records are benched later like any other round's.
        ({"no_source_changes": True, "enablement": True}, False),
    ],
    ids=["under the flag", "without the flag", "an enablement round"],
)
def test_a_proposal_naming_a_session_file_is_dropped_under_no_source_changes(tmp_path, params, kept):
    session = tmp_path / "session"
    proposal = {"name": "templated", "extra_args": f"--chat-template {session / 'runs' / 'template.jinja'}"}
    payload = {"proposal_set": [dict(proposal), {"name": "plain", "extra_args": "--max-num-seqs 64"}], "summary": "s"}

    _result, done = _finalize(_runner(session_dir=session), tmp_path, payload, params)

    names = [p["name"] for p in done["proposal_set"]]
    assert names == (["templated", "plain"] if kept else ["plain"])
    assert ("proposals_naming_session_file" in done) is not kept


def _vetted_by_finalize(tmp_path, monkeypatch, sub_result, **prep):
    """The patch lists ``_finalize`` hands the patch-safety gate for ``sub_result``."""
    vetted: list[list[str]] = []

    def _spy_vet(patches, **_kwargs):
        vetted.append(list(patches))
        return list(patches), [], {}, False

    monkeypatch.setattr(sr._patch_safety, "vet_patches", _spy_vet)
    _runner()._finalize(
        ctx=SimpleNamespace(task=SimpleNamespace(task_id="t1", params={}), extra={}),
        prep=sr._PreparedRun(domain=SimpleNamespace(key="serving_specialist"), gap="gap-1", workspace=tmp_path, **prep),
        sub_result=sub_result,
    )
    return vetted


def test_a_harvested_diff_is_the_whole_round_and_the_specialists_copy_of_it_is_not_added(tmp_path, monkeypatch):
    patches = tmp_path / "patches"
    patches.mkdir()
    harvested, copy = patches / "_worktree_diff.patch", patches / "001_x.patch"
    harvested.write_text("diff\n")
    copy.write_text("diff\n")

    vetted = _vetted_by_finalize(
        tmp_path,
        monkeypatch,
        SpecialistSubprocessResult(
            done_payload={"proposal_set": [], "summary": "s", "patches_written": [str(copy)]},
            patches=[str(harvested)],
            patch_roots={str(harvested): str(tmp_path)},
        ),
    )

    assert vetted == [[str(harvested)]]


def test_a_refused_worktree_leaves_no_patch_the_specialist_claims(tmp_path, monkeypatch):
    """A claimed path resolves through the worktree's path, which the agent may have pointed at a host directory."""
    (tmp_path / "worktree").mkdir()
    (tmp_path / "patches").mkdir()
    claimed = tmp_path / "patches" / "001_x.patch"
    claimed.write_text("diff\n")
    refused = "worktree_refused: replaced"
    payload = {"proposal_set": [], "summary": "s", "patches_written": [str(claimed), "creds.txt"]}

    vetted = _vetted_by_finalize(
        tmp_path,
        monkeypatch,
        SpecialistSubprocessResult(done_payload=payload, worktree_refused=refused, error=refused),
        worktree=tmp_path / "worktree",
    )

    assert vetted == [[]]


def test_a_specialist_keeps_only_citations_of_experiences_its_dispatch_showed(tmp_path):
    shown_id, unshown_id = "exp-" + "1" * 32, "exp-" + "2" * 32
    cite = {"id": shown_id, "stance": "avoid", "claim": "It reverted on this stack."}
    _, written = _finalize(
        _runner(),
        tmp_path,
        {
            "proposal_set": [
                {"name": "v1", "reason": "why", "experience_citations": [cite, {**cite, "id": unshown_id}]},
                {"name": "v2", "reason": "why"},
            ],
            "experience_citations": [{**cite, "stance": "adapt"}, {**cite, "id": unshown_id, "stance": "adapt"}],
            "summary": "s",
        },
        params={"kb_rendered_refs": [{"id": shown_id, "purpose": "representative"}]},
    )

    assert written["proposal_set"][0]["experience_citations"] == [cite]
    assert "experience_citations" not in written["proposal_set"][1]
    assert written["experience_citations"] == [{**cite, "stance": "adapt"}]


@pytest.mark.asyncio
async def test_patch_vetting_runs_off_the_event_loop_thread(tmp_path, monkeypatch):
    """``run`` wraps ``_finalize`` in ``to_thread``; vetting must not freeze the loop."""
    seen: dict[str, int] = {}
    loop_ident = threading.get_ident()
    orig = sr._patch_safety.vet_patches

    def _spy_vet(*args, **kwargs):
        seen["ident"] = threading.get_ident()
        return orig(*args, **kwargs)

    monkeypatch.setattr(sr._patch_safety, "vet_patches", _spy_vet)
    done = {
        "gap_canonical_id": "gap-1",
        "domain": "serving_specialist",
        "proposal_set": [{"name": "v1"}],
        "summary": "s",
        "reason": "test",
        "confidence": 0.0,
        "new_findings": [],
        "residual_questions": [],
    }
    repo = tmp_path / "framework"
    init_git_repo(repo)
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(repo))
    runner = SpecialistRunner(
        subprocess_config=sr.SpecialistSubprocessConfig(
            claude_executable=str(make_fake_claude(tmp_path / "bin", behavior="done_only", payload=done)),
            framework_source_roots=(str(repo),),
            poll_interval_seconds=0.2,
        ),
        session_dir=tmp_path / "session",
    )
    task = Task(
        task_id="t1",
        kind="specialist",
        state="queued",
        params={"domain": "serving_specialist", "framework": "sglang", "gap_canonical_id": "gap-1"},
        idempotency_key="t1",
        requires_lanes=tuple(),
    )
    await runner.run(RunnerContext(task=task, lease=None, extra={}))
    assert "ident" in seen
    assert seen["ident"] != loop_ident


def test_maybe_setup_worktree_bases_on_the_framework_being_optimised(tmp_path, monkeypatch):
    """A framework specialist must get a worktree of the framework it patches.

    ``framework_source_roots`` lists the framework search roots, and its order
    is arbitrary with respect to the session: on a pod that ships aiter as a git
    checkout, aiter sorts first. A WorldPlay session then handed its specialist
    an aiter worktree, the specialist authored correct patches against
    ``hyvideo/`` paths that are absent from it, and patch-safety flagged every
    one as ``missing_target`` — leaving an env-only proposal that toggled a
    switch with no code behind it and measured 0.0% five rounds running.
    """
    aiter = _checkout(tmp_path / "aiter", "aiter/__init__.py")
    worldplay = _checkout(tmp_path / "HY-WorldPlay", "hyvideo/__init__.py")
    monkeypatch.setenv("CUSTOM_REPO_PATH", str(worldplay))

    cfg = sr.SpecialistSubprocessConfig(
        framework_source_roots=(str(aiter), str(worldplay)),
    )
    r = _runner(subprocess_config=cfg)
    seen: dict = {}

    def _fake_setup(base, worktree_path, branch):
        seen["base"] = base
        return worktree_path, ""

    monkeypatch.setattr(worktrees, "_setup_worktree", _fake_setup)
    monkeypatch.setattr(worktrees, "recorded_admin_dir", lambda base, worktree: base / "worktrees" / "w")
    ctx = SimpleNamespace(
        task=SimpleNamespace(
            task_id="t",
            params={"framework": "custom", "domain": "framework_rewrite_specialist"},
        )
    )

    _wt, source, err, admin = r._maybe_setup_worktree(ctx, workspace=tmp_path)

    assert err == ""
    assert source.root == worldplay and seen["base"] == worldplay, f"specialist would patch {seen.get('base')}"
    assert admin == worldplay / "worktrees" / "w"


def test_maybe_setup_worktree_snapshots_a_framework_that_is_not_a_checkout(tmp_path, monkeypatch):
    """A pip-installed framework keeps its isolation without borrowing whatever checkout sorts first."""
    aiter = _checkout(tmp_path / "aiter", "aiter/__init__.py")
    package = tmp_path / "site-packages" / "worldplay"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("CUSTOM_REPO_PATH", str(package))

    cfg = sr.SpecialistSubprocessConfig(framework_source_roots=(str(aiter),))
    r = _runner(subprocess_config=cfg, session_dir=tmp_path / "session")
    seen: dict = {}

    def _fake_setup(base, worktree_path, branch):
        seen["base"] = base
        return worktree_path, ""

    monkeypatch.setattr(worktrees, "_setup_worktree", _fake_setup)
    monkeypatch.setattr(worktrees, "recorded_admin_dir", lambda base, worktree: base / "worktrees" / "w")
    ctx = SimpleNamespace(task=SimpleNamespace(task_id="t", params={"framework": "custom"}))

    _wt, source, err, _admin = r._maybe_setup_worktree(ctx, workspace=tmp_path)

    assert err == ""
    assert source.root == package and not source.checkout
    assert seen["base"].parent == tmp_path / "session" / "tree_snapshots"
    assert not (package / ".git").exists()


def test_maybe_setup_worktree_has_nothing_to_isolate_without_a_named_tree(tmp_path, monkeypatch):
    aiter = _checkout(tmp_path / "aiter", "aiter/__init__.py")
    monkeypatch.setenv("CUSTOM_REPO_PATH", str(tmp_path / "absent"))
    monkeypatch.delenv("FRAMEWORK_REPO_PATH", raising=False)
    monkeypatch.setattr(sr, "resolve_framework_tree", lambda framework: "")

    cfg = sr.SpecialistSubprocessConfig(framework_source_roots=(str(aiter),))
    r = _runner(subprocess_config=cfg)
    ctx = SimpleNamespace(
        task=SimpleNamespace(task_id="t", params={"framework": "custom", "domain": "framework_rewrite_specialist"})
    )

    assert r._maybe_setup_worktree(ctx, workspace=tmp_path) == (None, None, sr.NO_GIT_FRAMEWORK_SOURCE_ROOT, None)


def test_patch_path_within_bases_accepts_sandbox_paths(tmp_path):
    # Legitimate patch paths stay inside the worktree/workspace.
    worktree = tmp_path / "worktree"
    workspace = tmp_path / "workspace"
    worktree.mkdir()
    workspace.mkdir()
    bases = [worktree, workspace]

    inside = worktree / "patches" / "x.patch"
    inside.parent.mkdir(parents=True)
    inside.write_text("diff", encoding="utf-8")
    assert patch_claims.patch_path_within_bases(inside, bases) is True
    assert patch_claims.patch_path_within_bases(workspace / "y.patch", bases) is True


def test_patch_path_within_bases_rejects_outside_paths(tmp_path):
    # Absolute / traversal paths outside the sandbox are refused.
    from pathlib import Path

    worktree = tmp_path / "worktree"
    workspace = tmp_path / "workspace"
    worktree.mkdir()
    workspace.mkdir()
    bases = [worktree, workspace]

    assert patch_claims.patch_path_within_bases(Path("/etc/passwd"), bases) is False
    assert patch_claims.patch_path_within_bases(worktree / ".." / "escape.patch", bases) is False
    assert patch_claims.patch_path_within_bases(tmp_path / "sibling.patch", bases) is False


@pytest.mark.parametrize(
    ("reaped", "expected"),
    [
        ({"timed_out": True, "error": "deadline reached"}, SpecialistFailureType.TIMEOUT),
        ({"stale_heartbeat": True, "error": "heartbeat stale"}, SpecialistFailureType.STALE_HEARTBEAT),
        ({"exit_code": 1}, SpecialistFailureType.CRASH),
        ({"error": "boom"}, SpecialistFailureType.CRASH),
    ],
    ids=["timeout", "stale_heartbeat", "exit_code", "error"],
)
def test_a_reaped_subprocess_is_classified_by_why_it_was_reaped(tmp_path, reaped, expected):
    """The classifier keys off the error's leading token, not the reaper's own text kept after it."""
    prep = sr._PreparedRun(domain=SimpleNamespace(key="serving_specialist"), gap="gap-1", workspace=tmp_path)
    ctx = SimpleNamespace(task=SimpleNamespace(task_id="t1", params={}), extra={})
    result = _runner()._finalize(ctx=ctx, prep=prep, sub_result=SpecialistSubprocessResult(**reaped))
    assert result.status == "stale"
    assert result.error.endswith(reaped.get("error", ""))
    assert classify_specialist_failure(result.status, result.error) == (expected, True)


def test_finalize_notes_a_recovered_partial_payload(tmp_path):
    result, written = _finalize(
        _runner(),
        tmp_path,
        {"proposal_set": [{"name": "v1"}], "summary": "s", "_recovered_from_partial": True},
    )
    assert result.status == "partial"
    assert "recovered_from_partial" in result.notes
    assert written["_specialist_notes"]


def test_finalize_skips_non_dict_proposals_and_drops_scanned_patches_outside(tmp_path, monkeypatch):
    monkeypatch.setattr(sr._patch_safety, "vet_patches", lambda patches, **_: (list(patches), [], {}, False))
    outside = tmp_path.parent / "outside.patch"
    outside.write_text("diff\n", encoding="utf-8")
    prep = sr._PreparedRun(domain=SimpleNamespace(key="serving_specialist"), gap="gap-1", workspace=tmp_path)
    ctx = SimpleNamespace(task=SimpleNamespace(task_id="t1", params={}), extra={})
    result = _runner()._finalize(
        ctx=ctx,
        prep=prep,
        sub_result=SpecialistSubprocessResult(
            done_payload={"proposal_set": ["skip-me", {"name": "keep"}], "summary": "s"},
            patches=[str(outside)],
        ),
    )
    assert any(n.startswith("patches_scanned_outside_workspace:") for n in result.notes)


def test_record_subprocess_run_emits_one_ledger_row_per_turn(tmp_path):
    r = _runner(session_dir=tmp_path / "session")
    (tmp_path / "session").mkdir()
    prep = sr._PreparedRun(
        domain=SimpleNamespace(key="serving_specialist"),
        gap="gap-1",
        workspace=tmp_path,
        system_prompt="sys",
        user_prompt="usr",
    )
    ctx = SimpleNamespace(task=SimpleNamespace(task_id="t1", params={}), extra={})
    traced: list[int] = []

    def _spy(ctx, turn, metadata, latency_ms=None):
        traced.append(turn)

    r._trace_specialist_llm_call = _spy  # type: ignore[method-assign]
    r._record_subprocess_run(
        ctx,
        prep,
        SpecialistSubprocessResult(
            trace=AgentTrace(
                turn_usages=[{"input_tokens": 1}, {"input_tokens": 2}],
                usage={"model": "m", "input_tokens": 3},
            )
        ),
        "call-1",
        12,
    )
    assert traced == [1, 2]
