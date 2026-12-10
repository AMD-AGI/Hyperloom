# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from kernelforge.workflows.rewrite_controller.paths import ControllerLayout, operator_directory_name
from hyperloom.common.perf_metric import VERDICT_KEEP, GradedComparison
from hyperloom.inference_optimizer.breakdown.recorder import stack_event
from hyperloom.inference_optimizer.breakdown.recorder.assembler import event_parts
from hyperloom.inference_optimizer.breakdown.recorder.sections import STACK_EVENT_SECTIONS
from hyperloom.inference_optimizer.protocol.intent import Intent, IntentType
from hyperloom.inference_optimizer.session.session_binding import session_scope
from hyperloom.orchestrator.delivery import change
from hyperloom.orchestrator.delivery.change import open_windows
from hyperloom.orchestrator.delivery.checkout import PreparedCommit
from hyperloom.rounds.candidate_builds import TreeBuild, TreeBuildStatus
from hyperloom.orchestrator.kernel import controller_patch_integration as integration
from hyperloom.orchestrator.kernel.campaign_baseline import RepoBaseline
from hyperloom.orchestrator.kernel.controller_patch_integration import (
    KeepSession,
    integrate_controller_patches,
)
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.tests.mock_backend import MockBackend, ScriptedPlan

_GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "integration-test",
    "GIT_AUTHOR_EMAIL": "integration-test@local",
    "GIT_COMMITTER_NAME": "integration-test",
    "GIT_COMMITTER_EMAIL": "integration-test@local",
}


#: What the report mapper stamps on every AgentX round it accepts as evidence.
_AGENTX_EVIDENCE = {"valid_measurement": True, "diagnostic_only": False, "workload_identity": "agentx-workload"}


@pytest.fixture(autouse=True)
def _grading_follows_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Grade on the session's own ``benchmark_mode``, not on the shell's."""
    monkeypatch.delenv("HYPERLOOM_AGENTX", raising=False)
    monkeypatch.delenv("HYPERLOOM_PERF_METRIC", raising=False)


@pytest.fixture(autouse=True)
def _user_data_under_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep every session these tests build inside ``tmp_path``.

    The KEEP recorder is the Coordinator's, so each test constructs one, and an
    unset ``USER_DATA_PATH`` resolves to the shared ``/workspace/hyperloom``
    default.
    """
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "user_data"))


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        env={**os.environ, **_GIT_IDENTITY},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "first.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "second.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "baseline")
    return repo, _git(repo, "rev-parse", "HEAD")


def _named_repo(parent: Path, name: str, filename: str) -> tuple[Path, str]:
    repo = parent / name
    repo.mkdir()
    _git(repo, "init")
    (repo / filename).write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", f"{name} baseline")
    return repo, _git(repo, "rev-parse", "HEAD")


def _patch(repo: Path, relative: str, content: str) -> str:
    path = repo / relative
    original = path.read_text(encoding="utf-8")
    path.write_text(content, encoding="utf-8")
    patch = _git(repo, "diff", "--binary", "--", relative)
    path.write_text(original, encoding="utf-8")
    return patch + "\n"


def _publish(
    patches_root: Path,
    repo: Path,
    base_commit: str,
    *,
    kernel_name: str,
    kernel_path: str,
    patch: str,
) -> Path:
    operator_id = f"kernel:forge-loop:{kernel_name}:standalone:unknown:triton:mi355x"
    patch_dir = patches_root / operator_directory_name(operator_id)
    patch_dir.mkdir(parents=True)
    (patch_dir / "change.patch").write_text(patch, encoding="utf-8")
    (patch_dir / "report.md").write_text("# Report\n", encoding="utf-8")
    (patch_dir / "publication.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "operator_id": operator_id,
                "identity": {
                    "producer": "forge-loop",
                    "kernel_name": kernel_name,
                    "framework": "standalone",
                    "framework_version": "unknown",
                    "backend": "triton",
                    "gpu": "mi355x",
                },
                "base_commit": base_commit,
                "best_commit": "b" * 40,
                "repo_root": str(repo),
                "kernel_path": kernel_path,
                "operator_name": kernel_name,
                "micro_validated": True,
                "manifest": {"changed_files": [kernel_path]},
            }
        ),
        encoding="utf-8",
    )
    return patch_dir


def _publish_task(layout: ControllerLayout, patch_dir: Path, *, priority: int) -> None:
    """Write the Controller task the publication in ``patch_dir`` was made from, at ``priority``."""
    publication = json.loads((patch_dir / "publication.json").read_text(encoding="utf-8"))
    task_dir = layout.tasks_root / patch_dir.name
    task_dir.mkdir(parents=True)
    (task_dir / "driver.py").write_text("", encoding="utf-8")
    fields = ("identity", "base_commit", "repo_root", "kernel_path", "operator_name")
    task = {**{name: publication[name] for name in fields}, "driver_path": "driver.py", "priority": priority}
    (task_dir / "task.json").write_text(json.dumps(task), encoding="utf-8")


def _state(session_dir: Path, repo: Path) -> SharedState:
    state = SharedState(
        baseline_tput=100.0,
        current_best={"action": "baseline", "tput": 100.0},
        framework_repo_path=str(repo),
    )
    state.save(session_dir)
    return state


def _silent_backends() -> dict[str, object]:
    silent = ScriptedPlan(
        turns=[],
        default_intent=Intent(
            type=IntentType.SEND_MESSAGE,
            payload={"topic": "heartbeat", "body_md": "ok"},
        ),
    )
    return {
        "orchestration": MockBackend(silent, name="orch"),
    }


def _coordinator(session_dir: Path, repo: Path) -> Coordinator:
    """A session whose KEEPs are recorded the way the live loop records them.

    Promotion semantics live on the Coordinator's writeback, so a test that
    asserts them has to go through one rather than through a bare SharedState.
    """
    coordinator = Coordinator(session_dir, backends=_silent_backends())
    state = coordinator.shared_state
    state.baseline_tput = 100.0
    state.current_best = {"action": "baseline", "tput": 100.0}
    state.framework_repo_path = str(repo)
    state.save(session_dir)
    return coordinator


def _sealed(patches_root: Path) -> dict[str, RepoBaseline]:
    """The campaign's seal of every repository a publication names: each at its HEAD, deploying onto itself."""
    repositories: dict[str, RepoBaseline] = {}
    for publication in patches_root.glob("*/publication.json"):
        repo = Path(json.loads(publication.read_text(encoding="utf-8"))["repo_root"]).resolve()
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        repositories[str(repo)] = RepoBaseline(commit=head.stdout.strip().lower(), deploy_root=repo)
    return repositories


async def _integrate(
    *,
    patches_root: Path,
    session_dir: Path,
    shared_state: SharedState,
    validator,
    native=None,
    **options,
):
    """Integrate through the production KEEP recorder bound to *shared_state*.

    The recorder is the Coordinator's own integrate writeback, so what these
    tests observe in SharedState is what the live loop would have written.
    """
    coordinator = Coordinator(session_dir, backends=_silent_backends())
    coordinator.shared_state = shared_state
    if "repositories" not in options:
        options["repositories"] = _sealed(patches_root)
    return await integrate_controller_patches(
        patches_root=patches_root,
        session=KeepSession(
            session_dir=session_dir,
            shared_state=shared_state,
            record_keep=coordinator.writeback.record_integrate_keep,
            native=native,
        ),
        validator=validator,
        **options,
    )


@pytest.mark.asyncio
async def test_multiple_patches_are_kept_and_committed_one_by_one(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="first",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    _publish(
        patches,
        repo,
        base,
        kernel_name="second",
        kernel_path="second.py",
        patch=_patch(repo, "second.py", "VALUE = 3\n"),
    )
    seen: list[str] = []

    async def _validate(publication):
        seen.append(publication.identity["kernel_name"])
        return {
            "decision": "KEEP",
            "new_tput": 110.0 + len(seen),
            "gain_pct": 10.0 + len(seen),
        }

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _state(session_dir, repo)
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=state,
        validator=_validate,
    )

    assert seen == ["first", "second"]
    assert summary.kept_count == 2
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (repo / "second.py").read_text(encoding="utf-8") == "VALUE = 3\n"
    assert int(_git(repo, "rev-list", "--count", "HEAD")) == 3
    assert len(state.optimization_stack) == 2
    assert state.current_best["tput"] == 112.0


@pytest.mark.asyncio
async def test_patches_integrate_in_controller_task_priority_order(tmp_path: Path) -> None:
    """The Controller's task priority, not the directory listing, decides which patch lands first."""
    repo, base = _repo(tmp_path)
    layout = ControllerLayout(tmp_path / "cycle")
    for kernel_name, priority in (("first", 1), ("second", 0)):
        patch_dir = _publish(
            layout.patches_root,
            repo,
            base,
            kernel_name=kernel_name,
            kernel_path=f"{kernel_name}.py",
            patch=_patch(repo, f"{kernel_name}.py", "VALUE = 2\n"),
        )
        _publish_task(layout, patch_dir, priority=priority)
    seen: list[str] = []

    async def _validate(publication):
        seen.append(publication.identity["kernel_name"])
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    await _integrate(
        patches_root=layout.patches_root,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert seen == ["second", "first"]


@pytest.mark.asyncio
async def test_a_patch_whose_round_the_phase_cannot_fit_is_left_unapplied(tmp_path: Path, monkeypatch) -> None:
    """The Controller's reserve pays for the first round; a later one the KERNEL budget cannot fit never starts."""
    from hyperloom.orchestrator.phases import machine_state
    from hyperloom.orchestrator.phases.kernel_round_budget import controller_round_stop

    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    for name, value in (("first", 2), ("second", 3)):
        _publish(
            patches,
            repo,
            base,
            kernel_name=name,
            kernel_path=f"{name}.py",
            patch=_patch(repo, f"{name}.py", f"VALUE = {value}\n"),
        )
    seen: list[str] = []

    async def _validate(publication):
        seen.append(publication.identity["kernel_name"])
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _state(session_dir, repo)
    state.baseline_runtime_sec = 600.0
    monkeypatch.setattr(machine_state, "phase_budget_remaining_seconds", lambda _state, **_kw: 60.0)
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=state,
        validator=_validate,
        admit_round=lambda rounds_run: controller_round_stop(state, rounds_run),
    )

    assert seen == ["first"]
    assert [result.status for result in summary.results] == ["kept", "phase_time_exhausted"]
    assert (repo / "second.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert summary.status == "completed"


@pytest.mark.asyncio
async def test_conflicting_patch_is_skipped_without_reverting_prior_keep(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="a_first",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    _publish(
        patches,
        repo,
        base,
        kernel_name="b_conflict",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 99\n"),
    )

    async def _keep(_publication):
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_keep,
    )

    assert [result.status for result in summary.results] == [
        "kept",
        "reverted_apply_conflict",
    ]
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert int(_git(repo, "rev-list", "--count", "HEAD")) == 2
    assert "three-way left conflicts in first.py" in summary.results[1].reason
    assert _git(repo, "status", "--porcelain") == ""


@pytest.mark.asyncio
async def test_a_patch_that_cannot_be_written_is_reverted_and_never_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="a_first",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    placed = change.place_file

    def _place_then_fail(source, target, temp):
        placed(source, target, temp)
        raise OSError("No space left on device")

    monkeypatch.setattr(change, "place_file", _place_then_fail)

    async def _validate(_publication):
        pytest.fail("a patch that did not land was validated")

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches, session_dir=session_dir, shared_state=_state(session_dir, repo), validator=_validate
    )

    assert [result.status for result in summary.results] == ["reverted_apply_failed"]
    assert "No space left on device" in summary.results[0].reason
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert _git(repo, "status", "--porcelain") == ""
    assert open_windows(session_dir) == ()


_NEW_FILE_DIFF = """diff --git a/{path} b/{path}
new file mode 100644
--- /dev/null
+++ b/{path}
@@ -0,0 +1 @@
+HELPER = True
"""


# No blank line lands in a hunk's trailing context: ``_git`` strips them, which
# would truncate the diff this fixture publishes.
_TWO_LANE_MODULE = """import os
TILE = 64
SCALE = 2
def compute(x):
    return x * TILE * SCALE
"""


@pytest.mark.asyncio
async def test_two_lanes_inserting_at_one_anchor_both_land(tmp_path: Path) -> None:
    """Lanes diff against one base, so the second one's context has moved.

    Both insert their own sweep helpers after the imports. Dropping the second
    is how ``flydsl_moe_stage2`` lost a measured 1.1727x on 2026-09-13.
    """
    repo, _ = _repo(tmp_path)
    (repo / "first.py").write_text(_TWO_LANE_MODULE, encoding="utf-8")
    _git(repo, "commit", "-am", "two-lane module")
    base = _git(repo, "rev-parse", "HEAD")
    patches = tmp_path / "cycle" / "result" / "patches"
    for name, helper in (
        ("a_stage1", 'PAD_ZERO = os.environ.get("FORGE_SWEEP_PAD_ZERO", "1") == "1"\n'),
        ("b_stage2", 'TILE_N = int(os.environ.get("FORGE_SWEEP_TILE_N", "0"))\n'),
    ):
        _publish(
            patches,
            repo,
            base,
            kernel_name=name,
            kernel_path="first.py",
            patch=_patch(repo, "first.py", _TWO_LANE_MODULE.replace("import os\n", f"import os\n{helper}", 1)),
        )

    async def _keep(_publication):
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_keep,
    )

    assert [result.status for result in summary.results] == ["kept", "kept"]
    assert [result.merge_strategy for result in summary.results] == ["strict", "union_disjoint"]
    merged = (repo / "first.py").read_text(encoding="utf-8")
    assert "PAD_ZERO" in merged
    assert "TILE_N" in merged
    assert int(_git(repo, "rev-list", "--count", "HEAD")) == 4


@pytest.mark.asyncio
async def test_e2e_failure_reverts_only_current_patch_and_continues(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="first",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    _publish(
        patches,
        repo,
        base,
        kernel_name="second",
        kernel_path="second.py",
        patch=_patch(repo, "second.py", "VALUE = 3\n"),
    )

    async def _validate(publication):
        if publication.identity["kernel_name"] == "second":
            return {"decision": "REVERT", "new_tput": 90.0, "gain_pct": -10.0}
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert summary.kept_count == 1
    assert summary.reverted_count == 1
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (repo / "second.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert int(_git(repo, "rev-list", "--count", "HEAD")) == 2


@pytest.mark.asyncio
async def test_a_revert_leaves_the_operators_untracked_files_alone(tmp_path: Path) -> None:
    """A failed patch must not take the operator's own files with it."""
    repo, base = _repo(tmp_path)
    (repo / "notes.md").write_text("operator notes\n", encoding="utf-8")
    (repo / "bench_local").mkdir()
    (repo / "bench_local" / "run.sh").write_text("echo bench\n", encoding="utf-8")
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="first",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )

    async def _validate(_publication):
        return {"decision": "REVERT", "new_tput": 90.0, "gain_pct": -10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert summary.reverted_count == 1
    # The patch itself is gone.
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    # Everything the patch never named is still here.
    assert (repo / "notes.md").read_text(encoding="utf-8") == "operator notes\n"
    assert (repo / "bench_local" / "run.sh").read_text(encoding="utf-8") == "echo bench\n"


@pytest.mark.asyncio
async def test_a_commit_that_never_lands_leaves_the_index_clean_for_the_next_patch(tmp_path: Path, monkeypatch) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="first",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    _publish(
        patches,
        repo,
        base,
        kernel_name="second",
        kernel_path="second.py",
        patch=_patch(repo, "second.py", "VALUE = 3\n"),
    )

    monkeypatch.setattr(change, "prepare_commit", lambda _checkout, _files, _message: PreparedCommit("", ()))
    calls: list[str] = []

    async def _validate(publication):
        calls.append(publication.identity["kernel_name"])
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert [result.status for result in summary.results] == [
        "reverted_commit_failed",
        "reverted_commit_failed",
    ]
    # The second patch was reached, so the first one's revert left no dirty index.
    assert calls == ["first", "second"]
    assert _git(repo, "status", "--porcelain") == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, status", [("", "kept"), ("commit", "reverted_commit_failed")])
async def test_controller_activates_a_measured_native_build_only_after_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, status: str
) -> None:
    from hyperloom.orchestrator.kernel import request_handlers

    repo, base = _repo(tmp_path)
    target = repo / "first.py"
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="first",
        kernel_path=target.name,
        patch=_patch(repo, target.name, "VALUE = 2\n"),
    )
    if failure == "commit":
        monkeypatch.setattr(change, "prepare_commit", lambda _checkout, _files, _message: PreparedCommit("", ()))
    previous_bin = tmp_path / "previous"
    candidate_bin = tmp_path / "candidate"
    for path in (previous_bin, candidate_bin):
        path.mkdir()
    current = tmp_path / "current"
    current.symlink_to(previous_bin)
    build = TreeBuild(TreeBuildStatus.BUILT, key="measured", bin=candidate_bin)
    activated: list[TreeBuild] = []

    class NativeBuilds:
        checkout = repo

        def build_tree(self, paths):
            assert paths == [target.name]
            assert target.read_text(encoding="utf-8") == "VALUE = 2\n"
            assert current.resolve() == previous_bin
            return build

        def accept(self, candidate):
            assert _git(repo, "rev-parse", "HEAD") != base
            activated.append(candidate)
            current.unlink()
            current.symlink_to(candidate.bin)

    async def measure(payload, *_args, **_kwargs):
        assert payload["runtime_override"]["path_prefix"] == str(candidate_bin)
        assert current.resolve() == previous_bin
        assert _git(repo, "rev-parse", "HEAD") == base
        return {"status": "ok", "decision": "KEEP", "base_tput": 100.0, "new_tput": 120.0, "gain_pct": 20.0}

    monkeypatch.setattr(request_handlers, "_measure_applied_integration", measure)
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _state(session_dir, repo)
    state.framework = "llamacpp"
    state.save(session_dir)
    summary = await _integrate(
        patches_root=patches, session_dir=session_dir, shared_state=state, validator=None, native=NativeBuilds()
    )

    (result,) = summary.results
    assert result.status == status
    assert activated == ([] if failure else [build])
    assert current.resolve() == (previous_bin if failure else candidate_bin)
    assert target.read_text(encoding="utf-8") == ("VALUE = 1\n" if failure else "VALUE = 2\n")
    assert _git(repo, "rev-parse", "HEAD") == (base if failure else result.keep_commit)
    assert _git(repo, "status", "--porcelain") == ""
    assert len(state.optimization_stack) == (0 if failure else 1)


@pytest.mark.asyncio
async def test_controller_base_mismatch_is_rejected_before_apply(tmp_path: Path) -> None:
    repo, _base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        "a" * 40,
        kernel_name="mismatch",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )

    async def _must_not_validate(_publication):
        raise AssertionError("baseline mismatch must not reach E2E")

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_must_not_validate,
    )

    assert summary.results[0].status == "skipped_baseline_mismatch"
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert int(_git(repo, "rev-list", "--count", "HEAD")) == 1


@pytest.mark.asyncio
async def test_a_dirty_patch_path_is_skipped_without_cleaning_the_repository(tmp_path: Path) -> None:
    """The refusal must leave the operator's own edits exactly where they are."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="dirty",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    (repo / "first.py").write_text("USER_CHANGE = True\n", encoding="utf-8")
    (repo / "second.py").write_text("UNRELATED = True\n", encoding="utf-8")

    async def _must_not_validate(_publication):
        raise AssertionError("dirty worktree must not reach E2E")

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_must_not_validate,
    )

    assert summary.results[0].status == "skipped_dirty_worktree"
    assert (repo / "first.py").read_text(encoding="utf-8") == "USER_CHANGE = True\n"
    assert (repo / "second.py").read_text(encoding="utf-8") == "UNRELATED = True\n"


@pytest.mark.asyncio
async def test_a_file_left_out_of_a_real_commit_does_not_revert_the_keep(tmp_path: Path) -> None:
    # A file git would not take stays in the tree uncommitted; the commit landed, and the KEEP had already passed the
    # serving gate.
    repo, _ = _repo(tmp_path)
    (repo / ".gitignore").write_text("*.so\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-m", "ignore built modules")
    base = _git(repo, "rev-parse", "HEAD")
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="noted",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n") + _NEW_FILE_DIFF.format(path="first.so"),
    )

    async def _keep(_publication):
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_keep,
    )

    assert [result.status for result in summary.results] == ["kept"]
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (repo / "first.so").read_text(encoding="utf-8") == "HELPER = True\n"
    assert _git(repo, "show", "--name-only", "--format=", "HEAD") == "first.py"
    assert _git(repo, "status", "--porcelain") == ""


@pytest.mark.asyncio
async def test_a_commit_git_refuses_reverts_the_patch_and_says_why(tmp_path: Path, monkeypatch) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="first",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )

    def _refused(_checkout, _prepared):
        raise OSError("git update-ref: cannot lock ref 'HEAD'")

    monkeypatch.setattr(change, "advance_head", _refused)

    async def _keep(_publication):
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_keep,
    )

    assert [result.status for result in summary.results] == ["reverted_commit_failed"]
    assert "cannot lock ref" in summary.results[0].reason
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert _git(repo, "rev-parse", "HEAD") == base
    assert _git(repo, "status", "--porcelain") == ""
    assert open_windows(session_dir) == ()


@pytest.mark.asyncio
async def test_a_commit_that_never_lands_reverts_without_poisoning_the_next_patch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # The benign no-op shape: success, a note, and no commit.
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="first",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    _publish(
        patches,
        repo,
        base,
        kernel_name="second",
        kernel_path="second.py",
        patch=_patch(repo, "second.py", "VALUE = 3\n"),
    )

    prepare = change.prepare_commit

    def _no_op_for_first(checkout, files, message):
        return PreparedCommit("", ()) if "first" in message else prepare(checkout, files, message)

    monkeypatch.setattr(change, "prepare_commit", _no_op_for_first)

    async def _keep(_publication):
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _state(session_dir, repo)
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=state,
        validator=_keep,
    )

    assert [result.status for result in summary.results] == ["reverted_commit_failed", "kept"]
    assert summary.results[0].reason == "nothing to commit"
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert (repo / "second.py").read_text(encoding="utf-8") == "VALUE = 3\n"
    assert int(_git(repo, "rev-list", "--count", "HEAD")) == 2
    assert [entry["operator_id"] for entry in state.optimization_stack] == [
        "kernel:forge-loop:second:standalone:unknown:triton:mi355x"
    ]


@pytest.mark.asyncio
async def test_patches_from_separate_repositories_each_keep_their_own_baseline(tmp_path: Path) -> None:
    # A framework session hands the controller more than one editable repository (sglang and aiter here), and their
    # HEADs are unrelated.
    aiter, aiter_base = _named_repo(tmp_path, "aiter", "moe.py")
    sglang, sglang_base = _named_repo(tmp_path, "sglang", "norm.py")
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        aiter,
        aiter_base,
        kernel_name="moe_stage1",
        kernel_path="moe.py",
        patch=_patch(aiter, "moe.py", "VALUE = 2\n"),
    )
    _publish(
        patches,
        sglang,
        sglang_base,
        kernel_name="rmsnorm",
        kernel_path="norm.py",
        patch=_patch(sglang, "norm.py", "VALUE = 3\n"),
    )
    seen: list[str] = []

    async def _validate(publication):
        seen.append(publication.identity["kernel_name"])
        return {"decision": "KEEP", "new_tput": 110.0 + len(seen), "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        # The configured root is their common parent so both repositories are admissible; the point under test is the
        # baseline, not the allowlist.
        shared_state=_state(session_dir, tmp_path),
        validator=_validate,
    )

    assert seen == ["moe_stage1", "rmsnorm"]
    assert summary.kept_count == 2
    assert (aiter / "moe.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (sglang / "norm.py").read_text(encoding="utf-8") == "VALUE = 3\n"
    assert int(_git(aiter, "rev-list", "--count", "HEAD")) == 2
    assert int(_git(sglang, "rev-list", "--count", "HEAD")) == 2


@pytest.mark.asyncio
async def test_second_base_within_one_repository_is_still_rejected(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="first",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    _publish(
        patches,
        repo,
        "c" * 40,
        kernel_name="second",
        kernel_path="second.py",
        patch=_patch(repo, "second.py", "VALUE = 3\n"),
    )
    seen: list[str] = []

    async def _validate(publication):
        seen.append(publication.identity["kernel_name"])
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert seen == ["first"]
    assert summary.kept_count == 1
    assert [result.status for result in summary.results] == ["kept", "skipped_baseline_mismatch"]
    assert "pinned to controller base" in summary.results[1].reason
    assert (repo / "second.py").read_text(encoding="utf-8") == "VALUE = 1\n"


@pytest.mark.asyncio
async def test_an_invalid_publication_is_skipped_and_the_next_one_still_lands(tmp_path: Path) -> None:
    """One bad publication must not cost the patches queued behind it."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    broken = _publish(
        patches,
        repo,
        base,
        kernel_name="aaa_broken",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    sealed = _sealed(patches)
    (broken / "publication.json").write_text("{not json", encoding="utf-8")
    _publish(
        patches,
        repo,
        base,
        kernel_name="zzz_good",
        kernel_path="second.py",
        patch=_patch(repo, "second.py", "VALUE = 3\n"),
    )

    async def _validate(_publication):
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
        repositories=sealed,
    )

    statuses = {result.status for result in summary.results}
    assert "skipped_invalid" in statuses
    assert summary.kept_count == 1
    assert (repo / "second.py").read_text(encoding="utf-8") == "VALUE = 3\n"


@pytest.mark.asyncio
async def test_a_patch_that_does_not_apply_is_reverted_not_left_half_staged(tmp_path: Path) -> None:
    """A malformed diff fails at ``git apply``; the tree must come back clean."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="malformed",
        kernel_path="first.py",
        patch="diff --git a/first.py b/first.py\n@@ this is not a hunk @@\n",
    )
    validated = False

    async def _validate(_publication):
        nonlocal validated
        validated = True
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert summary.kept_count == 0
    assert [r.status for r in summary.results] == ["reverted_apply_conflict"]
    # A patch that never applied must not reach the benchmark.
    assert validated is False
    assert _git(repo, "status", "--porcelain") == ""


@pytest.mark.asyncio
async def test_a_patch_that_is_not_one_to_apply_is_refused_without_a_merge(tmp_path: Path, monkeypatch) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="linked",
        kernel_path="first.py",
        patch="diff --git a/link.py b/link.py\nnew file mode 120000\n--- /dev/null\n+++ b/link.py\n"
        "@@ -0,0 +1 @@\n+first.py\n\\ No newline at end of file\n",
    )

    async def _no_merge(*_args, **_kwargs):
        pytest.fail("a patch that is refused for what it is has nothing to merge")

    async def _no_validation(_publication):
        pytest.fail("a patch that never landed must not reach the benchmark")

    monkeypatch.setattr(integration, "merge_onto", _no_merge)
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_no_validation,
    )

    (result,) = summary.results
    assert result.status == "reverted_apply_conflict"
    assert "symbolic link" in result.reason
    assert _git(repo, "status", "--porcelain") == ""


@pytest.mark.asyncio
async def test_a_validator_that_raises_reverts_its_patch_and_continues(tmp_path: Path) -> None:
    """An E2E that dies is a failed patch, not a failed integration run."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="aaa_raises",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    _publish(
        patches,
        repo,
        base,
        kernel_name="zzz_survives",
        kernel_path="second.py",
        patch=_patch(repo, "second.py", "VALUE = 3\n"),
    )

    async def _validate(publication):
        if publication.identity["kernel_name"] == "aaa_raises":
            raise RuntimeError("serving benchmark died")
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    statuses = [r.status for r in summary.results]
    assert statuses[0] == "reverted_e2e_failed"
    assert "serving benchmark died" in (summary.results[0].reason or "")
    assert summary.kept_count == 1
    # The raising patch left nothing behind; the next one still landed.
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert (repo / "second.py").read_text(encoding="utf-8") == "VALUE = 3\n"


@pytest.mark.asyncio
async def test_a_keep_carries_the_server_settings_its_validation_measured(tmp_path: Path) -> None:
    """The KEEP is only reproducible with the args and envs it was measured under."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="tuned",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )

    async def _validate(_publication):
        return {
            "decision": "KEEP",
            "new_tput": 120.0,
            "gain_pct": 20.0,
            "extra_server_args": "--enable-foo",
            "extra_envs": {"FOO": "1"},
        }

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _state(session_dir, repo)
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=state,
        validator=_validate,
    )

    assert summary.kept_count == 1
    assert state.current_best["extra_server_args"] == "--enable-foo"
    assert state.current_best["extra_envs"] == {"FOO": "1"}


@pytest.mark.asyncio
async def test_a_commit_that_lands_is_reported_even_if_the_ledger_write_fails(tmp_path: Path) -> None:
    """The Git commit and the SharedState write are not one transaction."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="landed",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )

    async def _validate(_publication):
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _state(session_dir, repo)

    def _boom(*_args, **_kwargs):
        raise PermissionError("state file is read-only")

    state.save = _boom  # type: ignore[method-assign]
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=state,
        validator=_validate,
    )

    assert summary.kept_count == 1
    result = summary.results[0]
    assert result.status == "kept"
    assert "SharedState recording failed" in (result.reason or "")
    # The commit is real regardless of what the ledger managed to record.
    assert int(_git(repo, "rev-list", "--count", "HEAD")) == 2
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 2\n"


def _patch_adding_a_file(repo: Path, modified: str, created: str) -> str:
    """A diff that both edits a tracked file and introduces a new one."""
    original = (repo / modified).read_text(encoding="utf-8")
    (repo / modified).write_text("VALUE = 2\n", encoding="utf-8")
    (repo / created).write_text("HELPER = True\n", encoding="utf-8")
    _git(repo, "add", "-N", created)
    patch = _git(repo, "diff", "--binary", "--", modified, created)
    (repo / modified).write_text(original, encoding="utf-8")
    _git(repo, "rm", "--quiet", "--cached", "--force", created)
    (repo / created).unlink()
    return patch + "\n"


@pytest.mark.asyncio
async def test_a_file_the_validation_rewrote_is_restored_and_a_created_one_removed(tmp_path: Path) -> None:
    """Undoing does not depend on the tree still holding what the patch wrote."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="creates_a_file",
        kernel_path="first.py",
        patch=_patch_adding_a_file(repo, "first.py", "helper.py"),
    )

    async def _validate(_publication):
        # Something in the E2E path rewrites the source under the patch.
        (repo / "first.py").write_text("VALUE = 999  # instrumented\n", encoding="utf-8")
        return {"decision": "REVERT", "reason": "no gain"}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert summary.kept_count == 0
    result = summary.results[0]
    assert result.status == "reverted_e2e_failed"
    assert "undo" not in (result.reason or "")
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert not (repo / "helper.py").exists()
    assert _git(repo, "status", "--porcelain") == ""


@pytest.mark.asyncio
async def test_dirt_on_a_file_the_patch_never_touches_does_not_block_it(tmp_path: Path) -> None:
    """Hyperloom dirties the framework tree itself; a repo-wide check never passes."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="target",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    # Stand-in for the in-place instrumentation: a tracked file the patch does not name, modified and left
    # uncommitted.
    (repo / "second.py").write_text("INSTRUMENTED = True\n", encoding="utf-8")

    async def _validate(_publication):
        return {"decision": "KEEP", "new_tput": 110.0, "gain_pct": 10.0}

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert summary.kept_count == 1
    assert summary.results[0].status == "kept"
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    # The unrelated edit is still there, uncommitted and unharmed.
    assert (repo / "second.py").read_text(encoding="utf-8") == "INSTRUMENTED = True\n"
    assert _git(repo, "status", "--porcelain", "--untracked-files=no", "--", "second.py").strip()


@pytest.mark.asyncio
async def test_dirt_on_a_file_the_patch_does_touch_still_blocks_it(tmp_path: Path) -> None:
    """Scoping the check narrows it; it does not remove it."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="target",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    (repo / "first.py").write_text("VALUE = 41  # someone else's edit\n", encoding="utf-8")

    async def _validate(_publication):
        raise AssertionError("a patch on a dirty path must never reach validation")

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert summary.kept_count == 0
    result = summary.results[0]
    assert result.status == "skipped_dirty_worktree"
    assert "first.py" in (result.reason or "")
    # The other edit is left exactly as it was.
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 41  # someone else's edit\n"


@pytest.mark.asyncio
async def test_a_run_that_admitted_nothing_does_not_report_as_completed(tmp_path: Path) -> None:
    """A phase that dropped every patch at the door must not read as a clean run."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="target",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    (repo / "first.py").write_text("VALUE = 41\n", encoding="utf-8")

    async def _validate(_publication):
        raise AssertionError("unreachable")

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert summary.status == "no_patch_admitted"
    assert summary.kept_count == 0
    assert summary.skipped_count == 1


@pytest.mark.asyncio
async def test_a_repo_root_git_cannot_read_is_skipped_not_applied(tmp_path: Path) -> None:
    """An unreadable HEAD leaves no baseline, so nothing can be measured against it."""
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    (plain / "first.py").write_text("VALUE = 1\n", encoding="utf-8")
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        plain,
        "a" * 40,
        kernel_name="target",
        kernel_path="first.py",
        patch="--- a/first.py\n+++ b/first.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n",
    )

    async def _validate(_publication):
        raise AssertionError("a repository without a HEAD must never reach validation")

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, plain),
        validator=_validate,
    )

    assert summary.kept_count == 0
    assert summary.results[0].status == "skipped_baseline_mismatch"
    assert "could not read integration Git HEAD" in summary.results[0].reason
    assert (plain / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"


@pytest.mark.asyncio
async def test_a_repository_the_campaign_did_not_seal_is_refused_before_apply(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="elsewhere",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )

    async def _must_not_validate(_publication):
        raise AssertionError("an undeclared repository must never reach validation")

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_must_not_validate,
        repositories={},
    )

    assert summary.results[0].status == "skipped_undeclared_repository"
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert int(_git(repo, "rev-list", "--count", "HEAD")) == 1


@pytest.mark.asyncio
async def test_a_snapshot_worktree_patch_is_validated_and_kept_against_the_tree_it_deploys_onto(
    tmp_path: Path, monkeypatch
) -> None:
    from hyperloom.orchestrator.kernel import request_handlers

    worktree, base = _repo(tmp_path)
    served = tmp_path / "site-packages" / "framework"
    served.mkdir(parents=True)
    for name in ("first.py", "second.py"):
        (served / name).write_text((worktree / name).read_text(encoding="utf-8"), encoding="utf-8")
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        worktree,
        base,
        kernel_name="snapshot",
        kernel_path="first.py",
        patch=_patch(worktree, "first.py", "VALUE = 2\n"),
    )
    validated: list[dict] = []

    async def _integrate_handler(payload, *, session_dir, preapplied_git_patch, native):
        validated.append(payload)
        (served / "first.py").write_text((worktree / "first.py").read_text(encoding="utf-8"), encoding="utf-8")
        return {"status": "ok", "decision": "KEEP", "base_tput": 100.0, "new_tput": 120.0, "gain_pct": 20.0}

    monkeypatch.setattr(request_handlers, "integrate_handler", _integrate_handler)
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _state(session_dir, worktree)
    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=state,
        validator=None,
        repositories={str(worktree.resolve()): RepoBaseline(commit=base.lower(), deploy_root=served)},
    )

    assert summary.kept_count == 1
    (payload,) = validated
    assert payload["repo"] == str(worktree.resolve())
    assert payload["kernel_repo"] == str(served)
    assert payload["target_file"] == str(served / "first.py")
    entry = state.optimization_stack[-1]
    assert entry["target_file"] == str(served / "first.py")
    assert entry["framework_root"] == str(served)


@pytest.mark.asyncio
async def test_an_undo_that_cannot_finish_is_named_in_the_reason_and_stays_owed(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="target",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    session_dir = tmp_path / "session"
    session_dir.mkdir()

    async def _validate(_publication):
        (window,) = open_windows(session_dir)
        (session_dir / "runtime" / "change_windows" / window.id / "pre" / "0000").unlink()
        return {"decision": "REJECT", "new_tput": 90.0, "gain_pct": -10.0}

    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=_state(session_dir, repo),
        validator=_validate,
    )

    assert summary.kept_count == 0
    assert summary.results[0].status == "reverted_e2e_failed"
    assert "undo incomplete" in summary.results[0].reason
    assert _git(repo, "rev-parse", "HEAD").lower() == base
    assert [window.owner for window in open_windows(session_dir)] == ["kernel_rewrite_controller"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["agentx", "synthetic"])
async def test_controller_entry_uses_session_writeback_for_every_mode(tmp_path, monkeypatch, mode):
    from hyperloom.orchestrator.kernel import controller_submit
    from hyperloom.orchestrator.loop.writeback import WritebackCollaborator

    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "user_data"))
    repo, _ = _repo(tmp_path)
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    coordinator = _coordinator(session_dir, repo)
    coordinator.shared_state.benchmark_mode = mode
    phase = coordinator.phase_kernel
    monkeypatch.setattr(phase, "_kernel_rewrite_controller_timeouts", lambda: (60, 90))
    monkeypatch.setattr(
        controller_submit, "run_controller_subprocess", lambda **kwargs: {"status": "completed", "patch_count": 1}
    )
    monkeypatch.setattr(controller_submit, "record_controller_llm_usage", lambda **kwargs: None)
    callbacks = []

    async def capture_callback(**kwargs):
        callbacks.append(kwargs["session"].record_keep)
        return integration.ControllerIntegrationSummary("completed", (), 0, 0, 0)

    monkeypatch.setattr(integration, "integrate_controller_patches", capture_callback)
    await phase._run_kernel_rewrite_controller(tmp_path / "handoff", tmp_path / "output", {})

    assert coordinator.shared_state.kernel_rewrite_controller_result["integration"]["status"] == "completed"
    assert len(callbacks) == 1
    assert callbacks[0].__func__ is WritebackCollaborator.record_integrate_keep
    assert callbacks[0].__self__.shared_state is coordinator.shared_state


@pytest.mark.asyncio
async def test_a_controller_the_orchestrator_cancelled_is_not_this_cycles_result(tmp_path, monkeypatch):
    """A stop mid-Controller leaves the cycle unsettled, so the resumed entry runs a fresh Controller."""
    from hyperloom.rounds.subprocess_kill import ORCHESTRATOR_CANCELLED_RETURNCODE
    from hyperloom.orchestrator.kernel import controller_submit
    from hyperloom.orchestrator.phases.controller_settlement import kernel_controller_settled

    repo, base = _repo(tmp_path)
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    coordinator = _coordinator(session_dir, repo)
    coordinator.shared_state.kernel_optimizer = "forge"
    phase = coordinator.phase_kernel
    output = tmp_path / "cycle"
    _publish(
        ControllerLayout(output).patches_root,
        repo,
        base,
        kernel_name="published",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )
    monkeypatch.setattr(phase, "_kernel_rewrite_controller_timeouts", lambda: (60, 90))
    monkeypatch.setattr(
        controller_submit,
        "run_with_session_kill",
        lambda command, **_kwargs: subprocess.CompletedProcess(command, ORCHESTRATOR_CANCELLED_RETURNCODE, "", ""),
    )
    monkeypatch.setattr(controller_submit, "record_controller_llm_usage", lambda **kwargs: None)
    integrated: list[dict] = []

    async def _integrate(**kwargs):
        integrated.append(kwargs)
        return integration.ControllerIntegrationSummary("completed", (), 0, 0, 0)

    monkeypatch.setattr(integration, "integrate_controller_patches", _integrate)
    await phase._run_kernel_rewrite_controller(tmp_path / "handoff", output, {})

    read = controller_submit.read_controller_result(
        output_dir=output, returncode=ORCHESTRATOR_CANCELLED_RETURNCODE, timed_out=False
    )
    assert (read["status"], read["patch_count"]) == ("cancelled", 1)
    assert integrated == []
    assert coordinator.shared_state.kernel_rewrite_controller_result == {}
    assert kernel_controller_settled(coordinator.shared_state) is False


@pytest.mark.asyncio
async def test_synthetic_controller_keep_updates_state_and_stack_ledger(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="ledger",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    coordinator = _coordinator(session_dir, repo)
    state = coordinator.shared_state
    state.benchmark_mode = "synthetic"
    state.current_best = {"action": "explore", "tput": 110.0}
    state.optimization_stack = [{"action": "explore", "variant_name": "framework", "tput": 110.0}]
    state.gain_per_stack_entry = [10.0]
    state.cumulative_gain_validated = 10.0
    state.cumulative_gain_validated_stack_len = 1
    state.cumulative_gain_validated_ts = "2026-09-15T08:58:18+00:00"
    state.save(session_dir)

    async def _validate(_publication):
        return {
            "status": "ok",
            "decision": "KEEP",
            "base_tput": 110.0,
            "new_tput": 140.0,
            "gain_pct": 27.272727,
            "bench_result": {"output_throughput": 140.0},
        }

    with session_scope(session_dir):
        stack_event.record_adoption(
            stack_index=0,
            entry=state.optimization_stack[0],
            baseline_tput=100.0,
            graded=GradedComparison(
                objective="output_throughput",
                candidate=110.0,
                reference=100.0,
                verdict=VERDICT_KEEP,
            ),
        )
        stack_event.record_validation(
            stack_event.StackValidation(
                stack_len=1,
                graded=GradedComparison(
                    objective="output_throughput",
                    candidate=110.0,
                    reference=100.0,
                    verdict=VERDICT_KEEP,
                ),
                validated_gain_pct=10.0,
                source="writeback",
                measurement_basis="e2e_decision_round",
                ts=state.cumulative_gain_validated_ts,
            ),
        )

        summary = await integrate_controller_patches(
            patches_root=patches,
            session=KeepSession(
                session_dir=session_dir,
                shared_state=state,
                record_keep=coordinator.writeback.record_integrate_keep,
            ),
            repositories=_sealed(patches),
            validator=_validate,
        )
        ledger, _status = stack_event.assemble_stack_ext(
            event_parts(STACK_EVENT_SECTIONS),
            event=stack_event.stack_event_id(),
        )

    assert summary.kept_count == 1
    assert len(state.optimization_stack) == 2
    assert len(state.gain_per_stack_entry) == 2
    assert state.cumulative_gain_validated == pytest.approx(40.0)
    assert state.cumulative_gain_validated_stack_len == 2
    assert state.cumulative_gain_validated_ts != "2026-09-15T08:58:18+00:00"

    assert ledger["adoptions"]["count"] == 2
    kernel = ledger["adoptions"]["by_source"]["kernel"]
    assert kernel["count"] == 1
    assert kernel["total_gain_pct"] == 30.0
    assert kernel["by_backend"]["forge"]["count"] == 1
    assert kernel["by_backend"]["forge"]["total_gain_pct"] == 30.0
    assert ledger["validations"]["at_head"] is True
    assert ledger["validations"]["settled"]["stack_len"] == 2
    assert ledger["validated_total_gain_pct"] == pytest.approx(40.0)


@pytest.mark.asyncio
async def test_a_keep_carries_the_axes_of_the_measurement_it_was_graded_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A KEEP publishes the axes it was measured on, not the ones it replaced.

    ``current_best`` is the anchor the next candidate is graded against, so a
    promotion that carries the new output throughput beside the previous
    record's total, input and interactivity axes grades every later round
    against a measurement that was never taken.
    """
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="axes",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )

    async def _validate(_publication):
        return {
            "decision": "KEEP",
            "new_tput": 120.0,
            "gain_pct": 20.0,
            "bench_result": {
                "output_throughput": 120.0,
                "input_throughput": 1200.0,
                "total_throughput": 1320.0,
                "e2e_norm_intvty_p90": 40.0,
                "e2e_norm_intvty_p50": 40.0,
                "duration_seconds": 900.0,
                "request_error_rate": 0.0,
                **_AGENTX_EVIDENCE,
                "ttft_mean_ms": 55.0,
            },
        }

    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "user_data"))
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _coordinator(session_dir, repo).shared_state
    state.benchmark_mode = "agentx"
    state.current_best = {
        "action": "baseline",
        "tput": 100.0,
        "output_throughput": 100.0,
        "input_throughput": 900.0,
        "total_throughput": 1000.0,
        "e2e_norm_intvty_p90": 30.0,
        "e2e_norm_intvty_p50": 30.0,
        "duration_seconds": 900.0,
        "request_error_rate": 0.0,
        **_AGENTX_EVIDENCE,
        "ttft_mean_ms": 90.0,
    }

    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=state,
        validator=_validate,
    )

    assert summary.kept_count == 1
    assert state.current_best["tput"] == 120.0
    assert state.current_best["total_throughput"] == 1320.0
    assert state.current_best["input_throughput"] == 1200.0
    assert state.current_best["e2e_norm_intvty_p90"] == 40.0
    assert state.current_best["ttft_mean_ms"] == 55.0
    entry = state.optimization_stack[-1]
    assert entry["scope"] == "source_patch"
    assert entry["operator_id"]
    assert entry["base_sha"] == base
    assert entry["keep_commit"] == _git(repo, "rev-parse", "HEAD")


@pytest.mark.asyncio
async def test_an_agentx_keep_validates_its_gain_on_the_axis_it_was_graded_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agentic session's realized gain is the one its objective grades.

    The same KEEP reads as +20% on output, +32% on the throughput guard,
    and +40% on normalized interactivity. Only the interactivity gain belongs
    in the session figure, with the timestamp and stack length that let the
    ledger cross-check it.
    """
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="stamped",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )

    async def _validate(_publication):
        return {
            "decision": "KEEP",
            "new_tput": 120.0,
            "gain_pct": 40.0,
            "bench_result": {
                "output_throughput": 120.0,
                "input_throughput": 1200.0,
                "total_throughput": 1320.0,
                "e2e_norm_intvty_p90": 42.0,
                "e2e_norm_intvty_p50": 42.0,
                "duration_seconds": 900.0,
                "request_error_rate": 0.0,
                **_AGENTX_EVIDENCE,
            },
        }

    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "user_data"))
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _coordinator(session_dir, repo).shared_state
    state.benchmark_mode = "agentx"
    state.baseline_perf = {
        "output_throughput": 100.0,
        "input_throughput": 900.0,
        "total_throughput": 1000.0,
        "e2e_norm_intvty_p90": 30.0,
        "e2e_norm_intvty_p50": 30.0,
        "duration_seconds": 900.0,
        "request_error_rate": 0.0,
        **_AGENTX_EVIDENCE,
    }
    state.current_best = {
        "action": "baseline",
        "tput": 100.0,
        "output_throughput": 100.0,
        "input_throughput": 900.0,
        "total_throughput": 1000.0,
        "e2e_norm_intvty_p90": 30.0,
        "e2e_norm_intvty_p50": 30.0,
        "duration_seconds": 900.0,
        "request_error_rate": 0.0,
        **_AGENTX_EVIDENCE,
    }

    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=state,
        validator=_validate,
    )

    assert summary.kept_count == 1
    assert len(state.optimization_stack) == 1
    assert state.cumulative_gain_validated == pytest.approx(40.0)
    assert state.cumulative_gain_validated_ts
    assert state.cumulative_gain_validated_stack_len == 1
    assert len(state.gain_per_stack_entry) == 1


@pytest.mark.asyncio
async def test_a_keep_measured_below_the_anchor_does_not_lower_current_best(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The commit stands; the promotion does not.

    A patch graded against its own base can KEEP while measuring below the
    configuration already promoted this session. Publishing it as
    ``current_best`` would launch every later round on the slower recipe, so
    the lift refuses it -- without pretending the Git commit did not land.
    """
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="slower",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n"),
    )

    async def _validate(_publication):
        return {
            "decision": "KEEP",
            "new_tput": 120.0,
            "gain_pct": 20.0,
            # Fully measured, and below the promoted recipe on the axis this
            # session grades: refused for what it measured, not for what it
            # failed to report.
            "bench_result": {
                "output_throughput": 120.0,
                "input_throughput": 1200.0,
                "total_throughput": 1320.0,
                "e2e_norm_intvty_p90": 30.0,
                "e2e_norm_intvty_p50": 30.0,
                "duration_seconds": 900.0,
                "request_error_rate": 0.0,
                **_AGENTX_EVIDENCE,
            },
        }

    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "user_data"))
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _coordinator(session_dir, repo).shared_state
    state.benchmark_mode = "agentx"
    state.current_best = {
        "action": "explore",
        "tput": 150.0,
        "output_throughput": 150.0,
        "input_throughput": 1300.0,
        "total_throughput": 1450.0,
        "e2e_norm_intvty_p90": 40.0,
        "e2e_norm_intvty_p50": 40.0,
        "duration_seconds": 900.0,
        "request_error_rate": 0.0,
        **_AGENTX_EVIDENCE,
    }

    summary = await _integrate(
        patches_root=patches,
        session_dir=session_dir,
        shared_state=state,
        validator=_validate,
    )

    assert summary.results[0].status == "kept"
    assert _git(repo, "rev-parse", "HEAD").lower() != base
    assert state.current_best["tput"] == 150.0
    assert state.optimization_stack == []


@pytest.mark.asyncio
async def test_a_controller_keep_is_reinstalled_on_a_fresh_tree(tmp_path: Path) -> None:
    """A KEEP the Controller committed is part of current_best, so a resume onto a stock tree has to put it back."""
    from hyperloom.orchestrator.source_snapshot import install_source_layers, source_layer_overlay_dir

    repo, base = _repo(tmp_path)
    source = repo / "python" / "sglang" / "first.py"
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add sglang package")
    base = _git(repo, "rev-parse", "HEAD").lower()
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="reinstall",
        kernel_path="python/sglang/first.py",
        patch=_patch(repo, "python/sglang/first.py", "VALUE = 2\n"),
    )
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    coordinator = _coordinator(session_dir, repo)
    coordinator.shared_state.framework = "sglang"

    async def _validate(_publication):
        return {"status": "ok", "decision": "KEEP", "base_tput": 100.0, "new_tput": 130.0, "gain_pct": 30.0}

    summary = await integrate_controller_patches(
        patches_root=patches,
        session=KeepSession(
            session_dir=session_dir,
            shared_state=coordinator.shared_state,
            record_keep=coordinator.writeback.record_integrate_keep,
        ),
        repositories=_sealed(patches),
        validator=_validate,
    )
    assert summary.kept_count == 1
    entry = coordinator.shared_state.optimization_stack[-1]
    assert entry["source_import_root"] == "python"
    assert source_layer_overlay_dir(entry) == str(Path(entry["source_snapshot"]) / "files" / "python")
    _git(repo, "reset", "--hard", base)
    _git(repo, "clean", "-fdq")
    installed = install_source_layers(coordinator.shared_state.optimization_stack)

    assert installed.failed == []
    assert installed.unreproducible == []
    assert source.read_text(encoding="utf-8") == "VALUE = 2\n"


def _campaign_worktree(tmp_path: Path) -> tuple[Path, str]:
    """The repository a campaign over an installed package rewrites: a linked worktree of a bare snapshot."""
    seed, base = _repo(tmp_path)
    bare = tmp_path / "snapshot.git"
    _git(seed, "clone", "--quiet", "--bare", str(seed), str(bare))
    worktree = tmp_path / "snapshot.campaign"
    _git(bare, "worktree", "add", "--quiet", "-B", "campaign", str(worktree), base)
    return worktree, base


async def _keep(_publication):
    return {"status": "ok", "decision": "KEEP", "base_tput": 100.0, "new_tput": 130.0, "gain_pct": 30.0}


@pytest.mark.asyncio
async def test_a_patch_that_adds_a_file_is_committed_with_it_in_a_campaign_worktree(tmp_path: Path) -> None:
    worktree, base = _campaign_worktree(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        worktree,
        base,
        kernel_name="adds",
        kernel_path="first.py",
        patch=_patch(worktree, "first.py", "VALUE = 2\n") + _NEW_FILE_DIFF.format(path="pkg/helper.py"),
    )
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = _state(session_dir, worktree)

    summary = await _integrate(patches_root=patches, session_dir=session_dir, shared_state=state, validator=_keep)

    (result,) = summary.results
    assert result.status == "kept" and result.merge_strategy == "strict"
    assert _git(worktree, "rev-parse", "HEAD") == result.keep_commit
    assert _git(worktree, "rev-parse", "HEAD^") == base
    assert _git(worktree, "show", "--name-status", "--format=", "HEAD").split() == [
        "M",
        "first.py",
        "A",
        "pkg/helper.py",
    ]
    assert _git(worktree, "status", "--porcelain") == ""
    assert sorted(state.optimization_stack[-1]["target_files"]) == ["first.py", "pkg/helper.py"]
    assert open_windows(session_dir) == ()


@pytest.mark.asyncio
async def test_a_patch_head_already_holds_is_neither_written_nor_validated_nor_a_failure(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    patch = _patch(repo, "first.py", "VALUE = 2\n")
    (repo / "first.py").write_text("VALUE = 2\n", encoding="utf-8")
    _git(repo, "commit", "-am", "the rewrite, landed some other way")
    head = _git(repo, "rev-parse", "HEAD")
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(patches, repo, head, kernel_name="present", kernel_path="first.py", patch=patch)

    async def _validate(_publication):
        pytest.fail("a patch the repository already holds was validated")

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    coordinator = _coordinator(session_dir, repo)
    summary = await integrate_controller_patches(
        patches_root=patches,
        session=KeepSession(session_dir, coordinator.shared_state, coordinator.writeback.record_integrate_keep),
        repositories=_sealed(patches),
        validator=_validate,
    )

    (result,) = summary.results
    assert result.status == "skipped_already_present" and "already holds" in result.reason
    assert (summary.status, summary.kept_count, summary.reverted_count, summary.skipped_count) == ("completed", 0, 0, 1)
    assert _git(repo, "rev-parse", "HEAD") == head and _git(repo, "status", "--porcelain") == ""
    assert not (session_dir / "runtime" / "change_windows").exists()
    coordinator.phase_kernel._file_controller_integration_failure({"integration": summary.to_dict()})
    assert not coordinator.shared_state.last_action_failures


@pytest.mark.asyncio
async def test_a_refused_patch_beside_a_present_one_is_still_filed(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    present = _patch(repo, "first.py", "VALUE = 2\n")
    (repo / "first.py").write_text("VALUE = 2\n", encoding="utf-8")
    _git(repo, "commit", "-am", "landed")
    head = _git(repo, "rev-parse", "HEAD")
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(patches, repo, head, kernel_name="a_present", kernel_path="first.py", patch=present)
    _publish(
        patches,
        repo,
        head,
        kernel_name="b_dirty",
        kernel_path="second.py",
        patch=_patch(repo, "second.py", "VALUE = 3\n"),
    )
    (repo / "second.py").write_text("VALUE = 41\n", encoding="utf-8")
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    coordinator = _coordinator(session_dir, repo)

    summary = await integrate_controller_patches(
        patches_root=patches,
        session=KeepSession(session_dir, coordinator.shared_state, coordinator.writeback.record_integrate_keep),
        repositories=_sealed(patches),
        validator=_keep,
    )

    assert [result.status for result in summary.results] == ["skipped_already_present", "skipped_dirty_worktree"]
    assert summary.status == "no_patch_admitted"
    coordinator.phase_kernel._file_controller_integration_failure({"integration": summary.to_dict()})
    (failure,) = coordinator.shared_state.last_action_failures
    assert failure["error_class"] == "no_patch_admitted"
    assert "second.py" in str(failure) and "already holds" not in str(failure)


@pytest.mark.asyncio
async def test_an_untracked_file_where_the_patch_edits_one_is_uncommitted_work(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    (repo / "third.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", "-N", "third.py")
    patch = _patch(repo, "third.py", "VALUE = 2\n")
    _git(repo, "rm", "--quiet", "--cached", "third.py")
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(patches, repo, base, kernel_name="untracked", kernel_path="third.py", patch=patch)
    session_dir = tmp_path / "session"
    session_dir.mkdir()

    async def _validate(_publication):
        pytest.fail("a patch over the operator's untracked file was validated")

    summary = await _integrate(
        patches_root=patches, session_dir=session_dir, shared_state=_state(session_dir, repo), validator=_validate
    )

    (result,) = summary.results
    assert result.status == "skipped_dirty_worktree" and "third.py" in result.reason
    assert (repo / "third.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert _git(repo, "rev-parse", "HEAD") == base


@pytest.mark.asyncio
async def test_a_validation_the_run_cancels_takes_its_patch_back(tmp_path: Path) -> None:
    import asyncio

    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="cancelled",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n") + _NEW_FILE_DIFF.format(path="helper.py"),
    )
    session_dir = tmp_path / "session"
    session_dir.mkdir()

    async def _validate(_publication):
        assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 2\n"
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _integrate(
            patches_root=patches, session_dir=session_dir, shared_state=_state(session_dir, repo), validator=_validate
        )

    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert _git(repo, "status", "--porcelain") == ""
    assert open_windows(session_dir) == ()


class _Killed(BaseException):
    """The process dying during a validation."""


async def _killed_during_validation(tmp_path: Path, monkeypatch) -> tuple[Coordinator, Path]:
    """A session whose Controller pass died with one patch written into its repository and undecided."""
    repo, base = _repo(tmp_path)
    patches = tmp_path / "cycle" / "result" / "patches"
    _publish(
        patches,
        repo,
        base,
        kernel_name="killed",
        kernel_path="first.py",
        patch=_patch(repo, "first.py", "VALUE = 2\n") + _NEW_FILE_DIFF.format(path="helper.py"),
    )
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    coordinator = _coordinator(session_dir, repo)

    async def _validate(_publication):
        raise _Killed

    def _dies_too(_window):
        raise _Killed

    with monkeypatch.context() as dying:
        dying.setattr(change.ChangeWindow, "undo", _dies_too)
        with pytest.raises(_Killed):
            await integrate_controller_patches(
                patches_root=patches,
                session=KeepSession(session_dir, coordinator.shared_state, coordinator.writeback.record_integrate_keep),
                repositories=_sealed(patches),
                validator=_validate,
            )
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (repo / "helper.py").exists()
    return coordinator, repo


@pytest.mark.asyncio
async def test_a_pass_killed_during_validation_is_undone_by_the_resume(tmp_path: Path, monkeypatch) -> None:
    coordinator, repo = await _killed_during_validation(tmp_path, monkeypatch)
    windows = open_windows(coordinator.session_dir)
    assert len(windows) == 1
    window = windows[0]
    coordinator.writeback._resumed_from["is_resume"] = True

    report = await coordinator.writeback._resume_consistency_pass()

    (fix,) = [fix for fix in report["fixes"] if fix.get("kind") == "undid_open_change_window"]
    assert fix["window"] == window.id and fix["owner"] == "kernel_rewrite_controller"
    assert sorted(fix["restored"]) == [str(repo / "first.py"), str(repo / "helper.py")]
    assert "tree_replaced" not in fix
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert _git(repo, "status", "--porcelain") == ""
    assert open_windows(coordinator.session_dir) == ()
    assert not coordinator.shared_state.stop_reason


@pytest.mark.asyncio
async def test_a_resume_that_cannot_undo_a_killed_pass_stops_before_measuring(tmp_path: Path, monkeypatch) -> None:
    from hyperloom.orchestrator.loop._promote_outcome import IntegrateRecoveryIncomplete

    coordinator, repo = await _killed_during_validation(tmp_path, monkeypatch)
    windows = open_windows(coordinator.session_dir)
    assert len(windows) == 1
    window = windows[0]
    (coordinator.session_dir / "runtime" / "change_windows" / window.id / "pre" / "0000").unlink()
    coordinator.writeback._resumed_from["is_resume"] = True

    with pytest.raises(IntegrateRecoveryIncomplete, match="could not be undone"):
        await coordinator.writeback._resume_consistency_pass()

    assert coordinator.shared_state.stop_reason == "patch_recovery_incomplete"
    assert SharedState.load_or_init(coordinator.session_dir).stop_reason == "patch_recovery_incomplete"
    assert [record.id for record in open_windows(coordinator.session_dir)] == [window.id]


@pytest.mark.asyncio
async def test_a_patch_left_undecided_holds_new_integrations_and_specialist_snapshots(
    tmp_path: Path, monkeypatch
) -> None:
    from hyperloom.orchestrator.actions.executors.integrate_patch import IntegratePatchExecutor
    from hyperloom.orchestrator.loop.sub_agent_runner import RunnerContext
    from hyperloom.orchestrator.specialists.runner import SpecialistRunner, SpecialistSubprocessConfig
    from hyperloom.orchestrator.tests._helpers import integrate_extra
    from hyperloom.orchestrator.state.task_registry import Task

    coordinator, repo = await _killed_during_validation(tmp_path, monkeypatch)
    session_dir = coordinator.session_dir
    params = {"specialist_task_id": "spec-1", "patches": ["candidate.patch"]}
    task = Task(task_id="ti-1", kind="integrate_patch", state="queued", params=params, idempotency_key="ti-1")
    ctx = RunnerContext(task=task, lease=None, extra=integrate_extra(params))
    ctx.extra["shared_state"] = coordinator.shared_state

    result = await IntegratePatchExecutor(session_dir=session_dir)(ctx)

    assert (result["status"], result["error_class"]) == ("failed", "integrate_restore_incomplete")
    assert (repo / "first.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    runner = SpecialistRunner(subprocess_config=SpecialistSubprocessConfig(), session_dir=session_dir)
    assert runner._integrate_in_flight() is True
