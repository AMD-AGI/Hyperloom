# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The handover directory written from a session's enablement state and its round archives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hyperloom.common.active_image_env import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.contracts.enablement_handover import (
    BASE_LAUNCH_FILE,
    HANDOVER_FILE,
    Handover,
    Rebuild,
    read_base_launch,
    read_handover,
)
from hyperloom.orchestrator.bringup.trees import TreeIdentity, trees_path, write_trees
from hyperloom.orchestrator.enablement.artifacts import archived_artifact, archived_patch, archived_preimage
from hyperloom.orchestrator.enablement.handover import writer
from hyperloom.orchestrator.enablement.handover.launch import LaunchNotHandedOver
from hyperloom.orchestrator.enablement.handover.writer import (
    HandoverNotWritten,
    LaneEnd,
    MeasuredBaseline,
    handover_dir,
    write_enabled_handover,
    write_stopped_handover,
)
from hyperloom.orchestrator.enablement.recipe.setup_ledger import command_digest
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.tests._session_base import freeze_session_base
from inference_suite import parse_user_file
from inference_suite.contracts import BaseLaunch, Redacted
from inference_suite.contracts.launch import LaunchArg, LaunchEnv, LayerSource

from ._handover_session import measured_baseline

IMAGE = "sha256:" + "e" * 64
CLOSURE = {
    "interpreter": "/usr/bin/python3",
    "interpreter_tag": "3.12.3",
    "distributions": {"sglang": "0.5.21.dev1+g11b1fb21de", "torch": "2.6", "demo": "1.0"},
}
SGLANG_PATCH = "diff --git a/srt/a.py b/srt/a.py\n--- a/srt/a.py\n+++ b/srt/a.py\n@@ -1 +1 @@\n-a\n+b\n"
DOCS_PATCH = (
    "diff --git a/docs/index.md b/docs/index.md\n--- a/docs/index.md\n+++ b/docs/index.md\n@@ -1 +1 @@\n-a\n+b\n"
)
END = LaneEnd(origin="boot")


@pytest.fixture(autouse=True)
def _declared_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(IMAGE_REF_VAR, "rocm/sglang:nightly")
    monkeypatch.setenv(IMAGE_DIGEST_VAR, IMAGE)


def _session(tmp_path: Path, **enablement: Any) -> tuple[SharedState, MeasuredBaseline]:
    """A session whose repair re-set one base flag and added a flag and a variable."""
    base = freeze_session_base(tmp_path, args=("--attention-backend", "triton"), env={"BASE_ENV": "1"})
    state = SharedState.load_or_init(tmp_path)
    state.session_id, state.framework = "session-1", "sglang"
    state.enablement.environment_closure = dict(CLOSURE)
    for name, value in enablement.items():
        setattr(state.enablement, name, value)
    measured = measured_baseline(
        tmp_path,
        base,
        args=[
            LaunchArg("--attention-backend", ("fa3",), LayerSource.USER, (LayerSource.BASE,)),
            LaunchArg("--disable-cuda-graph", (), LayerSource.USER),
        ],
        env=[LaunchEnv("BASE_ENV", "1", LayerSource.BASE), LaunchEnv("SGLANG_USE_AITER", "0", LayerSource.USER)],
    )
    return state, measured


def _keep(session: Path, state: SharedState, task_id: str, patches: dict[str, str]) -> None:
    """Record a kept round and archive the patches it applied."""
    for name, text in patches.items():
        copy = archived_patch(session, task_id, name)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(text, encoding="utf-8")
    state.enablement.push_kept_round(
        task_id=task_id,
        patches=[f"/session/runs/specialist/{task_id}/patches/{name}" for name in patches],
        artifacts=[],
    )


def _written(tmp_path: Path, state: SharedState, measured: MeasuredBaseline) -> Handover:
    directory = write_enabled_handover(tmp_path, state, measured, END)
    assert directory == handover_dir(tmp_path) == tmp_path / "reports" / "enablement" / "handover"
    return read_handover(directory)


def test_a_repair_of_flags_and_env_hands_over_the_measured_launch(tmp_path: Path) -> None:
    state, measured = _session(tmp_path)

    handover = _written(tmp_path, state, measured)

    launch = parse_user_file(
        "handover", (handover_dir(tmp_path) / BASE_LAUNCH_FILE).read_bytes(), framework="sglang"
    ).launch
    assert isinstance(launch, BaseLaunch)
    assert launch.digest() == handover.launch
    assert launch.args == ("--attention-backend", "fa3", "--disable-cuda-graph")
    assert launch.env == {"BASE_ENV": "1", "SGLANG_USE_AITER": "0"}
    assert handover.components == () and handover.unexpressed == ()
    assert handover.environment.setup is None and handover.environment.files == ()
    assert handover.environment.inventory.distributions == CLOSURE["distributions"]
    assert handover.verdict.enabled and handover.verdict.rebuild is Rebuild.FROM_HANDOVER
    assert (handover.verdict.baseline_throughput, handover.verdict.accuracy) == (1500.0, 0.72)
    assert handover.verdict.accuracy_floor is None and handover.verdict.origin == "boot"
    identity = handover.identity
    assert (identity.session_id, identity.model, identity.framework, identity.board) == (
        "session-1",
        "org/model",
        "sglang",
        "mi355x",
    )
    assert (identity.tp, identity.ep, identity.workload) == (1, 1, "fixed")
    assert (identity.image_ref, identity.image_digest) == ("rocm/sglang:nightly", IMAGE)


def test_an_eval_origin_repair_states_its_floor_and_a_host_that_declares_no_image(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(IMAGE_REF_VAR)
    monkeypatch.delenv(IMAGE_DIGEST_VAR)
    state, measured = _session(tmp_path, accuracy_floor=0.6)

    handover = read_handover(write_enabled_handover(tmp_path, state, measured, LaneEnd(origin="eval")))

    assert (handover.verdict.origin, handover.verdict.accuracy_floor) == ("eval", 0.6)
    assert (handover.identity.image_ref, handover.identity.image_digest) == ("", "")


def _tree(tmp_path: Path, relative: str, *, package: bool) -> str:
    """A source tree the kept rounds patched: an importable package, or a checkout that holds one further down."""
    root = tmp_path / relative
    root.mkdir(parents=True)
    if package:
        (root / "__init__.py").write_text("", encoding="utf-8")
    return str(root)


def test_patches_are_handed_over_by_component_relative_to_upstream(tmp_path: Path) -> None:
    state, measured = _session(tmp_path, framework_root=_tree(tmp_path, "site/python/sglang", package=True))
    _keep(tmp_path, state, "round-1", {"0001-a.patch": SGLANG_PATCH})
    _keep(tmp_path, state, "round-2", {"0002-b.patch": SGLANG_PATCH.replace("a.py", "b.py")})
    write_trees([TreeIdentity("sglang-1", "/sgl-workspace/sglang/python/sglang", "1" * 40)], session_dir=tmp_path)

    handover = _written(tmp_path, state, measured)

    (component,) = handover.components
    assert component.component == "sglang" and component.applied_in_place
    assert (component.base_commit, component.dist_version) == ("1" * 40, "0.5.21.dev1+g11b1fb21de")
    assert [patch.path for patch in component.patches] == [
        "patch/sglang/0001-0001-a.patch",
        "patch/sglang/0002-0002-b.patch",
    ]
    first = (handover_dir(tmp_path) / component.patches[0].path).read_text()
    assert first.startswith("diff --git a/python/sglang/srt/a.py b/python/sglang/srt/a.py\n")
    assert handover.unexpressed == () and handover.verdict.rebuild is Rebuild.FROM_HANDOVER


def test_a_checkout_named_like_its_package_is_patched_from_the_top_of_the_repository(tmp_path: Path) -> None:
    state, measured = _session(tmp_path, framework_root=_tree(tmp_path, "src/sglang", package=False))
    placed = SGLANG_PATCH.replace("srt/a.py", "python/sglang/srt/a.py")
    stray = SGLANG_PATCH.replace("srt/a.py", "specialist_done.json")
    _keep(tmp_path, state, "round-1", {"0001-a.patch": stray + placed})
    _keep(tmp_path, state, "round-2", {"0002-scripts.patch": SGLANG_PATCH.replace("srt/a.py", "scripts/foo.py")})

    handover = _written(tmp_path, state, measured)

    (component,) = handover.components
    assert [patch.path for patch in component.patches] == ["patch/sglang/0001-0001-a.patch"]
    assert (handover_dir(tmp_path) / component.patches[0].path).read_text() == placed
    assert handover.unexpressed == ("patch:0002-scripts.patch",)
    assert handover.verdict.rebuild is Rebuild.NO


def test_a_patch_outside_every_layout_or_missing_from_the_archive_is_unexpressed(tmp_path: Path) -> None:
    state, measured = _session(tmp_path)
    _keep(tmp_path, state, "round-1", {"0001-docs.patch": DOCS_PATCH, "0002-gone.patch": SGLANG_PATCH})
    archived_patch(tmp_path, "round-1", "0002-gone.patch").unlink()

    handover = _written(tmp_path, state, measured)

    assert handover.components == ()
    assert handover.unexpressed == ("patch:0001-docs.patch", "patch:0002-gone.patch")
    assert handover.verdict.rebuild is Rebuild.NO
    assert "patch:0001-docs.patch" in handover.verdict.rebuild_reason


def test_setup_commands_are_handed_over_as_a_script_without_credentials(tmp_path: Path) -> None:
    plain = "pip install demo==1.0"
    credentialed = "pip install --index-url https://user:hunter2@pypi.example/simple private-pkg"
    arbitrary = "curl https://example.com/install.sh"
    state, measured = _session(tmp_path, setup_commands=[plain, credentialed, arbitrary])
    state.enablement.environment_closure_baseline = {"distributions": {"torch": "2.5", "gone": "0.1"}}

    handover = _written(tmp_path, state, measured)

    setup = handover.environment.setup
    assert setup.commands == (command_digest(plain),)
    assert (handover_dir(tmp_path) / setup.script.path).read_text() == f"#!/bin/sh\nset -e\n{plain}\n"
    assert handover.unexpressed == tuple(
        sorted(f"setup_commands:{command_digest(cmd)}" for cmd in (credentialed, arbitrary))
    )
    assert handover.environment.inventory.changed == {"sglang": "", "demo": "", "torch": "2.5", "gone": "0.1"}
    for path in handover_dir(tmp_path).rglob("*"):
        assert path.is_dir() or "hunter2" not in path.read_text()


def test_setup_commands_alone_leave_the_rebuild_unverified(tmp_path: Path) -> None:
    state, measured = _session(tmp_path, setup_commands=["pip install demo==1.0"])
    state.enablement.environment_closure_baseline = {"distributions": dict(CLOSURE["distributions"])}

    handover = _written(tmp_path, state, measured)

    assert handover.unexpressed == () and handover.environment.inventory.changed == {}
    assert handover.verdict.rebuild is Rebuild.UNVERIFIED


def test_installed_files_are_copied_with_what_they_replaced(tmp_path: Path) -> None:
    state, measured = _session(tmp_path)
    kept = {"target": "/opt/sglang/tables/table.py", "source": "/runs/table.py", "backup": "/runs/table.py.bak"}
    unarchived = {"target": "/opt/sglang/big weights.bin", "source": "/runs/big.bin", "backup": ""}
    state.enablement.push_kept_round(task_id="round-1", patches=[], artifacts=[kept, unarchived])
    copy = archived_artifact(tmp_path, "round-1", 0, kept["target"])
    copy.parent.mkdir(parents=True)
    copy.write_text("table = 1\n")
    archived_preimage(copy).write_text("table = 0\n")

    handover = _written(tmp_path, state, measured)

    (installed,) = handover.environment.files
    directory = handover_dir(tmp_path)
    assert installed.target == kept["target"]
    assert (directory / installed.copy.path).read_text() == "table = 1\n"
    assert (directory / installed.original.path).read_text() == "table = 0\n"
    assert handover.unexpressed == ("kept_artifacts:/opt/sglang/big_weights.bin",)
    assert handover.verdict.rebuild is Rebuild.NO


def test_a_provisioned_runtime_or_a_native_build_is_not_handed_over(tmp_path: Path) -> None:
    state, measured = _session(tmp_path, active_runtime={"source_root": "/session/enablement/stacks/a"})
    assert _written(tmp_path, state, measured).unexpressed == ("active_runtime",)

    state.enablement.active_runtime = {}
    state.enablement.build_manifest = [{"task_id": "tb-1"}, {"attempt_root": "/builds/tb-1", "ok": True}]
    handover = _written(tmp_path, state, measured)

    assert handover.unexpressed == ("active_runtime",)
    assert handover.verdict.rebuild is Rebuild.NO


def test_env_no_base_may_carry_is_left_out_and_a_credential_is_frozen(tmp_path: Path) -> None:
    state, _ = _session(tmp_path)
    base = read_base_launch(tmp_path)
    measured = measured_baseline(
        tmp_path / "second",
        base,
        args=[],
        env=[
            LaunchEnv("LD_LIBRARY_PATH", "/opt/fix/lib", LayerSource.USER),
            LaunchEnv("HF_TOKEN", "hf_secretsecretsecret", LayerSource.USER),
        ],
    )

    handover = _written(tmp_path, state, measured)

    launch = read_base_launch(handover_dir(tmp_path))
    assert handover.unexpressed == ("launch_env:LD_LIBRARY_PATH",)
    assert set(launch.env) == {"HF_TOKEN"} and isinstance(launch.env["HF_TOKEN"], Redacted)
    assert "hf_secretsecretsecret" not in (handover_dir(tmp_path) / BASE_LAUNCH_FILE).read_text()


def test_a_credential_in_the_measured_args_writes_no_handover(tmp_path: Path) -> None:
    state, _ = _session(tmp_path)
    measured = measured_baseline(
        tmp_path / "second",
        read_base_launch(tmp_path),
        args=[LaunchArg("--api-key", ("sk-secretsecretsecretsecret",), LayerSource.USER)],
        env=[],
    )

    with pytest.raises(LaunchNotHandedOver, match="credential"):
        write_enabled_handover(tmp_path, state, measured, END)
    assert list(handover_dir(tmp_path).iterdir()) == []


def test_a_baseline_that_left_no_launch_writes_no_handover(tmp_path: Path) -> None:
    state, _ = _session(tmp_path)

    with pytest.raises(HandoverNotWritten, match=r"launch\.json"):
        write_enabled_handover(tmp_path, state, MeasuredBaseline(run_dir=str(tmp_path / "none"), throughput=1.0), END)


def test_pinned_trees_that_lack_a_field_write_no_handover(tmp_path: Path) -> None:
    state, measured = _session(tmp_path)
    trees_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    trees_path(tmp_path).write_text('{"trees": [{"tree_id": "sglang-1"}]}', encoding="utf-8")

    with pytest.raises(HandoverNotWritten, match="pinned trees"):
        write_enabled_handover(tmp_path, state, measured, END)
    assert not (handover_dir(tmp_path) / HANDOVER_FILE).exists()


def test_a_combo_that_booted_without_a_keep_reads_its_closure_now(tmp_path: Path, monkeypatch) -> None:
    state, measured = _session(tmp_path, environment_closure={})
    probed: list[str] = []

    def _probe(_params, _evidence, *, framework, materialized_config):
        probed.append(framework)
        return dict(CLOSURE), {}

    monkeypatch.setattr(writer.keep_probe, "probe_keep_environment", _probe)
    assert _written(tmp_path, state, measured).environment.inventory.interpreter_tag == "3.12.3"
    assert probed == ["sglang"]

    monkeypatch.setattr(writer.keep_probe, "probe_keep_environment", lambda *_a, **_k: ({}, {}))
    handover = _written(tmp_path, state, measured)
    assert handover.environment.inventory is None and handover.unexpressed == ("environment_closure",)


def test_a_lane_that_did_not_enable_the_combo_hands_over_its_verdict_alone(tmp_path: Path) -> None:
    state, measured = _session(tmp_path, setup_commands=["pip install demo==1.0"])
    write_enabled_handover(tmp_path, state, measured, END)

    directory = write_stopped_handover(
        tmp_path, state, LaneEnd(origin="eval", stop_reason="enablement_attempts_exhausted")
    )

    handover = read_handover(directory)
    assert sorted(path.name for path in directory.iterdir()) == [HANDOVER_FILE]
    assert handover.launch is None and handover.components == () and handover.unexpressed == ()
    assert not handover.verdict.enabled and handover.verdict.rebuild is Rebuild.NO
    assert (handover.verdict.origin, handover.verdict.stop_reason) == ("eval", "enablement_attempts_exhausted")
    assert handover.identity.model == "org/model"


def test_a_session_that_froze_no_base_has_no_stopped_handover(tmp_path: Path) -> None:
    state = SharedState(session_id="session-1", framework="sglang")
    state.save(tmp_path)

    with pytest.raises(HandoverNotWritten, match="froze no base launch"):
        write_stopped_handover(tmp_path, state, LaneEnd(origin="boot", stop_reason="environment_fault"))
