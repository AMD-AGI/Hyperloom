# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The two pieces that let the forge-loop drive a fusion."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from kernelforge.workflows.forge_fusion import campaign as campaign_module
from kernelforge.workflows.forge_fusion.campaign import (
    CLOSING_RESERVE_SEC,
    CampaignBrief,
    CampaignPaths,
    CampaignRuntime,
    CampaignWorkspace,
    build_campaign_program_md,
    build_forge_loop_command,
    committed_tree_id,
    fused_module_path,
    recipe_deadline_unix,
    run_recipe_campaign,
)
from kernelforge.workflows.forge_fusion.models import Recipe
from kernelforge.workflows.forge_fusion.shadow_repo import (
    SHADOW_BRANCH,
    SHADOW_GIT_DIRNAME,
    ensure_git_workspace,
    reclaim_killed_shadow,
)


def _recipe(**over) -> Recipe:
    base = dict(
        pattern_id="residual_add_rmsnorm",
        description="Fold residual-add into RMSNorm.",
        env_flag="LFM2_FUSED_RESIDUAL",
        source_file="/sgl/models/lfm2.py",
        source_hints=["+ residual"],
        fusion_math="y, residual = norm(x + residual)",
        eager_reference_hint="Import RMSNorm; compare.",
        shapes={"hidden_size": 2048},
        matched_categories=["rmsnorm"],
        trigger_share=0.3,
    )
    base.update(over)
    return Recipe(**base)


def _git_commit(tmp_path: Path, message: str) -> str:
    """Commit every tracked modification the way the loop's keep does, and name it."""
    run = ["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*run, "add", "-A"], check=True, capture_output=True)
    subprocess.run([*run, "commit", "-q", "-m", message, "--no-gpg-sign"], check=True, capture_output=True)
    return subprocess.run(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def _committed_candidate(tmp_path: Path) -> tuple[Recipe, str]:
    """A workspace whose HEAD holds one candidate's tracked tree."""
    source = tmp_path / "models" / "lfm2.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("def forward(x):\n    return fused(x)\n", encoding="utf-8")
    recipe = _recipe(source_file=str(source))
    fused = Path(fused_module_path(recipe))
    fused.write_text("def fused(x):\n    return x\n", encoding="utf-8")
    # Tracked but named by no recipe: the loop stages it into the same commit.
    (tmp_path / "models" / "bench_notes.py").write_text("SHAPES = (16,)\n", encoding="utf-8")

    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True, capture_output=True)
    return recipe, _git_commit(tmp_path, "candidate")


def _framework_tree(tmp_path: Path) -> tuple[Path, Path]:
    """An installed framework package with a neighbouring wheel beside it."""
    install_root = tmp_path / "site-packages"
    package = install_root / "sglang" / "layers"
    package.mkdir(parents=True)
    (install_root / "sglang" / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    source = package / "lfm2.py"
    source.write_text("def forward(x):\n    return x\n", encoding="utf-8")
    neighbour = install_root / "torch"
    neighbour.mkdir()
    (neighbour / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    (neighbour / "big.so").write_bytes(b"\0" * 4096)
    return install_root, source


def _git_out(shadow, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=shadow.root,
        capture_output=True,
        text=True,
        env={**os.environ, **shadow.env},
        check=True,
    ).stdout


def _make_checkout(root: Path) -> str:
    """Turn ``root`` into the developer's own repository and return its HEAD."""
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "user base",
            "--no-gpg-sign",
        ],
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


class TestShadowRepo:
    def test_only_the_framework_package_is_indexed(self, tmp_path):
        """A pip install sits beside gigabytes that are no campaign's business."""
        root, source = _framework_tree(tmp_path)

        shadow = ensure_git_workspace(str(root), str(source), git_dir=str(tmp_path / "out" / "shadow.git"))

        tracked = _git_out(shadow, "ls-files").split()
        assert "sglang/layers/lfm2.py" in tracked
        assert not any(path.startswith("torch") for path in tracked)
        # The exclude also keeps git from WALKING the neighbour, which is what makes every later status cheap rather
        # than merely correct.
        assert not any(
            path.startswith("torch") for path in _git_out(shadow, "ls-files", "--others", "--exclude-standard").split()
        )

    def test_a_killed_runs_candidate_is_taken_back_out_of_the_framework_tree(self, tmp_path):
        """A hard kill skips the run's own reset, and the tree is what the next server boots."""
        root, source = _framework_tree(tmp_path)
        user_head = _make_checkout(root)
        placeholder = source.parent / "lfm2_fused_residual.py"
        out = tmp_path / "out"
        shadow = ensure_git_workspace(
            str(root),
            str(source),
            git_dir=str(out / SHADOW_GIT_DIRNAME),
            extra_paths=(str(placeholder),),
        )
        source.write_text("from .lfm2_fused_helper import fused as forward\n", encoding="utf-8")
        helper = source.parent / "lfm2_fused_helper.py"
        helper.write_text("def fused(x):\n    return x\n", encoding="utf-8")

        assert reclaim_killed_shadow(str(out)) == shadow.root

        assert source.read_text(encoding="utf-8") == "def forward(x):\n    return x\n"
        assert not helper.exists(), "the hook's module must not outlive the hook"
        assert not placeholder.exists()
        assert not (out / SHADOW_GIT_DIRNAME).exists()
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
        assert head.stdout.strip() == user_head

    def test_a_run_that_reset_its_own_tree_leaves_nothing_to_reclaim(self, tmp_path):
        root, source = _framework_tree(tmp_path)
        out = tmp_path / "out"
        ensure_git_workspace(str(root), str(source), git_dir=str(out / SHADOW_GIT_DIRNAME)).dispose()

        assert reclaim_killed_shadow(str(out)) == ""

    def test_a_source_outside_the_root_is_refused(self, tmp_path):
        """Nothing can be indexed for a file the export root does not contain."""
        root, _source = _framework_tree(tmp_path)
        stranger = tmp_path / "elsewhere.py"
        stranger.write_text("x = 1\n", encoding="utf-8")

        assert ensure_git_workspace(str(root), str(stranger), git_dir=str(tmp_path / "out" / "shadow.git")) is None


class TestCampaignCommand:
    def test_the_loop_is_told_who_owns_what(self, tmp_path):
        cmd = build_forge_loop_command(
            _recipe(),
            CampaignPaths(
                workspace="/fw",
                driver_path="/out/driver.py",
                experiments_dir="/out/exp",
                result_json="/out/r.json",
                program_md_file="/out/p.md",
            ),
            runtime=CampaignRuntime(gpu_target="gfx950"),
            fused_module="/sgl/models/lfm2_fused_residual_add_rmsnorm.py",
        )
        assert "forge-loop" in cmd
        assert cmd[cmd.index("--kernel-backend") + 1] == "fusion"
        assert cmd[cmd.index("--task-type") + 1] == "repository"
        # The loop refuses an unnamed / main / master branch, and a shadow repository is freshly initialized onto
        # exactly one of those.
        assert cmd[cmd.index("--git-branch") + 1] == SHADOW_BRANCH
        assert SHADOW_BRANCH not in {"", "main", "master"}
        # Discovery and the harness are the pipeline's.
        assert "--no-prepare-task" in cmd
        # The fused module is an entry point too, or the loop orients on a model file and never sees where the kernel
        # actually lives.
        assert cmd[cmd.index("--source-files") + 1] == (
            "/sgl/models/lfm2.py,/sgl/models/lfm2_fused_residual_add_rmsnorm.py"
        )

    @pytest.mark.parametrize(("deadline", "told"), [(1792893600.5, True), (0.0, False)])
    def test_the_loop_finishes_by_its_recipes_deadline(self, deadline, told):
        """A loop sized on its own default outlived a caller with less time and was killed before exporting a keeper."""
        cmd = build_forge_loop_command(
            _recipe(),
            CampaignPaths(
                workspace="/fw",
                driver_path="/out/driver.py",
                experiments_dir="/out/exp",
                result_json="/out/r.json",
                program_md_file="/out/p.md",
            ),
            runtime=CampaignRuntime(deadline_unix=deadline),
        )
        if told:
            assert float(cmd[cmd.index("--deadline-unix") + 1]) == deadline
        else:
            assert "--deadline-unix" not in cmd

    def test_each_recipe_is_dealt_its_share_of_what_the_run_has_left(self):
        """Recipes run one after another, so one deadline handed to all lets the first spend every recipe's time."""
        start = 1792893600.0
        run_end = start + 1800.0
        now, deadlines = start, []
        for recipes_left in (3, 2, 1):
            deadline = recipe_deadline_unix(run_end, recipes_left, now)
            deadlines.append(deadline)
            now = deadline

        assert start < deadlines[0] < deadlines[1] < deadlines[2]
        assert deadlines[2] <= run_end - CLOSING_RESERVE_SEC
        assert recipe_deadline_unix(0.0, 3, start) == 0.0, "no run deadline leaves each loop its default budget"

    def test_the_callers_agent_runtime_reaches_the_process_that_edits(self, tmp_path):
        """The loop resolves its own runtime from Config defaults otherwise."""
        cmd = build_forge_loop_command(
            _recipe(),
            CampaignPaths(
                workspace="/fw",
                driver_path="/out/driver.py",
                experiments_dir="/out/exp",
                result_json="/out/r.json",
                program_md_file="/out/p.md",
            ),
            runtime=CampaignRuntime(agent_backend="codex", agent_sandbox_mode="workspace-write"),
        )
        assert cmd[cmd.index("--agent-backend") + 1] == "codex"
        assert cmd[cmd.index("--agent-sandbox-mode") + 1] == "workspace-write"

    def test_the_task_document_names_the_only_writable_module(self, tmp_path):
        program = build_campaign_program_md(
            _recipe(),
            CampaignBrief(
                harness_path="/out/kernel_harness.py", fused_module="/sgl/models/lfm2_fused_residual_add_rmsnorm.py"
            ),
        )
        assert "/sgl/models/lfm2_fused_residual_add_rmsnorm.py" in program
        assert "Do NOT create any other new module." in program

    def test_the_authoring_pass_gets_no_harness_section(self, tmp_path):
        """It states its own contract, which is to WRITE the file."""
        program = build_campaign_program_md(_recipe(), CampaignBrief(harness_path=""))

        assert "harness" not in program.lower()

    def test_a_campaign_writes_its_driver_and_task_document(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            campaign_module.subprocess,
            "Popen",
            lambda *a, **k: (_ for _ in ()).throw(OSError("no forge-loop here")),
        )
        outcome = run_recipe_campaign(
            _recipe(),
            CampaignWorkspace(root=str(tmp_path), output_dir=str(tmp_path)),
            CampaignBrief(
                harness_path=str(tmp_path / "kernel_harness.py"), experience="earlier: parity failed at 12 dB"
            ),
        )
        written = {p.name for p in tmp_path.iterdir() if p.is_file()}
        assert "driver_residual_add_rmsnorm.py" in written
        assert "program_residual_add_rmsnorm.md" in written
        program = (tmp_path / "program_residual_add_rmsnorm.md").read_text()
        assert "LFM2_FUSED_RESIDUAL" in program
        assert "earlier: parity failed at 12 dB" in program
        assert outcome.result.kept is False
        assert "CAMPAIGN FAILED" in outcome.result.note

    def _campaign_with_result(self, tmp_path, monkeypatch, payload, reports=(), *, recipe=None):
        """Run a campaign whose forge-loop writes ``payload`` to --result-json."""
        recipe = recipe or _recipe()
        result_json = tmp_path / "forge_loop_residual_add_rmsnorm.json"
        report_log = tmp_path / "harness_reports_residual_add_rmsnorm.jsonl"

        class _Proc:
            stdout = iter(["Experiment: exp-1\n"])
            returncode = 0

            def wait(self, timeout=None):
                return 0

        real_popen = subprocess.Popen

        def fake_popen(cmd, *a, **k):
            # Only the forge-loop is stubbed; the campaign's own git plumbing has to really run.
            if cmd and cmd[0] == "git":
                return real_popen(cmd, *a, **k)
            result_json.write_text(json.dumps(payload), encoding="utf-8")
            report_log.write_text("".join(json.dumps(r) + "\n" for r in reports), encoding="utf-8")
            return _Proc()

        monkeypatch.setattr(campaign_module.subprocess, "Popen", fake_popen)
        return run_recipe_campaign(
            recipe,
            CampaignWorkspace(root=str(tmp_path), output_dir=str(tmp_path)),
            CampaignBrief(harness_path=str(tmp_path / "kernel_harness.py"), fused_module=fused_module_path(recipe)),
        )

    def test_a_campaign_that_beat_the_bar_is_kept(self, tmp_path, monkeypatch):
        recipe, commit = _committed_candidate(tmp_path)
        outcome = self._campaign_with_result(
            tmp_path,
            monkeypatch,
            {
                "mean_case_speedup": 1.21,
                "total_speedup": 1.21,
                "baseline_ms": 100.0,
                "best_ms": 82.6,
                "improved": True,
                "best_iteration": 3,
                "best_commit": commit,
                "experiment_id": "exp-1",
            },
            reports=[
                {
                    "compiled": True,
                    "skipped": False,
                    "eager_us": 120.0,
                    "fused_us": 96.0,
                    "parity": [{"snr_db": 51.0, "max_abs_err": 2e-05, "label": "T16"}],
                    "tracked_tree": committed_tree_id(str(tmp_path), commit),
                }
            ],
            recipe=recipe,
        )

        assert outcome.result.kept is True
        assert outcome.result.correctness_passed is True
        assert outcome.result.kernel_speedup == 1.21
        assert outcome.result.max_abs_err == 2e-05
        assert outcome.experiment_id == "exp-1"

    def test_a_campaign_below_the_fusion_bar_is_not_kept(self, tmp_path, monkeypatch):
        """The loop keeps on its own smaller margin; the fusion bar is 1.03."""
        outcome = self._campaign_with_result(
            tmp_path,
            monkeypatch,
            {
                "mean_case_speedup": 1.01,
                "baseline_ms": 100.0,
                "best_ms": 99.0,
                "improved": True,
                "best_iteration": 2,
                "experiment_id": "exp-1",
            },
        )

        assert outcome.result.kept is False
        assert outcome.result.kernel_speedup == 1.01

    def _campaign_won_on_time(self, tmp_path, monkeypatch, *, eager_launches, fused_launches):
        """A campaign the loop kept on timing alone, with the given launch counts."""
        recipe, commit = _committed_candidate(tmp_path)
        return self._campaign_with_result(
            tmp_path,
            monkeypatch,
            {
                "mean_case_speedup": 1.25,
                "baseline_ms": 0.120,
                "best_ms": 0.096,
                "improved": True,
                "best_iteration": 3,
                "best_commit": commit,
                "experiment_id": "exp-1",
            },
            reports=[
                {
                    "compiled": True,
                    "skipped": False,
                    "eager_us": 120.0,
                    "fused_us": 96.0,
                    "parity": [{"snr_db": 55.0, "max_abs_err": 1e-06, "label": "a"}],
                    "eager_launches": eager_launches,
                    "fused_launches": fused_launches,
                    "tracked_tree": committed_tree_id(str(tmp_path), commit),
                }
            ],
            recipe=recipe,
        )

    def test_a_loop_keeper_that_added_launches_is_refused(self, tmp_path, monkeypatch):
        """The loop scores on time, so it can keep a candidate that costs a launch."""
        outcome = self._campaign_won_on_time(tmp_path, monkeypatch, eager_launches=6, fused_launches=7)

        assert outcome.result.kept is False
        assert outcome.result.kernel_speedup == 1.25  # it really was faster
        assert "REJECTED" in outcome.result.note
        assert "ADDS launches: 6 -> 7" in outcome.result.note

    def test_a_crashed_campaign_does_not_report_the_previous_runs_keep(self, tmp_path, monkeypatch):
        """The result file outlives the run that wrote it."""
        stale = tmp_path / "forge_loop_residual_add_rmsnorm.json"
        stale.write_text(json.dumps({"mean_case_speedup": 1.4}), encoding="utf-8")

        class _Proc:
            stdout = iter(["boom\n"])

            def wait(self, timeout=None):
                return 1

        monkeypatch.setattr(campaign_module.subprocess, "Popen", lambda *a, **k: _Proc())
        outcome = run_recipe_campaign(
            _recipe(),
            CampaignWorkspace(root=str(tmp_path), output_dir=str(tmp_path)),
            CampaignBrief(harness_path=str(tmp_path / "kernel_harness.py")),
        )

        assert outcome.result.kept is False
        assert outcome.result.kernel_speedup is None
        assert "exited 1" in outcome.result.note
        assert not stale.exists(), "the stale result must be gone before the run"

    def test_a_commit_no_report_measured_is_not_a_verified_recipe(self, tmp_path, monkeypatch):
        """The manifest this feeds is the authoritative record, so an unmeasured commit says so."""
        recipe, commit = _committed_candidate(tmp_path)
        outcome = self._campaign_with_result(
            tmp_path,
            monkeypatch,
            {
                "mean_case_speedup": 1.21,
                "baseline_ms": 0.120,
                "best_ms": 0.099,
                "improved": True,
                "best_iteration": 2,
                "best_commit": commit,
                "experiment_id": "exp-1",
            },
            recipe=recipe,
        )

        assert outcome.result.correctness_passed is False
        assert outcome.result.kept is False
        assert outcome.result.eager_us is None
        assert outcome.result.max_abs_err is None
        assert "no harness report benchmarked that tree" in outcome.result.note
        # The loop's own number survives; it is the parity claim that is missing.
        assert outcome.result.kernel_speedup == 1.21
