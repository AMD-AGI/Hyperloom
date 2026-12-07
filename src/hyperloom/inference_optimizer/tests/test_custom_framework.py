# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``custom`` framework: an operator's workload, supplied at launch."""

from __future__ import annotations

import os

import pytest
import yaml


class TestRegistryEntry:
    def test_custom_is_offered_by_the_cli(self):
        from hyperloom.inference_optimizer.cli import parser as cli_parser

        p = cli_parser._build_parser()
        ns = p.parse_args(["optimize", "--framework", "custom", "--model", "/m"])
        assert ns.framework == "custom"


class TestConfigResolution:
    @pytest.mark.parametrize("stem", ["baseline", "profile"])
    def test_the_custom_configs_declare_the_scriptable_contract(self, stem):
        """A serving default here would boot a server for a server-less run."""
        from hyperloom.inference_optimizer.session.paths import asset_root

        cfg = yaml.safe_load((asset_root() / "assets" / "configs" / f"{stem}_custom.yaml").read_text())
        bench = cfg["benchmark"]
        assert bench["framework"] == "custom"
        assert bench["workload_kind"] == "scriptable"
        assert bench["server_lifecycle"]["enabled"] is False

    def test_the_custom_configs_pin_no_workload_of_their_own(self):
        """Hyperloom cannot know the operator's knobs, so it must invent none."""
        from hyperloom.inference_optimizer.session.paths import asset_root

        cfg = yaml.safe_load((asset_root() / "assets" / "configs" / "baseline_custom.yaml").read_text())
        assert set(cfg["benchmark"]["envs"]) == {"TP", "PATH"}


class TestEntrypointAndCheckout:
    def _bench(self) -> dict:
        return {"framework": "custom"}

    def test_the_lone_script_in_the_directory_is_the_entrypoint(self, tmp_path, monkeypatch):
        """What an operator with one script for one machine actually has."""
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "run_whatever.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))

        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert bench["benchmark_script"] == str(scripts / "run_whatever.sh")

    def test_the_runner_suffixed_script_wins_over_a_sibling(self, tmp_path, monkeypatch):
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "custom_mi355x.sh").write_text("#!/bin/sh\n")
        (scripts / "other.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))

        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert bench["benchmark_script"] == str(scripts / "custom_mi355x.sh")

    def test_a_family_board_resolves_its_own_name_not_the_family_one(self, tmp_path, monkeypatch):
        """The suffix is the board itself: mi325x is not folded into mi300x."""
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "custom_mi300x.sh").write_text("#!/bin/sh\n")
        (scripts / "custom_mi325x.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))

        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi325x", explicit_benchmark_script=False)
        assert bench["benchmark_script"] == str(scripts / "custom_mi325x.sh")

    def test_an_ambiguous_directory_picks_nothing(self, tmp_path, monkeypatch):
        """Two unnamed scripts is a question, not a default; let it surface."""
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "a.sh").write_text("#!/bin/sh\n")
        (scripts / "b.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))

        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert "benchmark_script" not in bench

    def test_a_machine_nothing_names_picks_no_board_suffixed_script(self, tmp_path, monkeypatch):
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "custom_mi355x.sh").write_text("#!/bin/sh\n")
        (scripts / "other.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))
        monkeypatch.delenv("GPU_TYPE", raising=False)
        monkeypatch.delenv("RUNNER_TYPE", raising=False)

        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type=None, explicit_benchmark_script=False)
        assert "benchmark_script" not in bench

    def test_an_explicit_script_is_never_overwritten(self, tmp_path, monkeypatch):
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "custom_mi355x.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))

        bench = {"framework": "custom", "benchmark_script": "/chosen/by/operator.sh"}
        fr.apply_scriptable_runtime_defaults(bench, {}, gpu_type="mi355x", explicit_benchmark_script=True)
        assert bench["benchmark_script"] == "/chosen/by/operator.sh"

    def test_the_checkout_reaches_the_orchestrator_env(self, tmp_path, monkeypatch):
        """PolicyGate reads os.environ; a path only in the YAML is invisible."""
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        repo = tmp_path / "my-framework"
        repo.mkdir()
        # setenv, not delenv: the helper under test writes os.environ directly, and monkeypatch only restores keys it
        # recorded. delenv on an absent key records nothing, so the write would outlive the test and land in the
        # source-root allowlist every later test computes.
        monkeypatch.setenv("CUSTOM_REPO_PATH", "")
        monkeypatch.setenv("CUSTOM_DIR", "")
        monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(repo))

        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert envs["CUSTOM_REPO_PATH"] == str(repo)
        assert envs["CUSTOM_DIR"] == str(repo)
        assert os.environ.get("CUSTOM_REPO_PATH") == str(repo)
        # The generic name has to travel in the config, not just os.environ: a Ray worker inherits the raylet's
        # environment from whenever it booted, and a stale checkout there wins over anything published afterwards.
        assert envs["FRAMEWORK_REPO_PATH"] == str(repo)

    def test_extra_env_pins_reach_the_benchmark_config(self, monkeypatch):
        """The operator's only channel for their own knobs has to land in envs."""
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", '{"MYFW_STEPS": "50", "MYFW_CKPT": "/w/x.pt"}')
        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert envs["MYFW_STEPS"] == "50"
        assert envs["MYFW_CKPT"] == "/w/x.pt"

    def test_a_config_value_outranks_an_extra_env_pin(self, monkeypatch):
        """setdefault, not overwrite: a variant's override still has to win."""
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", '{"MYFW_STEPS": "50"}')
        bench, envs = self._bench(), {"MYFW_STEPS": "4"}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert envs["MYFW_STEPS"] == "4"

    def test_an_unparseable_pin_does_not_take_the_run_down(self, monkeypatch):
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "{not json")
        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert envs == {}

    def test_extra_env_pins_stay_out_of_other_frameworks(self, monkeypatch):
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", '{"MYFW_STEPS": "50"}')
        envs: dict = {}
        fr.apply_scriptable_runtime_defaults(
            {"framework": "xdit"}, envs, gpu_type="mi355x", explicit_benchmark_script=False
        )
        assert "MYFW_STEPS" not in envs

    def test_the_helpers_stay_inert_for_other_frameworks(self, tmp_path, monkeypatch):
        from hyperloom.orchestrator.actions.executors.workload import _framework_runtime as fr

        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "custom_mi355x.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))

        bench = {"framework": "xdit"}
        envs: dict = {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert "CUSTOM_REPO_PATH" not in envs
        assert "custom_mi355x.sh" not in str(bench.get("benchmark_script") or "")


class TestMeasurementContract:
    """What replaces the hand-written blacklists for an operator's workload."""

    def _grid(self, payload):
        from hyperloom.orchestrator.actions.executors.explore_prefilter.grid_payload import grid_variants_from_payload

        return grid_variants_from_payload(payload)

    def test_overwriting_a_pinned_env_is_dropped(self):
        """Same output, different measurement: the quality gate cannot see it."""
        from hyperloom.orchestrator.actions.executors.explore_prefilter.launch_filters import (
            filter_operator_pinned_envs,
        )

        grid = self._grid([{"name": "halve_repeats", "extra_envs": {"MYFW_REPEATS": "1"}}])
        kept, dropped = filter_operator_pinned_envs(grid, {"MYFW_REPEATS": 3})
        assert kept == []
        assert "MYFW_REPEATS" in dropped[0][1]

    def test_adding_an_unpinned_env_is_the_point_of_exploring(self):
        from hyperloom.orchestrator.actions.executors.explore_prefilter.launch_filters import (
            filter_operator_pinned_envs,
        )

        grid = self._grid([{"name": "new_knob", "extra_envs": {"MYFW_CACHE": "1"}}])
        kept, dropped = filter_operator_pinned_envs(grid, {"MYFW_REPEATS": 3})
        assert [v.name for v in kept] == ["new_knob"]
        assert dropped == []

    def test_the_key_match_ignores_case(self):
        from hyperloom.orchestrator.actions.executors.explore_prefilter.launch_filters import (
            filter_operator_pinned_envs,
        )

        grid = self._grid([{"name": "lower", "extra_envs": {"myfw_repeats": "1"}}])
        kept, _ = filter_operator_pinned_envs(grid, {"MYFW_REPEATS": 3})
        assert kept == []

    def test_a_baseline_that_pins_nothing_constrains_nothing(self):
        from hyperloom.orchestrator.actions.executors.explore_prefilter.launch_filters import (
            filter_operator_pinned_envs,
        )

        grid = self._grid([{"name": "anything", "extra_envs": {"MYFW_X": "1"}}])
        kept, dropped = filter_operator_pinned_envs(grid, {})
        assert len(kept) == 1 and dropped == []

    def test_a_config_replay_carries_the_pinned_values_by_construction(self):
        """It reproduces a measured config; reading that as an edit strands it."""
        from hyperloom.orchestrator.actions.executors.explore_prefilter.launch_filters import (
            filter_operator_pinned_envs,
        )

        grid = self._grid(
            [
                {
                    "name": "geak_revalidate",
                    "extra_envs": {"MYFW_REPEATS": "3"},
                    "provenance": "geak_revalidate",
                }
            ]
        )
        kept, dropped = filter_operator_pinned_envs(grid, {"MYFW_REPEATS": 3})
        assert [v.name for v in kept] == ["geak_revalidate"]
        assert dropped == []

    @pytest.mark.parametrize(
        ("framework", "expected"),
        [
            pytest.param("xdit", ["flip_pinned", "new_knob"], id="shipped_framework_keeps_its_ab_leg"),
            pytest.param("custom", ["new_knob"], id="custom_drops_the_measurement_edit"),
        ],
    )
    def test_only_custom_drops_a_variant_that_edits_a_pinned_env(self, framework, expected, tmp_path, monkeypatch):
        """A shipped baseline pins knobs at their off value for explore to flip."""
        from hyperloom.orchestrator.actions.executors.explore import _ExploreRound

        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", "")
        rnd = _ExploreRound.__new__(_ExploreRound)
        rnd.params = {
            "grid": [
                {"name": "flip_pinned", "extra_envs": {"MYFW_REPEATS": "1"}},
                {"name": "new_knob", "extra_envs": {"MYFW_CACHE": "1"}},
            ]
        }
        rnd.ss = None
        rnd.framework = framework
        rnd.yaml_envs = {"MYFW_REPEATS": "3"}
        rnd.output_root = tmp_path
        rnd.base_remove_args = []
        rnd.base_unset_envs = []
        rnd.args_mode = "append"
        rnd._resolve_grid()
        assert [gv.name for gv in rnd.grid] == expected


class TestLaunchValidation:
    def _args(self, **kw):
        from argparse import Namespace

        return Namespace(framework_path=None, benchmark_scripts_dir=None, **kw)

    def test_custom_without_its_paths_exits_instead_of_running(self, monkeypatch):
        """Failing here beats failing at the first benchmark, half an hour in."""
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

        monkeypatch.setenv("FRAMEWORK_REPO_PATH", "")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", "")
        with pytest.raises(SystemExit) as exc:
            _apply_operator_supplied_paths(self._args(), "custom")
        assert exc.value.code == 2

    def test_a_path_that_is_not_a_directory_exits(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

        monkeypatch.setenv("FRAMEWORK_REPO_PATH", "")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", "")
        args = self._args()
        args.framework_path = str(tmp_path / "does-not-exist")
        with pytest.raises(SystemExit) as exc:
            _apply_operator_supplied_paths(args, "custom")
        assert exc.value.code == 2

    def test_the_flags_publish_the_env_the_executors_read(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

        repo, scripts = tmp_path / "fw", tmp_path / "sc"
        repo.mkdir()
        scripts.mkdir()
        monkeypatch.setenv("FRAMEWORK_REPO_PATH", "")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", "")
        args = self._args()
        args.framework_path = str(repo)
        args.benchmark_scripts_dir = str(scripts)

        _apply_operator_supplied_paths(args, "custom")
        assert os.environ["FRAMEWORK_REPO_PATH"] == str(repo.resolve())
        assert os.environ["HYPERLOOM_BYPASS_SCRIPTS_DIR"] == str(scripts.resolve())

    def test_a_shipped_framework_keeps_its_backend_freedom(self, monkeypatch):
        """The gate is scoped to custom; xdit/sglang launches are untouched."""
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

        for framework in ("sglang", "vllm", "xdit"):
            args = self._args()
            if framework == "xdit":
                args.xdit_model_name = "FLUX.2-dev"
            _apply_operator_supplied_paths(args, framework)

    def test_xdit_resume_accepts_env_without_flag(self, monkeypatch):
        """On resume, _restore exports XDIT_MODEL_NAME; apply must accept it."""
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

        monkeypatch.setenv("XDIT_MODEL_NAME", "FLUX.2-dev")
        args = self._args()
        _apply_operator_supplied_paths(args, "xdit")
        assert os.environ["XDIT_MODEL_NAME"] == "FLUX.2-dev"

    def test_xdit_without_flag_or_env_exits(self, monkeypatch):
        """Neither flag nor env → exit 2."""
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

        monkeypatch.delenv("XDIT_MODEL_NAME", raising=False)
        args = self._args()
        with pytest.raises(SystemExit) as exc:
            _apply_operator_supplied_paths(args, "xdit")
        assert exc.value.code == 2

    def test_an_exported_env_outranks_the_flag(self, monkeypatch, tmp_path):
        """Matches every other path override in the loop."""
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

        repo = tmp_path / "fw"
        repo.mkdir()
        monkeypatch.setenv("FRAMEWORK_REPO_PATH", "/already/exported")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", "/already/exported")
        args = self._args()
        args.framework_path = str(repo)

        _apply_operator_supplied_paths(args, "custom")
        assert os.environ["FRAMEWORK_REPO_PATH"] == "/already/exported"

    def test_an_exported_xdit_model_name_outranks_the_flag(self, monkeypatch):
        """XDIT_MODEL_NAME follows the same env-wins rule as the path overrides."""
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

        monkeypatch.setenv("XDIT_MODEL_NAME", "black-forest-labs/FLUX.2-dev")
        _apply_operator_supplied_paths(self._args(xdit_model_name="stale/override"), "xdit")
        assert os.environ["XDIT_MODEL_NAME"] == "black-forest-labs/FLUX.2-dev"


class TestEntrypointFailFast:
    def _args(self, **kw):
        from argparse import Namespace

        return Namespace(framework_path=None, benchmark_scripts_dir=None, **kw)

    @pytest.fixture(autouse=True)
    def _no_custom_checkout(self, monkeypatch):
        monkeypatch.setenv("CUSTOM_REPO_PATH", "")
        monkeypatch.setenv("CUSTOM_DIR", "")

    def test_an_empty_scripts_dir_exits_listing_candidates(self, monkeypatch, tmp_path, capsys):
        """Failing here beats looping round_nonzero_invalid_measurement for hours."""
        from hyperloom.inference_optimizer.cli.session_setup import _require_custom_entrypoint

        repo, scripts = tmp_path / "fw", tmp_path / "sc"
        repo.mkdir()
        scripts.mkdir()
        monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(repo))
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))
        monkeypatch.delenv("INFERENCEX_PATH", raising=False)

        with pytest.raises(SystemExit) as exc:
            _require_custom_entrypoint("custom", gpu_type="mi355x")
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "custom_mi355x.sh" in err
        assert str(scripts / "custom_mi355x.sh") in err

    @pytest.mark.parametrize(
        "script",
        [
            pytest.param("custom_mi355x.sh", id="runner_suffixed_script"),
            pytest.param("run_whatever.sh", id="lone_operator_script"),
        ],
    )
    def test_a_resolved_script_passes(self, monkeypatch, tmp_path, script):
        from hyperloom.inference_optimizer.cli.session_setup import _require_custom_entrypoint

        repo, scripts = tmp_path / "fw", tmp_path / "sc"
        repo.mkdir()
        scripts.mkdir()
        (scripts / script).write_text("#!/bin/sh\n")
        monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(repo))
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))

        _require_custom_entrypoint("custom", gpu_type="mi355x")

    def test_shipped_frameworks_are_not_gated(self):
        from hyperloom.inference_optimizer.cli.session_setup import _require_custom_entrypoint

        _require_custom_entrypoint("sglang", gpu_type="mi300x")
        _require_custom_entrypoint("xdit", gpu_type="mi300x")


class TestResumeReappliesOperatorPaths:
    def _args(self, **kw):
        from argparse import Namespace

        return Namespace(framework_path=None, benchmark_scripts_dir=None, **kw)

    def test_repassing_the_flags_publishes_them(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

        repo, scripts = tmp_path / "fw", tmp_path / "sc"
        repo.mkdir()
        scripts.mkdir()
        (scripts / "custom_mi355x.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("FRAMEWORK_REPO_PATH", "")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", "")
        args = self._args()
        args.framework_path = str(repo)
        args.benchmark_scripts_dir = str(scripts)

        _apply_operator_supplied_paths(args, "custom")
        assert os.environ["FRAMEWORK_REPO_PATH"] == str(repo.resolve())
        assert os.environ["HYPERLOOM_BYPASS_SCRIPTS_DIR"] == str(scripts.resolve())

    def test_archived_paths_fill_in_when_flags_are_omitted(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.cli.session_setup import (
            _apply_operator_supplied_paths,
            _restore_operator_supplied_paths_from_state,
        )
        from hyperloom.orchestrator.state.shared_state import SharedState

        repo, scripts = tmp_path / "fw", tmp_path / "sc"
        repo.mkdir()
        scripts.mkdir()
        (scripts / "custom_mi355x.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("FRAMEWORK_REPO_PATH", "")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", "")
        monkeypatch.setenv("CUSTOM_REPO_PATH", "")
        monkeypatch.setenv("CUSTOM_DIR", "")
        state = SharedState(
            session_id="s",
            framework="custom",
            framework_repo_path=str(repo),
            bypass_scripts_dir=str(scripts),
        )

        _restore_operator_supplied_paths_from_state(self._args(), state)
        _apply_operator_supplied_paths(self._args(), "custom")
        assert os.environ["FRAMEWORK_REPO_PATH"] == str(repo)
        assert os.environ["HYPERLOOM_BYPASS_SCRIPTS_DIR"] == str(scripts)

    def test_a_repassed_flag_outranks_the_archive(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.cli.session_setup import (
            _apply_operator_supplied_paths,
            _restore_operator_supplied_paths_from_state,
        )
        from hyperloom.orchestrator.state.shared_state import SharedState

        archived_scripts = tmp_path / "old"
        archived_scripts.mkdir()
        (archived_scripts / "custom_mi355x.sh").write_text("#!/bin/sh\n")
        new_repo, new_scripts = tmp_path / "fw", tmp_path / "sc"
        new_repo.mkdir()
        new_scripts.mkdir()
        (new_scripts / "custom_mi355x.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("FRAMEWORK_REPO_PATH", "")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", "")
        state = SharedState(
            session_id="s",
            framework="custom",
            framework_repo_path=str(tmp_path / "old-fw"),
            bypass_scripts_dir=str(archived_scripts),
        )
        args = self._args()
        args.framework_path = str(new_repo)
        args.benchmark_scripts_dir = str(new_scripts)

        _restore_operator_supplied_paths_from_state(args, state)
        _apply_operator_supplied_paths(args, "custom")
        assert os.environ["HYPERLOOM_BYPASS_SCRIPTS_DIR"] == str(new_scripts.resolve())
        assert os.environ["FRAMEWORK_REPO_PATH"] == str(new_repo.resolve())


class TestWriteScopeFlags:
    """``--allowed-write-path`` / ``--extra-read-path``: the same launch/resume contract as --framework-path."""

    def _args(self, **kw):
        from argparse import Namespace

        defaults = {
            "framework_path": None,
            "benchmark_scripts_dir": None,
            "allowed_write_path": None,
            "extra_read_path": None,
        }
        defaults.update(kw)
        return Namespace(**defaults)

    def test_flags_absent_leave_the_session_unconstrained(self, monkeypatch):
        from hyperloom.inference_optimizer.cli.session_setup import (
            _apply_operator_supplied_paths,
            _persist_operator_supplied_paths,
        )
        from hyperloom.inference_optimizer.write_scope import READABLE_ENV, WRITABLE_ENV, write_scope
        from hyperloom.orchestrator.state.shared_state import SharedState

        monkeypatch.setenv(WRITABLE_ENV, "")
        monkeypatch.setenv(READABLE_ENV, "")

        _apply_operator_supplied_paths(self._args(), "sglang")
        assert os.environ[WRITABLE_ENV] == ""
        assert os.environ[READABLE_ENV] == ""
        assert write_scope() is None

        state = SharedState(session_id="s", framework="sglang")
        _persist_operator_supplied_paths(state)
        assert state.allowed_write_paths == ()
        assert state.extra_read_paths == ()

    def test_flags_present_export_env_and_populate_state(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.cli.session_setup import (
            _apply_operator_supplied_paths,
            _persist_operator_supplied_paths,
        )
        from hyperloom.inference_optimizer.write_scope import (
            READABLE_ENV,
            WRITABLE_ENV,
            decode_paths,
            display_paths,
        )
        from hyperloom.orchestrator.state.shared_state import SharedState

        write_dir = tmp_path / "write"
        write_dir.mkdir()
        read_dir = tmp_path / "read"
        read_dir.mkdir()
        monkeypatch.setenv(WRITABLE_ENV, "")
        monkeypatch.setenv(READABLE_ENV, "")
        args = self._args(allowed_write_path=[str(write_dir)], extra_read_path=[str(read_dir)])

        _apply_operator_supplied_paths(args, "sglang")
        assert display_paths(decode_paths(os.environ[WRITABLE_ENV])) == [str(write_dir.resolve())]
        assert display_paths(decode_paths(os.environ[READABLE_ENV])) == [str(read_dir.resolve())]

        state = SharedState(session_id="s", framework="sglang")
        _persist_operator_supplied_paths(state)
        assert display_paths(state.allowed_write_paths) == [str(write_dir.resolve())]
        assert display_paths(state.extra_read_paths) == [str(read_dir.resolve())]

    def test_a_declared_path_containing_the_path_separator_is_not_split(self, monkeypatch, tmp_path):
        """A real directory may itself contain ``:`` (POSIX pathsep); the encoding must not read it back as two."""
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths
        from hyperloom.inference_optimizer.write_scope import (
            READABLE_ENV,
            WRITABLE_ENV,
            decode_paths,
            display_paths,
        )

        tricky = tmp_path / "a:b"
        tricky.mkdir()
        monkeypatch.setenv(WRITABLE_ENV, "")
        monkeypatch.setenv(READABLE_ENV, "")
        args = self._args(allowed_write_path=[str(tricky)])

        _apply_operator_supplied_paths(args, "sglang")

        assert display_paths(decode_paths(os.environ[WRITABLE_ENV])) == [str(tricky.resolve())]

    def test_a_pre_exported_env_wins_over_the_flag_with_a_warning(self, monkeypatch, tmp_path, capsys):
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths
        from hyperloom.inference_optimizer.write_scope import READABLE_ENV, WRITABLE_ENV, encode_paths

        pre_exported = tmp_path / "pre"
        pre_exported.mkdir()
        flagged = tmp_path / "flagged"
        flagged.mkdir()
        monkeypatch.setenv(WRITABLE_ENV, encode_paths([pre_exported]))
        monkeypatch.setenv(READABLE_ENV, "")
        args = self._args(allowed_write_path=[str(flagged)])

        _apply_operator_supplied_paths(args, "sglang")

        assert os.environ[WRITABLE_ENV] == encode_paths([pre_exported])
        assert "already exported" in capsys.readouterr().err

    def test_a_pre_exported_env_does_not_skip_validation_of_a_bad_flag_value(self, monkeypatch, tmp_path):
        """Even when the pre-exported env will win, a bad --allowed-write-path must still be caught."""
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths
        from hyperloom.inference_optimizer.write_scope import READABLE_ENV, WRITABLE_ENV, encode_paths

        pre_exported = tmp_path / "pre"
        pre_exported.mkdir()
        monkeypatch.setenv(WRITABLE_ENV, encode_paths([pre_exported]))
        monkeypatch.setenv(READABLE_ENV, "")
        args = self._args(allowed_write_path=["relative/bad"])

        with pytest.raises(SystemExit) as exc:
            _apply_operator_supplied_paths(args, "sglang")
        assert exc.value.code == 2

    def test_a_tilde_relative_path_is_expanded(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths
        from hyperloom.inference_optimizer.write_scope import (
            READABLE_ENV,
            WRITABLE_ENV,
            decode_paths,
            display_paths,
        )

        sub = tmp_path / "ws" / "mod"
        sub.mkdir(parents=True)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv(WRITABLE_ENV, "")
        monkeypatch.setenv(READABLE_ENV, "")
        args = self._args(allowed_write_path=["~/ws/mod"])

        _apply_operator_supplied_paths(args, "sglang")

        assert display_paths(decode_paths(os.environ[WRITABLE_ENV])) == [str(sub.resolve())]

    def test_a_relative_path_exits(self, monkeypatch):
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths
        from hyperloom.inference_optimizer.write_scope import READABLE_ENV, WRITABLE_ENV

        monkeypatch.setenv(WRITABLE_ENV, "")
        monkeypatch.setenv(READABLE_ENV, "")
        args = self._args(allowed_write_path=["relative/path"])
        with pytest.raises(SystemExit) as exc:
            _apply_operator_supplied_paths(args, "sglang")
        assert exc.value.code == 2

    def test_a_non_existent_path_exits(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths
        from hyperloom.inference_optimizer.write_scope import READABLE_ENV, WRITABLE_ENV

        monkeypatch.setenv(WRITABLE_ENV, "")
        monkeypatch.setenv(READABLE_ENV, "")
        args = self._args(extra_read_path=[str(tmp_path / "does-not-exist")])
        with pytest.raises(SystemExit) as exc:
            _apply_operator_supplied_paths(args, "sglang")
        assert exc.value.code == 2

    def test_resume_with_flags_omitted_restores_the_boundary(self, monkeypatch, tmp_path):
        """A resume that silently dropped the boundary would let an agent write outside it."""
        from hyperloom.inference_optimizer.cli.session_setup import (
            _apply_operator_supplied_paths,
            _restore_operator_supplied_paths_from_state,
        )
        from hyperloom.inference_optimizer.write_scope import (
            READABLE_ENV,
            WRITABLE_ENV,
            display_paths,
            write_scope,
        )
        from hyperloom.orchestrator.state.shared_state import SharedState

        write_dir = tmp_path / "write"
        write_dir.mkdir()
        monkeypatch.setenv(WRITABLE_ENV, "")
        monkeypatch.setenv(READABLE_ENV, "")
        state = SharedState(
            session_id="s",
            framework="sglang",
            allowed_write_paths=(str(write_dir),),
        )
        args = self._args()

        _restore_operator_supplied_paths_from_state(args, state)
        _apply_operator_supplied_paths(args, "sglang")
        scope = write_scope()
        assert scope is not None
        assert display_paths(scope.writable) == [str(write_dir)]

    def test_a_repassed_flag_outranks_the_archive(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.cli.session_setup import (
            _apply_operator_supplied_paths,
            _restore_operator_supplied_paths_from_state,
        )
        from hyperloom.inference_optimizer.write_scope import (
            READABLE_ENV,
            WRITABLE_ENV,
            decode_paths,
            display_paths,
        )
        from hyperloom.orchestrator.state.shared_state import SharedState

        archived_dir = tmp_path / "old"
        archived_dir.mkdir()
        new_dir = tmp_path / "new"
        new_dir.mkdir()
        monkeypatch.setenv(WRITABLE_ENV, "")
        monkeypatch.setenv(READABLE_ENV, "")
        state = SharedState(
            session_id="s",
            framework="sglang",
            allowed_write_paths=(str(archived_dir),),
        )
        args = self._args(allowed_write_path=[str(new_dir)])

        _restore_operator_supplied_paths_from_state(args, state)
        _apply_operator_supplied_paths(args, "sglang")
        assert display_paths(decode_paths(os.environ[WRITABLE_ENV])) == [str(new_dir.resolve())]


class TestDeclaredEntryKindDecidesContainment:
    """A declared directory keeps containment; a declared file permits only that exact path."""

    def test_a_declared_file_does_not_permit_a_path_beneath_it(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.write_scope import WRITABLE_ENV, encode_paths, path_is_writable

        declared_file = tmp_path / "mod.py"
        declared_file.write_text("x = 1\n")
        monkeypatch.setenv(WRITABLE_ENV, encode_paths([declared_file]))

        assert path_is_writable(declared_file) is True
        assert path_is_writable(tmp_path / "mod.py" / "evil.py") is False

    def test_a_declared_directory_still_permits_a_path_beneath_it(self, monkeypatch, tmp_path):
        from hyperloom.inference_optimizer.write_scope import WRITABLE_ENV, encode_paths, path_is_writable

        declared_dir = tmp_path / "ws"
        declared_dir.mkdir()
        monkeypatch.setenv(WRITABLE_ENV, encode_paths([declared_dir]))

        assert path_is_writable(declared_dir / "sub" / "file.py") is True


def test_an_argument_file_supplies_the_write_boundary(tmp_path):
    """`hyperloom optimize @file` is how a prepared workspace hands over its own flags."""
    from hyperloom.inference_optimizer.cli.parser import _build_parser

    module = tmp_path / "model_run_opt.py"
    argfile = tmp_path / "launch.args"
    argfile.write_text(f"--allowed-write-path\n{module}\n--extra-read-path\n{tmp_path}\n")

    parsed, _ = _build_parser().parse_known_args(["optimize", f"@{argfile}"])

    assert parsed.allowed_write_path == [str(module)]
    assert parsed.extra_read_path == [str(tmp_path)]
