# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``custom`` framework: an operator's workload, supplied at launch."""

from __future__ import annotations

import json
import os

import pytest
import yaml


class TestConfigResolution:
    @pytest.mark.parametrize("stem", ["baseline", "profile"])
    def test_the_custom_configs_declare_the_scriptable_contract(self, stem):
        """A serving default here would boot a server for a server-less run."""
        from hyperloom.rounds.shipped_configs import SHIPPED_CONFIGS_DIR

        cfg = yaml.safe_load((SHIPPED_CONFIGS_DIR / f"{stem}_custom.yaml").read_text())
        bench = cfg["benchmark"]
        assert bench["framework"] == "custom"
        assert bench["workload_kind"] == "scriptable"
        assert bench["server_lifecycle"]["enabled"] is False

    def test_the_custom_configs_pin_no_workload_of_their_own(self):
        """Hyperloom cannot know the operator's knobs, so it must invent none."""
        from hyperloom.rounds.shipped_configs import SHIPPED_CONFIGS_DIR

        cfg = yaml.safe_load((SHIPPED_CONFIGS_DIR / "baseline_custom.yaml").read_text())
        assert set(cfg["benchmark"]["envs"]) == {"TP", "PATH"}


class TestEntrypointAndCheckout:
    def _bench(self) -> dict:
        return {"framework": "custom"}

    @pytest.mark.parametrize(("gpu_flags", "expected"), [([], "mi300a"), (["--gpu-type", "mi300x"], "mi300x")])
    def test_local_run_selects_the_custom_script_for_its_workload_label(
        self, tmp_path, monkeypatch, gpu_flags, expected
    ):
        from hyperloom_common import gpu_card
        from hyperloom_multibranch import cli_options, run_defaults
        from hyperloom_multibranch.scheduling.session_base import freeze_session_base

        row = {"Card Series": "N/A", "Node ID": "0", "GFX Version": "gfx942", "VRAM Total Memory (B)": str(128 << 30)}
        smi = json.dumps({"card0": row})
        device = {"name": "AMD Instinct MI300A", "gcnArchName": "gfx942", "total_memory": 128 << 30}
        cards = gpu_card.probed_cards(smi, torch_output=lambda: json.dumps({"torch": [device]}))
        monkeypatch.setattr(gpu_card, "read_cards", lambda: cards)
        monkeypatch.setattr(run_defaults, "machine_cards", lambda: (0,))

        checkout = tmp_path / "checkout"
        checkout.mkdir()
        scripts = tmp_path / "scripts"
        scripts.mkdir()
        for name in ("custom_mi300a.sh", "custom_mi300x.sh"):
            (scripts / name).write_text("#!/bin/sh\n", encoding="utf-8")

        args = cli_options.build_parser().parse_args([
            "run", "--workload", "scriptable", "--framework", "custom", "--model", "/models/custom",
            "--precision", "bf16", "--framework-path", str(checkout), "--benchmark-scripts-dir", str(scripts), *gpu_flags,
        ])  # fmt: skip
        workload = cli_options.settings_from(args, tests_that_fit=lambda _: 1).workload
        launch = freeze_session_base(tmp_path / "toolbox", workload, "").launch
        assert workload.gpu_type == expected
        assert launch.script == str(scripts / f"custom_{expected}.sh")

    def test_the_lone_script_in_the_directory_is_the_entrypoint(self, tmp_path, monkeypatch):
        """What an operator with one script for one machine actually has."""
        from hyperloom.rounds.workload import framework_runtime as fr

        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "run_whatever.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))

        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert bench["benchmark_script"] == str(scripts / "run_whatever.sh")

    def test_the_runner_suffixed_script_wins_over_a_sibling(self, tmp_path, monkeypatch):
        from hyperloom.rounds.workload import framework_runtime as fr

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
        from hyperloom.rounds.workload import framework_runtime as fr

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
        from hyperloom.rounds.workload import framework_runtime as fr

        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "a.sh").write_text("#!/bin/sh\n")
        (scripts / "b.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))

        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert "benchmark_script" not in bench

    def test_a_machine_nothing_names_picks_no_board_suffixed_script(self, tmp_path, monkeypatch):
        from hyperloom.rounds.workload import framework_runtime as fr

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
        from hyperloom.rounds.workload import framework_runtime as fr

        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "custom_mi355x.sh").write_text("#!/bin/sh\n")
        monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(scripts))

        bench = {"framework": "custom", "benchmark_script": "/chosen/by/operator.sh"}
        fr.apply_scriptable_runtime_defaults(bench, {}, gpu_type="mi355x", explicit_benchmark_script=True)
        assert bench["benchmark_script"] == "/chosen/by/operator.sh"

    def test_the_checkout_reaches_the_orchestrator_env(self, tmp_path, monkeypatch):
        """PolicyGate reads os.environ; a path only in the YAML is invisible."""
        from hyperloom.rounds.workload import framework_runtime as fr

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
        # The generic name has to travel in the config, not just os.environ: a child process that inherits a stale
        # checkout from its parent would otherwise keep that path over anything published afterwards.
        assert envs["FRAMEWORK_REPO_PATH"] == str(repo)

    def test_extra_env_pins_reach_the_benchmark_config(self, monkeypatch):
        """The operator's only channel for their own knobs has to land in envs."""
        from hyperloom.rounds.workload import framework_runtime as fr

        monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", '{"MYFW_STEPS": "50", "MYFW_CKPT": "/w/x.pt"}')
        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert envs["MYFW_STEPS"] == "50"
        assert envs["MYFW_CKPT"] == "/w/x.pt"

    def test_a_config_value_outranks_an_extra_env_pin(self, monkeypatch):
        """setdefault, not overwrite: a variant's override still has to win."""
        from hyperloom.rounds.workload import framework_runtime as fr

        monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", '{"MYFW_STEPS": "50"}')
        bench, envs = self._bench(), {"MYFW_STEPS": "4"}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert envs["MYFW_STEPS"] == "4"

    def test_an_unparseable_pin_does_not_take_the_run_down(self, monkeypatch):
        from hyperloom.rounds.workload import framework_runtime as fr

        monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "{not json")
        bench, envs = self._bench(), {}
        fr.apply_scriptable_runtime_defaults(bench, envs, gpu_type="mi355x", explicit_benchmark_script=False)
        assert envs == {}

    def test_extra_env_pins_stay_out_of_other_frameworks(self, monkeypatch):
        from hyperloom.rounds.workload import framework_runtime as fr

        monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", '{"MYFW_STEPS": "50"}')
        envs: dict = {}
        fr.apply_scriptable_runtime_defaults(
            {"framework": "xdit"}, envs, gpu_type="mi355x", explicit_benchmark_script=False
        )
        assert "MYFW_STEPS" not in envs

    def test_the_helpers_stay_inert_for_other_frameworks(self, tmp_path, monkeypatch):
        from hyperloom.rounds.workload import framework_runtime as fr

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
