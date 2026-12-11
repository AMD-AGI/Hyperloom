# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit coverage for the xDiT (scriptable diffusion) framework integration."""

from __future__ import annotations


import pytest

from hyperloom.frameworks import framework_registry as fr
from hyperloom.measure.tests.run_dirs import write_scriptable_run_dir
from hyperloom.rounds import accuracy_gate as ag
from hyperloom.rounds import benchmark_result as br


class TestFrameworkRegistry:
    def test_xdit_registered_and_scriptable(self):
        assert "xdit" in fr.names()
        assert fr.is_supported("XDiT") is True
        assert fr.is_scriptable("xdit") is True

    def test_serving_frameworks_not_scriptable(self):
        for name in ("sglang", "vllm", "atom"):
            assert fr.is_scriptable(name) is False

    def test_extra_args_env_and_unit(self):
        assert fr.extra_args_env("xdit") == "EXTRA_XDIT_ARGS"
        assert fr.extra_args_env("sglang") == "EXTRA_SGLANG_ARGS"
        assert fr.throughput_unit("xdit") == "img/s"
        assert fr.throughput_unit("vllm") == "tok/s"

    def test_unknown_falls_back_to_default(self):
        assert fr.extra_args_env("rust-burn") == fr.extra_args_env(fr.DEFAULT_FRAMEWORK)
        assert fr.is_scriptable("rust-burn") is False


class TestFormatPrimaryMetric:
    @pytest.mark.parametrize(
        ("framework", "aggregate", "shown"),
        [
            pytest.param("sglang", 123.4, "123.4 tok/s", id="sglang"),
            pytest.param("vllm", 0.0, "0.0 tok/s", id="vllm-zero"),
            # 768 requests x 1024 output tokens in 395.75 s on TP=4: the stored value is the server total.
            pytest.param("sglang", 768 * 1024 / 395.75, "1987.2 tok/s", id="server-total-not-per-gpu"),
        ],
    )
    def test_serving_shows_aggregate_tok_s(self, framework, aggregate, shown):
        assert fr.format_primary_metric(framework, aggregate) == shown

    def test_xdit_shows_e2el_mean_ms_not_tok_s(self):
        # xDiT throughput is img/s; display equivalent per-image latency ms.
        out = fr.format_primary_metric("xdit", 0.15528)
        assert out == "6440.0 ms"
        assert "tok/s" not in out

    def test_xdit_non_positive_is_na_ms(self):
        assert fr.format_primary_metric("xdit", 0.0) == "n/a ms"
        assert fr.format_primary_metric("xdit", None) == "n/a ms"

    def test_unknown_framework_defaults_to_serving_label(self):
        assert fr.format_primary_metric("rust-burn", 10.0) == "10.0 tok/s"

    def test_none_or_empty_framework_falls_back_to_serving(self):
        # A None/empty framework must not crash and defaults to serving unit.
        assert fr.primary_metric_unit(None) == "tok/s"
        assert fr.primary_metric_unit("") == "tok/s"
        assert fr.primary_metric_value(None, 12.0) == 12.0
        assert fr.format_primary_metric(None, 12.0) == "12.0 tok/s"
        assert fr.format_primary_metric("", 12.0) == "12.0 tok/s"
        assert fr.format_primary_metric(None, None) == "0.0 tok/s"


class TestServerArgsEnvName:
    def test_exact(self):
        assert fr.server_args_env_name("xdit") == "EXTRA_XDIT_ARGS"
        assert fr.server_args_env_name("atom") == "EXTRA_ATOM_ARGS"
        assert fr.server_args_env_name("vllm") == "EXTRA_VLLM_ARGS"
        assert fr.server_args_env_name(None) == "EXTRA_SGLANG_ARGS"

    def test_version_suffix_substring(self):
        assert fr.server_args_env_name("vllm@0.21") == "EXTRA_VLLM_ARGS"
        assert fr.server_args_env_name("xdit-rocm") == "EXTRA_XDIT_ARGS"


class TestQualityGate:
    def test_quality_gate_passed_explicit(self):
        assert ag.quality_gate_passed({"passed": True}) is True
        assert ag.quality_gate_passed({"passed": False}) is False
        # Serving (require=False): a missing/empty gate does not block.
        assert ag.quality_gate_passed(None) is True
        assert ag.quality_gate_passed({}) is True

    def test_quality_gate_passed_required_fails_closed(self):
        # Scriptable (require=True): missing/empty/ambiguous gate fails closed.
        assert ag.quality_gate_passed(None, require=True) is False
        assert ag.quality_gate_passed({}, require=True) is False
        # Non-empty gate with no passed and no usable thresholds fails when required.
        assert ag.quality_gate_passed({"note": "n/a"}, require=True) is False
        # An explicit pass / usable thresholds still pass when required.
        assert ag.quality_gate_passed({"passed": True}, require=True) is True
        assert ag.quality_gate_passed({"lpips": 0.01, "lpips_max": 0.05}, require=True) is True

    def test_quality_gate_passed_skipped_reference_established(self, monkeypatch):
        # The baseline establishing the reference (skipped) must pass even when required and a reference is
        # configured.
        monkeypatch.setenv("HYPERLOOM_QUALITY_REF", "/tmp/ref.png")
        gate = {"passed": True, "skipped": True, "reason": "reference_established"}
        assert ag.quality_gate_passed(gate, require=True) is True

    def test_quality_gate_passed_skipped_fails_closed_when_ref_configured(self, monkeypatch):
        # A variant that SKIPPED the gate while a reference was configured did not actually compare -> fail closed
        # (scriptable require=True).
        monkeypatch.setenv("HYPERLOOM_QUALITY_REF", "/tmp/ref.png")
        for reason in ("no_reference_or_image", "reference_missing", "image_libs_unavailable"):
            gate = {"passed": True, "skipped": True, "reason": reason}
            assert ag.quality_gate_passed(gate, require=True) is False, reason

    def test_quality_gate_passed_skipped_fails_closed_regardless_of_env(self, monkeypatch):
        # A comparison is always expected, so a non-established skip is unverifiable and fails closed even when the
        # process env carries no HYPERLOOM_QUALITY_REF.
        monkeypatch.delenv("HYPERLOOM_QUALITY_REF", raising=False)
        gate = {"passed": True, "skipped": True, "reason": "no_reference_or_image"}
        assert ag.quality_gate_passed(gate, require=True) is False
        # Serving (require=False) never fails closed on a skip.
        assert ag.quality_gate_passed(gate, require=False) is True

    def test_quality_gate_passed_thresholds(self):
        ok = {"lpips": 0.01, "lpips_max": 0.05, "ssim": 0.99, "ssim_min": 0.95, "mse": 0.001, "mse_max": 0.002}
        bad = {"lpips": 0.10, "lpips_max": 0.05}
        assert ag.quality_gate_passed(ok) is True
        assert ag.quality_gate_passed(bad) is False

    def test_parse_quality_gate(self, tmp_path):
        run_dir = write_scriptable_run_dir(tmp_path / "suite_run_0", {"passed": True, "ssim": 0.97})
        out = ag.parse_quality_gate(tmp_path)
        assert out["quality_gate"]["passed"] is True
        assert out["source_file"] == str(run_dir / "report.json")

    def test_parse_eval_results_maps_quality_to_accuracy(self, tmp_path):
        write_scriptable_run_dir(tmp_path / "suite_run_0", {"passed": False})
        out = ag.parse_eval_results(tmp_path)
        assert out["accuracy"] == 0.0
        assert out["task"] == "quality_gate"

    def test_parse_eval_results_quality_pass(self, tmp_path):
        write_scriptable_run_dir(tmp_path / "suite_run_0", {"passed": True})
        out = ag.parse_eval_results(tmp_path)
        assert out["accuracy"] == 1.0

    def test_parse_eval_results_scriptable_missing_gate_fails_closed(self, tmp_path):
        # No quality_gate: scriptable must fail closed (accuracy 0.0), not GSM8K.
        out = ag.parse_eval_results(tmp_path, framework="xdit")
        assert out["accuracy"] == 0.0
        assert out["task"] == "quality_gate"
        assert "error" in out

    def test_parse_eval_results_scriptable_gate_without_limits_is_judged_by_hyperloom(self, tmp_path):
        write_scriptable_run_dir(tmp_path / "suite_run_0", {"ssim": 0.5})
        out = ag.parse_eval_results(tmp_path, framework="xdit")
        assert out["accuracy"] == 0.0

    def test_parse_eval_results_serving_missing_gate_skips(self, tmp_path):
        # Serving with no gate/GSM8K: returns accuracy None so the caller skips.
        out = ag.parse_eval_results(tmp_path, framework="vllm")
        assert out.get("accuracy") is None


class TestScriptableMeasurement:
    def test_valid_without_completed_requests(self):
        m = {"workload_kind": "scriptable", "output_throughput": 0.29, "completed_requests": None}
        assert br.is_valid_measurement(m) is True

    def test_quality_fail_rejected(self):
        m = {
            "workload_kind": "scriptable",
            "output_throughput": 0.29,
            "quality_gate": {"passed": False},
        }
        assert br.is_valid_measurement(m) is False

    def test_quality_threshold_fail_rejected_without_passed_key(self):
        # A gate that fails on thresholds (no explicit passed=False) is rejected.
        m = {
            "workload_kind": "scriptable",
            "output_throughput": 0.29,
            "quality_gate": {"lpips": 0.40, "lpips_max": 0.05},
        }
        assert br.is_valid_measurement(m) is False

    def test_quality_missing_gate_still_valid(self):
        # A missing/empty gate stays non-blocking for selection (require=False); required-gate enforcement happens
        # upstream.
        m = {"workload_kind": "scriptable", "output_throughput": 0.29}
        assert br.is_valid_measurement(m) is True

    def test_serving_still_requires_completed(self):
        m = {"framework": "sglang", "output_throughput": 100.0, "completed_requests": None}
        assert br.is_valid_measurement(m) is False


def _default_config(kind: str):
    from hyperloom.rounds.shipped_configs import shipped_config
    from hyperloom.rounds.workload import workload_envs as we

    if kind == "baseline":
        return we.default_baseline_config()
    return shipped_config(kind, fr.session_framework())


def _per_framework_tables() -> dict[str, dict]:
    from hyperloom.build_runtime import adapters
    from inference_suite.frameworks import Framework, framework_facts

    return {
        "_ADAPTERS": adapters._ADAPTERS,
        # D7 holds a Python server to its parser and a native one to its --help.
        "flag_check": {
            item.value: item
            for item in Framework
            if framework_facts(item).parser_source is not None
            or (framework_facts(item).server_command is not None and framework_facts(item).server_command.native)
        },
    }


class TestRegistryOwnsPerFrameworkAssets:
    """What the registry derives for a framework must exist for every framework it registers."""

    @pytest.mark.parametrize("kind", ["baseline", "profile"])
    @pytest.mark.parametrize("framework", list(fr.FRAMEWORKS))
    def test_every_registered_framework_resolves_its_shipped_config(self, monkeypatch, kind, framework):
        """A profile configuration ships for exactly the frameworks a profiler runs under."""
        monkeypatch.setenv("FRAMEWORK", framework)
        config = _default_config(kind)
        assert config.name == f"{kind}_{framework}.yaml"
        assert config.is_file() is (kind == "baseline" or fr.is_profiled(framework))

    @pytest.mark.parametrize("kind", ["baseline", "profile"])
    def test_unset_framework_has_no_config(self, monkeypatch, kind):
        monkeypatch.delenv("FRAMEWORK", raising=False)
        with pytest.raises(RuntimeError, match="FRAMEWORK is not set"):
            _default_config(kind)

    @pytest.mark.parametrize("kind", ["baseline", "profile"])
    def test_unregistered_framework_has_no_config(self, monkeypatch, kind):
        monkeypatch.setenv("FRAMEWORK", "tensorrt")
        with pytest.raises(KeyError):
            _default_config(kind)

    @pytest.mark.parametrize(
        "lookup",
        [fr.python_package, fr.source_root, fr.repo_url, lambda name: fr.shipped_config_name("baseline", name)],
    )
    def test_registry_lookups_reject_an_unregistered_name(self, lookup):
        with pytest.raises(KeyError):
            lookup("tensorrt")

    @pytest.mark.parametrize("table", sorted(_per_framework_tables()))
    def test_per_framework_tables_cover_every_serving_framework(self, table):
        """Tables the registry cannot hold still have to name every serving framework, and only registered ones."""
        keys = set(_per_framework_tables()[table])
        serving = {name for name in fr.names() if not fr.is_scriptable(name)}
        assert serving - keys == set()
        assert keys - set(fr.FRAMEWORKS) == set()


class TestLifecycleScriptableSkip:
    """Verify server_lifecycle correctly skips scriptable frameworks."""

    def test_scriptable_ineligible(self, tmp_path):
        import yaml

        cfg = {
            "benchmark": {
                "framework": "xdit",
                "workload_kind": "scriptable",
                "benchmark_script": "xdit_mi355x.sh",
            }
        }
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        from hyperloom.rounds.serving.server_lifecycle import (
            resolve_lifecycle_params,
        )

        result = resolve_lifecycle_params(cfg_file)
        assert result["eligible"] is False
        assert "scriptable" in result["reason"].lower()

    def test_serving_eligible_with_builtin_script(self, tmp_path):
        import yaml

        cfg = {
            "benchmark": {
                "framework": "sglang",
                "benchmark_script": "sglang_mi355x.sh",
            }
        }
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        from hyperloom.rounds.serving.server_lifecycle import (
            resolve_lifecycle_params,
        )

        result = resolve_lifecycle_params(cfg_file)
        assert result["eligible"] is True


class TestQualityGateReportSelection:
    """Verify parse_quality_gate picks the most recently modified report."""

    def test_mtime_preferred_over_name_sort(self, tmp_path):
        import time

        write_scriptable_run_dir(tmp_path / "aaa", {"passed": False})
        time.sleep(0.05)
        write_scriptable_run_dir(tmp_path / "zzz", {"passed": True})

        out = ag.parse_quality_gate(tmp_path)
        assert out["quality_gate"]["passed"] is True
        assert "zzz" in out["source_file"]


class TestSuiteQualityGate:
    """A scriptable round on inference_suite: the script's raw scores, judged by Hyperloom's limits (D2)."""

    @staticmethod
    def _round(tmp_path, quality_gate):
        return write_scriptable_run_dir(tmp_path / "round" / "suite_run_0", quality_gate).parent

    @pytest.mark.parametrize(
        ("scores", "passed"),
        [
            ({"lpips": 0.05, "ssim": 0.95, "mse": 0.001}, True),
            ({"lpips": 0.30, "ssim": 0.95, "mse": 0.001}, False),
            ({"lpips": None, "ssim": 0.80, "mse": 0.001}, False),
        ],
    )
    def test_raw_scores_are_judged_against_hyperloom_limits(self, scores, passed):
        assert ag.quality_gate_passed(scores, require=True) is passed

    def test_the_eval_of_a_scriptable_round_is_the_quality_gate_its_report_carries(self, tmp_path):
        workspace = self._round(tmp_path, {"lpips": 0.30, "ssim": 0.95, "mse": 0.001})
        out = ag.parse_eval_results(workspace, framework="custom")
        assert (out["task"], out["accuracy"]) == ("quality_gate", 0.0)
        assert out["quality_gate"]["lpips"] == 0.30

    def test_a_round_that_established_the_reference_passes_its_gate(self, tmp_path):
        gate = {"skipped": True, "reason": "reference_established", "reference": "/s/ref.png"}
        out = ag.parse_eval_results(self._round(tmp_path, gate), framework="xdit")
        assert out["accuracy"] == 1.0

    def test_a_round_without_a_gate_fails_closed(self, tmp_path):
        out = ag.parse_eval_results(self._round(tmp_path, None), framework="custom")
        assert out["accuracy"] == 0.0 and "no quality_gate" in out["error"]
