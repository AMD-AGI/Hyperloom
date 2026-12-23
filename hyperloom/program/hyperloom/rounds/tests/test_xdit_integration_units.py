# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit coverage for the xDiT (scriptable diffusion) framework integration."""

from __future__ import annotations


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
