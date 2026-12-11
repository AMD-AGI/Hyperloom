# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU power settings are read, asserted and recorded; nothing in a session sets them."""

from __future__ import annotations

import json
import subprocess

import pytest
from hyperloom_common import amd_smi as amd_smi_module
from hyperloom_common.amd_smi import AmdSmiError

from hyperloom.common import gpu_power_settings
from hyperloom.common.gpu_power_settings import (
    DeclaredPowerSettings,
    GpuPowerSettingsError,
    _parse_node_power,
    declared_node_problems,
    declared_setting_problems,
    read_gpu_power_settings,
    read_node_power_settings,
    reading_matches,
    socket_power_cap_w,
    visible_gpu_indices,
)

# --- reading and asserting the settings -----------------------------------------------------------------------------

_LIMIT = {
    "gpu_data": [
        {"gpu": 0, "limit": {"ppt0": {"socket_power_limit": {"value": 1400, "unit": "W"}}}},
        {"gpu": 1, "limit": {"ppt0": {"socket_power_limit": {"value": 1000, "unit": "W"}}}},
    ]
}
_PERF = {
    "gpu_data": [
        {"gpu": 0, "perf_level": "AMDSMI_DEV_PERF_LEVEL_AUTO"},
        {"gpu": 1, "perf_level": "AMDSMI_DEV_PERF_LEVEL_DETERMINISM"},
    ]
}


def _node_payload(status="ENABLED", limit=8000):
    return [{"node": {"power_management": {"limit": {"value": limit, "unit": "W"}, "status": status}}}]


def _fake_run(cmd, **_kwargs):
    payload = _LIMIT if "--limit" in cmd else _PERF
    return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")


@pytest.fixture
def amd_smi(monkeypatch):
    """Answer every ``amd-smi`` command with *run*, :func:`_fake_run` until a test installs another."""

    def _install(run=_fake_run):
        monkeypatch.setattr(amd_smi_module.subprocess, "run", run)

    _install()
    return _install


def test_the_settings_are_read_from_amd_smi_json(amd_smi):
    settings = read_gpu_power_settings()
    assert settings == {
        0: {"power_cap_w": 1400.0, "perf_level": "auto", "sclk_max_mhz": None},
        1: {"power_cap_w": 1000.0, "perf_level": "determinism", "sclk_max_mhz": None},
    }


@pytest.mark.parametrize(
    ("limit", "cap"),
    [
        ({"ppt0": {"socket_power_limit": {"value": 750, "unit": "W"}}}, 750.0),
        ({"ppt": {"socket_power_limit": {"value": 750, "unit": "W"}}}, 750.0),
        ({"socket_power_limit": {"value": 750, "unit": "W"}}, 750.0),
        ({"power_cap": {"value": 750, "unit": "W"}}, 750.0),
        ({"power_cap": 749.8}, 749.8),
        ({"ppt0": {"socket_power_limit": "N/A"}, "power_cap": 750}, 750.0),
        ({"ppt0": {"socket_power_limit": "N/A"}}, None),
        ({}, None),
        ("N/A", None),
    ],
)
def test_the_power_cap_is_read_from_whichever_key_the_amd_smi_release_uses(limit, cap):
    assert socket_power_cap_w(limit) == cap


def test_a_failing_amd_smi_is_an_error_not_an_empty_reading(amd_smi):
    def _fail(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 2, "", "permission denied")

    amd_smi(_fail)
    with pytest.raises(AmdSmiError):
        read_gpu_power_settings()


def test_declared_settings_are_checked_per_card(amd_smi):
    settings = read_gpu_power_settings()
    assert declared_setting_problems(settings, DeclaredPowerSettings(power_cap_w=1000.0), gpus={1}) == []
    problems = declared_setting_problems(settings, DeclaredPowerSettings(power_cap_w=1000.0, perf_level="determinism"))
    assert problems == [
        "GPU 0 power cap is 1400.0 W, declared 1000 W",
        "GPU 0 perf level is 'auto', declared 'determinism'",
    ]


def test_the_node_settings_are_read_from_amd_smi_json():
    assert _parse_node_power(_node_payload()) == {"npm": "enabled", "node_power_limit_w": 8000.0}
    assert _parse_node_power(_node_payload("DISABLED", 0)) == {"npm": "disabled", "node_power_limit_w": 0.0}
    assert _parse_node_power(_node_payload()[0]) == {"npm": "enabled", "node_power_limit_w": 8000.0}


def test_an_amd_smi_without_the_node_command_is_an_error_not_a_disabled_node(amd_smi):
    def _old_amd_smi(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 2, "", "invalid choice: 'node'")

    amd_smi(_old_amd_smi)
    with pytest.raises(AmdSmiError, match="invalid choice"):
        read_node_power_settings()


def test_declared_node_settings_are_checked():
    node = {"npm": "enabled", "node_power_limit_w": 8000.0}
    assert declared_node_problems(node, DeclaredPowerSettings(npm="enabled", node_power_limit_w=8000.0)) == []
    assert declared_node_problems(node, DeclaredPowerSettings()) == []
    assert declared_node_problems(node, DeclaredPowerSettings(npm="disabled", node_power_limit_w=6000.0)) == [
        "node power management is 'enabled', declared 'disabled'",
        "node power limit is 8000.0 W, declared 6000 W",
    ]
    unread = {"npm": "", "node_power_limit_w": None}
    assert declared_node_problems(unread, DeclaredPowerSettings(npm="enabled", node_power_limit_w=1.0)) == [
        "node power management is 'unreadable', declared 'enabled'",
        "node power limit is unreadable W, declared 1 W",
    ]


def _clock(mhz, filled=8):
    """amd-smi's ``metric --clock`` block: eight ``gfx_<n>`` slots, the first *filled* backed by an XCD."""
    na = {"clk": "N/A", "min_clk": "N/A", "max_clk": "N/A"}
    slots = {
        f"gfx_{n}": {"clk": {"value": 1000}, "min_clk": {"value": 500}, "max_clk": {"value": mhz}}
        for n in range(filled)
    }
    return {**slots, **{f"gfx_{n}": dict(na) for n in range(filled, 8)}}


class TestSclkLimit:
    """The graphics clock's maximum, read, recorded and asserted alongside the cap and perf level."""

    def _run(self, clocks=None):
        def _run(cmd, **_kwargs):
            if "--clock" in cmd:
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"gpu_data": clocks}), "")
            return _fake_run(cmd)

        return _run

    def test_the_limit_is_read_from_the_filled_xcd_slots(self, amd_smi):
        clocks = [{"gpu": 0, "clock": _clock(2100, filled=1)}, {"gpu": 1, "clock": _clock(2400)}]
        amd_smi(self._run(clocks))
        settings = read_gpu_power_settings()
        assert (settings[0]["sclk_max_mhz"], settings[1]["sclk_max_mhz"]) == (2100.0, 2400.0)

    def test_a_declared_limit_is_checked_per_card(self):
        assert declared_setting_problems({}, DeclaredPowerSettings(sclk_max_mhz=1500)) == [
            "no GPU the session can use was reported by amd-smi"
        ]
        cards = {gpu: {"sclk_max_mhz": mhz} for gpu, mhz in enumerate([1500.0, 2400.0, None])}
        problems = declared_setting_problems(cards, DeclaredPowerSettings(sclk_max_mhz=1500))
        assert problems == [
            "GPU 1 sclk max is 2400.0 MHz, declared 1500 MHz",
            "GPU 2 sclk max is unreadable MHz, declared 1500 MHz",
        ]

    @pytest.mark.parametrize(
        ("got", "ok"), [(1500.4, True), (1499.6, True), (1501.0, False), (None, False), (True, False)]
    )
    def test_a_reading_matches_only_within_rounding(self, got, ok):
        assert reading_matches(got, 1500) is ok


#: An MI355X board's amd-smi indices in ROCm order: ROCm numbers cards in KFD node order, amd-smi in PCI order.
_MI355X_ROCM_ORDER = [3, 0, 2, 1, 7, 4, 6, 5]


class TestVisibleCards:
    """A mask number is a ROCm number, never an amd-smi index: it must be translated before it reaches amd-smi."""

    @pytest.fixture(autouse=True)
    def _mi355x(self, monkeypatch):
        monkeypatch.setattr(gpu_power_settings, "gpus_in_rocm_order", lambda: list(_MI355X_ROCM_ORDER))
        for name in (
            "ROCR_VISIBLE_DEVICES",
            "HSA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
        ):
            monkeypatch.delenv(name, raising=False)

    @pytest.mark.parametrize(
        ("env", "cards"),
        [
            ({"ROCR_VISIBLE_DEVICES": "0"}, {3}),
            ({"ROCR_VISIBLE_DEVICES": "0,1,2,3"}, {0, 1, 2, 3}),
            ({"ROCR_VISIBLE_DEVICES": "4,5,6,7"}, {4, 5, 6, 7}),
            ({"ROCR_VISIBLE_DEVICES": "4,5,6,7", "HIP_VISIBLE_DEVICES": "0"}, {7}),
            ({"ROCR_VISIBLE_DEVICES": "0,1,2,3", "HIP_VISIBLE_DEVICES": "0"}, {3}),
            ({"HIP_VISIBLE_DEVICES": "1"}, {0}),
            ({"CUDA_VISIBLE_DEVICES": "1"}, {0}),
            ({"HSA_VISIBLE_DEVICES": "1"}, None),
            ({"GPU_DEVICE_ORDINAL": "1"}, None),
        ],
        ids=[
            "rocr-0",
            "rocr-0-3",
            "rocr-4-7",
            "hip-within-rocr-4-7",
            "hip-within-rocr-0-3",
            "hip-alone",
            "cuda-alone",
            "hsa-ignored-by-rocm",
            "gpu-device-ordinal-ignored-by-rocm",
        ],
    )
    def test_a_mask_names_the_physical_cards(self, env, cards):
        assert visible_gpu_indices(env) == cards

    def test_no_mask_is_every_card_and_asks_amd_smi_nothing(self, monkeypatch):
        monkeypatch.setattr(gpu_power_settings, "gpus_in_rocm_order", lambda: pytest.fail("no mask, no amd-smi"))
        assert visible_gpu_indices({}) is None

    @pytest.mark.parametrize(
        "env",
        [
            {"ROCR_VISIBLE_DEVICES": "GPU-745a0e162570d044"},
            {"ROCR_VISIBLE_DEVICES": "8"},
            {"ROCR_VISIBLE_DEVICES": "0,1", "HIP_VISIBLE_DEVICES": "2"},
            {"ROCR_VISIBLE_DEVICES": "3,3,2"},
            {"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "4"},
            {"HIP_VISIBLE_DEVICES": "1, 2"},
            {"HIP_VISIBLE_DEVICES": "1,,2"},
            {"HIP_VISIBLE_DEVICES": "1;2"},
            {"CUDA_VISIBLE_DEVICES": "01"},
            {"ROCR_VISIBLE_DEVICES": " 2"},
        ],
        ids=[
            "uuid",
            "beyond-the-board",
            "hip-beyond-rocr",
            "repeated-card",
            "set-but-empty",
            "space-after-comma",
            "empty-token",
            "semicolon",
            "leading-zero",
            "padded",
        ],
    )
    def test_a_mask_whose_cards_cannot_be_named_refuses(self, env):
        with pytest.raises(GpuPowerSettingsError):
            visible_gpu_indices(env)


def test_the_platform_fingerprint_records_the_settings(monkeypatch):
    from hyperloom.common.platform_probe import GPU_POWER_SETTINGS_ENV, platform_fingerprint

    monkeypatch.setenv(GPU_POWER_SETTINGS_ENV, json.dumps({"observed": {"0": {"power_cap_w": 1000.0}}}))
    record = platform_fingerprint()
    if record.get("status") != "ok":
        pytest.skip("no host sysfs")
    assert record["gpu"]["power_settings"]["observed"]["0"]["power_cap_w"] == 1000.0
