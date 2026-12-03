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


def _node_reader(status="ENABLED", limit=8000):
    return lambda: _parse_node_power(_node_payload(status, limit))


def _no_node_command():
    raise GpuPowerSettingsError("amd-smi node --power-management exited 2: invalid choice: 'node'")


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


def test_declared_settings_are_checked_per_card(amd_smi):
    settings = read_gpu_power_settings()
    assert declared_setting_problems(settings, DeclaredPowerSettings(power_cap_w=1000.0), gpus={1}) == []
    problems = declared_setting_problems(settings, DeclaredPowerSettings(power_cap_w=1000.0, perf_level="determinism"))
    assert problems == [
        "GPU 0 power cap is 1400.0 W, declared 1000 W",
        "GPU 0 perf level is 'auto', declared 'determinism'",
    ]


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

    def test_a_limit_mismatch_after_an_apply_is_not_blamed_on_the_apply(self, monkeypatch):
        """The apply sets the cap and level only; a limit the cards are not at was never the apply's to set."""
        from hyperloom.inference_optimizer.cli.bootstrap import resolve_gpu_power_settings

        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
        cards = {0: {"power_cap_w": 1400.0, "perf_level": "auto", "sclk_max_mhz": 2400.0}}
        declared = DeclaredPowerSettings(power_cap_w=1000.0, sclk_max_mhz=1500)
        monkeypatch.setattr(gpu_power_settings, "read_gpu_power_settings", lambda: cards)
        _, error = resolve_gpu_power_settings(declared, nodes=1, just_applied=True)
        assert error == (
            "the GPUs did not take the power settings just applied: GPU 0 power cap is 1400.0 W, declared 1000 W; "
            "the GPUs are not at the declared power settings (set them with amd-smi before launch): "
            "GPU 0 sclk max is 2400.0 MHz, declared 1500 MHz"
        )

    def test_a_resume_reasserts_the_archived_limit(self, monkeypatch):
        from types import SimpleNamespace

        from hyperloom.inference_optimizer.cli import bootstrap

        seen: list[DeclaredPowerSettings] = []
        monkeypatch.setattr(
            bootstrap, "_established_gpu_power_settings", lambda declared, **kw: seen.append(declared) or ({}, "")
        )
        state = SimpleNamespace(gpu_power_settings={"declared": {"sclk_max_mhz": 1500}}, nodes=1, session_id="s")
        bootstrap.resume_gpu_power_settings(SimpleNamespace(apply_gpu_power_settings=False), state)
        assert seen[0].sclk_max_mhz == 1500

    @pytest.mark.parametrize(("value", "ok"), [("1500", True), ("1500.5", False), ("0", False), ("-1", False)])
    def test_the_flag_takes_a_positive_whole_number_of_mhz(self, value, ok):
        from hyperloom.inference_optimizer.cli.parser import _build_parser

        argv = ["optimize", "--model", "m", "--framework", "vllm", "--gpu-sclk-max-mhz", value]
        if ok:
            assert _build_parser().parse_args(argv).gpu_sclk_max_mhz == int(value)
        else:
            with pytest.raises(SystemExit):
                _build_parser().parse_args(argv)


class TestResolve:
    def _resolve(self, monkeypatch, **kw):
        from hyperloom.inference_optimizer.cli.bootstrap import resolve_gpu_power_settings

        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
        kw.setdefault("nodes", 1)
        monkeypatch.setattr(amd_smi_module.subprocess, "run", _fake_run)
        if "read" in kw:
            monkeypatch.setattr(gpu_power_settings, "read_gpu_power_settings", kw.pop("read"))
        monkeypatch.setattr(gpu_power_settings, "read_node_power_settings", kw.pop("read_node", None) or _node_reader())
        fields = ("power_cap_w", "perf_level", "sclk_max_mhz", "npm", "node_power_limit_w")
        declared = DeclaredPowerSettings(**{key: value for key in fields if (value := kw.pop(key, None)) is not None})
        return resolve_gpu_power_settings(declared, **kw)

    def test_a_declared_npm_state_that_cannot_be_read_refuses(self, monkeypatch):
        _, error = self._resolve(monkeypatch, npm="disabled", read_node=_no_node_command)
        assert error == (
            "the declared node power management settings cannot be checked: amd-smi node --power-management exited 2: "
            "invalid choice: 'node'"
        )

    def test_a_node_declaration_needs_neither_the_card_reading_nor_the_mask(self, monkeypatch):
        def _unreadable():
            raise GpuPowerSettingsError("amd-smi static --limit exited 1")

        record, error = self._resolve(monkeypatch, npm="enabled", read=_unreadable)
        assert (error, record["node"]["npm"]) == ("", "enabled")
        assert self._resolve(monkeypatch, read=_unreadable) == (
            {"node": {"npm": "enabled", "node_power_limit_w": 8000.0}},
            "",
        )
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-745a0e162570d044")
        _, error = self._resolve(monkeypatch, npm="disabled")
        assert "node power management is 'enabled', declared 'disabled'" in error

    def test_a_declaration_that_cannot_be_read_refuses(self, monkeypatch):
        def _unreadable():
            raise GpuPowerSettingsError("amd-smi is not on PATH")

        _, error = self._resolve(monkeypatch, power_cap_w=1000.0, read=_unreadable)
        assert "cannot be checked" in error

    def test_a_multi_node_declaration_refuses(self, monkeypatch):
        _, error = self._resolve(monkeypatch, power_cap_w=1000.0, nodes=2)
        assert "multi-node" in error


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

    def test_a_declaration_whose_cards_cannot_be_named_refuses(self, monkeypatch):
        from hyperloom.inference_optimizer.cli.bootstrap import resolve_gpu_power_settings

        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-745a0e162570d044")
        cards = {0: {"power_cap_w": 1000.0, "perf_level": "auto"}}
        monkeypatch.setattr(gpu_power_settings, "read_gpu_power_settings", lambda: cards)
        _, error = resolve_gpu_power_settings(DeclaredPowerSettings(power_cap_w=1000.0), nodes=1)
        assert "cannot be checked" in error and "device numbers" in error

    def test_a_per_gpu_budget_whose_cards_cannot_be_named_refuses_the_launch(self, monkeypatch, capsys):
        from types import SimpleNamespace

        from hyperloom.inference_optimizer.cli import bootstrap

        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-745a0e162570d044")
        monkeypatch.setattr(bootstrap, "power_budget_unmeasurable_error", lambda **kw: "")
        args = SimpleNamespace(max_per_gpu_power_w={"3": 700.0}, apply_gpu_power_settings=False)
        with pytest.raises(SystemExit) as exc:
            bootstrap.resolve_launch_gpu_power(args, nodes=1, owner="s")
        assert exc.value.code == 2
        assert "--max-per-gpu-power-w cannot be checked against the visible cards" in capsys.readouterr().err


class TestSharedNpmNode:
    """With NPM enabled, the session must have every card on the node, or be allowed to share it on this run."""

    def _resume(self, monkeypatch, mask, *, allow=False, npm="ENABLED", archived=None, hip=None):
        from types import SimpleNamespace

        from hyperloom.inference_optimizer.cli import gpu_power_apply
        from hyperloom.inference_optimizer.cli.bootstrap import resume_gpu_power_settings

        for name, value in (("ROCR_VISIBLE_DEVICES", mask), ("HIP_VISIBLE_DEVICES", hip)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        monkeypatch.setattr(gpu_power_settings, "gpus_in_rocm_order", lambda: list(_MI355X_ROCM_ORDER))
        monkeypatch.setattr(gpu_power_apply, "warn_about_orphaned_cards", lambda: None)
        cards = {gpu: {"power_cap_w": 1400.0, "perf_level": "auto"} for gpu in _MI355X_ROCM_ORDER}
        monkeypatch.setattr(gpu_power_settings, "read_gpu_power_settings", lambda: cards)
        reader = _no_node_command if npm is None else _node_reader(npm, 8000)
        monkeypatch.setattr(gpu_power_settings, "read_node_power_settings", reader)
        state = SimpleNamespace(gpu_power_settings=archived or {}, nodes=1, session_id="s")
        return resume_gpu_power_settings(SimpleNamespace(allow_shared_npm_node=allow, nodes=1), state)

    @pytest.mark.parametrize("mask", ["0,1,2,3,4,5,6,7", None], ids=["whole-mask", "no-mask"])
    def test_a_session_with_the_whole_npm_node_runs(self, monkeypatch, mask):
        """No mask counts as every card, as everywhere else, whatever the session's tensor parallelism."""
        record, error = self._resume(monkeypatch, mask)
        assert (error, "shared_npm_node" in record) == ("", False)

    def test_a_hip_mask_narrows_the_session_further(self, monkeypatch):
        """HIP indexes into what ROCR left: ROCm 0 and 4, then HIP 1, leaves only amd-smi 7."""
        _, error = self._resume(monkeypatch, "0,4", hip="1")
        assert "GPU(s) 0, 1, 2, 3, 4, 5, 6 are outside this session" in error

    def test_a_mask_whose_cards_cannot_be_named_refuses_unless_allowed(self, monkeypatch):
        _, error = self._resume(monkeypatch, "GPU-745a0e162570d044")
        assert error.startswith("node power management is enabled and the cards this session uses cannot be named")
        record, error = self._resume(monkeypatch, "GPU-745a0e162570d044", allow=True)
        assert (error, record["shared_npm_node"]) == ("", None)


def test_the_platform_fingerprint_records_the_settings(monkeypatch):
    from hyperloom.common.platform_probe import GPU_POWER_SETTINGS_ENV, platform_fingerprint

    monkeypatch.setenv(GPU_POWER_SETTINGS_ENV, json.dumps({"observed": {"0": {"power_cap_w": 1000.0}}}))
    record = platform_fingerprint()
    if record.get("status") != "ok":
        pytest.skip("no host sysfs")
    assert record["gpu"]["power_settings"]["observed"]["0"]["power_cap_w"] == 1000.0
