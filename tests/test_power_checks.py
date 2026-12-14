# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session's start reads of the machine, records and refuses (``hyperloom.power.checks``).

The cards, the node and the partition shape are stood in for (``machine_settings``): no test reads a machine.
"""

from __future__ import annotations

from hyperloom.power import checks, gpu_partition
from hyperloom.power.gpu_partition import PartitionLayout
from hyperloom.power.gpu_power_settings import DeclaredPowerSettings

#: A board's amd-smi indices in the runtime's order: a mask's number is the runtime's, never amd-smi's.
ORDER = [3, 0, 2, 1, 7, 4, 6, 5]
CARDS_NOT_AT = "the GPUs are not at the declared power settings (set them with amd-smi before the run): "
NODE_NOT_AT = "the node is not at the declared power management settings (NPM is set on the BMC): "


def _read(mode="", environ=None, allow=False, **declared) -> checks.Machine:
    return checks.read(mode, DeclaredPowerSettings(**declared), allow_shared_npm_node=allow, environ=environ or {})


def _eight(machine_settings, npm="enabled") -> None:
    """A node of eight cards, its power management on."""
    machine_settings.cards = {
        gpu: {"power_cap_w": 1400.0, "perf_level": "auto", "sclk_max_mhz": 2400.0} for gpu in range(8)
    }
    machine_settings.order = list(ORDER)
    machine_settings.node = {"npm": npm, "node_power_limit_w": 8000.0}


def test_nothing_declared_records_what_the_machine_reports(machine_settings):
    got = _read()
    assert got.refusals == () and got.warnings == ()
    assert got.compute_partition == {
        "mode": "SPX", "partitions": 1, "cu_per_partition": 256, "gib_per_partition": 192.0, "fanout_expected": False,
    }  # fmt: skip
    card = {"power_cap_w": 1400.0, "perf_level": "auto", "sclk_max_mhz": 2400.0}
    assert got.gpu_power_settings == {
        "declared": {},
        "observed": {"0": card, "1": card},
        "node": {"npm": "disabled", "node_power_limit_w": 0.0},
    }
    assert got.notes == ("compute partitioning: SPX (1 x 256 CU, 192 GiB)",)


def test_a_host_with_no_amd_smi_reads_nothing_and_refuses_nothing(suite):
    assert _read() == checks.Machine()


def test_a_declaration_on_a_host_that_cannot_be_read_is_refused(suite):
    got = _read(mode="DPX", power_cap_w=1000.0)
    assert len(got.refusals) == 2
    assert got.refusals[0].startswith("--compute-partition-mode DPX was declared, but GPU 0's compute-partition state")
    assert got.refusals[1] == "the declared GPU power settings cannot be checked: amd-smi is not on PATH"
    assert got.gpu_power_settings == {"declared": {"power_cap_w": 1000.0}} and got.compute_partition == {}
    of_the_node = _read(npm="enabled")
    assert of_the_node.refusals == (
        "the declared node power management settings cannot be checked: amd-smi is not on PATH",
    )


def test_each_declared_value_the_machine_is_not_at_is_one_line(machine_settings):
    machine_settings.cards[1]["power_cap_w"] = 1000.0
    got = _read(
        power_cap_w=1000.0, perf_level="determinism", sclk_max_mhz=1500, npm="enabled", node_power_limit_w=8000.0
    )
    assert got.refusals == (
        CARDS_NOT_AT + "GPU 0 power cap is 1400.0 W, declared 1000 W",
        CARDS_NOT_AT + "GPU 0 sclk max is 2400.0 MHz, declared 1500 MHz",
        CARDS_NOT_AT + "GPU 0 perf level is 'auto', declared 'determinism'",
        CARDS_NOT_AT + "GPU 1 sclk max is 2400.0 MHz, declared 1500 MHz",
        CARDS_NOT_AT + "GPU 1 perf level is 'auto', declared 'determinism'",
        NODE_NOT_AT + "node power management is 'disabled', declared 'enabled'",
        NODE_NOT_AT + "node power limit is 0.0 W, declared 8000 W",
    )


def test_declared_values_the_machine_is_at_hold_and_are_recorded(machine_settings):
    got = _read(mode="SPX", power_cap_w=1400.0, perf_level="AUTO", sclk_max_mhz=2400, npm="disabled")
    assert got.refusals == ()
    assert got.gpu_power_settings["declared"] == {
        "power_cap_w": 1400.0, "perf_level": "auto", "sclk_max_mhz": 2400, "npm": "disabled",
    }  # fmt: skip
    assert got.compute_partition["mode"] == "SPX"


def test_a_mode_the_card_is_not_in_is_refused_and_a_split_card_is_recorded_with_a_warning(machine_settings):
    machine_settings.layout = PartitionLayout(mode="DPX", partitions=2, cu_per_partition=128, gib_per_partition=96.0)
    refused = _read(mode="SPX")
    assert len(refused.refusals) == 1 and refused.compute_partition == {}
    assert refused.refusals[0].startswith("GPU 0 is in DPX, not the declared SPX. Nothing in a run changes the mode")
    for got in (_read(mode="DPX"), _read()):
        assert got.refusals == ()
        assert (got.compute_partition["mode"], got.compute_partition["partitions"]) == ("DPX", 2)
        assert got.compute_partition["fanout_expected"] is False
        assert len(got.warnings) == 1 and got.warnings[0].startswith("GPU 0 is in DPX, and nothing in this session")
        assert got.notes == ("compute partitioning: DPX (2 x 128 CU, 96 GiB)",)


def test_the_card_whose_partitions_are_read_is_the_one_the_environment_names(machine_settings, monkeypatch):
    asked = []
    monkeypatch.setattr(
        gpu_partition, "observe_partition", lambda gpu_id=0: asked.append(gpu_id) or machine_settings.layout
    )
    assert _read(environ={checks.PARTITION_GPU_ENV: "3"}).warnings == () and asked == [3]
    got = _read(environ={checks.PARTITION_GPU_ENV: "the-second"})
    assert asked[-1] == 0 and "is no card's number" in got.warnings[0]
    assert checks.partition_gpu({}) == (0, "")


def test_only_the_cards_the_mask_names_are_checked_and_recorded(machine_settings):
    _eight(machine_settings, npm="disabled")
    machine_settings.cards[3]["power_cap_w"] = 1000.0  # the runtime's card 0 is amd-smi's 3 on this board
    got = _read(environ={"ROCR_VISIBLE_DEVICES": "0"}, power_cap_w=1000.0)
    assert got.refusals == () and list(got.gpu_power_settings["observed"]) == ["3"]
    every = _read(power_cap_w=1000.0)
    assert len(every.refusals) == 7 and len(every.gpu_power_settings["observed"]) == 8


def test_a_mask_whose_cards_cannot_be_named_refuses_a_declaration_of_the_cards(machine_settings):
    environ = {"ROCR_VISIBLE_DEVICES": "GPU-745a0e162570d044"}
    got = _read(environ=environ, power_cap_w=1400.0)
    assert len(got.refusals) == 1 and "device numbers" in got.refusals[0]
    assert got.refusals[0].startswith("the declared GPU power settings cannot be checked: ")
    assert got.gpu_power_settings == {"declared": {"power_cap_w": 1400.0}}
    # With nothing declared of the cards, every card is recorded and nothing is refused.
    plain = _read(environ=environ, npm="disabled")
    assert plain.refusals == () and sorted(plain.gpu_power_settings["observed"]) == ["0", "1"]


def test_part_of_a_node_whose_power_management_is_on_is_refused_unless_it_is_allowed(machine_settings):
    """Firmware shares one power budget across the node's cards: work on the others moves the session's numbers."""
    _eight(machine_settings)
    mask = {"ROCR_VISIBLE_DEVICES": "0,4"}  # amd-smi's 3 and 7 on this board
    got = _read(environ=mask)
    assert len(got.refusals) == 1 and "shared_npm_node" not in got.gpu_power_settings
    assert got.refusals[0].startswith(
        "node power management is enabled and GPU(s) 0, 1, 2, 4, 5, 6 are outside this session: firmware shares"
    )
    assert "pass --allow-shared-npm-node (at every start and resume)" in got.refusals[0]
    allowed = _read(environ=mask, allow=True)
    assert allowed.refusals == () and allowed.gpu_power_settings["shared_npm_node"] == [0, 1, 2, 4, 5, 6]
    narrowed = _read(environ={**mask, "HIP_VISIBLE_DEVICES": "1"})  # of what the first mask left, the second card
    assert "GPU(s) 0, 1, 2, 3, 4, 5, 6 are outside this session" in narrowed.refusals[0]


def test_the_whole_node_and_a_node_without_the_management_are_not_shared(machine_settings):
    _eight(machine_settings)
    for environ in ({}, {"ROCR_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}):  # no mask is every card
        got = _read(environ=environ)
        assert got.refusals == () and "shared_npm_node" not in got.gpu_power_settings
    for node in ({"npm": "disabled", "node_power_limit_w": 0.0}, {"npm": "", "node_power_limit_w": None}, None):
        machine_settings.node = node
        got = _read(environ={"ROCR_VISIBLE_DEVICES": "0"})
        assert got.refusals == () and ("node" in got.gpu_power_settings) is (node is not None)


def test_on_such_a_node_a_mask_whose_cards_cannot_be_named_refuses_unless_it_is_allowed(machine_settings):
    _eight(machine_settings)
    environ = {"ROCR_VISIBLE_DEVICES": "GPU-745a0e162570d044"}
    got = _read(environ=environ)
    assert got.refusals[0].startswith(
        "node power management is enabled and the cards this session uses cannot be named"
    )
    allowed = _read(environ=environ, allow=True)
    assert allowed.refusals == () and allowed.gpu_power_settings["shared_npm_node"] is None


def test_at_a_resume_a_flag_left_out_stands_as_the_session_holds_it():
    held = {
        "declared": {
            "power_cap_w": 1000.0, "perf_level": "determinism", "sclk_max_mhz": 1500, "npm": "enabled",
            "node_power_limit_w": 8000.0,
        },
        "observed": {"0": {"power_cap_w": 1000.0}},
    }  # fmt: skip
    whole = DeclaredPowerSettings(
        power_cap_w=1000.0, perf_level="determinism", sclk_max_mhz=1500, npm="enabled", node_power_limit_w=8000.0
    )
    # The mode is the one the session was measured in, whether a start declared it or only read it.
    assert checks.at_a_resume("", DeclaredPowerSettings(), {"mode": "DPX"}, held) == ("DPX", whole)
    # A flag the resume gives takes the place of the session's, as in Hyperloom 1.x.
    mode, declared = checks.at_a_resume(
        "SPX", DeclaredPowerSettings(power_cap_w=1200.0, npm="disabled"), {"mode": "DPX"}, held
    )
    assert (mode, declared.power_cap_w, declared.npm, declared.perf_level) == ("SPX", 1200.0, "disabled", "determinism")
    # A session that read nothing and declared nothing asserts nothing.
    assert checks.at_a_resume("", DeclaredPowerSettings(), {}, {}) == ("", DeclaredPowerSettings())
