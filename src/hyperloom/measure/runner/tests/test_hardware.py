# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import dataclasses
import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from hyperloom_common import amd_smi
from hyperloom_common.amd_smi import AmdSmiError

from hyperloom.common import kfd_topology
from hyperloom.common.gpu_power_settings import DeclaredPowerSettings
from hyperloom.contracts.power_settings import CardSettings, ObservedSettings
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.measure.runner import hardware
from hyperloom.measure.runner.hardware import (
    EccCounts,
    GpuFacts,
    amd_smi_or_none,
    busy_gpus,
    check_hardware,
    check_settings,
    ecc_counts,
    read_gpu_facts,
)
from hyperloom.orchestrator.tests._fixtures import MI325X_CARD, MI355X_CARD
from hyperloom.sandbox.tests.kernel_tree import KernelTree

MI300X_CARD = dataclasses.replace(MI325X_CARD, name="AMD Instinct MI300X", device_id="74a1", memory_mib=196592)


def _runner(answers):
    return lambda args: answers.get(" ".join(args))


@pytest.fixture(autouse=True)
def _amd_smi_numbers_the_cards_as_the_runtime_does(monkeypatch: pytest.MonkeyPatch) -> None:
    """amd-smi's card n is the runtime's card n, unless a test of the mapping sets another order."""
    monkeypatch.setattr(hardware, "gpus_in_rocm_order", lambda: list(range(4)))


def _static_row(index: int, *, name: str = "AMD Instinct MI355X", **extra) -> dict:
    """An ``amd-smi static`` row of an MI355X as amd-smi 27 prints it, under ``name``."""
    return {
        "gpu": index,
        "asic": {
            "market_name": name,
            "device_id": "0x75A3",
            "num_compute_units": 256,
            "target_graphics_version": "gfx950",
        },
        "vram": {"size": {"value": 294912, "unit": "MB"}, "max_bandwidth": {"value": 8000, "unit": "GB/s"}},
        "clock": {
            "sys": {
                "frequency_levels": {
                    "Level 0": {"value": "400", "unit": "MHz"},
                    "Level 1": {"value": "2400", "unit": "MHz"},
                }
            }
        },
        **extra,
    }


STATIC = json.dumps(
    {
        "gpu_data": [
            _static_row(i, limit={"ppt0": {"socket_power_limit": {"value": 1400, "unit": "W"}}}) for i in range(4)
        ]
    }
)
PARTITION = json.dumps(
    {
        "gpu_data": [
            {"gpu": i, "partition": {"accelerator_partition": "SPX", "memory_partition": "NPS1"}} for i in range(4)
        ]
    }
)
ECC = json.dumps(
    {"gpu_data": [{"gpu": i, "ecc": {"total_correctable_count": i, "total_uncorrectable_count": 0}} for i in range(4)]}
)


def test_facts_of_the_visible_gpus_only():
    run = _runner({"static --json": STATIC, "static --partition --json": PARTITION})

    facts = read_gpu_facts([1, 2], run)

    assert facts == [GpuFacts(1, MI355X_CARD, 1400.0, "SPX/NPS1"), GpuFacts(2, MI355X_CARD, 1400.0, "SPX/NPS1")]
    assert [gpu.index for gpu in read_gpu_facts([1, 9], run)] == [1], "a card amd-smi does not list is counted missing"


def test_the_facts_and_ecc_counts_of_a_card_are_those_of_the_amd_smi_card_at_its_kfd_node(monkeypatch):
    """amd-smi numbers the cards by PCI address and the runtime by KFD node; on MI300X-class boards the two differ."""
    monkeypatch.setattr(hardware, "gpus_in_rocm_order", lambda: [3, 0, 2, 1])
    static = json.dumps({"gpu_data": [_static_row(i, name=f"amd-smi card {i}") for i in range(4)]})

    facts = read_gpu_facts([0, 1], _runner({"static --json": static}))

    assert [(gpu.index, gpu.card.name) for gpu in facts] == [(0, "amd-smi card 3"), (1, "amd-smi card 0")]
    assert ecc_counts([0, 1], _runner({"metric --ecc --json": ECC}), _runner({})) == {
        0: EccCounts(3, 0),
        1: EccCounts(0, 0),
    }


def test_an_amd_smi_that_cannot_say_how_it_numbers_the_cards_gives_no_reading(monkeypatch):
    def unknown():
        raise AmdSmiError("amd-smi list reports a card without its KFD node, so its ROCm number is unknown")

    monkeypatch.setattr(hardware, "gpus_in_rocm_order", unknown)

    assert read_gpu_facts([0], _runner({"static --json": STATIC})) is None
    assert ecc_counts([0], _runner({"metric --ecc --json": ECC}), _runner({})) is None


@pytest.mark.parametrize(
    "limit",
    [
        {"ppt": {"socket_power_limit": {"value": 750, "unit": "W"}}},
        {"socket_power_limit": {"value": 750, "unit": "W"}},
        {"power_cap": {"value": 750, "unit": "W"}},
    ],
)
def test_the_power_cap_is_read_in_every_layout_amd_smi_reports_it(limit):
    static = json.dumps({"gpu_data": [_static_row(0, limit=limit)]})

    (facts,) = read_gpu_facts([0], _runner({"static --json": static}))

    assert facts.power_cap_w == 750.0


def test_an_amd_smi_that_fails_reads_as_none_instead_of_raising(monkeypatch):
    def run(cmd, **_kwargs):
        if cmd[1] == "missing":
            raise FileNotFoundError(cmd[0])
        return subprocess.CompletedProcess(cmd, 0 if cmd[1] == "static" else 2, "{}", "failed")

    monkeypatch.setattr(amd_smi.subprocess, "run", run)

    assert amd_smi_or_none(["static", "--json"]) == "{}"
    assert amd_smi_or_none(["metric", "--json"]) is None
    assert amd_smi_or_none(["missing"]) is None


def test_an_unreadable_tool_gives_none_and_not_a_guess():
    assert read_gpu_facts([0], _runner({})) is None
    assert read_gpu_facts([0], _runner({"static --json": "not json"})) is None
    assert ecc_counts([0], _runner({}), _runner({})) is None


def test_a_visible_card_amd_smi_cannot_describe_gives_none_and_one_that_is_not_visible_does_not_matter():
    undescribed = {"gpu": 1, "asic": {"market_name": "AMD Instinct MI355X"}}
    static = json.dumps({"gpu_data": [_static_row(0), undescribed]})

    assert read_gpu_facts([0, 1], _runner({"static --json": static})) is None
    assert read_gpu_facts([0], _runner({"static --json": static})) == [GpuFacts(0, MI355X_CARD, None, None)]


def test_ecc_counts_need_every_visible_gpu():
    run, no_ras = _runner({"metric --ecc --json": ECC}), _runner({})

    assert ecc_counts([1, 2], run, no_ras) == {1: EccCounts(1, 0), 2: EccCounts(2, 0)}
    assert ecc_counts([1, 9], run, no_ras) is None


def test_hardware_mismatches_are_named():
    facts = [GpuFacts(0, MI355X_CARD, 1400.0, "SPX/NPS1")]

    assert check_hardware(facts, card=MI355X_CARD, gpu_count=1) == []
    problems = check_hardware(facts, card=MI300X_CARD, gpu_count=2)
    assert problems == [
        "1 GPUs visible, 2 needed",
        "GPU 0 is AMD Instinct MI355X (gfx950, 256 CUs, 294912 MiB, 2400 MHz), "
        "not AMD Instinct MI300X (gfx942, 304 CUs, 196592 MiB, 2100 MHz)",
    ]


def _kind_problems(card_on_the_machine, card_on_the_sheet):
    facts = [GpuFacts(0, card_on_the_machine, 1400.0, "SPX/NPS1")]
    return check_hardware(facts, card=card_on_the_sheet, gpu_count=1)


def test_a_card_of_the_same_kind_passes_whatever_its_name_says():
    """A node whose VBIOS calls an MI355X 'AMD Instinct MI355 OAM' runs the sheet's MI355X tests."""
    oam = dataclasses.replace(MI355X_CARD, name="AMD Instinct MI355 OAM", device_id="")

    assert _kind_problems(oam, MI355X_CARD) == []


def test_another_kind_of_card_is_refused_whatever_its_name_says():
    assert _kind_problems(MI325X_CARD, MI355X_CARD) != []
    # the same arch and compute units with less memory is another card
    assert _kind_problems(MI300X_CARD, MI325X_CARD) != []
    # a name that matches the sheet's does not make a different card the same
    assert _kind_problems(dataclasses.replace(MI325X_CARD, name=MI355X_CARD.name), MI355X_CARD) != []
    # a clock reading is not what makes a kind: under load a card can read above its top level
    assert _kind_problems(dataclasses.replace(MI355X_CARD, engine_clock_mhz=2402), MI355X_CARD) == []


def test_a_sheet_card_read_without_compute_units_is_compared_on_arch_and_memory():
    """A session that fell back to rocm-smi or torch knows no compute units; the runner's amd-smi does."""
    probed = dataclasses.replace(MI300X_CARD, compute_units=None, memory_bandwidth_gbps=None, engine_clock_mhz=None)

    assert _kind_problems(MI300X_CARD, probed) == []
    assert _kind_problems(MI355X_CARD, dataclasses.replace(probed, memory_mib=MI355X_CARD.memory_mib)) != []


def test_a_sheet_without_a_card_is_not_compared_with_the_machine_s_cards():
    assert _kind_problems(MI325X_CARD, None) == []


def _ras(*gpus: dict[str, tuple[int, int] | None]) -> str:
    """``rocm-smi --showrasinfo`` for each GPU's blocks: ``(correctable, uncorrectable)``, or ``None`` for a block that lists none."""
    lines = ["", "======================================== RAS Info ========================================", ""]
    for index, blocks in enumerate(gpus):
        lines += [f"GPU[{index}]: \tRAS INFO", "         Block       Status    Correctable Error  Uncorrectable Error"]
        for name, counts in blocks.items():
            cells = "" if counts is None else f"{counts[0]:>19}{counts[1]:>21}"
            lines.append(f"{name:>14}        ENABLED{cells}")
        lines += ["           SEM       DISABLED", "_" * 90, ""]
    return "\n".join(lines)


RAS = _ras(
    {"UMC": (3, 1), "SDMA": (0, 0), "GFX": (2, 0), "ATHUB": None},
    {"UMC": (0, 0), "SDMA": (0, 0), "ATHUB": None},
)


def _rocm_smi(tree: KernelTree, ras: str, cards: Sequence[int] = (0, 1)):
    """rocm-smi on ``tree``'s machine: ``--showrasinfo`` prints ``ras`` and ``--showbus`` lists the machine's ``cards``
    by PCI address, as rocm-smi numbers them."""
    listed = sorted(cards, key=tree.pci_address)
    bus = "\n".join(f"GPU[{index}]\t\t: PCI Bus: {tree.pci_address(card).upper()}" for index, card in enumerate(listed))
    return _runner({"--showrasinfo": ras, "--showbus": bus})


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> KernelTree:
    """A machine of 2 GPUs on PCI buses in the reverse of their nodes' order: rocm-smi's card 0 is the runtime's 1."""
    tree = KernelTree(tmp_path, gpus=2)
    monkeypatch.setattr(kfd_topology, "KFD_PATH", tree.kfd)
    return tree


def test_ecc_counts_fall_back_to_the_ras_information_when_amd_smi_is_absent(machine: KernelTree) -> None:
    counts = ecc_counts([0, 1], _runner({}), _rocm_smi(machine, RAS))

    assert counts == {0: EccCounts(0, 0), 1: EccCounts(5, 1)}


def test_the_ras_counts_are_those_of_the_visible_gpus_only(machine: KernelTree) -> None:
    assert ecc_counts([1], _runner({}), _rocm_smi(machine, RAS)) == {1: EccCounts(5, 1)}


def test_amd_smi_is_asked_first_and_the_ras_information_only_when_it_cannot_say(machine: KernelTree) -> None:
    ras = _rocm_smi(machine, RAS)

    assert ecc_counts([0, 1], _runner({"metric --ecc --json": ECC}), ras) == {
        0: EccCounts(0, 0),
        1: EccCounts(1, 0),
    }
    assert ecc_counts([0, 1], _runner({"metric --ecc --json": "not json"}), ras) == {
        0: EccCounts(0, 0),
        1: EccCounts(5, 1),
    }


def test_ras_information_that_does_not_cover_every_visible_gpu_is_not_a_reading(machine: KernelTree) -> None:
    assert ecc_counts([0, 1], _runner({}), _rocm_smi(machine, _ras({"UMC": (3, 1)}))) is None
    assert ecc_counts([0], _runner({}), _rocm_smi(machine, "WARNING: no RAS")) is None
    assert ecc_counts([0, 1], _runner({}), _rocm_smi(machine, RAS, cards=[1])) is None, "rocm-smi does not list card 0"
    # a GPU whose blocks list no counts says nothing about its errors
    assert ecc_counts([1], _runner({}), _rocm_smi(machine, _ras({"ATHUB": None}))) is None


def test_the_ras_counts_need_a_pci_address_of_its_own_for_every_gpu_node(machine: KernelTree) -> None:
    properties = machine.node(0) / "properties"
    stated = properties.read_text()
    properties.write_text("drm_render_minor 128\n")
    assert ecc_counts([1], _runner({}), _rocm_smi(machine, RAS)) is None, "card 0's node states no PCI address"

    properties.write_text(stated)
    (machine.node(1) / "properties").write_text(f"drm_render_minor 136\ndomain 0\nlocation_id {0x15 << 8}\n")
    assert ecc_counts([0], _runner({}), _rocm_smi(machine, RAS)) is None, "card 1's node states card 0's address"


@pytest.fixture
def container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> KernelTree:
    """A machine of 8 GPUs seen from a container given the last 4, which the runtime numbers 0 to 3; the DRM class
    directory lists all 8."""
    machine = KernelTree(tmp_path)
    machine.show_only(4, 5, 6, 7)
    machine.refuse_denied(monkeypatch)
    monkeypatch.setattr(kfd_topology, "KFD_PATH", machine.kfd)
    monkeypatch.setattr(kfd_topology, "DRM_PATH", machine.drm)
    return machine


def test_busy_gpus_are_the_visible_cards_the_kernel_lists_a_process_on(container: KernelTree) -> None:
    container.holds(100, 0, vram=120 << 30)
    assert busy_gpus([0, 1]) == [], "the first GPU the machine lists is another container's, not card 0"

    container.holds(101, 5, vram=120 << 30)
    assert busy_gpus([0, 1]) == [1]
    assert busy_gpus([0]) == [], "a card this sandbox cannot use is not its concern"


def test_on_a_card_the_kernel_lists_its_processes_decide_not_its_used_vram(container: KernelTree) -> None:
    """40 GiB used with no process over 1 GiB is the driver's, not another test's; a process with 2 GiB makes a card
    busy though its used VRAM is under 1% of it."""
    container.vram_used(4, 40 << 30)
    container.holds(100, 4, vram=512 << 20)
    container.holds(101, 5, vram=2 << 30)

    by_used_vram = [kfd_topology.vram_busy(gpu._replace(held=None)) for gpu in kfd_topology.card_vram([0, 1]).values()]
    assert by_used_vram == [True, False], "the fixture is one where used VRAM alone would decide the other way"
    assert busy_gpus([0, 1]) == [1]


def test_without_the_kernels_list_of_processes_used_vram_above_one_percent_and_one_gib_decides(
    container: KernelTree,
) -> None:
    """The driver's reservation on an idle 16 GB card (519 MiB) stays under the 1 GiB floor; a large card keeps 1%."""
    (container.kfd / "proc").rmdir()
    for card in (4, 5):
        (container.device(card) / "mem_info_vram_total").write_text(f"{16304 << 20}\n")
    container.vram_used(4, 519 << 20)
    container.vram_used(5, 2 << 30)
    container.vram_used(6, 2 << 30)
    container.vram_used(7, 4 << 30)

    assert [gpu.held for gpu in kfd_topology.card_vram([0, 1, 2, 3]).values()] == [None] * 4
    assert busy_gpus([0, 1, 2, 3]) == [1, 3]
    assert kfd_topology.card_vram([1])[1].used_mib == 2 << 10, "the driver's bytes are read as MiB"


def test_memory_use_that_cannot_be_read_is_none_not_free(container: KernelTree) -> None:
    assert busy_gpus([4]) is None, "a card this view is not given is unread"
    (container.node(4) / "properties").write_text("cpu_cores_count 0\n")
    assert busy_gpus([0]) is None, "a card whose node names no render node is unread"
    (container.device(5) / "mem_info_vram_total").unlink()
    (container.device(6) / "mem_info_vram_used").write_text("N/A\n")
    (container.device(7) / "mem_info_vram_total").write_text("0\n")
    for card in (1, 2, 3):
        assert busy_gpus([card]) is None, card


def test_the_ras_counts_of_a_card_are_those_rocm_smi_lists_at_its_pci_address(container: KernelTree) -> None:
    """rocm-smi lists a container's cards by PCI address, so its card 0 is the runtime's card 3 here; in a container
    given 4 of an MI325X machine's 8 GPUs, the runtime's 0 to 3 are rocm-smi's 3, 0, 2 and 1."""
    ras = _ras({"UMC": (7, 2)}, {"UMC": (0, 0)}, {"UMC": (0, 0)}, {"UMC": (0, 0)})

    counts = ecc_counts([0, 1, 2, 3], _runner({}), _rocm_smi(container, ras, cards=[4, 5, 6, 7]))

    assert counts == {0: EccCounts(0, 0), 1: EccCounts(0, 0), 2: EccCounts(0, 0), 3: EccCounts(7, 2)}


def test_a_card_s_pci_address_is_the_domain_and_location_its_node_states(container: KernelTree) -> None:
    (container.node(5) / "properties").write_text("drm_render_minor 168\ndomain 2\nlocation_id 62730\n")

    assert kfd_topology.card_pci_addresses([0, 1]) == {0: "0000:35:00.0", 1: "0002:f5:01.2"}


# --- the settings a sheet declares its cards run at -----------------------------------------------------------------

#: The KFD node of each card, by ``amd-smi`` index, on a node ROCm and ``amd-smi`` number alike and on one they number
#: differently: ROCm numbers cards in node order, so its cards 0 and 1 on the second are ``amd-smi``'s 3 and 0.
SAME_ORDER = (2, 3, 4, 5)
OTHER_ORDER = (3, 5, 4, 2, 7, 9, 8, 6)
NPM_OFF, NPM_ON = ("DISABLED", 0), ("ENABLED", 8000)


def node_amd_smi(
    nodes: Sequence[int] = SAME_ORDER,
    *,
    caps: Sequence[float] | None = None,
    modes: Sequence[str] | None = None,
    npm: tuple[str, float] = NPM_OFF,
) -> dict[str, Any]:
    """What a node's ``amd-smi`` 26 prints, by command: its cards capped at ``caps`` watts (1400 each) and in ``modes``
    (SPX each), all at perf level auto with a 2400 MHz clock limit, and the node's power management ``npm``."""
    gpus = range(len(nodes))
    caps, modes = caps or [1400] * len(nodes), modes or ["SPX"] * len(nodes)
    slot = {"clk": {"value": 94, "unit": "MHz"}, "max_clk": {"value": 2400, "unit": "MHz"}}
    status, limit = npm
    return {
        "list": [{"gpu": gpu, "node_id": nodes[gpu], "partition_id": 0} for gpu in gpus],
        "static --limit": {
            "gpu_data": [
                {"gpu": gpu, "limit": {"ppt0": {"socket_power_limit": {"value": caps[gpu], "unit": "W"}}}}
                for gpu in gpus
            ]
        },
        "metric --perf-level": {"gpu_data": [{"gpu": gpu, "perf_level": "AMDSMI_DEV_PERF_LEVEL_AUTO"} for gpu in gpus]},
        "metric --clock": {"gpu_data": [{"gpu": gpu, "clock": {f"gfx_{n}": slot for n in range(8)}} for gpu in gpus]},
        "partition": {
            "current_partition": [{"gpu_id": gpu, "memory": "NPS1", "accelerator_type": modes[gpu]} for gpu in gpus]
        },
        "node --power-management": [
            {"node": {"power_management": {"limit": {"value": limit, "unit": "W"}, "status": status}}}
        ],
    }


def answering(printed: dict[str, Any]) -> Callable[..., subprocess.CompletedProcess]:
    """``subprocess.run`` on a node whose ``amd-smi`` prints ``printed[command]`` and knows no other command; every
    other program runs as it would."""
    real = subprocess.run

    def run(cmd, *args, **kwargs):
        if cmd[0] != "amd-smi":
            return real(cmd, *args, **kwargs)
        command = " ".join(cmd[1:-1])
        if command not in printed:
            return subprocess.CompletedProcess(cmd, 2, "", f"invalid choice: {cmd[1]!r}")
        return subprocess.CompletedProcess(cmd, 0, json.dumps(printed[command]), "")

    return run


def _without(command: str, printed: dict[str, Any] | None = None) -> dict[str, Any]:
    """``printed`` (:func:`node_amd_smi`'s) as an ``amd-smi`` that lacks ``command`` prints it."""
    return {name: answer for name, answer in (printed or node_amd_smi()).items() if name != command}


def _check(monkeypatch, declared=DeclaredHardware(), *, mask: str | None = "0", printed: dict[str, Any] | None = None):
    """The settings check of a test whose ``ROCR_VISIBLE_DEVICES`` is ``mask``, on the node of ``printed``."""
    monkeypatch.setattr(amd_smi.subprocess, "run", answering(node_amd_smi() if printed is None else printed))
    return check_settings(declared, {} if mask is None else {"ROCR_VISIBLE_DEVICES": mask})


def _card(gpu: int, cap: float | None = 1400.0, mode: str = "SPX") -> CardSettings:
    """What a card of :func:`node_amd_smi`'s node reads as."""
    return CardSettings(gpu, cap, "auto", 2400.0, mode)


def _power(**declared: Any) -> DeclaredHardware:
    """A sheet's declaration of power settings alone."""
    return DeclaredHardware(DeclaredPowerSettings(**declared))


AS_THE_NODE_IS = DeclaredHardware(
    DeclaredPowerSettings(power_cap_w=1400.0, perf_level="auto", sclk_max_mhz=2400, npm="disabled"),
    partition_mode="SPX",
)


@pytest.mark.parametrize("declared", [AS_THE_NODE_IS, DeclaredHardware()], ids=["as declared", "nothing declared"])
def test_cards_at_what_the_sheet_declares_are_no_problem_and_what_they_read_as_is_recorded_either_way(
    monkeypatch, declared
):
    check = _check(monkeypatch, declared, mask="0,1")

    assert (check.problems, check.notes) == ((), ())
    assert check.settings == ObservedSettings((_card(0), _card(1)), npm="disabled", node_power_limit_w=0.0)


@pytest.mark.parametrize(
    ("declared", "problem"),
    [
        (_power(power_cap_w=1000.0), "GPU 0 power cap is 1400.0 W, declared 1000 W"),
        (_power(perf_level="high"), "GPU 0 perf level is 'auto', declared 'high'"),
        (_power(sclk_max_mhz=2000), "GPU 0 sclk max is 2400.0 MHz, declared 2000 MHz"),
        (_power(npm="enabled"), "node power management is 'disabled', declared 'enabled'"),
        (_power(node_power_limit_w=6000.0), "node power limit is 0.0 W, declared 6000 W"),
        (DeclaredHardware(partition_mode="CPX"), "GPU 0 compute-partition mode is 'SPX', declared 'CPX'"),
    ],
)
def test_a_setting_that_is_not_what_the_sheet_declares_is_a_problem_naming_the_card_and_both_values(
    monkeypatch, declared, problem
):
    assert _check(monkeypatch, declared).problems == (problem,)


UNREADABLE = [
    ("static --limit", _power(power_cap_w=1400.0), "GPU power settings", "--json exited 2: invalid choice: 'static'"),
    ("metric --clock", _power(sclk_max_mhz=2400), "GPU power settings", "--json exited 2: invalid choice: 'metric'"),
    (
        "partition",
        DeclaredHardware(partition_mode="SPX"),
        "compute-partition mode",
        "failed (2): invalid choice: 'partition'",
    ),
    (
        "node --power-management",
        _power(npm="disabled"),
        "node power management settings",
        "--json exited 2: invalid choice: 'node'",
    ),
    ("list", _power(power_cap_w=1400.0), "settings of the test's cards", "--json exited 2: invalid choice: 'list'"),
]


@pytest.mark.parametrize(("command", "declared", "what", "failure"), UNREADABLE, ids=[row[0] for row in UNREADABLE])
def test_a_declared_setting_amd_smi_cannot_read_is_a_problem_and_an_undeclared_one_only_a_note(
    monkeypatch, command, declared, what, failure
):
    why = f"amd-smi {command} {failure}"

    assert _check(monkeypatch, declared, printed=_without(command)).problems == (
        f"the declared {what} cannot be checked: {why}",
    )
    undeclared = _check(monkeypatch, printed=_without(command))
    assert undeclared.problems == ()
    assert undeclared.notes == (f"undeclared settings that could not be read: the {what} ({why})",)


def test_what_amd_smi_cannot_read_is_recorded_as_unread_and_a_node_it_reads_nothing_of_has_no_reading(monkeypatch):
    partly = _check(monkeypatch, printed=_without("static --limit"))

    assert partly.settings == ObservedSettings(
        (CardSettings(0, partition_mode="SPX"),), npm="disabled", node_power_limit_w=0.0
    )
    nothing = _check(monkeypatch, printed={})
    assert nothing.settings is None and nothing.problems == ()
    assert nothing.notes == (
        "undeclared settings that could not be read: "
        "the settings of the test's cards (amd-smi list --json exited 2: invalid choice: 'list'); "
        "the node power management settings (amd-smi node --power-management --json exited 2: invalid choice: 'node')",
    )


def test_a_card_of_the_test_that_amd_smi_reports_no_power_settings_of_is_not_at_what_the_sheet_declares(monkeypatch):
    printed = node_amd_smi()
    for command in ("static --limit", "metric --perf-level", "metric --clock"):
        printed[command]["gpu_data"].pop()

    check = _check(monkeypatch, _power(power_cap_w=1400.0), mask="3", printed=printed)

    assert check.problems == ("GPU 3 power cap is unreadable W, declared 1400 W",)
    assert check.settings is not None and check.settings.cards == (CardSettings(3, partition_mode="SPX"),)


def test_a_reading_no_card_can_be_at_is_recorded_as_unread(monkeypatch):
    check = _check(monkeypatch, printed=node_amd_smi(caps=[-1, 1400, 1400, 1400]))

    assert check.settings is not None and check.settings.cards == (_card(0, None),)


def test_a_mask_number_is_a_rocm_number_and_the_test_s_cards_are_read_by_their_amd_smi_index(monkeypatch):
    """ROCm's cards 0 and 1 are ``amd-smi``'s 3 and 0 on this node: those two are capped at 1000 W, the rest at 750 W."""
    printed = node_amd_smi(OTHER_ORDER, caps=[1000, 750, 750, 1000, 750, 750, 750, 750])

    check = _check(monkeypatch, _power(power_cap_w=1000.0), mask="0,1", printed=printed)

    assert check.problems == ()
    assert check.settings is not None and check.settings.cards == (_card(0, 1000.0), _card(3, 1000.0))
    assert _check(monkeypatch, _power(power_cap_w=1000.0), mask="1,2", printed=printed).problems == (
        "GPU 2 power cap is 750.0 W, declared 1000 W",
    )


def test_a_test_with_no_device_mask_has_every_card_amd_smi_lists_and_needs_no_list_to_name_them(monkeypatch):
    check = _check(monkeypatch, AS_THE_NODE_IS, mask=None, printed=_without("list"))

    assert (check.problems, check.notes) == ((), ())
    assert check.settings is not None and [card.gpu for card in check.settings.cards] == [0, 1, 2, 3]


def test_cards_split_into_compute_partitions_are_a_problem_when_the_sheet_declares_no_mode(monkeypatch):
    printed = node_amd_smi(modes=["CPX", "CPX", "SPX", "TPX"])

    assert _check(monkeypatch, mask="0,1", printed=printed).problems == (
        "GPU(s) 0, 1 are split into compute partitions (CPX) and the sheet declares no compute-partition mode: "
        "a session on partitioned cards declares their mode",
    )
    assert _check(monkeypatch, DeclaredHardware(partition_mode="CPX"), mask="0,1", printed=printed).problems == ()
    # a whole card, and a card in a mode no sheet can declare, are recorded as they read
    others = _check(monkeypatch, mask="2,3", printed=printed)
    assert others.problems == () and others.settings is not None
    assert [card.partition_mode for card in others.settings.cards] == ["SPX", "TPX"]


def test_a_node_with_power_management_enabled_is_a_problem_for_a_test_on_part_of_it_unless_the_sheet_allows_it(
    monkeypatch,
):
    printed = node_amd_smi(npm=NPM_ON)
    declared = _power(npm="enabled", node_power_limit_w=8000.0)

    (problem,) = _check(monkeypatch, declared, mask="0,1", printed=printed).problems
    assert problem.startswith("node power management is enabled and GPU(s) 2, 3 are outside the test: ")
    allowed = _check(
        monkeypatch, dataclasses.replace(declared, allow_shared_npm_node=True), mask="0,1", printed=printed
    )
    assert allowed.problems == () and allowed.settings is not None and allowed.settings.shared_npm_node == (2, 3)
    whole = _check(monkeypatch, declared, mask="0,1,2,3", printed=printed)
    assert whole.problems == () and whole.settings is not None and whole.settings.shared_npm_node == ()
    assert (whole.settings.npm, whole.settings.node_power_limit_w) == ("enabled", 8000.0)


def test_a_node_with_power_management_enabled_whose_cards_cannot_be_told_apart_is_a_problem_unless_allowed(
    monkeypatch,
):
    printed = _without("list", node_amd_smi(npm=NPM_ON))
    untold = "the test's cards cannot be told from the node's others (amd-smi list --json exited 2: "

    (problem,) = _check(monkeypatch, printed=printed).problems
    assert problem.startswith(f"node power management is enabled and {untold}")
    allowed = _check(monkeypatch, DeclaredHardware(allow_shared_npm_node=True), printed=printed)
    assert allowed.problems == () and allowed.settings is not None and allowed.settings.shared_npm_node == ()
    assert allowed.notes[0].startswith(f"node power management is enabled and {untold}")
    assert allowed.notes[0].endswith("; the sheet allows a shared node")
