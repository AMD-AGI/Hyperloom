# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import dataclasses
import json
from pathlib import Path

import pytest

from hyperloom_common import amd_smi, gpu_card
from hyperloom_common.amd_smi import AmdSmiError
from hyperloom_common.gpu_card import (
    GpuCard,
    board_label,
    cards_of,
    one_kind,
    probed_cards,
    publish_session_card,
    read_cards,
    rocr_uuids,
    session_card,
    session_gfx,
)

_RECORDED_MI325X = Path(__file__).parent / "fixtures" / "amd_smi_static_mi325x.json"
#: The MI325X's compute-unit count and the ROCm node id its card sits at: what the fixtures and cases agree on.
_MI325X_SMS = 304
_ROCM_NODE_ID = 5

_MI325X = GpuCard("AMD Instinct MI325X", "74a5", "gfx942", _MI325X_SMS, 262128, 6144.0, 2100)
_MI355X = GpuCard("AMD Instinct MI355X", "75a3", "gfx950", 256, 294912, 8000.0, 2400)

#: The CUDA card the cases below describe -- the laptop this was brought up on -- and what each probe reports of it.
#: Its name is what tells it apart from a desktop 5080 and an RTX PRO 6000: all three are one ISA.
_LAPTOP = "NVIDIA GeForce RTX 5080 Laptop GPU"
_LAPTOP_SMS, _LAPTOP_CLOCK, _LAPTOP_MIB = 60, 3090, 16303
_LAPTOP_LABEL = "rtx5080laptop"
_SM_120, _SM_121 = "sm_120", "sm_121"
#: The half precision the peak checks read: BF16 and FP16 share one rate row, so one of the two is enough.
_HALF = "fp16"
#: The clock both published sm_120 boards are quoted at -- the desktop 5080 the 84-SM row reproduces and the RTX PRO
#: 6000 the 188-SM one does. Two boards, one top-of-range boost, so the peak table names it once.
_SM_120_BOOST_MHZ = 2617


def _row(index=0, *, asic=None, vram=None, clock=None):
    """One ``amd-smi static`` row of an MI325X; ``asic`` replaces single fields, ``vram`` and ``clock`` whole blocks."""
    return {
        "gpu": index,
        "asic": {
            "market_name": "AMD Instinct MI325X",
            "device_id": "0x74A5",
            "num_compute_units": _MI325X_SMS,
            "target_graphics_version": "GFX942",
            **(asic or {}),
        },
        "vram": vram or {"size": {"value": 262128, "unit": "MB"}, "max_bandwidth": {"value": 6144, "unit": "GB/s"}},
        "clock": clock or {"sys": {"frequency_levels": {"Level 0": {"value": "112"}, "Level 1": {"value": "2100"}}}},
    }


def test_the_recorded_mi325x_host_reads_as_four_cards_of_one_kind():
    cards = cards_of(json.loads(_RECORDED_MI325X.read_text()))

    assert list(cards) == [0, 1, 2, 3]
    assert set(cards.values()) == {_MI325X}


def test_a_peak_is_compute_units_times_top_clock_times_the_arch_rate():
    assert [_MI325X.peak_tflops(p) for p in ("bf16", _HALF, "fp8", "fp32", "fp4")] == [
        1307.4,
        1307.4,
        2614.9,
        163.4,
        None,
    ]
    assert [_MI355X.peak_tflops(p) for p in ("bf16", "fp8", "fp4", "fp32")] == [2516.6, 5033.2, 10066.3, 157.3]


def test_the_cuda_arch_rates_reproduce_the_published_rates_at_the_documented_boost():
    card = dataclasses.replace(_MI325X, gfx=_SM_121, compute_units=48, engine_clock_mhz=2400)

    assert [card.peak_tflops(p) for p in ("bf16", _HALF, "fp8", "fp4", "fp32")] == [
        125.0,
        125.0,
        250.0,
        500.0,
        31.0,
    ]


def test_a_card_without_a_clock_or_on_an_arch_without_rates_has_no_peak():
    assert dataclasses.replace(_MI325X, engine_clock_mhz=None).peak_tflops("bf16") is None
    assert dataclasses.replace(_MI325X, gfx="gfx1250").peak_tflops("bf16") is None


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("AMD Instinct MI300X", "mi300x"),
        ("AMD Instinct MI300X HF", "mi300x"),
        ("AMD Instinct MI300X VF", "mi300x"),
        ("AMD Instinct MI300X OAM", "mi300x"),
        ("AMD Instinct MI300XL", "mi300xl"),
        ("AMD Radeon AI PRO R9700", "r9700"),
        ("AMD Radeon AI PRO R9700S", "r9700s"),
        ("AMD Radeon PRO W7900 Dual Slot", "w7900"),
        ("AMD Radeon PRO W7900D", "w7900d"),
        ("Radeon 8060S Graphics", "radeon8060s"),
        ("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", "sparkn1x"),
        ("NVIDIA RTX Spark N1X", "sparkn1x"),
        ("NVIDIA GeForce RTX 5080", "rtx5080"),
        ("NVIDIA GeForce RTX 5080 Laptop GPU", "rtx5080laptop"),
        ("NVIDIA RTX PRO 6000 Blackwell Edition GPU", "pro6000"),
        ("(6144-core Blackwell RTX GPU)", ""),
        ("AMD Radeon Graphics", ""),
        ("", ""),
    ],
)
def test_a_marketing_name_is_filed_under_its_model_designation(name, label):
    assert board_label(name) == label


@pytest.mark.parametrize("market_name", ["N/A", "0x1586"])
def test_a_card_the_driver_cannot_name_has_no_name(market_name):
    assert cards_of([_row(asic={"market_name": market_name})])[0].name == ""


def test_a_reading_the_card_does_not_report_is_none():
    card = cards_of([_row(vram={"size": {"value": 262128, "unit": "MB"}, "max_bandwidth": "N/A"}, clock="N/A")])[0]

    assert (card.memory_bandwidth_gbps, card.engine_clock_mhz) == (None, None)


@pytest.mark.parametrize(
    ("replaced", "missing"),
    [
        ({"asic": {"target_graphics_version": "N/A"}}, "no arch"),
        ({"asic": {"num_compute_units": "N/A"}}, "no compute-unit count"),
        ({"vram": {"size": "N/A"}}, "no memory size"),
    ],
)
def test_a_card_missing_a_required_fact_is_refused_by_index_and_fact(replaced, missing):
    with pytest.raises(AmdSmiError, match=rf"card 3 reports {missing}$"):
        cards_of({"gpu_data": [_row(3, **replaced)]})


def test_bare_numbers_and_value_unit_readings_parse_alike():
    bare = _row(
        vram={"size": 262128, "max_bandwidth": 6144},
        clock={"sys": {"frequency_levels": {"Level 0": 112, "Level 1": 2100}}},
    )

    assert cards_of([bare]) == cards_of([_row()]) == {0: _MI325X}


def test_cards_that_differ_in_name_bandwidth_or_clock_are_one_kind_named_by_one_that_has_a_label():
    unnamed = dataclasses.replace(
        _MI325X, name="AMD Radeon Graphics", memory_bandwidth_gbps=None, engine_clock_mhz=2102
    )

    assert one_kind([unnamed, _MI325X]) is _MI325X
    assert one_kind([unnamed]) is unnamed


def test_the_clock_is_the_top_level_not_a_live_reading_above_it():
    levels = {"Level 0": {"value": "500"}, "Level 1": {"value": "2402"}, "Level 2": {"value": "2400"}}

    assert cards_of([_row(clock={"sys": {"frequency_levels": levels}})])[0].engine_clock_mhz == 2400


@pytest.mark.parametrize(("field", "other"), [("gfx", "gfx950"), ("compute_units", 1), ("memory_mib", 1)])
def test_a_card_differing_in_a_computing_fact_is_another_kind(field, other):
    assert not _MI325X.same_kind(dataclasses.replace(_MI325X, **{field: other}))


def test_cards_of_more_than_one_kind_or_none_are_refused_listing_each_kind():
    with pytest.raises(ValueError) as mixed:
        one_kind([_MI325X, _MI355X, _MI325X])
    assert str(mixed.value) == (
        "the GPUs are not one kind of card: "
        f"2x AMD Instinct MI325X (gfx942, {_MI325X_SMS} CUs, 262128 MiB, 2100 MHz); "
        "1x AMD Instinct MI355X (gfx950, 256 CUs, 294912 MiB, 2400 MHz)"
    )
    with pytest.raises(ValueError, match="there is none"):
        one_kind([])


def test_a_published_card_is_read_back_and_publishing_none_withdraws_it(monkeypatch):
    monkeypatch.setenv("HYPERLOOM_GPU_CARD", "")
    assert (session_card(), session_gfx()) == (None, "")

    publish_session_card(_MI325X)
    assert (session_card(), session_gfx()) == (_MI325X, "gfx942")

    publish_session_card(None)
    assert session_card() is None


def _amd_smi_answers(monkeypatch, *, static, listed):
    answers = {("static",): static, ("list",): listed}
    monkeypatch.setattr(amd_smi, "read_amd_smi_json", lambda *args: answers[args])


def test_read_cards_numbers_the_cards_as_rocm_does(monkeypatch):
    static = [_row(0, asic={"num_compute_units": 10}), _row(1, asic={"num_compute_units": 11})]
    _amd_smi_answers(
        monkeypatch, static=static, listed=[{"gpu": 0, "node_id": _ROCM_NODE_ID}, {"gpu": 1, "node_id": 2}]
    )

    assert [card.compute_units for card in read_cards()] == [11, 10]


_ROCM_SMI = {
    "card0": {
        "Card Series": "AMD Instinct MI325X",
        "Card Model": "0x74a5",
        "Node ID": "5",
        "GFX Version": "gfx942",
        "VRAM Total Memory (B)": str(262128 << 20),
    },
    "card1": {
        "Card Series": "AMD Instinct MI355X",
        "Card Model": "0x75a3",
        "Node ID": "2",
        "GFX Version": "gfx950",
        "VRAM Total Memory (B)": str(294912 << 20),
    },
}
_TORCH = {
    "torch": [{"name": "AMD Instinct MI325X", "gcnArchName": "gfx942:sramecc+:xnack-", "total_memory": 262128 << 20}]
}
_TORCH_MI325X = GpuCard("AMD Instinct MI325X", "", "gfx942", None, 262128, None, None)


def test_rocm_smi_describes_its_cards_in_rocm_order_without_compute_units_or_clock():
    cards = probed_cards(json.dumps(_ROCM_SMI))

    assert cards == [
        GpuCard("AMD Instinct MI355X", "75a3", "gfx950", None, 294912, None, None),
        GpuCard("AMD Instinct MI325X", "74a5", "gfx942", None, 262128, None, None),
    ]
    assert cards[0].peak_tflops("bf16") is None
    assert cards[0].describe() == "AMD Instinct MI355X (gfx950, 294912 MiB)"


def test_torch_describes_a_cards_name_arch_and_memory_among_other_lines():
    assert probed_cards(f"[INFO] started {{attempt: 1}}\n{json.dumps(_TORCH)}\n[INFO] done\n") == [_TORCH_MI325X]


@pytest.mark.parametrize("name", ["N/A", "0x74a1"])
def test_a_card_rocm_smi_or_torch_cannot_name_has_no_name(name):
    rocm_smi = {"card0": {**_ROCM_SMI["card0"], "Card Series": name}}
    torch = {"torch": [{**_TORCH["torch"][0], "name": name}]}

    assert [card.name for card in [*probed_cards(json.dumps(rocm_smi)), *probed_cards(json.dumps(torch))]] == ["", ""]


def test_output_that_describes_no_card_or_one_without_its_arch_is_refused():
    with pytest.raises(AmdSmiError, match="no GPU is described in 'amd-smi: command not found'"):
        probed_cards("amd-smi: command not found\n")
    with pytest.raises(AmdSmiError, match="rocm-smi reports a card without its arch"):
        probed_cards(json.dumps({"card0": {"Card Series": "AMD Instinct MI300X", "VRAM Total Memory (B)": "1048576"}}))


def test_a_uuid_device_mask_names_a_card_by_its_serial_in_rocm_order(monkeypatch):
    static = [_row(0, asic={"asic_serial": "0x41311B60902C6BF9"}), _row(1, asic={"asic_serial": "0x93E19F9622C13CBB"})]
    _amd_smi_answers(
        monkeypatch, static=static, listed=[{"gpu": 0, "node_id": _ROCM_NODE_ID}, {"gpu": 1, "node_id": 2}]
    )

    assert rocr_uuids() == ["gpu-93e19f9622c13cbb", "gpu-41311b60902c6bf9"]


def _probes_answer(monkeypatch, answers):
    """amd-smi and nvidia-smi cannot run; each other probe prints its entry of ``answers``, or fails without one."""

    def unreadable(*_args):
        raise AmdSmiError("amd-smi static could not run")

    def no_nvidia():
        raise AmdSmiError("nvidia-smi could not run")

    def output(argv, label=None):
        tool = label or argv[0]
        if tool not in answers:
            raise AmdSmiError(f"{tool} could not run")
        return json.dumps(answers[tool])

    monkeypatch.setattr(amd_smi, "read_amd_smi_json", unreadable)
    monkeypatch.setattr(gpu_card, "_nvidia_cards", no_nvidia)
    monkeypatch.setattr(gpu_card, "_probe_output", output)


def test_a_machine_amd_smi_cannot_describe_is_asked_through_rocm_smi_then_torch(monkeypatch):
    _probes_answer(monkeypatch, {"rocm-smi": _ROCM_SMI, "torch": _TORCH})
    assert [card.gfx for card in read_cards()] == ["gfx950", "gfx942"]

    _probes_answer(monkeypatch, {"torch": _TORCH})
    assert read_cards() == [_TORCH_MI325X]


def test_a_machine_no_probe_describes_cannot_be_read_and_gives_each_reason(monkeypatch):
    _probes_answer(monkeypatch, {})

    with pytest.raises(
        AmdSmiError,
        match="amd-smi static could not run; nvidia-smi could not run; rocm-smi could not run; torch could not run",
    ):
        read_cards()


def test_the_ladder_asks_the_platforms_own_tools_before_the_generic_one():
    assert [probe.name for probe in gpu_card.PROBE_LADDER] == [
        gpu_card._AMD_SMI,
        gpu_card._NVIDIA_SMI,
        gpu_card._ROCM_SMI,
        "torch",
    ]


@pytest.mark.parametrize(
    ("host_tools", "named"),
    [
        ({gpu_card._AMD_SMI}, gpu_card._AMD_SMI),
        ({gpu_card._NVIDIA_SMI}, gpu_card._NVIDIA_SMI),
        (set(), ""),
    ],
)
def test_identity_probe_names_the_first_tool_the_host_has(monkeypatch, host_tools, named):
    monkeypatch.setattr(gpu_card.shutil, "which", lambda tool: f"/usr/bin/{tool}" if tool in host_tools else None)

    assert gpu_card.identity_probe() == named


_GB10_ROW = "0, NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU), 12.1, 31232, 3003"
_GB10 = GpuCard("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", "", _SM_121, None, 31232, None, 3003)


def _nvidia_host(monkeypatch, output: str, returncode: int = 0) -> None:
    """A host with ``nvidia-smi`` and no ``amd-smi``, whose every query prints ``output``."""

    def unreadable(*_args):
        raise AmdSmiError("amd-smi static could not run")

    class Done:
        def __init__(self, argv):
            self.returncode = returncode
            self.stdout = output
            self.stderr = "No devices were found" if returncode else ""

    def run(argv, **_kwargs):
        assert argv[:2] == [gpu_card._NVIDIA_SMI, "--query-gpu=index,name,compute_cap,memory.total,clocks.max.sm"]
        return Done(argv)

    monkeypatch.setattr(amd_smi, "read_amd_smi_json", unreadable)
    monkeypatch.setattr(
        gpu_card.shutil, "which", lambda tool: f"/usr/bin/{tool}" if tool == gpu_card._NVIDIA_SMI else None
    )
    monkeypatch.setattr(gpu_card.subprocess, "run", run)
    monkeypatch.setattr(gpu_card, "_probe_output", lambda argv, label=None: _unreachable(argv))


def _unreachable(argv) -> str:
    raise AmdSmiError(f"{argv[0]} could not run")


def test_a_host_with_no_amd_smi_reads_its_cards_through_nvidia_smi(monkeypatch):
    _nvidia_host(monkeypatch, _GB10_ROW + "\n")

    assert read_cards() == [_GB10]
    assert _GB10.peak_tflops("bf16") is None
    assert _GB10.describe() == "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU) (sm_121, 31232 MiB, 3003 MHz)"


def test_a_card_nvidia_smi_reports_no_clock_for_has_no_engine_clock(monkeypatch):
    _nvidia_host(monkeypatch, "0, NVIDIA RTX Spark N1X, 12.1, 31232, [N/A]\n")

    assert read_cards() == [dataclasses.replace(_GB10, name="NVIDIA RTX Spark N1X", engine_clock_mhz=None)]


@pytest.mark.parametrize(
    ("row", "missing"),
    [
        ("0, NVIDIA RTX Spark N1X, [N/A], 31232, 3003", "no compute capability"),
        ("0, NVIDIA RTX Spark N1X, 12.1, [N/A], 3003", "no memory size"),
    ],
)
def test_a_card_nvidia_smi_cannot_describe_is_refused_by_index_and_fact(monkeypatch, row, missing):
    _nvidia_host(monkeypatch, row + "\n")

    with pytest.raises(AmdSmiError, match=rf"nvidia-smi: card 0 reports {missing}"):
        read_cards()


def test_a_query_nvidia_smi_answers_with_nothing_or_an_error_is_refused(monkeypatch):
    _nvidia_host(monkeypatch, "")
    with pytest.raises(AmdSmiError, match="nvidia-smi reports no GPU"):
        read_cards()

    _nvidia_host(monkeypatch, "", returncode=9)
    with pytest.raises(AmdSmiError, match="nvidia-smi exited 9: No devices were found"):
        read_cards()


def test_a_host_whose_own_tool_answers_is_never_asked_another(monkeypatch):
    """The platform's own SMI wins, even where both are installed: the ladder stops at the first card it describes."""
    asked = []

    def run(argv, **_kwargs):
        asked.append(argv)
        raise AssertionError("nvidia-smi is not asked on a host whose amd-smi describes its cards")

    static = [_row(0), _row(1, asic={"target_graphics_version": "GFX950", "market_name": "AMD Instinct MI355X"})]
    _amd_smi_answers(
        monkeypatch, static=static, listed=[{"gpu": 0, "node_id": _ROCM_NODE_ID}, {"gpu": 1, "node_id": 2}]
    )
    monkeypatch.setattr(gpu_card.subprocess, "run", run)

    assert [card.gfx for card in read_cards()] == ["gfx950", "gfx942"]
    assert asked == []


_TORCH_CUDA = {
    "torch": [
        {
            "name": _LAPTOP,
            # What a CUDA build really answers: the property exists and carries the card's own name, not a gfx target.
            "gcnArchName": _LAPTOP,
            "total_memory": _LAPTOP_MIB << 20,
            "major": 12,
            "minor": 0,
            "multi_processor_count": _LAPTOP_SMS,
        }
    ]
}

#: What ``nvidia-smi`` prints for that card: index, name, compute capability, memory MiB and top SM clock.
_LAPTOP_ROW = f"0, {_LAPTOP}, 12.0, {_LAPTOP_MIB}, {_LAPTOP_CLOCK}\n"


def test_a_cuda_builds_gcn_arch_name_is_read_as_a_name_not_an_arch():
    """On CUDA the field holds the marketing name; taking it as the arch matched no rate row and no probe's card."""
    card = gpu_card._torch_card(_TORCH_CUDA["torch"][0])

    assert (card.gfx, card.compute_units) == (_SM_120, _LAPTOP_SMS)


def test_a_rocm_builds_gcn_arch_name_still_decides_the_arch():
    """``gcnArchName`` is a gfx target on ROCm, suffix and all, and stays the arch there."""
    card = gpu_card._torch_card(
        {
            "name": "AMD Instinct MI325X",
            "gcnArchName": "gfx942:sramecc+:xnack-",
            "total_memory": 288 << 30,
            "major": 9,
            "minor": 4,
            "multi_processor_count": _MI325X_SMS,
        }
    )

    assert (card.gfx, card.compute_units) == ("gfx942", _MI325X_SMS)


def test_a_cuda_host_is_read_for_the_sm_count_nvidia_smi_cannot_report(monkeypatch):
    _nvidia_host(monkeypatch, _LAPTOP_ROW)
    monkeypatch.setattr(gpu_card, "_probe_output", lambda argv, label=None: json.dumps(_TORCH_CUDA))

    [card] = read_cards()

    assert (card.gfx, card.compute_units, card.engine_clock_mhz) == (_SM_120, _LAPTOP_SMS, _LAPTOP_CLOCK)
    assert card.peak_tflops(_HALF) == 189.8
    assert gpu_card.board_of(card) == _LAPTOP_LABEL
    # The one fact neither tool on a CUDA host reports comes from the board's published figure.
    assert card.memory_bandwidth_gbps == 896.0


def test_a_card_its_isa_does_not_name_a_board_for_is_filed_under_its_marketing_name():
    """``sm_120`` is an RTX 5080, a 5080 Laptop and an RTX PRO 6000: only the name says which one this is."""
    laptop = GpuCard(_LAPTOP, "", _SM_120, _LAPTOP_SMS, _LAPTOP_MIB, None, _LAPTOP_CLOCK)
    workstation = GpuCard("NVIDIA RTX PRO 6000 Blackwell", "", _SM_120, 188, 97887, None, _SM_120_BOOST_MHZ)
    unnamed = GpuCard("", "", _SM_121, None, 31232, None, 3003)

    assert (gpu_card.board_of(laptop), gpu_card.board_of(workstation)) == (_LAPTOP_LABEL, "pro6000")
    assert gpu_card.board_of(unnamed) == "gb10"


def test_a_count_the_reading_probe_reported_is_not_asked_for_again(monkeypatch):
    """An AMD host reports its own compute units, so the torch probe never runs a second time for them."""
    asked = []

    def output(argv, label=None):
        asked.append(argv[0])
        raise AssertionError("no second probe runs for a count amd-smi reported")

    static = [_row(0)]
    _amd_smi_answers(monkeypatch, static=static, listed=[{"gpu": 0, "node_id": 0}])
    monkeypatch.setattr(gpu_card, "_probe_output", output)

    assert read_cards() == [_MI325X]
    assert asked == []


#: Each NVIDIA board a probe can read, as (SM count, top boost MHz, {precision: dense TFLOPS}). The peaks are the
#: vendor's dense figures, and the one rate row per ISA has to reproduce every one of them.
_PUBLISHED_PEAKS = {
    _SM_120: [
        (84, _SM_120_BOOST_MHZ, {"fp32": 56.3, "fp4": 900.1}),
        (188, _SM_120_BOOST_MHZ, {"fp32": 126.0}),
    ],
    "sm_100": [(148, 1965, {"fp4": 9000.0, "fp8": 4500.0, _HALF: 2250.0})],
    "sm_103": [(160, 2019, {"fp4": 15000.0, "fp8": 5000.0, _HALF: 2500.0})],
}


def test_the_cublas_arch_rates_reproduce_the_published_dense_peaks():
    """One rate row per ISA, and each board's peak follows from its own SM count and clock."""
    for arch, boards in _PUBLISHED_PEAKS.items():
        for sms, clock, peaks in boards:
            card = GpuCard("", "", arch, sms, _LAPTOP_MIB, None, clock)
            for precision, peak in peaks.items():
                assert card.peak_tflops(precision) == pytest.approx(peak, rel=0.001), (arch, precision)


@pytest.mark.parametrize(
    ("arch", "supported"),
    [(_SM_120, True), ("sm_100", True), ("sm_103", True), ("gfx942", False)],
)
def test_fp4_is_supported_on_the_blackwell_targets_and_not_on_cdna3(arch, supported):
    assert gpu_card.supports_precision(arch, "fp4") is supported
