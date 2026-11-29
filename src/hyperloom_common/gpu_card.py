# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One GPU as its machine describes it, the card a session publishes for its consumers, and per-arch peak rates."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess  # nosec B404 - fixed probe commands.
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType
from typing import Any

from hyperloom_common import amd_smi
from hyperloom_common.amd_smi import AmdSmiError

__all__ = [
    "BOARD_BY_ARCH",
    "PEAK_PRECISIONS",
    "PROBE_COMMANDS",
    "PROBE_LADDER",
    "SESSION_CARD_ENV",
    "GpuCard",
    "Probe",
    "board_label",
    "board_of",
    "cards_of",
    "identity_probe",
    "one_kind",
    "peak_rate",
    "probed_cards",
    "publish_session_card",
    "read_cards",
    "rocr_uuids",
    "session_card",
    "session_gfx",
    "supports_precision",
]

#: The session's card as JSON; children of the session inherit it.
SESSION_CARD_ENV = "HYPERLOOM_GPU_CARD"

PEAK_PRECISIONS = ("fp32", "fp16", "bf16", "fp8", "fp4")

#: What a probe can report about a card. A fact a probe does not declare stays ``None`` on the card it read, and a
#: probe is only asked for a fact it declared when another probe could not report it.
ARCH = "arch"
UNITS = "compute units"
MEMORY = "memory size"
BANDWIDTH = "memory bandwidth"
CLOCK = "engine clock"

_FP32_RATE = 256
#: The BF16/FP16 rate one Blackwell-class SM runs the tensor path at, per clock. Every other SM rate on that part is a
#: multiple of it -- FP8 is twice it and FP4 four times -- so the row states the ratio rather than four numbers that could
#: drift apart.
_SM_BF16_RATE = 1024
#: Dense matrix FLOPs per compute unit per engine-clock cycle. BF16 runs at the FP16 rate.
_PEAK_RATES: dict[str, dict[str, int]] = {
    "gfx942": {"fp32": _FP32_RATE, "fp16": 2048, "fp8": 4096},
    "gfx950": {"fp32": _FP32_RATE, "fp16": 4096, "fp8": 8192, "fp4": 16384},
    "gfx1201": {"fp32": _FP32_RATE, "fp16": 1024, "fp8": 2048},
    "gfx1100": {"fp32": _FP32_RATE, "fp16": 512},
    "gfx1151": {"fp16": 512},
    # NVIDIA GB10 (Blackwell, sm_121): its white paper's dense rates over 48 SMs at the 2.4 GHz boost they are quoted
    # at -- 125 TFLOPS BF16/FP16, 250 FP8 and 500 FP4 from the 1 PFLOP sparse figure, and 31 TFLOPS FP32.
    "sm_121": {"fp32": 269, "fp16": 1085, "fp8": 2170, "fp4": 4340},
    # A rate is per SM per cycle, so one row serves every board on the ISA, and each board's peak then follows from its
    # own SM count and clock -- which is why the table is keyed by ISA and never by board.
    #
    # sm_120 (RTX 5080, RTX 5080 Laptop, RTX PRO 6000): 128 FP32 lanes x 2 = 256, and the tensor path runs 1024 BF16,
    # 2048 FP8 and 4096 FP4 dense per SM per cycle. The four numbers reproduce NVIDIA's own figures on every board:
    # the RTX PRO 6000's 126 TFLOPS FP32 over 188 SMs at 2617 MHz, its 96 GB GDDR7 at 1792 GB/s, and the RTX 5080's
    # 1801 AI TOPS, which is fp4 *sparse* -- 84 SMs x 2617 MHz x 4096 / 1e6 = 900 TFLOPS dense, doubled.
    "sm_120": {"fp32": _FP32_RATE, "fp16": _SM_BF16_RATE, "fp8": _SM_BF16_RATE * 2, "fp4": _SM_BF16_RATE * 4},
    # sm_100 (B200): 148 SMs at the 1965 MHz the dense peaks are quoted at. FP4 and FP8 are 4x and 2x the BF16 rate,
    # as on every Blackwell part, and the row reproduces all four published dense figures -- 2250 TFLOPS BF16/FP16,
    # 4500 FP8, 9000 FP4 and 75 FP32.
    "sm_100": {"fp32": 258, "fp16": 7738, "fp8": 15476, "fp4": 30952},
    # sm_103 (B300, Blackwell Ultra): 160 SMs. FP8 stays 2x BF16, but Ultra doubles FP4 *density* rather than the
    # sparse ratio -- FP4 is 6x the BF16 rate here, not 4x -- so 2500 TFLOPS BF16, 5000 FP8 and 15000 FP4 come out at
    # the 2019 MHz those peaks imply. Its published 75 TFLOPS FP32 is a lower sustained clock than the 256 here.
    "sm_103": {"fp32": _FP32_RATE, "fp16": 7738, "fp8": 15476, "fp4": 46428},
}

#: The board an ISA names, for the ISA that names exactly one. An ISA shared by several boards names none of them --
#: ``sm_120`` is both an RTX 5080 and an RTX PRO 6000 -- and there the card's marketing name decides
#: (:func:`board_of`). Keyed by ISA because that is what a probe reports; the label is what KB records are filed under.
BOARD_BY_ARCH: Mapping[str, str] = MappingProxyType(
    {
        "gfx942": "mi300x",
        "gfx950": "mi355x",
        "gfx1100": "w7900",
        "gfx1151": "radeon8060s",
        "sm_121": "gb10",
        "sm_100": "b200",
        "sm_103": "b300",
    }
)

#: Memory bandwidth is the one fact no probe on a CUDA host can report: ``nvidia-smi`` publishes neither a bus width
#: nor a bandwidth, and the memory clock it does publish is meaningless without the width. These are the vendors' own
#: published figures, keyed by the board label :func:`board_of` derives, used *only* where the machine reported
#: nothing -- a card whose label is not here keeps ``None`` rather than borrowing another board's number. SM counts are
#: deliberately absent: torch counts them, and a published one substituted for a missing one would move the derived
#: peak without the machine ever having said so. Each GDDR7 row is what its own memory clock implies -- the RTX 5080
#: Laptop's ``clocks.max.mem`` of 14001 MHz is 28 Gbps on a 256-bit bus, 896 GB/s.
_PUBLISHED_BANDWIDTH_GBPS: Mapping[str, float] = MappingProxyType(
    {
        # 30 Gbps GDDR7 on 256-bit.
        "rtx5080": 960.0,
        # 28 Gbps GDDR7 on 256-bit.
        "rtx5080laptop": 896.0,
        # 28 Gbps GDDR7 on 512-bit, 96 GB.
        "pro6000workstation": 1792.0,
        # NVIDIA quotes this one itself, 96 GB at 600 W.
        "pro6000server": 1597.0,
        # HBM3e: 192 GB and 288 GB respectively, both at 8 TB/s.
        "b200": 8000.0,
        "b300": 8000.0,
    }
)


#: A CUDA SM target's ISA. torch reports a *processor* count -- an SM on this kind of ISA, and not a compute-unit count
#: on an AMD one (it counts an RDNA card's compute units by half) -- so its count fills a card only here.
_SM_ISA = re.compile(r"sm_\d+")

@dataclass(frozen=True)
class Probe:
    """One way of asking this machine which cards it has.

    A probe is asked only when its ``tool`` is on the host, and it is trusted only for the facts it declares -- so the
    ladder can hold a tool that reports less than another without any caller knowing which tool answered. ``read``
    raises :class:`AmdSmiError` with its own reason when the tool is there but cannot describe a card.
    """

    #: What a refusal calls the tool.
    name: str
    #: The executable whose presence makes the probe worth asking.
    tool: str
    #: The facts :meth:`read` fills in; the rest stay ``None`` on the cards it reads.
    facts: frozenset[str]
    read: Callable[[], list[GpuCard]]

    def present(self) -> bool:
        """Whether this machine has the tool at all."""
        return shutil.which(self.tool) is not None


#: Unmasked, so torch numbers the cards as the runtime does. ``major``/``minor`` are the compute capability an SM target
#: is named by, and ``multi_processor_count`` its SM count -- the one fact ``nvidia-smi`` cannot report.
_TORCH_PROBE = (
    "import json, os; "
    "[os.environ.pop(v, None) for v in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')]; "
    "import torch; "
    "facts = ('name', 'gcnArchName', 'total_memory', 'major', 'minor', 'multi_processor_count'); "
    "cards = map(torch.cuda.get_device_properties, range(torch.cuda.device_count())); "
    "print(json.dumps({'torch': [{f: getattr(c, f, None) for f in facts} for c in cards]}))"
)
#: The tool each probe is run and refused by, named once: a ladder that spells the same tool two ways is a ladder whose
#: presence check and whose reader can disagree about which tool answered.
_AMD_SMI, _NVIDIA_SMI, _ROCM_SMI = "amd-smi", "nvidia-smi", "rocm-smi"
#: The subcommand amd-smi describes a card with, and the interpreter a probe falls back to when this process has
#: no executable of its own -- the same two values the local ladder and the wire commands are built from.
_AMD_SMI_STATIC = "static"
_PYTHON = "python3"

_ROCM_SMI_ARGV = (_ROCM_SMI, "--showproductname", "--showmeminfo", "vram", "--json")


def _torch_argv() -> tuple[str, ...]:
    """The torch probe, run by the interpreter this process is in.

    ``python3`` on ``PATH`` is not necessarily the interpreter that will run the workload: a venv, a container image or
    a bare system python all answer to that name, and torch is installed in exactly one of them. The count is only worth
    asking for from the interpreter whose torch this session will import.
    """
    return (sys.executable or _PYTHON, "-c", _TORCH_PROBE)


#: amd-smi is the only probe that reports every fact: it counts compute units, reads the memory clock and the top
#: engine clock beside the arch and the size.
_AMD_SMI_FACTS = frozenset({ARCH, UNITS, MEMORY, BANDWIDTH, CLOCK})
#: rocm-smi names the card and its arch, and nothing else.
_ROCM_SMI_FACTS = frozenset({ARCH, MEMORY})
#: nvidia-smi reports no compute-unit count on any release and no memory bus width, so a card read here carries no
#: peak and no bandwidth until a probe that counts SMs fills the count in.
_NVIDIA_FACTS = frozenset({ARCH, MEMORY, CLOCK})
#: torch reports the count and the memory, but not the top clock.
_TORCH_FACTS = frozenset({ARCH, MEMORY, UNITS})

#: What a host with no AMD SMI is asked for its cards with: a CSV, not the JSON :func:`probed_cards` reads.
_NVIDIA_QUERY = "index,name,compute_cap,memory.total,clocks.max.sm"
_PROBE_TIMEOUT_SEC = 120.0

#: amd-smi prints the device id as the name of a card libdrm does not know.
_BARE_DEVICE_ID = re.compile(r"0x[0-9a-f]+", re.IGNORECASE)
#: Vendor and generic nouns: they say who made the card or what it is, never which one it is.
_BRAND_WORDS = frozenset({"amd", "instinct", "radeon", "pro", "ai", "graphics", "nvidia", "geforce", "rtx", "gpu"})
#: Form-factor and generation words: neither tells one model from the next.
_VARIANT_WORDS = frozenset({"hf", "vf", "oam", "dual", "slot", "edition", "blackwell"})
#: Product-line words a designation that begins with a model number keeps in front of it.
_LINE_WORDS = ("rtx", "radeon", "geforce")
#: A card's name carries its family in parentheses beside its model: "RTX Spark N1X (6144-core Blackwell RTX GPU)".
_PARENTHETICAL = re.compile(r"\([^)]*\)")


@dataclass(frozen=True)
class GpuCard:
    """One GPU as its machine reports it; a fact is ``None`` when the probe that read it does not report it."""

    #: Empty when the driver has no marketing name for the card.
    name: str
    #: Lower-case hex without ``0x``.
    device_id: str
    gfx: str
    compute_units: int | None
    memory_mib: int
    memory_bandwidth_gbps: float | None
    #: Top level of the system clock.
    engine_clock_mhz: int | None

    def same_kind(self, other: GpuCard) -> bool:
        """Whether ``other`` has this card's arch and memory, and its compute units where both cards report them."""
        units = (self.compute_units, other.compute_units)
        return (None in units or units[0] == units[1]) and (self.gfx, self.memory_mib) == (other.gfx, other.memory_mib)

    def peak_tflops(self, precision: str) -> float | None:
        """Vendor dense peak in TFLOPS; ``None`` without compute units, an engine clock or a rate for the arch.

        ``engine_clock_mhz`` is the top of the range the platform reports -- amd-smi's engine clock, ``nvidia-smi``'s
        ``clocks.max.sm`` -- not a sustained boost, so the figure is an upper bound on the same hardware: the RTX 5080
        Laptop's own 3090 MHz reads 14% above what its published 2280 MHz boost implies. It is used as reported rather
        than corrected, because a correction would be a number this machine never said.
        """
        rate = peak_rate(self.gfx, precision)
        if rate is None or self.compute_units is None or self.engine_clock_mhz is None:
            return None
        return round(self.compute_units * self.engine_clock_mhz * rate / 1e6, 1)

    def describe(self) -> str:
        """The card's name and kind, for a message."""
        facts = ((self.compute_units, "CUs"), (self.memory_mib, "MiB"), (self.engine_clock_mhz, "MHz"))
        known = ", ".join(f"{value} {unit}" for value, unit in facts if value is not None)
        return f"{self.name or 'unnamed card'} ({self.gfx}, {known})"


def peak_rate(gfx: str, precision: str) -> int | None:
    """Dense matrix FLOPs per compute unit per engine-clock cycle; ``None`` when unknown."""
    return _PEAK_RATES.get(gfx, {}).get("fp16" if precision == "bf16" else precision)


def board_label(name: str) -> str:
    """The model designation in a marketing name, lower case: ``AMD Instinct MI355X`` is ``mi355x``, and
    ``NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)`` is ``sparkn1x``.

    Written once for both vendors' naming: vendor and generic nouns are dropped (``NVIDIA``, ``GeForce``, ``GPU``), a
    form factor or generation is not a designation (``dual slot``, ``Blackwell``), and a PRO is part of an RTX
    designation while it is a qualifier on a Radeon. A label that comes out starting with a model number keeps the
    product line it came from (``rtx5080laptop``, ``radeon8060s``), since a label names files and directories.
    """
    designation = _PARENTHETICAL.sub(" ", name)
    words = [word for word in re.split(r"[\s_]+", designation.strip().lower()) if word]
    # "RTX PRO 6000" is one product line's name for the part; "Radeon PRO W7900" is a qualifier on one.
    stripped = _BRAND_WORDS - ({"pro"} if "rtx" in words else set())
    label = re.sub(r"[^a-z0-9]", "", "".join(word for word in words if word not in stripped | _VARIANT_WORDS))
    return f"{_line_word(words)}{label}" if label[:1].isdigit() else label


def _line_word(words: Sequence[str]) -> str:
    """The product line a digit-leading label came from: the last line word before its model number, else nothing."""
    before = words[: next((index for index, word in enumerate(words) if word[:1].isdigit()), len(words))]
    return next((word for word in reversed(before) if word in _LINE_WORDS), "")


def board_of(card: GpuCard) -> str:
    """The board a card is filed under: the designation in its marketing name, else its ISA when that names one board.

    A name is the only thing that identifies a board on an ISA shared by several: ``sm_120`` is an RTX 5080, an RTX
    5080 Laptop and an RTX PRO 6000, and no probe reports which of them it read. A card the driver cannot name falls
    back to its arch, which is as specific as the machine got.
    """
    return board_label(card.name) or BOARD_BY_ARCH.get(card.gfx, card.gfx)


def supports_precision(gfx: str, precision: str) -> bool:
    """Whether ``gfx``'s matrix path multiplies in ``precision``.

    A rate row is the evidence: an arch whose table entry carries a precision's rate has the units for it, and one
    that does not has no such units to rate. That keeps a capability and the number that encodes it from drifting.
    """
    return peak_rate(gfx, precision) is not None


def cards_of(document: Any) -> dict[int, GpuCard]:
    """The cards of an ``amd-smi static --json`` document, by amd-smi index.

    Raises:
        AmdSmiError: a card reports no arch, compute-unit count or memory size.
    """
    return {row["gpu"]: _card(row) for row in amd_smi.gpu_rows(document)}


def probed_cards(output: str) -> list[GpuCard]:
    """The cards in the first JSON document of ``output`` that describes any: what one of :data:`PROBE_LADDER`'s JSON
    probes printed, possibly among other lines. rocm-smi's and torch's are in ROCm order, amd-smi's in its own.

    Raises:
        AmdSmiError: no document describes a card, or one describes a card without its arch or memory size.
    """
    decoder = json.JSONDecoder()
    for start in re.finditer(r"[\[{]", output):
        try:
            document, _ = decoder.raw_decode(output, start.start())
        except ValueError:
            continue
        cards = _document_cards(document)
        if cards:
            return cards
    raise AmdSmiError(f"no GPU is described in {output.strip()[-300:]!r}")


def read_cards() -> list[GpuCard]:
    """This machine's cards, indexed the way the platform on it numbers them, from the first probe that describes any.

    The ladder is walked in its own order, and every probe that answered nothing leaves its reason in the refusal, so
    a host that describes no card says what each tool it was asked said. A card the reading probe cannot count compute
    units on is handed to one that can (:func:`_with_missing_units`) -- ``nvidia-smi`` reports no such count, and
    without it the card carries no peak at all. What the machine could not report is not invented: only a bandwidth a
    known board publishes is filled in (:func:`_with_published_bandwidth`).

    Raises:
        AmdSmiError: no probe describes a card; the message gives each one's reason.
    """
    probe, cards = _first_reading()
    return _with_published_bandwidth(_with_missing_units(probe, cards))


def _with_published_bandwidth(cards: list[GpuCard]) -> list[GpuCard]:
    """``cards`` with a published bandwidth where the machine reported none; a card it did report is left alone.

    A roofline without a bandwidth is a roofline with no ridge point, so the one fact no probe on a CUDA host can
    report is taken from the vendor's specification for the board the card names -- and only for a board that names
    one (:data:`_PUBLISHED_BANDWIDTH_GBPS`). Nothing is inferred for a card whose label is not there.
    """
    return [_with_published(card) for card in cards]


def _with_published(card: GpuCard) -> GpuCard:
    """``card`` with its board's published bandwidth, when the machine reported none and the board is known."""
    if card.memory_bandwidth_gbps is not None:
        return card
    bandwidth = _PUBLISHED_BANDWIDTH_GBPS.get(board_of(card))
    return card if bandwidth is None else replace(card, memory_bandwidth_gbps=bandwidth)


def identity_probe() -> str:
    """The tool this machine is read through -- the first probe on the ladder that is on the host -- or ``""``.

    For a consumer that must pick its own accessor rather than read a card: the pre-boot occupancy check asks this,
    so the tool that describes a card and the tool that reports who holds it cannot be two different ones. A host with
    neither tool answers ``""``, which leaves the caller on the AMD path, where the missing-``amd-smi`` message lives.
    """
    return next((probe.name for probe in PROBE_LADDER if probe.present()), "")


def _first_reading() -> tuple[Probe, list[GpuCard]]:
    """The probe that describes this machine's cards, and the cards it described.

    Raises:
        AmdSmiError: no probe describes a card; the message gives each one's reason, in the order they were asked.
    """
    reasons = []
    for probe in PROBE_LADDER:
        try:
            cards = probe.read()
        except AmdSmiError as exc:
            reasons.append(str(exc))
            continue
        if cards:
            return probe, cards
        reasons.append(f"{probe.name} reports no GPU")
    raise AmdSmiError("; ".join(reasons))


def _with_missing_units(probe: Probe, cards: list[GpuCard]) -> list[GpuCard]:
    """``cards`` with a compute-unit count filled in from another probe, where ``probe`` could not report one.

    Only an SM target is counted across probes. torch's ``multi_processor_count`` is an SM count on that kind of ISA
    and is not a compute-unit count on an AMD card -- it counts an RDNA card's units by half -- and a halved count
    would put a peak under the real one, which is worse than no peak. A reading that already counted them comes back
    untouched, so an AMD host runs no second probe.
    """
    if all(card.compute_units is not None for card in cards):
        return cards
    for other in PROBE_LADDER:
        if other is probe or UNITS not in other.facts:
            continue
        try:
            counted = other.read()
        except AmdSmiError:
            continue
        if len(counted) != len(cards):
            continue
        cards = [_counted(card, unit) for card, unit in zip(cards, counted)]
        if all(card.compute_units is not None for card in cards):
            break
    return cards


def _counted(card: GpuCard, counted: GpuCard) -> GpuCard:
    """``card`` with ``counted``'s compute-unit count, when that count describes the same SM card."""
    same_sm_card = counted.gfx == card.gfx and _SM_ISA.fullmatch(card.gfx) is not None
    if card.compute_units is None and same_sm_card and counted.compute_units is not None:
        return replace(card, compute_units=counted.compute_units)
    return card


def _amd_smi_cards() -> list[GpuCard]:
    """This machine's cards from ``amd-smi static``, by ROCm device number.

    Raises:
        AmdSmiError: ``amd-smi`` reports no card, or one without its arch, compute-unit count or memory size.
    """
    cards = cards_of(amd_smi.read_amd_smi_json(_AMD_SMI_STATIC))
    if not cards:
        raise AmdSmiError("amd-smi static reports no GPU")
    return [cards[index] for index in amd_smi.gpus_in_rocm_order()]


def _json_cards(argv: Sequence[str] | Callable[[], Sequence[str]], label: str = "") -> Callable[[], list[GpuCard]]:
    """A reader for a probe that prints one JSON document: rocm-smi's and torch's, which :func:`probed_cards` parses.

    ``argv`` may be given as a callable so that an argv built from the running process -- torch's interpreter -- is
    resolved when the probe is asked, not when the ladder is imported. ``label`` names the probe in a refusal.
    """

    def read() -> list[GpuCard]:
        resolved = argv() if callable(argv) else argv
        return probed_cards(_probe_output(resolved, label or None))

    return read


def _nvidia_cards() -> list[GpuCard]:
    """The cards ``nvidia-smi`` reports, by its index: the shape a host with no AMD SMI, and so no ROCm, has.

    It reports each card's name, compute capability, memory size and top SM clock, and no compute-unit count -- so a
    card read here carries no peak. The memory clock is not published for a unified-memory part at all, which leaves
    the bandwidth ``None`` too.

    Raises:
        AmdSmiError: ``nvidia-smi`` cannot run, or reports a card without its arch or memory size.
    """
    try:
        done = subprocess.run(  # nosec B603 - a fixed query.
            [_NVIDIA_SMI, f"--query-gpu={_NVIDIA_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AmdSmiError(f"nvidia-smi could not run: {exc}") from exc
    if done.returncode != 0:
        said = done.stderr.strip().splitlines()[-1:]
        raise AmdSmiError(f"nvidia-smi exited {done.returncode}" + (f": {said[0][:200]}" if said else ""))
    rows = [[field.strip() for field in line.split(",")] for line in done.stdout.splitlines() if line.strip()]
    cards = [_nvidia_card(index, row) for index, row in enumerate(rows)]
    if not cards:
        raise AmdSmiError("nvidia-smi reports no GPU")
    return cards


def _nvidia_card(index: int, row: list[str]) -> GpuCard:
    """One ``nvidia-smi`` row: index, name, compute capability, memory MiB, top SM clock MHz.

    Raises:
        AmdSmiError: the row is not that wide, or reports no arch or memory size.
    """
    if len(row) != 5:
        raise AmdSmiError(f"nvidia-smi: card {index} reads as {row!r}, not name, arch, memory and clock")
    name, capability, memory_mib, clock_mhz = row[1], row[2], _positive_int(row[3]), _positive_int(row[4])
    matched = re.fullmatch(r"(\d+)\.(\d+)", capability)
    gfx = f"sm_{matched.group(1)}{matched.group(2)}" if matched else ""
    if not (gfx and memory_mib):
        missing = ", no ".join(
            what for what, value in (("compute capability", gfx), (MEMORY, memory_mib)) if not value
        )
        raise AmdSmiError(f"nvidia-smi: card {index} reports no {missing}")
    return GpuCard(
        name=_market_name(name),
        device_id="",
        gfx=gfx,
        compute_units=None,
        memory_mib=memory_mib,
        memory_bandwidth_gbps=None,
        engine_clock_mhz=clock_mhz,
    )


#: The ladder a machine is asked what cards it has with, in the order it is asked. Nothing in the order names a vendor:
#: a host is read by the tool it has, and an AMD host's own tool answers first because that is the one on it -- a host
#: without that tool falls through to the one a CUDA host ships, and to torch after both. It is declared after the
#: readers it names because the tuple is built at import, and each reader is called through its name so that a host
#: can be faked by replacing one.
PROBE_LADDER: tuple[Probe, ...] = (
    Probe(_AMD_SMI, _AMD_SMI, _AMD_SMI_FACTS, lambda: _amd_smi_cards()),
    Probe(_NVIDIA_SMI, _NVIDIA_SMI, _NVIDIA_FACTS, lambda: _nvidia_cards()),
    Probe(_ROCM_SMI, _ROCM_SMI, _ROCM_SMI_FACTS, _json_cards(_ROCM_SMI_ARGV)),
    # This process's own interpreter, which is the only one whose torch the session will use.
    Probe("torch", sys.executable or _PYTHON, _TORCH_FACTS, _json_cards(_torch_argv, "torch")),
)

#: The same ladder as shell commands, for a node reachable only over the wire: there the readers above are not
#: importable, so the node is sent the commands and answers with the first one that prints a card. Joined with ``||``
#: by the caller, because a node without AMD's SMI exits non-zero on the first two and torch is then the one that
#: answers. ``nvidia-smi`` is absent on purpose: it prints a CSV, and :func:`probed_cards` reads JSON -- a CUDA node is
#: described by its torch, which reports the SM count ``nvidia-smi`` cannot.
PROBE_COMMANDS: tuple[str, ...] = (
    shlex.join((_AMD_SMI, _AMD_SMI_STATIC, "--json")),
    shlex.join(_ROCM_SMI_ARGV),
    shlex.join((_PYTHON, "-c", _TORCH_PROBE)),
)


def rocr_uuids() -> list[str]:
    """What a UUID device mask calls each card (``gpu-<serial>``, lower case), by ROCm device number.

    Raises:
        AmdSmiError: ``amd-smi`` cannot be read.
    """
    static_rows = amd_smi.gpu_rows(amd_smi.read_amd_smi_json(_AMD_SMI_STATIC))
    rows = {row["gpu"]: _block(row, "asic") for row in static_rows}
    serials = (_text(rows[index].get("asic_serial")) for index in amd_smi.gpus_in_rocm_order())
    return ["gpu-" + serial.lower().removeprefix("0x") for serial in serials]


def one_kind(cards: Iterable[GpuCard]) -> GpuCard:
    """The card that stands for all of ``cards``, a named one when any is; raises ``ValueError`` listing the kinds
    unless there is exactly one."""
    cards = list(cards)
    kinds = [card for index, card in enumerate(cards) if not any(card.same_kind(seen) for seen in cards[:index])]
    if len(kinds) != 1:
        counted = "; ".join(f"{sum(map(kind.same_kind, cards))}x {kind.describe()}" for kind in kinds)
        raise ValueError(f"the GPUs are not one kind of card: {counted or 'there is none'}")
    return next((card for card in cards if board_label(card.name)), cards[0])


def publish_session_card(card: GpuCard | None) -> None:
    """Make ``card``, or no card, what :func:`session_card` answers with."""
    if card is None:
        os.environ.pop(SESSION_CARD_ENV, None)
    else:
        os.environ[SESSION_CARD_ENV] = json.dumps(asdict(card))


def session_card(environ: Mapping[str, str] = os.environ) -> GpuCard | None:
    """The card the session published; ``None`` when it read none."""
    published = environ.get(SESSION_CARD_ENV)
    return GpuCard(**json.loads(published)) if published else None


def session_gfx(environ: Mapping[str, str] = os.environ) -> str:
    """The arch of the card the session published; empty when it read none."""
    card = session_card(environ)
    return card.gfx if card else ""


def _probe_output(argv: Sequence[str], label: str | None = None) -> str:
    tool = label or argv[0]
    try:
        done = subprocess.run(  # nosec B603 - one probe of the ladder, by its own fixed argv.
            list(argv), capture_output=True, text=True, timeout=_PROBE_TIMEOUT_SEC, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AmdSmiError(f"{tool} could not run: {exc}") from exc
    if done.returncode != 0:
        said = done.stderr.strip().splitlines()[-1:]
        raise AmdSmiError(f"{tool} exited {done.returncode}" + (f": {said[0][:200]}" if said else ""))
    return done.stdout


def _document_cards(document: Any) -> list[GpuCard]:
    if isinstance(document, dict) and "torch" in document:
        return [_torch_card(facts) for facts in document["torch"]]
    if isinstance(document, dict) and "gpu_data" not in document:
        rows = [row for key, row in document.items() if re.fullmatch(r"card\d+", key) and isinstance(row, dict)]
        return [_rocm_smi_card(row) for row in sorted(rows, key=lambda row: int(row.get("Node ID") or 0))]
    return list(cards_of(document).values())


def _rocm_smi_card(row: dict[str, Any]) -> GpuCard:
    gfx, memory_bytes = _text(row.get("GFX Version")).lower(), _positive_int(row.get("VRAM Total Memory (B)"))
    if not (gfx and memory_bytes):
        raise AmdSmiError("rocm-smi reports a card without its arch or memory size")
    return GpuCard(
        name=_market_name(row.get("Card Series")),
        device_id=_text(row.get("Card Model")).lower().removeprefix("0x"),
        gfx=gfx,
        compute_units=None,
        memory_mib=memory_bytes >> 20,
        memory_bandwidth_gbps=None,
        engine_clock_mhz=None,
    )


def _torch_card(facts: dict[str, Any]) -> GpuCard:
    """One card as torch describes it: its arch from ``gcnArchName`` on ROCm and from the compute capability on CUDA,
    and its compute-unit count from ``multi_processor_count``.

    Raises:
        AmdSmiError: torch reports a card without its arch or memory size.
    """
    gfx = _torch_arch(facts)
    memory_bytes = _positive_int(facts.get("total_memory"))
    if not (gfx and memory_bytes):
        raise AmdSmiError("torch reports a card without its arch or memory size")
    return GpuCard(
        name=_market_name(facts.get("name")),
        device_id="",
        gfx=gfx,
        compute_units=_positive_int(facts.get("multi_processor_count")),
        memory_mib=memory_bytes >> 20,
        memory_bandwidth_gbps=None,
        engine_clock_mhz=None,
    )


#: What ``gcnArchName`` holds on a ROCm build: a gfx target, sometimes with an ``:sramecc+:xnack-`` suffix.
_GFX_TARGET = re.compile(r"gfx[0-9a-z]+")


def _torch_arch(facts: Mapping[str, Any]) -> str:
    """The arch torch describes a card by, in the spelling the rest of this module uses.

    ``gcnArchName`` is a gfx target only on a ROCm build: on CUDA the property still exists and holds the card's own
    name -- ``NVIDIA GeForce RTX 5080 Laptop GPU`` on the RTX 5080 -- so it is read only where it is a gfx target, and
    a CUDA build's arch comes from the compute capability instead. Reading it blind put a card's marketing name in the
    arch field, which then matched no rate row and no card another probe had described.
    """
    named = _text(facts.get("gcnArchName")).lower().split(":")[0].strip()
    return named if _GFX_TARGET.fullmatch(named) else _compute_capability(facts)


def _compute_capability(facts: Mapping[str, Any]) -> str:
    """``sm_<major><minor>`` from torch's ``major``/``minor``, the way ``nvidia-smi`` spells a compute capability;
    empty when torch reports neither, which is what a ROCm build does."""
    major, minor = _positive_int(facts.get("major")), facts.get("minor")
    return f"sm_{major}{minor}" if major is not None and isinstance(minor, int) and minor >= 0 else ""


def _card(row: dict[str, Any]) -> GpuCard:
    asic, vram = _block(row, "asic"), _block(row, "vram")
    gfx = _text(asic.get("target_graphics_version")).lower()
    compute_units = _positive_int(asic.get("num_compute_units"))
    memory_mib = _positive_int(vram.get("size"))  # amd-smi's "MB" is binary
    if not (gfx and compute_units and memory_mib):
        required = (("arch", gfx), ("compute-unit count", compute_units), (MEMORY, memory_mib))
        missing = ", no ".join(what for what, value in required if not value)
        raise AmdSmiError(f"amd-smi static: card {row['gpu']} reports no {missing}")
    return GpuCard(
        name=_market_name(asic.get("market_name")),
        device_id=_text(asic.get("device_id")).lower().removeprefix("0x"),
        gfx=gfx,
        compute_units=compute_units,
        memory_mib=memory_mib,
        memory_bandwidth_gbps=_number(vram.get("max_bandwidth")),
        engine_clock_mhz=_engine_clock_mhz(row.get("clock")),
    )


def _block(row: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    block = row.get(key)
    return block if isinstance(block, dict) else {}


def _text(value: Any) -> str:
    """A string a tool reported; empty for ``N/A`` and ``[N/A]`` -- amd-smi's and nvidia-smi's -- and anything else."""
    text = value.strip() if isinstance(value, str) else ""
    return "" if text.upper() in {"N/A", "[N/A]"} else text


def _market_name(value: Any) -> str:
    """A card's marketing name; empty for a name that is only its device id."""
    name = _text(value)
    return "" if _BARE_DEVICE_ID.fullmatch(name) else name


def _number(block: Any) -> float | None:
    """A reading's number: bare or ``{"value": n, "unit": ...}``, as a number or a numeric string."""
    value = block.get("value") if isinstance(block, dict) else block
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    return amd_smi.metric_value(value)


def _positive_int(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number >= 1 else None


def _engine_clock_mhz(clock: Any) -> int | None:
    """The top level of the system clock. A lower level is the live reading, which can exceed it under load."""
    levels = _block(_block(clock if isinstance(clock, dict) else {}, "sys"), "frequency_levels")
    return _positive_int(list(levels.values())[-1]) if levels else None
