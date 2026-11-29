# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which GPU a run targets: the arch targets the stored GPU labels stand for, and the local probe."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from enum import Enum

from hyperloom_common.gpu_card import BOARD_BY_ARCH, AmdSmiError, read_cards, session_card


def _spelling(value: str) -> str:
    """``value`` lowercase with spaces and dashes as underscores, the one spelling names are compared in."""
    return re.sub(r"[\s-]+", "_", str(value or "").strip().lower())


# The labels KB records are stored under; changing one strands the records filed under it. One table, shared with the
# card reader (:data:`hyperloom_common.gpu_card.BOARD_BY_ARCH`), because a designation is one fact: an ISA that names
# exactly one board names it everywhere, and an ISA that names several (gfx1201, sm_120) names none of them.
_GPU_TYPE_BY_ARCH = BOARD_BY_ARCH
_ARCH_BY_GPU_TYPE = {gpu_type: arch for arch, gpu_type in _GPU_TYPE_BY_ARCH.items()}
# A concrete target only: rocminfo also lists generic ISAs such as ``gfx12-generic`` beside the chip's own. A CUDA
# target (``sm_121``) is concrete in the same sense and has to match here, or ``GPU_TARGET=sm_121`` -- the only
# spelling a non-ROCm host can offer -- is refused as malformed when the campaign reads it back.
_GFX_RE = re.compile(r"\b(?:gfx[0-9a-f]+|sm_\d+)\b(?!-)", re.IGNORECASE)


def canon_arch(value: str) -> str:
    """The canonical lowercase gfx target ``value`` names; ``""`` when it names none.

    A spelling that contains a gfx target names it (``gfx942:sramecc+`` is ``gfx942``), and a stored label names its
    target; any other value names none. Use it to pick a target, not to key stored records;
    :func:`canonical_gpu_type` does that.
    """
    raw = str(value or "").strip().lower()
    match = _GFX_RE.search(raw)
    if match:
        return match.group(0)
    return _ARCH_BY_GPU_TYPE.get(raw, "")


def canonical_gpu_type(value: str) -> str:
    """The label a stored gfx target's records are filed under; any other value keeps its own normalized spelling.

    Exact, because the result keys KB records: only the gfx target itself maps, so a spelling that merely contains
    one (``gfx942:sramecc+``) or names another board on the same target (``mi325x``) keeps the records it was stored
    under.
    """
    normalized = _spelling(value)
    return _GPU_TYPE_BY_ARCH.get(normalized, normalized)


@dataclass(frozen=True)
class OccupancyRule:
    """The register and LDS levels at which a kernel on one gfx target drops an occupancy step."""

    vgpr_limit: int
    vgpr_within: str
    vgpr_beyond: str
    lds_limit_kib: int
    lds_within: str
    lds_beyond: str


#: CDNA3/CDNA4 (gfx942/gfx950): the 256-VGPR and ~80 KiB-LDS dual-occupancy thresholds hold for both.
CDNA_OCCUPANCY = OccupancyRule(
    vgpr_limit=256,
    vgpr_within="occupancy≥2 possible",
    vgpr_beyond="occupancy=1 ONLY",
    lds_limit_kib=80,
    lds_within="dual-occupancy OK",
    lds_beyond="single-occupancy",
)


class Profiler(Enum):
    """The hardware profiler a gfx target is profiled with."""

    #: rocprof-compute (Omniperf): the profiled Analysis tier and the implementer's rocpc_profile.py run on it.
    ROCPROF_COMPUTE = "rocprof-compute"
    #: rocprofv3 only: kernel traces and the counters the device lists, which the implementer drives by hand.
    ROCPROFV3 = "rocprofv3"
    NONE = "none"


@dataclass(frozen=True)
class ArchProfile:
    """What KernelForge does differently on one gfx target.

    A target without a profile keeps the Instinct defaults every consumer had before profiles existed.
    """

    family: str
    #: Knowledge folder, relative to the knowledge root, injected as the ``hardware`` pillar.
    hardware_knowledge: str = "hardware"
    profiler: Profiler = Profiler.ROCPROF_COMPUTE
    #: Kernel backends that can build for the target; ``None`` means every registered backend.
    kernel_backends: frozenset[str] | None = None
    occupancy: OccupancyRule = CDNA_OCCUPANCY
    #: Always-inlined note that re-reads the Instinct vocabulary of the backend prompts for this target;
    #: ``{kernel_backends}`` stands for the backends that build for it.
    prompt_note: str = ""

    def supports_kernel_backend(self, backend: str) -> bool:
        return self.kernel_backends is None or backend in self.kernel_backends

    def rendered_prompt_note(self) -> str:
        """``prompt_note`` with the target's kernel backends filled in from ``kernel_backends``."""
        return self.prompt_note.format(kernel_backends=", ".join(sorted(self.kernel_backends or ())))


_RDNA3_PROMPT_NOTE = """\
## Target architecture: gfx1100 (RDNA 3, Radeon PRO W7900 / W7900D) — overrides any Instinct fact in this prompt

The backend guidance and the knowledge cards are mostly written for Instinct (CDNA) GPUs. On this target:
- Matrix instructions are **WMMA** (`v_wmma_*`, 16x16x16), not MFMA. Wherever the guidance says MFMA,
  read WMMA; MFMA intrinsics, scaled MFMA and their shape tables do not exist here.
- There are **no AGPRs**. Accumulators live in ordinary VGPRs; ignore AGPR budgets and `v_accvgpr_*` advice.
- HIP and Triton compile gfx1100 for **wave32** (HIP unless `-mwavefrontsize64` is passed). Lane, shuffle, ballot
  and reduction math follows the wave size the build chose (`.amdhsa_wavefront_size32` in the dump), not CDNA's 64.
- **No FP8/FP4** matrix path and no FNUZ/OCP question: FP16, BF16, INT8 and INT4 are the WMMA input types.
- Memory is **GDDR6 (~864 GB/s)** behind a 96 MB Infinity Cache, not HBM; the roofline ridge is far lower.
- rocprof-compute does not support this target, so "wait/MFMA" ratios and its PMC reports are unavailable and the
  Analysis Agent stays static. Judge bottlenecks with the RDNA 3 cards under `hardware/rdna3/`; the implementer
  can profile with rocprofv3 (its Self-profiling section says how).
- The kernel backends that build here are {kernel_backends}. HipKittens and the `gl.amd.cdna3`/`cdna4` Gluon ops
  are CDNA only.
- Benchmarks are noisy on this board: a gain under ~10% on a kernel of tens of microseconds is usually not
  measurable. Prefer changes with a large expected gain, and benchmark cases long enough to time reliably.
Every concrete number for this chip is in `hardware/rdna3/`. Where another card cites `hardware/mi350_*.md`, read the
RDNA 3 card for that topic instead (the map in `hardware/rdna3/INDEX.md` pairs them); the MI350 numbers are wrong here."""

#: gfx1100/gfx1151/gfx1201 static wave32: 1536 VGPRs per SIMD, allocation granule 24 and at most 16 waves; LLVM's
#: Feature1536VGPRs owns that rule. LDS is 128 KiB per WGP with a 64 KiB work-group cap.
_RDNA_WAVE32_OCCUPANCY = OccupancyRule(
    vgpr_limit=96,
    vgpr_within="16 waves/SIMD, full occupancy in wave32",
    vgpr_beyond="fewer than 16 waves/SIMD: 1536 / VGPRs rounded up to 24",
    lds_limit_kib=64,
    lds_within="fits the 64 KiB work-group cap; 128 KiB per WGP",
    lds_beyond="over the 64 KiB work-group cap: will not launch",
)

_RDNA35_PROMPT_NOTE = """\
## Target architecture: gfx1151 (RDNA 3.5, Radeon 8060S, Strix Halo APU) — overrides any Instinct fact in this prompt

The backend guidance and the knowledge cards are mostly written for Instinct (CDNA) GPUs. On this target:
- Matrix instructions are **WMMA** (`v_wmma_*`, 16x16x16), not MFMA, and there are **no AGPRs**: accumulators live
  in ordinary VGPRs. HIP and Triton compile it for **wave32**.
- **No FP8/FP4** matrix path: FP16, BF16, INT8 and INT4 are the WMMA input types.
- It is an **APU**: the Radeon 8060S's 40 CUs (32 on the 8050S, 16 on the 8040S, also gfx1151) share LPDDR5X-8000 on
  a 256-bit bus (about 256 GB/s) with the CPU, behind a 2 MB L2 and a 32 MB MALL. There is no dedicated VRAM, and
  bandwidth is a fraction of a discrete GPU's, so decode is bandwidth-bound early.
- rocprof-compute supports gfx1151 (from 3.6.0), so profiling runs as on Instinct: the profiled Analysis tier and
  the implementer's rocprof-compute Self-profiling section.
- The kernel backends that build here are {kernel_backends}. In the ROCm 10.0 vLLM 0.27 image, CK does not build for
  gfx1151 and FlyDSL reports a capability mismatch; HipKittens and the `gl.amd.cdna3`/`cdna4` Gluon ops are CDNA
  only.
- Benchmarks are noisy on this board: prefer changes with a large expected gain, and benchmark cases long enough to
  time reliably.
The RDNA 3 cards under `hardware/rdna3/` hold for the ISA (WMMA, wave32, 1536 VGPRs per SIMD); their memory, CU, peak
and roofline-ridge figures are the W7900's and do not apply here. On the 8060S the FP16 matrix peak is about 60
TFLOPS against about 256 GB/s, a ridge near 234 FLOP/byte."""

_RDNA4_PROMPT_NOTE = """\
## Target architecture: gfx1201 (RDNA 4, Radeon AI PRO R9700) — overrides any Instinct fact in this prompt

Use wave32 and WMMA; inspect the compiled gfx1201 ISA before choosing lane layouts or matrix instructions.
Use VGPRs for accumulators and the GDDR6 memory facts in `hardware/rdna4/`.
For GPT-OSS BF16 activation × packed-MXFP4 weight tuning, read
`languages/triton/skills/optimize/triton_levers/r9700_mxfp4_matmul_ogs.md`.
Use rocprofv3 kernel tracing where installed, retain raw traces,
and collect only small runtime-supported counter groups with finite timeouts; unavailable counters and native
scaled-FP4 ceilings remain unknown. The Analysis Agent stays static-only under the current profiling plan;
the implementer self-profiles with rocprofv3 when profiling is requested."""

_NO_PROFILER = (
    "No profiler is available (no `rocprof-compute`, no `rocprofv3`), so the Analysis Agent stays static and the "
    "implementer gets no PMC counters. Judge a candidate by the driver's measured milliseconds and by the wall-clock "
    "shape of the kernel, never by \"MFMA busy\" or \"wait\" ratios."
)
_HOST_PROFILER = (
    "No AMD profiler runs here (no `rocprof-compute`, no `rocprofv3`); `ncu` profiles the target when the host has "
    "it, which a deployment can check with `which ncu`. Without it the Analysis Agent stays static and the "
    "implementer gets no PMC counters: judge a candidate by the driver's measured milliseconds and the kernel's "
    "wall-clock shape, never by \"MFMA busy\" or \"wait\" ratios."
)

# The NVIDIA family names an SM target is filed under. One spelling each, because the stored labels compare by it: the
# three consumer and data-centre Blackwell parts differ by memory, not by family, and say so once here.
_BLACKWELL = "Blackwell"
_BLACKWELL_ULTRA = "Blackwell Ultra"

# The backends that build for an SM target: Triton and nothing else, because there is no HIP, no CK and no
# hipBLASLt on a CUDA host. Named once, since every SM target says it and a fifth one would say it again.
_TRITON_ONLY = frozenset({"triton"})


def _cuda_prompt_note(arch: str, family: str, memory: str, profiling: str) -> str:
    """The note an NVIDIA SM target re-reads the AMD vocabulary of the backend prompts with.

    Written once for every SM target: what such a part has to unlearn -- MFMA, wave64, AGPRs, HBM, rocprof -- is the
    same on all of them, and only the arch, the memory it measures against and what can profile it differ. ``memory``
    and ``profiling`` are whole clauses, so an arch that is not unified memory says so in the same sentence the GB10
    does not.
    """
    return f"""\
## Target architecture: {arch} ({family}, NVIDIA SM) driven through Triton — overrides any AMD fact in this prompt

The backend guidance and the knowledge cards are written for Instinct (CDNA) and RDNA parts. On this target:
- The ISA is NVIDIA SASS, reached through the **Triton** backend only. There is no HIP, no `hipcc`, no `amdclang++`,
  no `rocm_agent_enabler`, and no AMD chip library (`ck`, `hipblaslt`, `aiter`, `flydsl`).
- There are no MFMA or WMMA instructions and no AGPRs. Matrix work goes through Triton's `tl.dot`, which lowers to
  `mma`/`wgmma` (`tcgen05` where the shape allows) on this SM. Warp size is **32**, not CDNA's 64: lane, shuffle,
  ballot and reduction math follow 32.
- Memory is {memory}
- {profiling}
- The kernel backends that build here are {{kernel_backends}}.
- Triton compiles for this SM ahead of the first launch, so the first run of a new variant pays the compile cost;
  keep benchmark cases long enough that it does not dominate."""


_ARCH_PROFILES: dict[str, ArchProfile] = {
    "gfx942": ArchProfile(family="CDNA3"),
    "gfx950": ArchProfile(family="CDNA4"),
    # CUDA SM targets: Triton is the only backend that builds here, nothing on the box speaks rocprof, and the two
    # consumer parts share one ISA while differing in SM count, so no board is named here (see BOARD_BY_ARCH).
    "sm_120": ArchProfile(
        family=_BLACKWELL,
        profiler=Profiler.NONE,
        kernel_backends=_TRITON_ONLY,
        prompt_note=_cuda_prompt_note(
            "sm_120",
            "Blackwell, RTX 5080 / RTX PRO 6000 class",
            "GDDR7 on a 256-bit-class bus, not HBM, and the two boards differ in capacity and width: every bandwidth, "
            "capacity and ridge-point number in `hardware/` is an AMD number and is **wrong here** — measure instead "
            "of citing one.",
            _NO_PROFILER,
        ),
    ),
    "sm_121": ArchProfile(
        family=_BLACKWELL,
        profiler=Profiler.NONE,
        kernel_backends=_TRITON_ONLY,
        prompt_note=_cuda_prompt_note(
            "sm_121",
            "Blackwell, GB10 class",
            "LPDDR5X behind a wide, small-L2 cache and shared with the CPU, not HBM: every bandwidth, capacity and "
            "ridge-point number in `hardware/` is an AMD number and is **wrong here** — measure instead of citing one.",
            _NO_PROFILER,
        ),
    ),
    "sm_100": ArchProfile(
        family=_BLACKWELL,
        profiler=Profiler.NONE,
        kernel_backends=_TRITON_ONLY,
        prompt_note=_cuda_prompt_note(
            "sm_100",
            "Blackwell, B200 class",
            "HBM3e, and this part's capacity, bandwidth and L2 are its own: the MI300X and MI355X figures in "
            "`hardware/` are AMD numbers, so read the ridge point off this card's own peak and bandwidth.",
            _HOST_PROFILER,
        ),
    ),
    "sm_103": ArchProfile(
        family=_BLACKWELL_ULTRA,
        profiler=Profiler.NONE,
        kernel_backends=_TRITON_ONLY,
        prompt_note=_cuda_prompt_note(
            "sm_103",
            "Blackwell Ultra, B300 class",
            "HBM3e, and this part's capacity, bandwidth and L2 are its own: the MI300X and MI355X figures in "
            "`hardware/` are AMD numbers, so read the ridge point off this card's own peak and bandwidth.",
            _HOST_PROFILER,
        ),
    ),
    "gfx1100": ArchProfile(
        family="RDNA3",
        hardware_knowledge="hardware/rdna3",
        profiler=Profiler.ROCPROFV3,
        kernel_backends=_TRITON_ONLY | {"hip", "hipblaslt", "ck"},
        occupancy=_RDNA_WAVE32_OCCUPANCY,
        prompt_note=_RDNA3_PROMPT_NOTE,
    ),
    "gfx1151": ArchProfile(
        family="RDNA3.5",
        hardware_knowledge="hardware/rdna3",
        kernel_backends=_TRITON_ONLY | {"hip", "hipblaslt"},
        occupancy=_RDNA_WAVE32_OCCUPANCY,
        prompt_note=_RDNA35_PROMPT_NOTE,
    ),
    "gfx1201": ArchProfile(
        family="RDNA4",
        hardware_knowledge="hardware/rdna4",
        profiler=Profiler.ROCPROFV3,
        occupancy=_RDNA_WAVE32_OCCUPANCY,
        prompt_note=_RDNA4_PROMPT_NOTE,
    ),
}
_DEFAULT_PROFILE = ArchProfile(family="")


def arch_profile(gpu_target: str) -> ArchProfile:
    """The profile of the gfx target ``gpu_target`` names; targets without one get the Instinct defaults."""
    return _ARCH_PROFILES.get(canon_arch(gpu_target), _DEFAULT_PROFILE)


def detect_arch(timeout_s: float = 15.0) -> str:
    """The local target: the card the session published, else what ``rocminfo`` reports, else what this machine's card
    probes read. ``""`` when none of them names one, or they name several.

    ``rocminfo`` is asked before the probes because it is the cheaper read on the host that has it, and a ROCm host
    then detects exactly what it detected before. A host without it is read through the probe ladder
    (:func:`hyperloom_common.gpu_card.read_cards`), which is what a CUDA host has instead.
    """
    published = session_card()
    if published is not None and published.gfx:
        return published.gfx
    return _rocminfo_target(timeout_s) or _probed_target()


def _rocminfo_target(timeout_s: float) -> str:
    """The one target ``rocminfo`` reports; ``""`` when it cannot run, fails, or reports none or several."""
    try:
        completed = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    if completed.returncode != 0:
        return ""
    targets = {match.lower() for match in _GFX_RE.findall(completed.stdout or "")}
    return targets.pop() if len(targets) == 1 else ""


def _probed_target() -> str:
    """The one target this machine's card probes read; ``""`` when they read none or disagree."""
    try:
        targets = {card.gfx for card in read_cards() if card.gfx}
    except (AmdSmiError, OSError, ValueError):
        return ""
    return targets.pop() if len(targets) == 1 else ""


__all__ = [
    "CDNA_OCCUPANCY",
    "ArchProfile",
    "OccupancyRule",
    "Profiler",
    "arch_profile",
    "canon_arch",
    "canonical_gpu_type",
    "detect_arch",
]
