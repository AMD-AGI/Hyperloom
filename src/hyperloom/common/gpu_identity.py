# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Canonical AMD GPU type -> dispatch identity table."""

from __future__ import annotations

#: gpu_type -> (dispatch gfx arch, compute-unit count).
#: Keys double as the Magpie runner label, so a board named here resolves to
#: ``{framework}_{gpu_type}.sh`` in Magpie's benchmark scripts.
AMD_GPU_DISPATCH_IDENTITIES: dict[str, tuple[str, int]] = {
    "mi300x": ("gfx942", 304),
    "mi308x": ("gfx942", 304),
    "mi325x": ("gfx942", 304),
    "mi355x": ("gfx950", 256),
    # RDNA 3.5 APU. CU count read from amd-smi on a Strix Halo part; unlike the
    # CDNA rows this identity never selects an AITER dispatch target, because
    # AITER has no RDNA build.
    "radeon8060s": ("gfx1151", 32),
    # Krackan 2E / gfx1153. amd-smi on HYD-KOR-KRA2e-02 (device 0x1902) reports
    # 4 CUs. The Radeon 820M bin of the same ISA reports 2. One runner covers
    # the ISA; the count here is the 4 CU engineering sample.
    "radeon820m": ("gfx1153", 4),
}

#: gfx arches without an AITER build. Callers that would otherwise assume an
#: AITER operator path from a dispatch identity must check this first.
NON_AITER_GFX_ARCHES: frozenset[str] = frozenset({"gfx1151", "gfx1153"})


def gfx_arch_for_gpu_type(gpu_type: str | None) -> str | None:
    """Return the gfx arch for a GPU type, or ``None`` when unrecognised."""
    identity = AMD_GPU_DISPATCH_IDENTITIES.get(str(gpu_type or "").strip().lower())
    return identity[0] if identity else None


def is_gfx_arch(gpu_type: str | None, arch: str) -> bool:
    """Return whether ``gpu_type`` means ``arch``.

    Callers receive a GPU type that may already have been resolved to an arch, so the
    arch names itself as well as every board that dispatches to it.
    """
    key = str(gpu_type or "").strip().lower()
    return bool(key) and (key == arch or gfx_arch_for_gpu_type(key) == arch)


def has_aiter(gpu_type: str | None) -> bool:
    """Return whether ``gpu_type`` can run AITER operators."""
    arch = gfx_arch_for_gpu_type(gpu_type) or str(gpu_type or "").strip().lower()
    return bool(arch) and arch not in NON_AITER_GFX_ARCHES


__all__ = [
    "AMD_GPU_DISPATCH_IDENTITIES",
    "NON_AITER_GFX_ARCHES",
    "gfx_arch_for_gpu_type",
    "has_aiter",
    "is_gfx_arch",
]
