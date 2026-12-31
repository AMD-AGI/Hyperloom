---
title: RDNA 4 (gfx1200, gfx1201) — WMMA matrix instructions
kind: hardware
topic: matrix
gens: [gfx1200, gfx1201]
updated: 2026-12-25
---

# WMMA matrix instructions (RDNA 4 / gfx12)

gfx1200/gfx1201's matrix path (WMMA v2). As on RDNA 3, there is no MFMA and no AGPR file: matrix
instructions are `v_wmma_*` operations (most commonly `16x16x16`, with `16x16x32` also available for
IU4) whose accumulators live in ordinary VGPRs.

## Instructions

| Instruction | A, B | C, D |
|---|---|---|
| `v_wmma_f32_16x16x16_f16` | FP16 | FP32 |
| `v_wmma_f32_16x16x16_bf16` | BF16 | FP32 |
| `v_wmma_f16_16x16x16_f16` | FP16 | FP16 |
| `v_wmma_bf16_16x16x16_bf16` | BF16 | BF16 |
| `v_wmma_f32_16x16x16_fp8_fp8` | FP8 (E4M3) | FP32 |
| `v_wmma_f32_16x16x16_fp8_bf8` | FP8 × BF8 | FP32 |
| `v_wmma_f32_16x16x16_bf8_fp8` | BF8 × FP8 | FP32 |
| `v_wmma_f32_16x16x16_bf8_bf8` | BF8 (E5M2) | FP32 |
| `v_wmma_i32_16x16x16_iu8` | INT8 / UINT8 | INT32 |
| `v_wmma_i32_16x16x16_iu4` | INT4 / UINT4 | INT32 |
| `v_wmma_i32_16x16x32_iu4` | INT4 / UINT4 | INT32 |

- **16×16×16 is the common tile shape** across FP16, BF16, FP8, BF8, IU8 and IU4, not the only shape:
  IU4 also provides `16x16x32` (`v_wmma_i32_16x16x32_iu4`) on `gfx12`. Tile dimensions follow the
  selected instruction's M×N×K shape (multiples of 16 in M and N, and 16 or 32 in K).
- **FP8 and BF8 WMMA arrive on gfx12** (mixed `fp8`/`bf8` combinations are supported in addition to
  uniform FP8/BF8). Native scaled-FP4 ceilings on R9700 are not pinned here; verify against the target
  ROCm/LLVM toolchain before relying on FP4 forms.

## Wavefront size and operand layout

- **Wave32 is the recommended default on `gfx1201`.** Target wave32 when compiling WMMA kernels for
  `gfx1200`/`gfx1201`, and check `.amdhsa_wavefront_size32` in the compiled object before doing lane,
  shuffle or reduction math. LLVM also exposes `gfx12` wave64 builtins (such as
  `__builtin_amdgcn_wmma_f32_16x16x16_f16_w64_gfx12`, per LLVM
  `clang/include/clang/Basic/BuiltinsAMDGPU.td`), so verify the emitted wavefront mode in the ISA rather
  than assuming wave64 WMMA forms do not exist.
- **No half-wave A/B replication on gfx12.** Unlike gfx11 (RDNA 3), where lanes 0–15 had to be duplicated
  into lanes 16–31, gfx12 WMMA distributes the K dimension across both half-waves so lanes 0–15 and
  16–31 hold distinct K elements, halving per-lane A/B operand VGPRs compared to gfx11.
- **Fragment sizes per lane, wave32** (as the LLVM assembler accepts them for `gfx1201`):

| Operand | VGPRs |
|---|---|
| A or B, FP16/BF16 | 4 |
| A or B, FP8/BF8/IU8 | 2 |
| A or B, IU4 | 1 (2 for `16x16x32`) |
| C / D, 32-bit | 8 |
| C / D, 16-bit | 4 |

The VGPR budget and LDS limits are in this folder's `INDEX.md`.

## HIP builtins and libraries

- LLVM exposes `gfx12`-specific `__builtin_amdgcn_wmma_*_w32_gfx12` (recommended default) and
  `__builtin_amdgcn_wmma_*_w64_gfx12` builtins (for example,
  `__builtin_amdgcn_wmma_f32_16x16x16_f16_w64_gfx12`, per LLVM
  `clang/include/clang/Basic/BuiltinsAMDGPU.td`; requiring `--offload-arch=gfx1200` or
  `--offload-arch=gfx1201`). Their operand vector widths differ from the gfx11 `_w32` builtins because A
  and B are not replicated across half-waves.
- `rocWMMA` and `hipBLASLt` / `rocBLAS` provide portable higher-level paths on `gfx1200`/`gfx1201` when
  raw builtins are not required.

## Verifying in the ISA

- Confirm `v_wmma_*` instructions appear in the hot loop and no `v_mfma_*` instructions are referenced.
- Confirm wave32 execution (`.amdhsa_wavefront_size32`) and inspect the compiled `gfx1201` disassembly
  to verify exact A/B/C/D VGPR counts, operand packing and absence of redundant half-wave copy overhead.
