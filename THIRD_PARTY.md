<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Third-party content

Hyperloom is MIT. This file lists the content in it that is not AMD's work:
first what ships in the wheel, because forge's knowledge base and its runnable
examples are packaged data, then what is in the tree and stays out of the
wheel. `REUSE.toml` carries the machine-readable version of both tables and
`reuse lint` enforces it; this file records *why* each entry is there, which
the annotations cannot. One kind is named in `REUSE.toml` alone: the recorded
answers of other projects under `examples/agentx/recorded`, which are inputs to
tests and stay out of the wheel too.

| Content | Origin | Licence | Why it ships |
|---|---|---|---|
| `hyperloom/libs/kernelforge/knowledge/local_wiki/resources/languages/flydsl/API_docs/examples/0{1,2,3,4}-*.py` | FlyDSL project | Apache-2.0 | Working reference kernels the agent reads when authoring FlyDSL. Four files. `04-preshuffle_gemm.py` carries no upstream header — see the note in `REUSE.toml`. |
| `hyperloom/libs/kernelforge/examples/flydsl-softmax-forge-loop/softmax_kernel.py` | FlyDSL project | Apache-2.0 | Starting point of a runnable example campaign. |
| `hyperloom/libs/kernelforge/examples/triton2flydsl-mxfp8-grouped-gemm/mxfp8_grouped_gemm.py` | SGLang (`kernels/ops/moe/mxfp8_moe_amd_gfx95.py`) | Apache-2.0 | The protected Triton oracle for a rewrite example. The pipeline reads it and never edits it; the FlyDSL port it produces is AMD's. |
| `hyperloom/program/hyperloom/inspector/static/modern/**` (built, gitignored) | npm packages bundled by Vite from `frontend/inspector` (Svelte, Svelte Flow and the d3 modules it and the force layout use) | MIT, ISC, BSD-3-Clause (d3-ease) | The Inspector's modern UI is compiled into the wheel so the pod needs no Node. The build writes `static/modern/THIRD_PARTY_LICENSES.txt` with each bundled package's licence text and fails on a licence outside its allowlist; a new licence type also needs `LICENSES/` and the `REUSE.toml` entry updated. |

## Named but not vendored

`languages/flydsl/API_docs/cute_layout_algebra_guide.md` describes the CuTe
layout algebra and cites CUTLASS (BSD-3-Clause) as its origin. The prose is
AMD's own and the guide embeds no CUTLASS source, so `REUSE.toml` declares
nothing of CUTLASS: `LICENSES/BSD-3-Clause.txt` is there for the NCCL headers
below. If CUTLASS code is ever quoted into that guide, add an override
annotation at the same time.

## In the tree, and not in the wheel

| Content | Origin | Licence | Why it is here |
|---|---|---|---|
| `hyperloom/tools/ruppell/runtime/third_party/nccl_profiler/*.h` and `LICENSE.txt` | NCCL `v2.29.2-1`, `ext-profiler/example/nccl/`: the profiler-plugin headers, unchanged, as ruppell carries them | BSD-3-Clause, NVIDIA CORPORATION ([`LICENSES/BSD-3-Clause.txt`](LICENSES/BSD-3-Clause.txt)) | `hyperloom/tools/ruppell/` is ruppell, AMD's tracer under MIT; its collectives plugin is built against these headers. Its own [`THIRD_PARTY.md`](hyperloom/tools/ruppell/THIRD_PARTY.md) says the same |

## Third-party tools and agents

The following notice goes with the MIT licence in [`LICENSE`](LICENSE):

> Hyperloom launches the Claude Code and Codex agents and the DeepSeek Harness,
> and you may drive Hyperloom from another agent tool, such as Cursor. These
> tools are governed by their own separate license terms and are not
> covered by the MIT license above. Users are responsible for reviewing and
> complying with the individual licenses for each of those tools.

## Adding to this list

Anything copied in from another project needs three things, together: an
`SPDX-FileCopyrightText`/`SPDX-License-Identifier` header or a `REUSE.toml`
override with `precedence = "override"` (`aggregate` would assert AMD copyright
over someone else's work), the licence text under `LICENSES/`, and a row here.
`reuse lint` runs in CI and will catch a missing licence file, but it cannot
catch the blanket `**` entry quietly claiming MIT over a file that is not MIT —
that part is on the reviewer.
