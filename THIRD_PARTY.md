<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Third-party content

Hyperloom is MIT. This file lists the content in it that is not AMD's work:
first what ships in the wheel, a table with no entry today, then what is in the
tree and stays out of the wheel. `REUSE.toml` carries the machine-readable
version of both tables and `reuse lint` enforces it; this file records *why*
each entry is there, which the annotations cannot. One kind is named in
`REUSE.toml` alone: the recorded answers of other projects under
`examples/agentx/recorded`, which are inputs to tests and stay out of the wheel
too.

| Content | Origin | Licence | Why it ships |
|---|---|---|---|

## In the tree, and not in the wheel

| Content | Origin | Licence | Why it is here |
|---|---|---|---|
| `hyperloom/tools/ruppell/runtime/third_party/nccl_profiler/*.h` and `LICENSE.txt` | NCCL `v2.29.2-1`, `ext-profiler/example/nccl/`: the profiler-plugin headers, unchanged, as ruppell carries them | BSD-3-Clause, NVIDIA CORPORATION ([`LICENSES/BSD-3-Clause.txt`](LICENSES/BSD-3-Clause.txt)) | `hyperloom/tools/ruppell/` is a copy of ruppell, AMD's tracer under MIT, at one commit ([`hyperloom/VENDOR.md`](hyperloom/VENDOR.md)); its collectives plugin is built against these headers. The copy's own [`THIRD_PARTY.md`](hyperloom/tools/ruppell/THIRD_PARTY.md) says the same |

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
