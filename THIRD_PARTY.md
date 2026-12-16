<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Third-party content

Hyperloom is MIT. This file lists the content in it that is not AMD's work and
ships in the wheel; the table has no entry today. `REUSE.toml` carries the
machine-readable version of this table and `reuse lint` enforces it; this file
records *why* each entry is there, which the annotations cannot.

| Content | Origin | Licence | Why it ships |
|---|---|---|---|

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
