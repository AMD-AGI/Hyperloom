<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Arbor's schema, pinned

A copy of Arbor's `arbor-v1` declaration and mapping, from `arbor/collect/kb/` in `AMD-AGI/Arbor` (Apache-2.0,
Copyright 2026 Advanced Micro Devices, Inc.), at the commit `ARBOR_COMMIT` names in
`src/hyperloom_kb/tests/test_arbor_contract.py`. Arbor owns them: never edit them here. They are a test fixture, not
a packaged schema. Keep the layout: the mapping names its declaration by a path relative to itself.

## Refresh

When an Arbor pull request changes either file, copy both at its merge commit, from the repository root:

```bash
ARBOR=/path/to/Arbor REF=<arbor commit>
F=src/hyperloom_kb/tests/fixtures/arbor
git -C "$ARBOR" show "$REF:arbor/collect/kb/declarations/arbor-v1.yaml" > "$F/declarations/arbor-v1.yaml"
git -C "$ARBOR" show "$REF:arbor/collect/kb/mappings/arbor-v1.yaml" > "$F/mappings/arbor-v1.yaml"
git -C "$ARBOR" rev-parse "$REF^{commit}"
```

Set `ARBOR_COMMIT` in the test to the commit the last line prints, then run the test. If it fails:

- **`ARBOR_SCHEMA_REF` differs:** Arbor changed its schema. Set the new value.
- **The mapping does not load:** this package needs a fix before Arbor can collect through it.
- **The test's document no longer projects:** update `arbor_raw_document()` to what Arbor's export now writes.
