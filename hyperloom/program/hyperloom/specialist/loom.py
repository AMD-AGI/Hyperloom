# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a specialist checks in a Loom package before paying for a server launch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hyperloom.measure.loom_package import check_loom_package, read_loom_document
from hyperloom.measure.user_tree import UserTreeError

__all__ = ["HAL_GUIDANCE", "LOOM_GUIDANCE", "check_loom_worktree"]

HAL_GUIDANCE = """
For Loom, the trace tool ranks HAL dispatches over the whole server lifetime, including startup and any warmup.
The percentages are shares of summed device durations, not wall time, a phase split or graded operator ceilings.
Read the existing profile's digest with analysis_result even if the brief has no ceilings. Do not reprofile just
to get a phase split. Verify a dispatch against the program that calls it and measure its change on a normal test.
Never put device profiling flags in a recipe. A bandwidth estimate, when present, models undrafted decode only."""

LOOM_GUIDANCE = """
Your worktree root is the Loom model package. Use component "loom" for worktree_check and worktree_patch.
After worktree_sync, call worktree_check before editing and again after. It compares model.json and deployment.json
with the snapshot, in which only the capacities below may change, and checks that every file they name exists in the
package. Inspect program/*.loom and the active preset in model.json. You may edit program/*.loom: the check passes it
uncompiled, and only a server test compiles it. A test's compile also refuses a new or changed tokenizer, vocabulary
or chat template file, config.json, generation_config.json or weights, a symlink, and a file name with a space or a
non-ASCII letter. Each test runs loom-serve on its own patched copy. Match the launch to deployment.json when present
and to the selected preset in model.json. The reported presets are alternatives, not the effective launch.
rows, prefill_capacity and pending_requests in a preset's execution or the deployment's definition are package edits,
not flags, and so is draft_depth where the package already drafts. Every other field of model.json and deployment.json
stays as the snapshot has it, and deployment.json is neither added nor removed.

Use generator_choices as prior work, not runtime settings. Look up the relevant resolved.choices evidence in
llm_config.json if present and verify it against program/*.loom: a generated program can have been patched since.
Editing a record of a choice does not regenerate code. Separate prefill time to first token from decode throughput.
- For drafted decode, compare the cost of drafting and verification per accepted token with undrafted decode.
  Check the occupancy gate, its slot coverage and whether skipped batches still pay for drafter catch-up. Test
  around the crossover in active sequences, not just a requested client concurrency. Keep a low-load control.
- For quantized kernels, check the actual shape dispatch, unpack path and GEMM tile before duplicating a recorded
  optimization. Isolate a prefill edit from a decode edit. Before trusting changes to recurrent state precision
  or drafting, compare greedy answers with the unchanged package at low and high concurrency and with drafting
  on and off. Record any untested cases; a throughput result alone does not establish correctness."""

_EXECUTION = (
    "rows",
    "context_capacity",
    "prefill_capacity",
    "max_tokens",
    "draft_depth",
    "max_sessions",
    "pending_requests",
)
_CHOICES = (
    "draft.gate.occ_min",
    "draft.gate.slots",
    "draft.gate.max_sessions",
    "draft.gate.warm_skip",
    "draft.gate.fill",
    "draft.gate.occ_depth",
    "decode.head.gemm_from",
    "decode.q6k.swar",
    "decode.gemm.s64_g",
    "decode.gemm.s64_u",
    "decode.gemm.s64_rg",
    "decode.gemm.s64_hoist",
    "decode.gdn.state_dtype",
    "prefill.gemm.pf64",
    "prefill.gemm.m32",
)


def _fields(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _execution(value: object) -> dict[str, int]:
    fields = _fields(value)
    return {key: fields[key] for key in _EXECUTION if type(fields.get(key)) is int}


def _generator_choices(config: Path) -> dict[str, object]:
    """Only recorded settings, never free-form evidence or the drafter's earlier tuning trials."""
    if not config.exists():
        return {}
    try:
        resolved = read_loom_document(config).get("resolved")
    except UserTreeError:
        # Optional generator provenance is not part of the server's document contract.
        return {}
    records = _fields(_fields(resolved).get("choices"))
    choices = {}
    for name in _CHOICES:
        value = _fields(records.get(name)).get("value")
        if isinstance(value, int) or (name == "decode.gdn.state_dtype" and value in ("bf16", "f16", "f32")):
            choices[name] = value
    return choices


def check_loom_worktree(root: Path, snapshot: Path) -> dict[str, object]:
    """Check the package's documents as a test's compile does: against the session's ``snapshot``, only tunable
    capacities changed, and every file they name in the package. Programs are not compiled and the other files a
    compile refuses are not checked. Report the package's inputs, not a claim about what ran."""
    documents = check_loom_package(root, snapshot=snapshot)
    presets = _fields(documents.card.get("presets"))
    return {
        "presets": {name: _execution(_fields(preset).get("execution")) for name, preset in presets.items()},
        "deployment_definition": (
            _execution(documents.deployment.get("definition")) if documents.deployment is not None else None
        ),
        "generator_choices": _generator_choices(root / "llm_config.json"),
    }
