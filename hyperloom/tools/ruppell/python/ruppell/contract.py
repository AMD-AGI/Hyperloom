# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a host may rely on, as data: the stable list of docs/hosts.md.

A host is a harness that reads ruppell's results and runs its commands (docs/hosts.md). What is listed here
does not go away and does not change its meaning without a notice to hosts and a new number in the file's
format (ruppell.formats); anything may be added beside it. tests/test_hosts_contract_offline.py holds a run's
files, the database's views, birdeye's tables and the commands' options to these lists, and docs/hosts.md to
them too: so a rename or a removal fails a test before it reaches a host.

A field is a path of keys: ``<x>`` stands for any key (a process's label, a criterion's name, a client
phase), ``[]`` for each element of a list, and a trailing ``?`` marks a field that is there only when it has
something to say (a failed criterion's action; a window's bounds on a report cut to a window; the check of a
ruppell run's report).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

FILE_FORMAT = "file_format"
STEP = "step"
RANK = "rank"
CATEGORY = "category"
FLAG_OUT = "--out"
FLAG_JOBS = "--jobs"
FLAG_STEPS = "--steps"
NAME = "name"
STEP_KIND = "step kind"
STEPS = "steps"
STEPS_WITH_KERNELS = "steps with kernels"
STEPS_TRACED = "steps traced"
COUNT_PER_STEP = "Count per step"
KERNEL_DURATION_US_PER_STEP = "Kernel duration (µs) per step"
WEIGHTED_TIME_MS = "weighted time (ms)"
PERCENT_OF_THE_STEP_KIND = "Percent of the step kind (%)"
PERCENT_OF_WEIGHTED_TIME = "Percent of weighted time (%)"
KERNEL_DURATION_US_PER_STEP_MEDIAN = "Kernel duration (µs) per step_median"

#: file name -> its stable fields
FIELDS: Dict[str, List[str]] = {
    "check.json": [
        FILE_FORMAT,
        "ok",
        "criteria.<name>.pass",
        "criteria.<name>.value",
        "criteria.<name>.id",
        "criteria.<name>.process?",
        "criteria.<name>.status?",
        "criteria.<name>.action?",
        "criteria.<name>.warning?",
    ],
    "report.json": [
        FILE_FORMAT,
        "processes[].label",
        "processes[].context",
        "merge.merge_ok",
        "schema.ok",
        "adapters_not_active",
    ],
    "census_summary.json": [
        FILE_FORMAT,
        "files",
        "incomplete_processes",
        "processes.<label>.engine_steps",
        "processes.<label>.records_complete",
        "processes.<label>.by_client_phase.<phase>.mean_running_requests_time_weighted?",
        "processes.<label>.by_client_phase.<phase>.decode_steps?",
        "processes.<label>.by_client_phase.<phase>.decode_attributed_share?",
        "processes.<label>.by_client_phase.<phase>.decode_module_share?",
    ],
    # one JSON object a line: a step of a process
    "census.jsonl": ["process", STEP, "kernel_ns", "attributed_ns", "by_op_ns", "fields.kind", "fields.phase"],
    "run.json": [
        FILE_FORMAT,
        "commit",
        "tool_build",
        "mode",
        "versions",
        "workarounds",
        "supported",
        "launched_by?",
        "untested?",
        "untraced?",
    ],
    "birdeye.json": [
        FILE_FORMAT,
        "summary",
        "coverage",
        "limitations",
        "notes_per_sheet",
        "window.from_first_step_s?",
        "window.steps_in_window?",
        "window.steps?",
        # the run's check, which a ruppell run's report carries unless --no-check
        "check.of?",
        "check.ok?",
        "check.from?",
        "check.failed[].id?",
        "check.warnings[].id?",
    ],
    # the report's facts, a part each; a part that does not apply is absent
    "profile.json": [
        FILE_FORMAT,
        "source",
        RANK,
        "ranks",
        "window.cut",
        "window.steps?",
        "window.from_first_step_s?",
        "window.steps_in_window?",
        "check.ok?",
        "recorded.detail_rule?",
        "steps.by_kind.<kind>.recorded?",
        "steps.by_kind.<kind>.traced?",
        "steps.by_kind.<kind>.with_kernels?",
        "load.running_requests_time_weighted?",
        "shares.unit?",
        "shares.by_step_kind?",
        "shares.by_op.unit?",
        "shares.by_op.shares?",
        "shares.by_category.shares?",
        "shares.by_module.shares?",
        "kernels[].kernel?",
        "kernels[].step_kind?",
        "kernels[].weighted_ms?",
        "kernels[].pct?",
        "kernels[].pct_of_step_kind?",
        "kernels[].op?",
        "findings[].id?",
        "findings[].fired?",
    ],
}

#: the views of `ruppell sql` a host queries, with the columns it may name
VIEWS: Dict[str, Tuple[str, ...]] = {
    "steps": (RANK, STEP, "kind"),
    "all_steps": (RANK, STEP, "kind", "traced"),
    "kernels": (RANK, STEP, "dur_ns", "short_name", "op", "scope", CATEGORY),
}

#: command -> the options a host passes it
COMMANDS: Dict[str, Tuple[str, ...]] = {
    "run": (FLAG_OUT,),
    "env": (FLAG_OUT, "--plugins"),
    "db": (FLAG_JOBS,),
    "check": ("--expect-ranks", "--aiperf", "--phase", FLAG_JOBS),
    "census": ("--phase", FLAG_JOBS),
    "birdeye": ("--window", FLAG_STEPS, "--rank", FLAG_OUT, "--no-check"),
    "sql": ("-e", FLAG_STEPS, "--max-rows", "--out-format", "--no-check"),
    "tracelens": (FLAG_STEPS, "-o"),
    "version": ("--json",),
}

#: how the lines of `ruppell check`'s summary begin: the verdict, then under each criterion that failed or
#: warns, why and what to do
SUMMARY_LINES: Tuple[str, ...] = ("ruppell check: ", "  failed: ", "  warning: ", "    why: ", "    do: ")

#: the files a host looks for by name: in the run directory after `ruppell check`, and in a birdeye directory
RUN_FILES: Tuple[str, ...] = ("check.json", "report.json", "census_summary.json", "census.jsonl")
BIRDEYE_FILES: Tuple[str, ...] = (
    "REPORT.md",
    "birdeye.json",
    "profile.json",
    "category_by_step_kind.csv",
    "kernel_by_step_kind.csv",
)

#: the tables of birdeye a host and its agents read (each is <name>.csv in a birdeye directory, when the run
#: has what it is about), with their columns as birdeye.tables declares them. A table may gain columns; none of
#: these is renamed or removed. birdeye's other tables are not held.
TABLES: Dict[str, Tuple[str, ...]] = {
    "kernel_summary": (
        "Parent op category",
        "Parent cpu_op",
        "Kernel name",
        "Kernel stream",
        "Kernel duration (µs)_sum",
        "Kernel duration (µs)_count",
        "Kernel duration (µs)_mean",
        "Kernel duration (µs)_min",
        "Kernel duration (µs)_max",
        "Percent of kernels time (%)",
        "Percent of total time (%)",
    ),
    "ops_summary": (
        NAME,
        "total_direct_kernel_time_sum",
        "total_direct_kernel_time_ms",
        "Count",
        "Categories",
        "Percentage (%)",
        "Cumulative Percentage (%)",
    ),
    "GEMM": (
        NAME,
        "param: B",
        "param: M",
        "param: N",
        "param: K",
        "param: dtype_A_B",
        "GFLOPS_first",
        "Data Moved (MB)_first",
        "FLOPS/Byte_first",
        "TFLOPS/s_mean",
        "TB/s_mean",
        "Kernel Time (µs)_sum",
        "Kernel Time (µs)_mean",
        "name_count",
    ),
    "coll_analysis": (
        "Collective",
        "Ranks",
        "Count",
        "Duration (µs)_sum",
        "Duration (µs)_mean",
        "Duration (µs)_min",
        "Duration (µs)_max",
        "Aligned launches",
        "Transfer (µs)_sum",
        "Wait (µs)_sum_mean_rank",
        "Wait (%)",
        "Start skew (µs)_mean",
        "Start skew (µs)_max",
    ),
    "steps": (
        RANK,
        STEP_KIND,
        STEPS,
        STEPS_WITH_KERNELS,
        "period (µs)_mean",
        "period (µs)_median",
        "period (µs)_p90",
        "busy (µs)_mean",
        "busy/period",
        "kernels per step_mean",
        "kernel time (µs) per step_mean",
        "graph kernels per step_mean",
        "eager kernels per step_mean",
        "steps recorded",
        "busy (µs)_median",
        "kernel time (µs) per step_median",
    ),
    "category_by_step_kind": (
        STEP_KIND,
        CATEGORY,
        STEPS,
        STEPS_TRACED,
        STEPS_WITH_KERNELS,
        COUNT_PER_STEP,
        KERNEL_DURATION_US_PER_STEP,
        WEIGHTED_TIME_MS,
        PERCENT_OF_THE_STEP_KIND,
        PERCENT_OF_WEIGHTED_TIME,
        KERNEL_DURATION_US_PER_STEP_MEDIAN,
    ),
    "kernel_by_step_kind": (
        STEP_KIND,
        CATEGORY,
        NAME,
        STEPS,
        STEPS_TRACED,
        STEPS_WITH_KERNELS,
        COUNT_PER_STEP,
        KERNEL_DURATION_US_PER_STEP,
        WEIGHTED_TIME_MS,
        PERCENT_OF_THE_STEP_KIND,
        PERCENT_OF_WEIGHTED_TIME,
        KERNEL_DURATION_US_PER_STEP_MEDIAN,
        "op",
    ),
    "module_by_step_kind": (
        STEP_KIND,
        "module",
        "pass",
        STEPS,
        STEPS_TRACED,
        STEPS_WITH_KERNELS,
        COUNT_PER_STEP,
        KERNEL_DURATION_US_PER_STEP,
        WEIGHTED_TIME_MS,
        PERCENT_OF_THE_STEP_KIND,
        PERCENT_OF_WEIGHTED_TIME,
        KERNEL_DURATION_US_PER_STEP_MEDIAN,
    ),
    "op_by_step_kind": (
        STEP_KIND,
        "op",
        STEPS,
        STEPS_TRACED,
        STEPS_WITH_KERNELS,
        COUNT_PER_STEP,
        KERNEL_DURATION_US_PER_STEP,
        WEIGHTED_TIME_MS,
        PERCENT_OF_THE_STEP_KIND,
        PERCENT_OF_WEIGHTED_TIME,
        KERNEL_DURATION_US_PER_STEP_MEDIAN,
    ),
    "category_by_rank": (
        CATEGORY,
        "ranks with it",
        "mean (ms)",
        "lowest (ms)",
        "highest (ms)",
        "spread (%)",
        "highest rank",
        "lowest rank",
        "Count lowest",
        "Count highest",
    ),
    "kernel_by_rank": (
        CATEGORY,
        NAME,
        "ranks with it",
        "mean (ms)",
        "lowest (ms)",
        "highest (ms)",
        "spread (%)",
        "highest rank",
        "lowest rank",
        "Count lowest",
        "Count highest",
    ),
}
