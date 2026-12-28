# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""birdeye's tables, declared once: each one's name, columns, key, scope, and whether a window cuts it.

A table used to be spread over the function that computes it, the list that orders the sheets, the
compare's own list of keys, the report, the docs and the tests; a sheet missing from the order was dropped
without a word. Now a sheet is made through `sheet()`, which takes its columns from here and refuses a name
that is not listed, and the order, the per-rank set and the compare's keys are read from here.

What a table declares:
- **columns:** the fixed ones, in the CSV's order. `tail` says what follows them when the run decides it
  (a column for each rank; the counters that were read).
- **key:** the columns that name a row. No two rows of a table share them.
- **scope:** RUN (one table, every rank in it), RANK (one rank's own: the chosen rank's, and with several
  ranks asked for, a set each), PROCESS (the two counter sheets, by process).
- **cut:** whether `--window` and `--steps` cut it. The two counter sheets are of the whole run.
- **tracelens:** TraceLens's table of the same name, where it has one: "same", or how it differs.
- **compare:** how `birdeye-compare` sets reports side by side: the columns it matches rows by (a row's
  key, or fewer where it sums over the rest), the values it shows, and the one it ranks by.

The order here is the order the sheets are written and listed in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

STEPS = "steps"
STEPS_WITH_KERNELS = "steps with kernels"
TYPE = "type"
TIME_MS = "time ms"
PERCENT = "percent"
SAME = "same"
STEP_KIND = "step kind"
PARENT_CPU_OP = "Parent cpu_op"
KERNEL_NAME = "Kernel name"
KERNEL_DURATION_US_SUM = "Kernel duration (µs)_sum"
PERCENT_OF_KERNELS_TIME = "Percent of kernels time (%)"
CATEGORY = "category"
COUNT = "Count"
NAME = "name"
TOTAL_DIRECT_KERNEL_TIME_MS = "total_direct_kernel_time_ms"
PERCENTAGE = "Percentage (%)"
OP_CATEGORY = "op category"
COLLECTIVE = "Collective"
DURATION_US_SUM = "Duration (µs)_sum"
PERIOD_US_MEAN = "period (µs)_mean"

RUN, RANK, PROCESS = "run", "rank", "process"


@dataclass(frozen=True)
class Compare:
    keys: Tuple[str, ...]
    values: Tuple[str, ...]
    rank_by: str


@dataclass(frozen=True)
class Table:
    name: str
    columns: Tuple[str, ...]
    key: Tuple[str, ...]
    scope: str
    doc: str
    tail: Optional[str] = None
    cut: bool = True
    tracelens: Optional[str] = None
    compare: Optional[Compare] = None

    def describe(self) -> dict:
        """The declaration as plain data (a host's profile file, the docs)."""
        return {
            "name": self.name,
            "columns": list(self.columns),
            "more_columns": self.tail,
            "key": list(self.key),
            "scope": self.scope,
            "cut_by_window": self.cut,
            "tracelens": self.tracelens,
            "what": self.doc,
        }


class Sheet:
    """A table's rows: its name, its columns and one list a row. `table` is its declaration, or None for a
    sheet read back from a CSV or made by the compare."""

    def __init__(
        self, name: str, columns: List[str], rows: List[list], note: Optional[str] = None, table: Optional[Table] = None
    ):
        self.name, self.columns, self.rows, self.note, self.table = name, columns, rows, note, table

    def dicts(self) -> List[dict]:
        return [dict(zip(self.columns, r)) for r in self.rows]

    def col(self, column: str) -> int:
        """A column's place in a row. A sheet that has no such column says which sheet it is."""
        if column not in self.columns:
            raise ValueError(f"sheet {self.name!r} has no column {column!r}")
        return self.columns.index(column)

    def __len__(self):
        return len(self.rows)


# the columns the two tables by step kind share, and the two by rank
BY_KIND = (
    STEPS,
    "steps traced",
    STEPS_WITH_KERNELS,
    "Count per step",
    "Kernel duration (µs) per step",
    "weighted time (ms)",
    "Percent of the step kind (%)",
    "Percent of weighted time (%)",
    "Kernel duration (µs) per step_median",
)
BY_RANK = (
    "ranks with it",
    "mean (ms)",
    "lowest (ms)",
    "highest (ms)",
    "spread (%)",
    "highest rank",
    "lowest rank",
    "Count lowest",
    "Count highest",
)
PER_RANK = "one column for each rank, `<rank> (ms)`"

_TABLES = (
    Table(
        "gpu_timeline",
        (RANK, TYPE, TIME_MS, PERCENT),
        (RANK, TYPE),
        RUN,
        "each rank's window split into computation, exposed communication, exposed copies, busy and idle",
        tracelens=SAME,
        compare=Compare((RANK, TYPE), (TIME_MS, PERCENT), TIME_MS),
    ),
    Table(
        "gpu_timeline_by_step_kind",
        (RANK, STEP_KIND, STEPS, TYPE, TIME_MS, PERCENT),
        (RANK, STEP_KIND, TYPE),
        RUN,
        "the same split inside the steps of each kind",
    ),
    Table(
        "kernel_summary",
        (
            "Parent op category",
            PARENT_CPU_OP,
            KERNEL_NAME,
            "Kernel stream",
            KERNEL_DURATION_US_SUM,
            "Kernel duration (µs)_count",
            "Kernel duration (µs)_mean",
            "Kernel duration (µs)_min",
            "Kernel duration (µs)_max",
            PERCENT_OF_KERNELS_TIME,
            "Percent of total time (%)",
        ),
        ("Parent op category", PARENT_CPU_OP, KERNEL_NAME, "Kernel stream"),
        RANK,
        "kernels by the op that launched them, the kernel and its stream",
        tracelens=SAME,
        compare=Compare((KERNEL_NAME,), (KERNEL_DURATION_US_SUM, "Kernel duration (µs)_count"), KERNEL_DURATION_US_SUM),
    ),
    Table(
        "category_summary",
        (
            CATEGORY,
            COUNT,
            KERNEL_DURATION_US_SUM,
            "busy (µs)",
            PERCENT_OF_KERNELS_TIME,
            "Percent of total time (%)",
        ),
        (CATEGORY,),
        RANK,
        "every activity by its kernel's category",
        compare=Compare(
            (CATEGORY,),
            (COUNT, KERNEL_DURATION_US_SUM, "busy (µs)", PERCENT_OF_KERNELS_TIME),
            KERNEL_DURATION_US_SUM,
        ),
    ),
    Table(
        "ops_summary",
        (
            NAME,
            "total_direct_kernel_time_sum",
            TOTAL_DIRECT_KERNEL_TIME_MS,
            COUNT,
            "Categories",
            PERCENTAGE,
            "Cumulative Percentage (%)",
        ),
        (NAME,),
        RANK,
        "ops by the kernel time they launched directly",
        tracelens=SAME,
        compare=Compare((NAME,), (COUNT, TOTAL_DIRECT_KERNEL_TIME_MS, PERCENTAGE), TOTAL_DIRECT_KERNEL_TIME_MS),
    ),
    Table(
        "ops_summary_by_category",
        (OP_CATEGORY, COUNT, TOTAL_DIRECT_KERNEL_TIME_MS, PERCENTAGE, "Cumulative Percentage (%)"),
        (OP_CATEGORY,),
        RANK,
        "the same by the op's category",
        tracelens=SAME,
        compare=Compare((OP_CATEGORY,), (COUNT, TOTAL_DIRECT_KERNEL_TIME_MS, PERCENTAGE), TOTAL_DIRECT_KERNEL_TIME_MS),
    ),
    Table(
        "short_kernel_histogram",
        ("bin_start", "bin_end", "count"),
        ("bin_start", "bin_end"),
        RANK,
        "how long the short kernels are, in bins",
        tracelens=SAME,
    ),
    Table(
        "short_kernels_summary",
        (
            PARENT_CPU_OP,
            KERNEL_NAME,
            "Short Kernel duration (µs) sum",
            "Short Kernel count",
            "Short Kernel duration (µs) mean",
            "Short Kernel duration (µs) percent of total time",
        ),
        (PARENT_CPU_OP, KERNEL_NAME),
        RANK,
        "the short kernels by op and kernel",
        tracelens=SAME,
    ),
    Table(
        "coll_analysis",
        (
            COLLECTIVE,
            "Ranks",
            COUNT,
            DURATION_US_SUM,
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
        (COLLECTIVE,),
        RUN,
        "each collective kernel across the ranks: its time, and of it the transfer and the wait for a late rank",
        tracelens="the name is TraceLens's; the table differs",
        compare=Compare(
            (COLLECTIVE,),
            (COUNT, DURATION_US_SUM, "Transfer (µs)_sum", "Wait (µs)_sum_mean_rank"),
            DURATION_US_SUM,
        ),
    ),
    Table(
        "coll_by_op",
        (
            "Operation",
            "Backend",
            "Dtype",
            "Elements",
            "Bytes",
            "Group size",
            "Ranks",
            COUNT,
            "Graph-replayed",
            DURATION_US_SUM,
            "Duration (µs)_mean",
            "Aligned launches",
            "Transfer (µs)_mean",
            "Algorithmic bandwidth (GB/s)",
            "Bus bandwidth (GB/s)",
            "Wait (%)",
            "NCCL algorithm",
            "NCCL protocol",
            "NCCL channels",
        ),
        ("Operation", "Backend", "Dtype", "Elements", "Bytes", "Group size"),
        RUN,
        "collectives by the call that made them: operation, backend, dtype, size and group",
    ),
    Table(
        "GEMM",
        (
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
        (NAME, "param: B", "param: M", "param: N", "param: K", "param: dtype_A_B"),
        RANK,
        "GEMM ops by shape and dtype, with the work and the bytes each moves",
        tracelens="the name is TraceLens's; the columns differ",
    ),
    Table(
        STEPS,
        (
            RANK,
            STEP_KIND,
            STEPS,
            STEPS_WITH_KERNELS,
            PERIOD_US_MEAN,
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
        (RANK, STEP_KIND),
        RUN,
        "the steps of each kind on each rank: how many, how long, how busy",
        compare=Compare(
            (RANK, STEP_KIND),
            (
                STEPS,
                PERIOD_US_MEAN,
                "period (µs)_median",
                "busy (µs)_mean",
                "busy/period",
                "kernels per step_mean",
            ),
            PERIOD_US_MEAN,
        ),
    ),
    Table(
        "step_periods",
        (
            RANK,
            STEP_KIND,
            "requests",
            "traced",
            STEPS,
            "host period (µs)_mean",
            "host period (µs)_median",
            "host period (µs)_p90",
        ),
        (RANK, STEP_KIND, "requests", "traced"),
        RUN,
        "every engine step the run recorded, traced or not: how long it took on the host, by kind and by the "
        "requests it ran, the traced steps beside the untraced ones",
    ),
    Table(
        "step_coverage",
        (
            RANK,
            STEP_KIND,
            STEPS,
            "Percent of steps (%)",
            "host time (ms)",
            "Percent of host time (%)",
            "steps traced",
            STEPS_WITH_KERNELS,
            "host time traced (ms)",
            "Percent of the kind's host time traced (%)",
            "requests_mean",
            "requests_mean (traced)",
            "rows_mean",
            "rows_mean (traced)",
            "context_mean",
            "context_mean (traced)",
        ),
        (RANK, STEP_KIND),
        RUN,
        "how much of the run the tables hold: each step kind's share of every recorded engine step and of the "
        "host's time in them, beside its traced steps and the load those ran",
    ),
    Table(
        "category_by_step_kind",
        (STEP_KIND, CATEGORY) + BY_KIND,
        (STEP_KIND, CATEGORY),
        RANK,
        "each step kind's time by category, weighed to the steps the run recorded of the kind",
    ),
    Table(
        "kernel_by_step_kind",
        (STEP_KIND, CATEGORY, NAME) + BY_KIND + ("op",),
        (STEP_KIND, CATEGORY, NAME),
        RANK,
        "the same by kernel; last, the op most of the kernel's time in the step kind runs under",
    ),
    Table(
        "module_by_step_kind",
        (STEP_KIND, "module", "pass") + BY_KIND,
        (STEP_KIND, "module", "pass"),
        RANK,
        "the same by module: its path with the layers' numbers folded, the backward pass apart from the forward",
    ),
    Table(
        "op_by_step_kind",
        (STEP_KIND, "op") + BY_KIND,
        (STEP_KIND, "op"),
        RANK,
        "the same by the op that launched the kernels",
    ),
    Table(
        "category_by_rank",
        (CATEGORY,) + BY_RANK,
        (CATEGORY,),
        RUN,
        "each category's time on every rank, and how far apart the ranks are",
        tail=PER_RANK,
    ),
    Table("kernel_by_rank", (CATEGORY, NAME) + BY_RANK, (CATEGORY, NAME), RUN, "the same by kernel", tail=PER_RANK),
    Table(
        "counters",
        (
            "kernel",
            "grid",
            "op",
            "inputs",
            "types",
            "dispatches_counted",
            "groups",
            "flops",
            "flops_model",
            "flops_ratio",
            "precision",
            "fetch_bytes",
            "write_bytes",
            "hbm_read_bytes",
            "hbm_write_bytes",
            "bytes_model",
            "hbm_bytes_ratio",
            "l2_hit",
            "vl1d_hit",
            "intensity_hbm",
            "time_us",
            "timed_n",
            "tflops",
            "hbm_tbps",
            "pct_peak_flops",
            "pct_peak_bw",
            "bound",
        ),
        ("kernel", "grid", "op", "inputs", "types"),
        PROCESS,
        "per-kernel hardware counters: work, bytes, hit rates, and rates against the peaks",
    ),
    Table(
        "device_activity",
        (PROCESS, "over", STEPS, "samples"),
        (PROCESS, "over"),
        PROCESS,
        "the device's sampled activity counters: over the report's steps, by step kind, and in counter steps read whole",
        tail="one column for each activity counter that was read",
    ),
)

#: The declarations by name, in the order the sheets are written and listed in.
TABLES: Dict[str, Table] = {t.name: t for t in _TABLES}
ORDER: Tuple[str, ...] = tuple(TABLES)
#: The sheets that are one rank's own.
RANK_SHEETS: Tuple[str, ...] = tuple(t.name for t in _TABLES if t.scope == RANK)


def sheet(name: str, rows: List[list], note: Optional[str] = None, more: Sequence[str] = ()) -> Sheet:
    """A table's sheet, with the columns it declares. ``more``: the columns the run decides, for a table that
    declares a `tail`. A name that is not declared is an error: a table exists by being listed here."""
    t = TABLES.get(name)
    if t is None:
        raise KeyError(f"{name}: not one of birdeye's tables (ruppell/birdeye/tables.py declares them)")
    if more and t.tail is None:
        raise ValueError(f"{name} declares no columns beyond its own, and was given {list(more)}")
    return Sheet(name, list(t.columns) + list(more), rows, note, table=t)


def ordered(sheets: Dict[str, Sheet]) -> Dict[str, Sheet]:
    """The sheets in the declared order. A sheet that is not declared is an error, where it used to be dropped."""
    unknown = [k for k in sheets if k not in TABLES]
    if unknown:
        raise KeyError(f"{', '.join(unknown)}: not declared in ruppell/birdeye/tables.py")
    return {k: sheets[k] for k in ORDER if k in sheets}


def describe() -> List[dict]:
    """Every table's declaration, as plain data."""
    return [t.describe() for t in _TABLES]
