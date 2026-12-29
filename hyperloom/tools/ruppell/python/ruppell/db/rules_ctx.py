# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the rules of ruppell.db.rules share: the source they read, each rank's engine steps and serving span,
the launching thread where the source has API calls, and the part of a call during which the GPU was idle.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def _has(s, table: str) -> bool:
    return bool(
        s.q(f"SELECT count(*) FROM duckdb_tables() WHERE database_name = 'd' AND table_name = '{table}'")[0][0]
        and s.q(f"SELECT count(*) FROM (SELECT 1 FROM d.{table} LIMIT 1)")[0][0]
    )


def _api_view(s, steps: Optional[Tuple[int, int]]) -> None:
    """``_api``: the source's API calls with their names; with a steps window, those that start inside
    the window steps' GPU span on their rank (as the database's own views keep them)."""
    win = ""
    if steps is not None and len(s.steps["step"]):
        st = s.steps
        bounds = {}
        for r, a, b in zip(st["rank"].tolist(), st["start"].tolist(), st["end"].tolist()):
            lo, hi = bounds.get(r, (a, b))
            bounds[r] = (min(lo, a), max(hi, b))
        s.register(
            "_win",
            {
                "rank": np.array(list(bounds), np.int64),
                "lo": np.array([v[0] for v in bounds.values()], np.int64),
                "hi": np.array([v[1] for v in bounds.values()], np.int64),
            },
        )
        win = "JOIN _win w ON w.rank = x.rank AND x.start_ns BETWEEN w.lo AND w.hi"
    s.con.execute(
        f"CREATE OR REPLACE TEMP VIEW _api AS SELECT x.rank, x.thread, x.corr, x.op, x.start_ns, x.end_ns, "
        f"x.end_ns - x.start_ns AS d, o.name FROM d.api x {win} "
        f"LEFT JOIN d.api_ops o ON o.rank = x.rank AND o.op = x.op"
    )


def engine_steps(s) -> np.ndarray:
    """Which of the source's steps are engine steps: phase "engine", or every step when no step has a
    phase. The others (a ruppell run's named steps: load_model, profile_run, capture_model, warmup) are
    startup. (birdeye's, which leads its report with them.)"""
    from ruppell.birdeye.analyses import engine_steps as of

    return of(s)


class Ctx2:
    """What the rules share: the source, birdeye's analysis context, the thresholds, the ranks' labels;
    per rank, the engine steps (``_eng``) and their span, serving (``_serve``: rank, lo, hi; the whole
    rank without engine steps); with API calls, the launching thread, the one with the most calls
    (``_launch``: rank, thread). On a run recorded with detail sampling, the intervals kernel records
    were off (``_rec_off``: rank, lo, hi; ``off_ns`` their time per rank; ``serve_off`` the part of it
    inside serving): nothing is known of the GPU there, so no rule reads it as idle."""

    def __init__(self, src, fmt, steps, th, source=None):
        from ruppell import birdeye
        from ruppell.birdeye.analyses import Ctx, unrecorded

        s = self.s = source if source is not None else birdeye.source(src, fmt, steps)
        self.ctx = Ctx(s)
        self.th = th
        self.steps = steps
        self.label = lambda r: s.ranks[int(r)]["label"]
        st = s.steps
        eng = engine_steps(s)
        self.has_eng = bool(eng.any())
        kinds = np.array(s.step_kinds + [""], object)[st["kind"][eng]] if self.has_eng else np.array([], object)
        s.register(
            "_eng",
            {
                "rank": st["rank"][eng].astype(np.int64),
                "step": st["step"][eng],
                "s0": st["start"][eng],
                "s1": st["end"][eng],
                "kind": kinds.astype(str),
            },
        )
        span = {
            int(r): (int(a), int(b))
            for r, a, b in s.q("SELECT rank, min(start_ns), max(end_ns) FROM activities GROUP BY rank")
        }
        self.serve = dict(span)
        for r in set(st["rank"][eng].tolist()):
            m = eng & (st["rank"] == r)
            self.serve[int(r)] = (int(st["start"][m].min()), int(st["end"][m].max()))
        s.register(
            "_serve",
            {
                "rank": np.array(list(self.serve), np.int64),
                "lo": np.array([v[0] for v in self.serve.values()], np.int64),
                "hi": np.array([v[1] for v in self.serve.values()], np.int64),
            },
        )
        off = self.off = unrecorded(s)
        s.register("_rec_off", off)
        self.off_ns = {
            int(r): int((off["hi"] - off["lo"])[off["rank"] == r].sum()) for r in np.unique(off["rank"]).tolist()
        }
        self.serve_off: Dict[int, int] = {}
        for r, (lo, hi) in self.serve.items():
            m = off["rank"] == r
            self.serve_off[r] = int(np.maximum(np.minimum(off["hi"][m], hi) - np.maximum(off["lo"][m], lo), 0).sum())
        self._islands = False
        self.api = _has(s, "api")
        self._launching(steps)

    def _launching(self, steps) -> None:
        """With API calls, each rank's launching thread, the one with the most calls (``_launch``: rank, thread)."""
        s = self.s
        self.launch: Dict[int, int] = {}
        if self.api:
            _api_view(s, steps)
            self.launch = {
                int(r): int(t)
                for r, t in s.q(
                    "SELECT rank, arg_max(thread, n) FROM (SELECT rank, thread, count(*) AS n FROM _api GROUP BY ALL) "
                    "GROUP BY rank"
                )
            }
            s.register(
                "_launch",
                {
                    "rank": np.array(list(self.launch), np.int64),
                    "thread": np.array(list(self.launch.values()), np.int64),
                },
            )

    def with_idle(self, rel: str) -> str:
        """SQL: the calls of ``rel`` (rank, start_ns, end_ns, d and what else it has) with ``idle``, the part of
        each call during which nothing ran on its rank's GPU, in ns. A call that waits for work the GPU is doing
        (a synchronize at a step's end) has little; one that holds the launches while the GPU has nothing left
        has its whole time. On a run recorded with detail sampling, the time kernel records were off is not
        idle: nothing is known of the GPU there.

        The rank's activities, and those intervals, merged where they overlap, are its busy stretches
        (``_isl``: rank, s, e, and cum, the busy time before the stretch). The busy time up to a moment is then
        cum plus the moment's place in its stretch, found with one ordered join; a call's busy time is the
        difference between its two ends. So no call is joined to the kernels inside it: a synchronize that
        spans a step would meet thousands."""
        s = self.s
        if not self._islands:
            s.con.execute("""
                CREATE OR REPLACE TEMP TABLE _isl AS
                WITH x AS (SELECT rank, start_ns AS s, end_ns AS e FROM activities
                           UNION ALL SELECT rank, lo, hi FROM _rec_off),
                     m AS (SELECT rank, s, e, max(e) OVER (PARTITION BY rank ORDER BY s, e
                                  ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS pe FROM x),
                     -- the frame takes a row's peers (the same start and end) with it, so they share a stretch
                     g AS (SELECT rank, s, e, sum(CASE WHEN pe IS NULL OR s > pe THEN 1 ELSE 0 END)
                                  OVER (PARTITION BY rank ORDER BY s, e) AS stretch FROM m),
                     i AS (SELECT rank, min(s) AS s, max(e) AS e FROM g GROUP BY rank, stretch)
                SELECT rank, s, e, coalesce(sum(e - s) OVER (PARTITION BY rank ORDER BY s
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)::BIGINT AS cum FROM i""")
            self._islands = True

        def busy(t: str, i: str) -> str:
            return f"coalesce({i}.cum + greatest(least({t}, {i}.e) - {i}.s, 0), 0)"

        return (
            f"SELECT c.*, greatest(c.d - ({busy('c.end_ns', 'i2')} - {busy('c.start_ns', 'i1')}), 0)::BIGINT AS idle "
            f"FROM ({rel}) c ASOF LEFT JOIN _isl i1 ON i1.rank = c.rank AND i1.s <= c.start_ns "
            f"ASOF LEFT JOIN _isl i2 ON i2.rank = c.rank AND i2.s <= c.end_ns"
        )
