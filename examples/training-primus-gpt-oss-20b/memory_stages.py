# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Primus's simulated memory projection of a pipelined layout, as the first rank of every stage it names, in one
process: run as ``python3 memory_stages.py <ranks> projection memory --config ... --memory-mode simulate ...`` from
the Primus checkout, ``<ranks>`` comma-separated.

Primus projects one rank (``RANK``, by default 0: the first stage). A pipeline's stages hold different layers and keep
different numbers of micro-batches in flight, and the one that runs out of memory is seldom the first: Inkling Large's
16-stage target projects 113 GB on its first stage and 312 GB on its last. This prints one line per stage and then
Primus's own summary for the fullest, the lines the memory gate reads.
"""

import os
import runpy
import sys

from primus.core.projection.memory_projection import simulate

GIB = 1024**3


def main() -> None:
    ranks = [int(rank) for rank in sys.argv[1].split(",")]
    project = simulate.project_from_config

    def every_stage(primus_config, *, rank=None, verbose=True, pipeline_schedule_algorithm=None):
        stages = []
        for first in ranks:
            # The model's profilers place their layers by the RANK they are built under, not by ``rank``.
            os.environ["RANK"] = str(first)
            stages.append(
                project(
                    primus_config, rank=first, verbose=False, pipeline_schedule_algorithm=pipeline_schedule_algorithm
                )
            )
        for stage in stages:
            print(f"[stage of rank {stage['rank']}] total {stage['total_bytes'] / GIB:.4f} GB")
        fullest = max(stages, key=lambda stage: stage["total_bytes"])
        os.environ["RANK"] = str(fullest["rank"])
        return project(
            primus_config, rank=fullest["rank"], verbose=True, pipeline_schedule_algorithm=pipeline_schedule_algorithm
        )

    simulate.project_from_config = every_stage
    sys.argv = ["primus/cli/main.py", *sys.argv[2:]]
    runpy.run_path("primus/cli/main.py", run_name="__main__")


if __name__ == "__main__":
    main()
