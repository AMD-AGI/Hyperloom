# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The lane's default adapter is the first one the tree holds, and what the lane knows of "the default adapter" is
what that adapter states of itself (arbor/forge_adapters: ``NAMES``, ``default_name``, ``facts``).

In this repository both adapters are there, and the default is the one for the published KernelForge, as before.
A tree cut without the second runs the first with no setting changed, and never asks for the second: the last test
lays such a tree. A tree cut without the first runs the second by default; that is held with the second adapter
(test_forge_adapter_kernel_agents.py), which such a tree carries."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from arbor import forge, forge_adapters, stages

PACKAGE = Path(forge.__file__).resolve().parent


def test_in_this_tree_the_default_is_the_present_adapter_and_the_lane_states_its_facts():
    facts = forge_adapters.facts()
    assert forge_adapters.default_name() == forge_adapters.NAMES[0] == "kernelforge"
    assert forge.ADAPTER == forge_adapters.HERE / "kernelforge.py" and facts.PROGRAM == "kernelforge"
    assert forge.ADAPTER_LEAST_MINUTES == facts.LEAST_MINUTES == 60.0
    assert forge.PROFILE_OVER_HOURS == facts.PROFILE_OVER_HOURS == 2.0
    assert forge.ADAPTER_FLAGS == ("--kb-warmstart", "--experience-kb", "--profiling")
    assert forge.ADAPTER_MARK == (facts.EXPERIMENTS, facts.MARK) == ("forge_experiments", "arbor_forge.json")


def test_the_default_is_the_first_adapter_whose_file_a_tree_holds(tmp_path):
    assert forge_adapters.default_name(tmp_path) == "kernelforge"  # none there: the first, which fails where it starts
    (tmp_path / "kernel_agents.py").write_text("")
    assert forge_adapters.default_name(tmp_path) == "kernel_agents"
    (tmp_path / "kernelforge.py").write_text("")
    assert forge_adapters.default_name(tmp_path) == "kernelforge"


def test_a_gate_s_flags_and_measures_are_asked_of_the_default_adapter():
    spec = {"stage": "S2", "gate": {"measure": "snr_db", "min": 30, "require": ["correct", "topk_identical"]}}
    assert stages.forge_driver_flags(spec) == ["topk_identical"]
    assert stages.forge_turn_measure({"stage": "S3", "gate": {"measure": "gap_share", "min": 0.5}}) == "gap_share"
    assert stages.forge_turn_measure({"stage": "S3", "gate": {"measure": "saved_pct", "min": 12}}) is None


#: What the lane says of its default adapter in a tree, and which adapters' modules that reading imported.
WHAT_THE_LANE_SAYS = r"""
import json, sys
from arbor import forge, stages

profiled = {"forge": {"command": forge.DEFAULT_COMMAND + " --profiling", "minutes": 60}}
forge.quiet = lambda container, argv, workdir=None: 1          # the program does not import: what does the lane say
print(json.dumps({
    "adapter": forge.ADAPTER.name,
    "least": forge.ADAPTER_LEAST_MINUTES,
    "floor": forge.PROFILE_OVER_HOURS,
    "flags": list(forge.ADAPTER_FLAGS),
    "mark": list(forge.ADAPTER_MARK),
    "least_profiled": forge.least_minutes(profiled),
    "refusals": forge.refusals(profiled),
    "unusable": forge.usable({}),
    "driver_flags": stages.forge_driver_flags({"stage": "S2", "gate": {"require": ["correct", "topk_identical"]}}),
    "turn_measure": stages.forge_turn_measure({"stage": "S3", "gate": {"measure": "gap_share", "min": 0.5}}),
    "imported": sorted(name.rsplit(".", 1)[1] for name in sys.modules if name.startswith("arbor.forge_adapters.")),
}))
"""


def said_in_a_tree_without(adapter: str, tmp_path: Path) -> dict:
    """What the lane says in a copy of this package laid without one adapter's file (a copy that is itself without
    it gives the same tree)."""
    shutil.copytree(PACKAGE, tmp_path / "arbor", ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (tmp_path / "arbor" / "forge_adapters" / f"{adapter}.py").unlink(missing_ok=True)
    done = subprocess.run(
        [sys.executable, "-c", WHAT_THE_LANE_SAYS],
        cwd=tmp_path,
        env={"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_tree_without_the_second_adapter_runs_the_first_and_never_asks_for_the_second(tmp_path):
    said = said_in_a_tree_without("kernel_agents", tmp_path)
    assert said["adapter"] == "kernelforge.py" and said["least"] == 60.0 and said["floor"] == 2.0
    assert said["flags"] == ["--kb-warmstart", "--experience-kb", "--profiling"]
    assert said["mark"] == ["forge_experiments", "arbor_forge.json"]
    assert said["driver_flags"] == ["topk_identical"] and said["turn_measure"] == "gap_share"
    assert said["imported"] == ["kernelforge"], "the lane reads the default adapter's facts and no other's"
