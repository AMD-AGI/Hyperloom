# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Load a workload schema (ruppell/schemas/<name>.json, in the package) and check a run against it.

Applies to processes with engine steps: every engine step must carry every
required step field, with the declared type, and the process's context must
carry every required run field. The result names what is missing, and where.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Dict, List, Optional

SERVING = "serving"


def _shipped():
    """The schemas this ruppell ships: package data, so an installed ruppell has them as a source tree does."""
    return resources.files("ruppell") / "schemas"


def load(name: str = SERVING) -> dict:
    """A schema this ruppell ships, by name; or any schema, by a path that ends in .json."""
    if name.endswith(".json"):
        with open(name) as f:
            return json.load(f)
    return json.loads((_shipped() / f"{name}.json").read_text(encoding="utf-8"))


def _type_ok(value, t: str) -> bool:
    if t == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "str":
        return isinstance(value, str)
    if t == "list[int]":
        return isinstance(value, list) and all(isinstance(x, int) for x in value)
    if t.startswith("enum["):
        return value in t[5:-1].split(",")
    if t == "object":
        return isinstance(value, dict)
    return True


def names() -> List[str]:
    """The schemas this ruppell ships (ruppell/schemas/<name>.json), by name."""
    try:
        return sorted(p.name[:-5] for p in _shipped().iterdir() if p.name.endswith(".json"))
    except OSError:
        return []


def part(a, only: Optional[List[str]] = None) -> dict:
    """One process's side of the check (an engine.Analysis): the schema its context declares, its engine
    steps' number, and, when it has engine steps, its result against each schema this ruppell ships (or
    against ``only``). Which schema applies is the run's to say (``combine``): a process does not know what
    the others declared."""
    engine = [s for s in a.step_list if s["fields"].get("phase") == "engine"]
    out = {
        "label": a.proc.label,
        "declared": a.proc.context.get("schema"),
        "engine_steps": len(engine),
        "by_schema": {},
    }
    if not engine:
        return out
    for name in names() if only is None else only:
        try:
            schema = load(name)
        except FileNotFoundError:
            continue
        req_step = {k: v for k, v in schema["step"].items() if v.get("required")}
        req_run = {k: v for k, v in schema["run"].items() if v.get("required")}
        missing_run = [
            k for k, v in req_run.items() if k not in a.proc.context or not _type_ok(a.proc.context[k], v["type"])
        ]
        bad: Dict[str, int] = {}
        first_bad: Dict[str, int] = {}
        for s in engine:
            for k, v in req_step.items():
                if k not in s["fields"] or not _type_ok(s["fields"][k], v["type"]):
                    bad[k] = bad.get(k, 0) + 1
                    first_bad.setdefault(k, s["step"])
        out["by_schema"][name] = {
            "engine_steps": len(engine),
            "missing_or_wrong_run_fields": missing_run,
            "steps_missing_or_wrong": {k: {"steps": n, "first_step": first_bad[k]} for k, n in bad.items()},
            "ok": not missing_run and not bad,
        }
    return out


def combine(parts: List[dict], name: str = None) -> Dict:
    """The run's check from its processes' parts (``part``), in the order of the run's process directories.
    The schema is ``name``, or the one the run declared (ruppell.init(schema=...) records it in the context:
    serving for vLLM, training for the DLRMv4 adapter), or serving."""
    if name is None:
        declared = [p["declared"] for p in parts if p["declared"]]
        name = declared[0] if declared else SERVING
    try:
        schema = load(name)
    except FileNotFoundError:
        return {"schema": name, "checked": False, "reason": "schema file not found"}
    out: Dict = {"schema": f"{schema['name']} v{schema['version']}", "checked": True, "processes": {}}
    ok = True
    for p in parts:
        if not p["engine_steps"]:
            continue
        result = p["by_schema"][name]
        ok = ok and result["ok"]
        out["processes"][p["label"]] = result
    out["ok"] = ok
    out["processes_checked"] = len(out["processes"])
    return out


def validate_run(analyses, name: str = None) -> Dict:
    """analyses: engine.Analysis objects of one run, checked against ``name``, or the schema the run declared,
    or serving (``combine``)."""
    return combine([part(a, only=None if name is None else [name]) for a in analyses], name)


def required_step_fields(name: str = SERVING) -> List[str]:
    return [k for k, v in load(name)["step"].items() if v.get("required")]
