# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The campaign spec a hosted run is given, validated field by field.

The contract is ``contracts/campaign_spec.v1.schema.json``.  This module does not use a JSON Schema library at run
time; :data:`FIELDS` is the same contract as a table, and a test holds the two together.  Unknown fields are ignored
(a reader of one major version accepts what a later minor version adds).  The scalar fields of ``multibranch`` are
typed here too; what one of them requires of another (``multibranch.workload`` and the fields only one workload takes)
and its list of autonomous agents are the session command's to check (:mod:`hyperloom.scheduling.hosted_run`).
``flow`` may be left out for ``multibranch``, the default.  Flow ``conc_sweep``
sweeps the closed multi-branch session ``conc_sweep.session_dir`` names and optimizes nothing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from hyperloom.common.agentx_objective import AgentXObjective

SCHEMA = "hyperloom.campaign-spec/v1"
FLOW = "flow"
FLOW_MULTIBRANCH = "multibranch"
#: Sweep a closed multi-branch session over its concurrencies; ``conc_sweep.session_dir`` names it.
FLOW_CONC_SWEEP = "conc_sweep"
MULTIBRANCH_SECTION = "multibranch"
#: Where a run measures: this machine's cards, or the sandboxes of a grant handed to it.
MEASUREMENT_LOCAL = "local"
MEASUREMENT_HOSTED = "hosted"
#: The profile whose application container has cards of its own, the only one a run measures locally on.
PROFILE_WITH_CARDS = "hosted-gpu"
DEFAULT_MAX_PARALLEL_TESTS = 8
#: The numbers in ``multibranch`` the session's cards are declared to run at, and its power budget; ``run`` checks
#: each one's range.
POWER_NUMBERS = ("gpu_power_cap_w", "gpu_sclk_max_mhz", "node_power_limit_w", "max_power_w", "max_per_gpu_power_w")
#: The names in ``multibranch`` the session's cards are declared to run at; ``run`` checks each one.
CARD_SETTING_NAMES = ("gpu_perf_level", "node_power_management", "compute_partition_mode")


class CampaignError(ValueError):
    """The spec is refused.  ``problems`` holds every reason found, each naming its field."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("campaign spec refused: " + "; ".join(problems))


class Kind(str, Enum):
    """What a field's value must be."""

    STR = "non-empty string"
    TEXT = "string"
    INT = "integer"
    NUM = "number"
    BOOL = "boolean"
    STR_MAP = "object of strings"
    ENUM = "one of a fixed set"
    INT_LIST = "non-empty list of positive integers"


@dataclass(frozen=True)
class Field:
    """One scalar field of the spec: where it is, what it must be, and the attribute it lands on."""

    path: str  # dotted: "hardware.tp"
    attr: str
    kind: Kind
    required: bool = False
    minimum: float | None = None
    exclusive_minimum: float | None = None
    choices: tuple[Any, ...] = ()


#: The contract as a table.  Section-level requirements follow from the ``required`` flags below.
FIELDS: tuple[Field, ...] = (
    Field("name", "name", Kind.TEXT),
    Field(FLOW, FLOW, Kind.ENUM, choices=(FLOW_MULTIBRANCH, FLOW_CONC_SWEEP)),
    Field("model.path", "model_path", Kind.STR, required=True),
    Field("framework.name", "framework_name", Kind.STR, required=True),
    Field("framework.image", "framework_image", Kind.STR, required=True),
    Field("hardware.gpu_type", "gpu_type", Kind.STR, required=True),
    Field("hardware.tp", "tp", Kind.INT, required=True, minimum=1),
    Field("hardware.ep", "ep", Kind.INT, minimum=1),
    Field("hardware.nodes", "nodes", Kind.ENUM, choices=(1,)),
    Field("workload.conc", "conc", Kind.INT, minimum=1),
    Field("workload.isl", "isl", Kind.INT, minimum=1),
    Field("workload.osl", "osl", Kind.INT, minimum=1),
    Field("workload.precision", "precision", Kind.STR),
    Field("budget.max_hours", "max_hours", Kind.NUM, required=True, exclusive_minimum=0),
    Field("budget.max_gpu_hours", "max_gpu_hours", Kind.NUM, minimum=0),
    Field("budget.max_llm_usd", "max_llm_usd", Kind.NUM, minimum=0),
    Field("launch.server_args", "server_args", Kind.TEXT),
    Field("launch.extra_env", "extra_env", Kind.STR_MAP),
    Field("options.source_changes", "source_changes", Kind.BOOL),
    Field("options.eval", "eval", Kind.ENUM, choices=(True,)),
    Field("placement.profile", "profile", Kind.ENUM, required=True, choices=(PROFILE_WITH_CARDS, "hosted-cpu")),
    Field("placement.measurement", "measurement", Kind.ENUM, choices=(MEASUREMENT_LOCAL, MEASUREMENT_HOSTED)),
    Field("placement.max_parallel_tests", "max_parallel_tests", Kind.INT, minimum=1),
    Field("source.repo", "source_repo", Kind.STR),
    Field("source.sha", "source_sha", Kind.STR),
    Field("source.kind", "source_kind", Kind.ENUM, choices=("user", "ci")),
    Field("source.task_id", "source_task_id", Kind.TEXT),
    Field("conc_sweep.session_dir", "sweep_session_dir", Kind.STR),
    Field("conc_sweep.concs", "sweep_concs", Kind.INT_LIST),
    Field("conc_sweep.parallel", "sweep_parallel", Kind.INT, minimum=1),
    Field("multibranch.workload", "workload", Kind.STR),
    Field("multibranch.inferencex_commit", "inferencex_commit", Kind.TEXT),
    Field("multibranch.reference_script", "reference_script", Kind.STR),
    Field("multibranch.max_branches", "max_branches", Kind.INT, minimum=1),
    Field("multibranch.dev_leases", "dev_leases", Kind.INT, minimum=0),
    Field("multibranch.agentx_duration_sec", "agentx_duration_sec", Kind.INT, minimum=1),
    Field(
        "multibranch.agentx_objective",
        "agentx_objective",
        Kind.ENUM,
        choices=tuple(objective.value for objective in AgentXObjective),
    ),
    Field("multibranch.xdit_model_name", "xdit_model_name", Kind.STR),
    Field("multibranch.boot_budget_sec", "boot_budget_sec", Kind.INT, minimum=1),
    Field("multibranch.conc_sweep", "conc_sweep", Kind.BOOL),
    Field("multibranch.conc_sweep_concs", "conc_sweep_concs", Kind.INT_LIST),
    Field("multibranch.conc_sweep_parallel", "conc_sweep_parallel", Kind.INT, minimum=1),
    Field("multibranch.allow_shared_npm_node", "allow_shared_npm_node", Kind.BOOL),
    *(Field(f"multibranch.{name}", name, Kind.NUM) for name in POWER_NUMBERS),
    *(Field(f"multibranch.{name}", name, Kind.STR) for name in CARD_SETTING_NAMES),
)

#: Sections that must be present because one of their fields is required.
REQUIRED_SECTIONS: tuple[str, ...] = tuple(dict.fromkeys(f.path.split(".")[0] for f in FIELDS if f.required))


@dataclass(frozen=True)
class CampaignSpec:
    """A validated spec.  ``None`` means the field was not given."""

    flow: str
    measurement: str
    max_parallel_tests: int
    multibranch: Any
    name: str | None
    model_path: str
    framework_name: str
    framework_image: str
    gpu_type: str
    tp: int
    max_hours: float
    profile: str
    ep: int | None = None
    conc: int | None = None
    isl: int | None = None
    osl: int | None = None
    precision: str | None = None
    max_gpu_hours: float | None = None
    max_llm_usd: float | None = None
    server_args: str | None = None
    extra_env: Mapping[str, str] | None = None
    source_changes: bool | None = None
    eval: bool | None = None
    source_repo: str | None = None
    source_sha: str | None = None
    source_kind: str | None = None
    source_task_id: str | None = None
    sweep_session_dir: str | None = None
    sweep_concs: tuple[int, ...] | None = None
    sweep_parallel: int | None = None
    workload: str | None = None
    inferencex_commit: str | None = None
    reference_script: str | None = None
    max_branches: int | None = None
    dev_leases: int | None = None
    agentx_duration_sec: int | None = None
    agentx_objective: str | None = None
    xdit_model_name: str | None = None
    boot_budget_sec: int | None = None
    conc_sweep: bool | None = None
    conc_sweep_concs: tuple[int, ...] | None = None
    conc_sweep_parallel: int | None = None
    allow_shared_npm_node: bool | None = None
    gpu_power_cap_w: float | None = None
    gpu_sclk_max_mhz: float | None = None
    node_power_limit_w: float | None = None
    max_power_w: float | None = None
    max_per_gpu_power_w: float | None = None
    gpu_perf_level: str | None = None
    node_power_management: str | None = None
    compute_partition_mode: str | None = None


def _is_num(value: object) -> bool:
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def _is_int(value: object) -> bool:
    """JSON Schema's integer: ``8`` and ``8.0`` both are."""
    if isinstance(value, int):
        return not isinstance(value, bool)
    return isinstance(value, float) and math.isfinite(value) and value.is_integer()


_DESCRIPTIONS = {
    Kind.STR: "a non-empty string",
    Kind.TEXT: "a string",
    Kind.BOOL: "true or false",
    Kind.STR_MAP: "an object of string values",
    Kind.INT_LIST: "a non-empty list of positive integers",
}


def _describe(field: Field) -> str:
    if field.kind == Kind.ENUM:
        return "one of " + ", ".join(repr(c) for c in field.choices)
    if field.kind in (Kind.INT, Kind.NUM):
        noun = "an integer" if field.kind == Kind.INT else "a number"
        if field.exclusive_minimum is not None:
            return f"{noun} > {field.exclusive_minimum:g}"
        return noun if field.minimum is None else f"{noun} >= {field.minimum:g}"
    return _DESCRIPTIONS[field.kind]


#: The kinds whose check reads the value alone, not the field's choices or bounds.
_VALUE_CHECKS: dict[Kind, Callable[[object], bool]] = {
    Kind.STR: lambda value: isinstance(value, str) and bool(value.strip()),
    Kind.TEXT: lambda value: isinstance(value, str),
    Kind.BOOL: lambda value: isinstance(value, bool),
    Kind.STR_MAP: lambda value: (
        isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in value.items())
    ),
    Kind.INT_LIST: lambda value: isinstance(value, list) and bool(value) and all(_is_int(v) and v >= 1 for v in value),
}


def _well_typed(field: Field, value: object) -> bool:
    kind = field.kind
    if kind in _VALUE_CHECKS:
        return _VALUE_CHECKS[kind](value)
    if kind == Kind.ENUM:
        return any(value == c and type(value) is type(c) for c in field.choices)
    if not (_is_int(value) if kind == Kind.INT else _is_num(value)):
        return False
    if field.minimum is not None and value < field.minimum:
        return False
    return field.exclusive_minimum is None or value > field.exclusive_minimum


_ECHOED = (Kind.INT, Kind.NUM, Kind.BOOL, Kind.ENUM)


def _got(field: Field, value: object) -> str:
    """What was found, for a field whose values are not free text: a string a submitter put in is never echoed."""
    return f", got {value!r:.40}" if field.kind in _ECHOED else ""


def _lookup(doc: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    """Whether the dotted path is present, and its value."""
    section, _, key = path.rpartition(".")
    parent: Any = doc.get(section) if section else doc
    return (key in parent, parent.get(key))


def _check_sections(doc: Mapping[str, Any], problems: list[str]) -> None:
    for section in dict.fromkeys(f.path.split(".")[0] for f in FIELDS if "." in f.path):
        if section in doc and not isinstance(doc[section], dict):
            problems.append(f"{section} must be an object")
        elif section in REQUIRED_SECTIONS and section not in doc:
            problems.append(f"{section} is required")


def _read_fields(doc: Mapping[str, Any], problems: list[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for field in FIELDS:
        section = field.path.split(".")[0]
        if "." in field.path and not isinstance(doc.get(section), dict):
            continue  # reported once by _check_sections
        present, value = _lookup(doc, field.path)
        if not present:
            if field.required:
                problems.append(f"{field.path} is required")
        elif not _well_typed(field, value):
            problems.append(f"{field.path} must be {_describe(field)}{_got(field, value)}")
        else:
            values[field.attr] = _read_value(field, value)
    return values


def _read_value(field: Field, value: Any) -> Any:
    if field.kind == Kind.INT:
        return int(value)
    if field.kind == Kind.INT_LIST:
        return tuple(sorted({int(v) for v in value}))
    return value


def _check_sweep(values: Mapping[str, Any], problems: list[str]) -> None:
    flow = values.get(FLOW, FLOW_MULTIBRANCH)
    session_dir = values.get("sweep_session_dir")
    if flow == FLOW_CONC_SWEEP and session_dir is None:
        problems.append("conc_sweep.session_dir is required for flow 'conc_sweep'")
    if session_dir is not None and not session_dir.startswith("/"):
        problems.append("conc_sweep.session_dir must be an absolute path")
    if flow != FLOW_CONC_SWEEP and any(key.startswith("sweep_") for key in values):
        problems.append(f"conc_sweep is read only for flow 'conc_sweep', got flow {flow!r}")


def _check_rules(values: Mapping[str, Any], problems: list[str]) -> None:
    _check_sweep(values, problems)
    measurement = values.get("measurement", MEASUREMENT_HOSTED)
    profile = values.get("profile")
    if measurement == MEASUREMENT_LOCAL and profile not in (None, PROFILE_WITH_CARDS):
        problems.append(
            f"placement.measurement 'local' measures on the application container's own cards:"
            f" placement.profile must be {PROFILE_WITH_CARDS!r}, got {profile!r}"
        )
    for key in values.get("extra_env") or {}:
        if not key or "=" in key:
            problems.append(f"launch.extra_env has the invalid name {key!r}")


def parse_campaign(doc: object) -> CampaignSpec:
    """Check *doc* (a parsed JSON document) and return the spec; every problem found is reported in one error."""
    if not isinstance(doc, dict):
        raise CampaignError(["the spec must be a JSON object"])
    problems: list[str] = []
    if doc.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}, got {doc.get('schema')!r}")
    _check_sections(doc, problems)
    values = _read_fields(doc, problems)
    _check_rules(values, problems)
    if problems:
        raise CampaignError(problems)
    values.pop("nodes", None)
    return CampaignSpec(
        flow=values.pop(FLOW, FLOW_MULTIBRANCH),
        measurement=values.pop("measurement", MEASUREMENT_HOSTED),
        max_parallel_tests=values.pop("max_parallel_tests", DEFAULT_MAX_PARALLEL_TESTS),
        multibranch=doc.get(MULTIBRANCH_SECTION),
        name=values.pop("name", None),
        **values,
    )
