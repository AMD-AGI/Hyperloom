# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Pack loading, config loading, validation.

Pack = contract (shared across campaigns of one type).
Config = instantiation (one model, one env, one campaign).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path


from arbor import component

#: The folder of a pack that holds its knowledge.
_KNOWLEDGE = "knowledge"
#: What a component section of the wrong shape is reported as.
_COMPONENT_SHAPE = "component.shape"

VALID_OBJECTIVE_KINDS = {"maximize_perf", "find_witness"}
VALID_WORKLOAD_KINDS = {"serving", "kernel", "repro", "document"}
# tools/: helper scripts the pack's `tools:` names (the agentx pack's KV-trace tools); not pinned, not served.
ALLOWED_PACK_DIRS = {_KNOWLEDGE, "validator", "eval", "tools"}

# A pack's results/ is refused unless the user opts in (`arbor run --allow-pack-results`):
# some contributed packs keep their results there.
PACK_RESULTS_DIR = "results"
PACK_RESULTS_FLAG = "--allow-pack-results"
PACK_RESULTS_CONCERNS = (
    "a pack is the contract every campaign of its kind shares, so results kept in it reach every "
    "campaign that uses the pack, where an agent may read another model's, node's or image's "
    "numbers as evidence about its own; they also grow the pack and its repository"
)

# Skills every campaign agent gets unless its pack lists them in
# `opt-out-skills:` (names under <arbor_root>/.claude/skills/). Empty:
# campaigns run as before until a skill is added here.
DEFAULT_ON_SKILLS: tuple[str, ...] = ()


@dataclass
class Pack:
    name: str
    description: str
    objective: dict
    validator: dict
    workload: dict
    constraints: list[str]
    knowledge_dir: Path
    pack_dir: Path
    # Optional pace-threshold overrides (arbor.state.Policy field names).
    # Absent from older packs, which is why it
    # defaults rather than being required.
    policy: dict | None = None
    # Skills the campaign agent may use, by name: <arbor_root>/.claude/skills/<name>/.
    # The agent gets DEFAULT_ON_SKILLS minus `opt-out-skills:`, plus `skills:`
    # (agent_skills). Listing "profiler" makes every profile go through that
    # skill (render.py states the precedence); a pack without it profiles its
    # own way. With nothing declared and no default-on skills, the agent runs
    # as it did before packs declared skills.
    skills: list[str] | None = None
    opt_out_skills: list[str] | None = None
    # The skills the pack loads, {load: [...]}, each placed by its own metadata (arbor/lifecycle/__init__.py).
    # None when the pack does not declare it, as every older pack.
    lifecycle: dict | None = None
    # v0.9.2's keys, read only to refuse them: families now resolve by a skill's name, and a
    # trigger skill names its events in its metadata.
    plugins: list[str] | None = None
    triggers: dict | None = None
    # pack.yaml has a key YAML read as true: an `on:` meant as `triggers:`.
    on_key: bool = False
    # What changes under a host (component mode): its `lifecycle.load` replaces the pack's
    # (arbor/lifecycle/__init__.py loaded).
    component: dict | None = None
    # Pre-built code knowledge graphs (graphify): {name: path_to_graph.json}.
    # The harness keeps these current with `graphify update` after each commit.
    graphs: dict | None = None
    # A set map waits for a profile of the served config (arbor/profile_gate.py) unless the pack opts out:
    # `profile_before_map: false`, with `profile_before_map_reason` saying why it cannot profile.
    profile_before_map: bool | None = None
    profile_before_map_reason: str = ""
    # A pack that extends another (`extends: <base>`, arbor/pack/schema.py resolve): the base's name and directory,
    # and the pack as resolved, its own pack.yaml merged over the base's. Empty for a pack that extends nothing.
    base: str = ""
    base_dir: Path | None = None
    manifest: dict | None = None

    @property
    def dirs(self) -> list[Path]:
        """Where the pack's files are, in the order they are looked for: its own directory, then its base's."""
        return [self.pack_dir, *([self.base_dir] if self.base_dir else [])]

    def find(self, rel: str) -> Path | None:
        """A file or directory of the pack by its path in it: its own, else its base's; None when neither has it."""
        return next((d / rel for d in self.dirs if (d / rel).exists()), None)

    def files(self, sub: str, pattern: str = "*") -> list[Path]:
        """The files matching ``pattern`` in the pack's directory ``sub``, by name: its own, and those of its base's
        it does not replace."""
        found: dict[str, Path] = {}
        for d in self.dirs:
            for path in sorted((d / sub).glob(pattern)) if (d / sub).is_dir() else []:
                found.setdefault(path.name, path)
        return [found[name] for name in sorted(found)]


def pack_files(pack, sub: str, pattern: str = "*") -> list[Path]:
    """``Pack.files``, for any object that stands for a pack: one with only a directory has its own files."""
    if hasattr(pack, "files"):
        return pack.files(sub, pattern)
    root = (
        Path(getattr(pack, "knowledge_dir", None) or Path(pack.pack_dir) / sub)
        if sub == _KNOWLEDGE
        else Path(pack.pack_dir) / sub
    )
    return sorted(root.glob(pattern)) if root.is_dir() else []


def pack_dirs(pack) -> list[Path]:
    """The directories a pack's files are in: its own and, when it extends one, its base's."""
    return list(pack.dirs) if hasattr(pack, "dirs") else [Path(pack.pack_dir)]


#: The config keys that name a script of the pack by its path in the campaign's container.
SCRIPT_KEYS = ("bench_script", "correctness_script", "baseline_script")


def resolve_scripts(pack, config: dict) -> dict[str, str]:
    """A config may name a pack's script under the pack's own directory whoever holds it. For a pack that extends
    another, a path under the pack's directory to a file only its base holds is turned to the base's, in ``config``;
    what was turned is returned, key to the path as the config wrote it."""
    from pathlib import PurePosixPath

    base_dir = getattr(pack, "base_dir", None)
    turned: dict[str, str] = {}
    if not base_dir:
        return turned
    name = Path(pack.pack_dir).name
    for key in SCRIPT_KEYS:
        value = config.get(key)
        if not isinstance(value, str) or name not in PurePosixPath(value).parts:
            continue
        parts = list(PurePosixPath(value).parts)
        at = len(parts) - 1 - parts[::-1].index(name)
        rel = PurePosixPath(*parts[at + 1 :]) if parts[at + 1 :] else None
        if rel and not (Path(pack.pack_dir) / rel).exists() and (Path(base_dir) / rel).exists():
            parts[at] = Path(base_dir).name
            turned[key], config[key] = value, str(PurePosixPath(*parts))
    return turned


def protected_paths(pack, bench_script: str) -> list[str]:
    """The pack's protected paths as the campaign's container sees them, from where its bench script is there (a
    pack's directory is two above its bench script).

    A pack that extends another has its files in two directories, side by side: each protected path is pinned in
    the pack's own directory when the pack holds it there, and in its base's when the base does. One neither holds
    is pinned in the directory of the bench script, where its absence is reported as it is for any pack."""
    from pathlib import PurePosixPath

    protected = list(pack.validator.get("protected", []))
    root = PurePosixPath(bench_script).parent.parent
    base_dir = getattr(pack, "base_dir", None)
    if not base_dir:
        return [f"{root}/{p}" for p in protected]
    paths: list[str] = []
    for p in protected:
        held = [d for d in (Path(pack.pack_dir), Path(base_dir)) if (d / p).exists()]
        paths += [f"{root.parent / d.name}/{p}" for d in held] or [f"{root}/{p}"]
    return paths


@dataclass
class Campaign:
    pack: Pack
    config: dict
    identity: str
    goal: str
    space: dict
    session_root: Path
    # "standalone" (Arbor owns the node, its container and its clock) or "component"
    # (a host owns them: arbor/component.py, docs/component-mode.md). Read once here;
    # the driver records it in session.json and refuses a config that changes it.
    mode: str = "standalone"
    # Why the asked objective (arbor/objective.py) could not be read; the start refuses it. "" otherwise.
    objective_error: str = ""
    # The config file this campaign was loaded from: relative paths in the config (prompt_profile) resolve against
    # its directory (arbor/policy/prompts.py). "" for a campaign built in memory.
    config_path: str = ""


def load_pack(pack_dir: str | Path) -> Pack:
    """The pack at ``pack_dir`` as resolved: one that extends another is its own pack.yaml merged over its base's
    (arbor/pack/schema.py ``resolve``). An extension that cannot be used raises ValueError, saying why."""
    from arbor.pack import schema

    pack_dir = Path(pack_dir)
    resolved = schema.resolve(pack_dir)
    unusable = [f.message for f in resolved.findings if f.type == schema.UNREADABLE]
    if unusable:
        raise ValueError("; ".join(unusable))
    manifest = resolved.doc
    return Pack(
        name=manifest["name"],
        description=manifest.get("description", ""),
        objective=manifest["objective"],
        validator=manifest["validator"],
        workload=manifest["workload"],
        constraints=manifest.get("constraints", []),
        knowledge_dir=pack_dir / _KNOWLEDGE,
        pack_dir=pack_dir,
        policy=manifest.get("policy") or None,
        skills=manifest.get("skills"),
        opt_out_skills=manifest.get("opt-out-skills"),
        plugins=manifest.get("plugins"),
        lifecycle=manifest.get("lifecycle"),
        triggers=manifest.get("triggers"),
        on_key=True in manifest,
        component=manifest.get("component"),
        graphs=manifest.get("graphs"),
        profile_before_map=manifest.get("profile_before_map"),
        profile_before_map_reason=str(manifest.get("profile_before_map_reason") or ""),
        base=resolved.base,
        base_dir=resolved.base_dir,
        manifest=manifest,
    )


def agent_skills(pack: Pack, default_on: tuple[str, ...] | None = None) -> list[str] | None:
    """The skills a campaign agent may invoke: default-on minus opt-outs, plus opt-ins.

    None only when the pack declares neither field and nothing is default-on:
    the agent's SDK options then stay as they were before packs listed skills.
    Otherwise a list, possibly empty, which is the whole set: a pack that opts
    out of a skill must not get it back through the SDK's own default.
    """
    if default_on is None:
        default_on = DEFAULT_ON_SKILLS
    opt_in = getattr(pack, "skills", None)
    opt_out = getattr(pack, "opt_out_skills", None)
    if opt_in is None and opt_out is None and not default_on:
        return None
    opted_out = set(opt_out or [])
    names: list[str] = []
    for name in [*(s for s in default_on if s not in opted_out), *(opt_in or [])]:
        if name not in names:
            names.append(name)
    return names


def load_campaign(config_path: str | Path, arbor_root: str | Path) -> Campaign:
    config_path = Path(config_path)
    arbor_root = Path(arbor_root)
    config = json.loads(config_path.read_text())
    # `"time_budget_minutes": "none"`: no time budget, said in so many words (the launcher asks for it where a
    # config gives no number, and writes it as the host's `"deadline": "none"`). Read here as no budget, so the
    # same config runs under `arbor run`.
    budget = config.get("time_budget_minutes") if isinstance(config, dict) else None
    if isinstance(budget, str) and budget.strip().lower() == component.NO_DEADLINE:
        config["time_budget_minutes"] = None
    if component.host_gates(config):
        # A host that gates every KEEP decides what a component runs on, so the user's own ~/.arbor/settings.env is
        # taken back before anything reads it (arbor/__init__.py); the first load does it, and says what it
        # dropped. Where the campaign owns its KEEPs (a launcher driving a person's own campaign) it applies.
        from arbor import forget_user_settings

        dropped = forget_user_settings()
        if dropped:
            print(
                f"[arbor] Component mode: not using {', '.join(dropped)} from the user's ~/.arbor/settings.env; "
                "the host's environment and config decide",
                file=sys.stderr,
            )
    pack = load_pack(arbor_root / "packs" / config["pack"])
    resolve_scripts(pack, config)
    # --opt-objective, or the config's opt_objective (arbor/objective.py): another metric in place of the pack's, for
    # every load, so the program, the bench, the gate and the bars agree. One Arbor cannot read is refused at the start.
    from arbor import objective as _objective

    objective_error = ""
    text = _objective.asked(config)
    if text:
        try:
            pack.objective = _objective.apply(pack.objective, text)
        except ValueError as exc:
            objective_error = str(exc)
    # A bar the session measured on its node (arbor/measure/noise.py), for every load, like the objective above.
    from arbor.measure import noise as _noise

    _noise.apply(pack.objective, config)
    return Campaign(
        pack=pack,
        config=config,
        identity=config.get("identity", ""),
        goal=config.get("goal", ""),
        space=config.get("space", {}),
        session_root=Path(os.path.expandvars(os.path.expanduser(config.get("session_root", "")))),
        mode=component.mode_of(config),
        objective_error=objective_error,
        config_path=str(config_path.resolve()),
    )


def _skill_names_ok(value) -> bool:
    return isinstance(value, list) and all(isinstance(s, str) and s and s.strip() == s for s in value)


def _file_problems(pack: Pack) -> list[tuple[str, str]]:
    """The folders and the scripts a pack must have. A pack that extends another finds its files in itself first,
    then in its base (Pack.dirs)."""
    problems: list[tuple[str, str]] = []
    dirs = pack_dirs(pack)
    if not any((d / _KNOWLEDGE).is_dir() for d in dirs):
        problems.append(("knowledge.dir", "knowledge/ directory missing"))

    if not any((d / "validator").is_dir() for d in dirs):
        problems.append(("validator.dir", "validator/ directory missing"))

    bench = pack.validator.get("bench", "")
    if bench and not any((d / bench).exists() for d in dirs):
        problems.append(("validator.bench", f"bench script not found: {bench}"))

    correctness = pack.validator.get("correctness", "")
    if correctness and not any((d / correctness).exists() for d in dirs):
        problems.append(("validator.correctness", f"correctness script not found: {correctness}"))
    return problems


def _objective_problems(pack: Pack) -> list[tuple[str, str]]:
    """What the pack optimizes, and the kind of workload it is."""
    problems: list[tuple[str, str]] = []
    kind = pack.objective.get("kind", "")
    if kind not in VALID_OBJECTIVE_KINDS:
        problems.append(("objective.kind", f"unknown objective.kind: {kind!r}"))

    if not pack.objective.get("metric"):
        problems.append(("objective.metric", "objective.metric missing or empty"))

    if not pack.objective.get("direction"):
        problems.append(("objective.direction", "objective.direction missing or empty"))

    wk = pack.workload.get("kind", "")
    if wk not in VALID_WORKLOAD_KINDS:
        problems.append(("workload.kind", f"unknown workload.kind: {wk!r}"))
    return problems


def _dir_problems(pack: Pack, allow_results: bool) -> list[tuple[str, str]]:
    """The directories in the pack that Arbor does not know, and a results/ that was not allowed."""
    problems: list[tuple[str, str]] = []
    for entry in pack.pack_dir.iterdir():
        if entry.name in ("pack.yaml",):
            continue
        if entry.is_dir() and entry.name == PACK_RESULTS_DIR:
            if not allow_results:
                problems.append(
                    (
                        "dir.results",
                        f"{PACK_RESULTS_DIR}/ inside the pack is refused by default: "
                        f"{PACK_RESULTS_CONCERNS}. Keep results in the session or a results repository; "
                        f"to keep this pack's {PACK_RESULTS_DIR}/ anyway, pass {PACK_RESULTS_FLAG} to "
                        f"`arbor run`",
                    )
                )
        elif entry.is_dir() and entry.name not in ALLOWED_PACK_DIRS:
            problems.append(("dir.unknown", f"unrecognized directory: {entry.name}/"))
    return problems


def _skill_problems(pack: Pack, default_on: tuple[str, ...]) -> list[tuple[str, str]]:
    """The skills a pack names for every chapter: lists of the wrong shape, an opt-out that opts out of nothing, and
    skills that are not there."""
    skill_problems: list[tuple[str, str]] = []
    if pack.skills is not None and not _skill_names_ok(pack.skills):
        skill_problems.append(("skills.shape", f"skills must be a list of skill names: {pack.skills!r}"))
    if pack.opt_out_skills is not None and not _skill_names_ok(pack.opt_out_skills):
        skill_problems.append(
            ("skills.shape", f"opt-out-skills must be a list of skill names: {pack.opt_out_skills!r}")
        )
    if skill_problems:
        return skill_problems
    # Opting out of a skill that is not default-on is a typo or a stale pack.
    for name in pack.opt_out_skills or []:
        if name not in default_on:
            skill_problems.append(
                ("skills.opt_out", f"opt-out-skills: {name} is not default-on (default-on: {list(default_on)})")
            )
        if name in (pack.skills or []):
            skill_problems.append(("skills.opt_out", f"skill {name} is in both skills and opt-out-skills"))
    # Packs live in <arbor_root>/packs/<name> (load_campaign).
    skills_dir = pack.pack_dir.parent.parent / ".claude" / "skills"
    for name in agent_skills(pack, default_on) or []:
        if not (skills_dir / name / "SKILL.md").is_file():
            skill_problems.append(("skills.missing", f"skill not found: {name} (no .claude/skills/{name}/SKILL.md)"))
    return skill_problems


def _profile_problems(pack: Pack) -> list[tuple[str, str]]:
    """``profile_before_map`` of another kind than true or false, or false with no reason."""
    if pack.profile_before_map is not None and not isinstance(pack.profile_before_map, bool):
        return [("profile_before_map", f"profile_before_map is {pack.profile_before_map!r}: true or false")]
    if pack.profile_before_map is False and not pack.profile_before_map_reason.strip():
        return [
            (
                "profile_before_map",
                "profile_before_map: false needs profile_before_map_reason, saying why the pack maps "
                "without a profile (arbor/profile_gate.py)",
            )
        ]
    return []


def pack_problems(
    pack: Pack, default_on: tuple[str, ...] | None = None, allow_results: bool = False
) -> list[tuple[str, str]]:
    """What is wrong with the pack: each problem as (the kind of finding it is, what it says). The kinds are
    ``arbor/pack/schema.py``'s ``KINDS``, which says what each means and what a start answers.
    ``allow_results``: a results/ directory is accepted (the user passed --allow-pack-results); without it, it is
    refused with why and how to opt in."""
    if default_on is None:
        default_on = DEFAULT_ON_SKILLS
    problems = _file_problems(pack)
    problems += _objective_problems(pack)
    problems += _dir_problems(pack, allow_results)
    problems += _skill_problems(pack, default_on)
    problems.extend(lifecycle_problems(pack))
    problems += _profile_problems(pack)
    return problems


def validate_pack(pack: Pack, default_on: tuple[str, ...] | None = None, allow_results: bool = False) -> list[str]:
    """The pack's errors, in words (``pack_problems`` names the kind of each)."""
    return [message for _kind, message in pack_problems(pack, default_on, allow_results)]


def _retired_problems(pack: Pack) -> list[tuple[str, str]]:
    """The keys the lifecycle section replaced, and a pack that gives its skills both ways."""
    problems: list[tuple[str, str]] = []
    if pack.on_key:
        problems.append(
            (
                "retired.on",
                "pack.yaml has an `on:` key, which YAML reads as true; a trigger skill names its events in "
                "its own metadata (metadata.arbor.triggers)",
            )
        )
    if pack.plugins is not None:
        problems.append(
            (
                "retired.plugins",
                "plugins: is gone: load a family's skills by name in lifecycle.load (dossier:discover); "
                "Arbor finds their family under .claude/skills/",
            )
        )
    if pack.triggers is not None:
        problems.append(
            (
                "retired.triggers",
                "triggers: is gone: a trigger skill names its events in its metadata "
                "(metadata.arbor.triggers); load it in lifecycle.load",
            )
        )
    if pack.lifecycle is not None and (pack.skills is not None or pack.opt_out_skills is not None):
        problems.append(
            (
                "lifecycle.both",
                "a pack gives its agent's skills with skills: (every chapter) or lifecycle: (loaded, and "
                "placed by their metadata), not both",
            )
        )
    return problems


def lifecycle_problems(pack: Pack) -> list[tuple[str, str]]:
    """What is wrong with the skills the pack loads (arbor/lifecycle/__init__.py), each as (kind, what it says): the section's
    shape, the keys it replaced, and skills that are not there, are for developing Arbor, or cannot be placed by their
    metadata. A loaded skill's own errors (arbor/skillcheck.py) count as the pack's."""
    from arbor import lifecycle, skillcheck

    problems = _retired_problems(pack)
    shape = [("lifecycle.shape", error) for error in lifecycle.errors(pack.lifecycle)] + _component_problems(pack)
    if shape or pack.lifecycle is None:
        return [*problems, *shape]
    root = pack.pack_dir.parent.parent  # packs live in <arbor_root>/packs/<name>
    found = skillcheck.find(root)
    lists = [pack.lifecycle[lifecycle.LOAD]]
    hosted = (pack.component or {}).get("lifecycle")
    if hosted:
        lists.append(hosted[lifecycle.LOAD])
    for names in lists:
        _plan, placed = lifecycle.place(names, found)
        problems += [
            (
                "lifecycle.skill",
                f"{problem} (no {skillcheck.resolve(root, problem.split()[-1]).relative_to(root).as_posix()})"
                if problem.startswith("skill not found: ")
                else problem,
            )
            for problem in placed
        ]
        for name in names:
            if name in found:
                problems += [("lifecycle.skill", problem) for problem in skillcheck.skill_problems(found[name])[0]]
    once: dict[str, str] = {}
    for kind, message in problems:
        once.setdefault(message, kind)
    return [(kind, message) for message, kind in once.items()]


def lifecycle_errors(pack: Pack) -> list[str]:
    """``lifecycle_problems``, in words."""
    return [message for _kind, message in lifecycle_problems(pack)]


def _component_problems(pack: Pack) -> list[tuple[str, str]]:
    """What is wrong with the pack's ``component:`` section, which Arbor reads only under a host."""
    from arbor import lifecycle

    section = pack.component
    if section is None:
        return []
    if not isinstance(section, dict):
        return [(_COMPONENT_SHAPE, f"component must be a mapping: {section!r}")]
    problems = [
        (
            "component.unknown",
            f"component.{key} is not built yet; Arbor reads only {', '.join(lifecycle.COMPONENT_KEYS)}",
        )
        for key in section
        if key not in lifecycle.COMPONENT_KEYS
    ]
    if "lifecycle" in section:
        if pack.lifecycle is None:
            problems.append(
                (_COMPONENT_SHAPE, "component.lifecycle replaces lifecycle.load, which the pack does not declare")
            )
        else:
            problems += [(_COMPONENT_SHAPE, f"component.{error}") for error in lifecycle.errors(section["lifecycle"])]
    return problems


def _component_errors(pack: Pack) -> list[str]:
    return [message for _kind, message in _component_problems(pack)]


def validate_campaign(campaign: Campaign, allow_results: bool = False) -> list[str]:
    """The pack's errors and the config's (``config_problems``), in words."""
    return validate_pack(campaign.pack, allow_results=allow_results) + config_problems(campaign)


def config_problems(campaign: Campaign) -> list[str]:
    """What is wrong with the campaign's config for a host's start: the keys it needs, the mode and its block."""
    errors: list[str] = []

    if not campaign.config.get("pack"):
        errors.append("config missing 'pack' field")

    if not campaign.config.get("docker_container"):
        errors.append("config missing 'docker_container'")

    if not campaign.config.get("workspace_root"):
        errors.append("config missing 'workspace_root'")

    if not campaign.config.get("bench_script"):
        errors.append("config missing 'bench_script'")

    if not campaign.config.get("correctness_script"):
        errors.append("config missing 'correctness_script'")

    # The mode and its component block (arbor/component.py). The driver refuses to
    # start on these, and on a component config's other refusals, with exit 2.
    errors.extend(component.config_errors(campaign.config))
    # A launcher's knowledge packages (the config's knowledge.packages): a malformed one, or one that is not there.
    from arbor.knowledge import registry as _knowledge

    errors.extend(_knowledge.config_errors(campaign.config))
    from arbor.measure import noise as _noise

    errors.extend(_noise.errors(campaign))
    # The switch that turns every owed skill off for a run (arbor/lifecycle/owed.py): false is its only value.
    from arbor.lifecycle import owed as _owed

    errors.extend(_owed.config_errors(campaign.config))
    # The two checks on every KEEP of a host's run (arbor/component.py ``keep_checks``): false, or an object.
    errors.extend(component.keep_checks_errors(campaign.config))
    # An editable package's `sources` (arbor/execute/builds.py): a list of path patterns, or the check that reads
    # it would take a string letter by letter.
    from arbor.execute import builds as _builds

    errors.extend(_builds.config_errors(campaign.config))
    # A kernel lane's forge (arbor/forge.py): the policy's `kernel_forge`, and the config's `forge` block.
    from arbor import forge as _forge

    errors.extend(_forge.refusals(campaign.config, getattr(campaign.pack, "policy", None)))
    if campaign.objective_error:
        errors.append(campaign.objective_error)

    return errors
