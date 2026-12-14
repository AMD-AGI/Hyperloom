# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A reading: one measured round of a session's tree, with a launch, at an operating point.

A campaign measures while it changes things. A reading measures and changes nothing: it boots a server from the
session's base launch with one of the session's launches on top, sends one round of load, and stops the server. It
is a round of ``inference_suite`` that owns its server, so it is the bench that measures a campaign, and its figures
compare with a campaign's.

What a reading is of:

- **the launch**: ``kept``, the launch the campaign ended on, or ``start``, the one it began with, and on top of
  either, flags and environment of the caller's own (a variant to read against a control);
- **the tree**: the one that goes with the launch (``first``, the tree the session began on, for ``start``;
  ``standing``, the served tree as it stands, for ``kept``), or one named: either word, or any commit of the served
  tree. A commit is checked out for the reading and put back after. In another container than the campaign's
  the served tree is as installed, and a reading of any tree but the first has the campaign's tree laid in
  before it (``jobs.lay_in``): what cannot be laid in refuses the reading. A reading of ``kept`` that names no
  tree is refused where the served tree is not the one the session's campaign last kept, as after another
  session's campaign on the same tree (``jobs.not_the_kept_tree``); ``standing`` by name takes the tree as it
  stands, whatever it is;
- **the point**: the campaign's concurrency and sequence lengths, or others given. At another concurrency the
  launch is the session's own, or, when asked (``point_launch="source"``), the one the base launch's source
  publishes for that concurrency with the session's changes on top.

A pair is two readings in one go: the start launch on the first tree, then the kept launch on the kept tree.

A series is one launch read at several concurrencies on one server: the first round boots it, each later one
finds it running, and it is stopped at the end. A point's figures are then of a server that has served the
points before it, as a sweep of a served model's are. Where a point's launch is not the one the server runs
(the source launches that concurrency another way), the server is stopped and the point boots its own.

A held reading is a series' round as a call of its own (``held_reading``): the server stays up after it, in a
folder the caller names, and the tree stays at the reading's commit. The folder records both (``held.json``,
beside the suite's record of the server), so the next reading there may be another process's, as when each
point of a sweep is a job. ``release`` stops the server and puts the tree back. A reading that finds the
server gone boots one.

An accuracy reading is another round of the same launch on the same tree: no load, and the suite's eval alone
(GSM8K), with every acceptance simulation taken out of the launch, so that the eval scores the model's own text.
The base launch's golden layer is left out, and what the launch itself sets of a simulated acceptance is removed
(``agentx.real_acceptance``); a draft stays as the launch names it.

Readings go into ``<session>/readings/``, each in a folder of its own with the round's config, the suite's run
directory and ``bench.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, agentx, bench, config, jobs, session
from hyperloom.frontdoor import launch as launches
from hyperloom.frontdoor import tree as trees

KEPT, START = "kept", "start"
FIRST, STANDING = "first", "standing"
#: Where a point at another concurrency takes its launch from: the session's own, or the base launch's source.
SESSION, SOURCE = "session", "source"
ACCURACY = "accuracy"
#: The names an eval's score may have in a round's report, in the order one is taken: Hyperloom 1.x's.
ACCURACY_METRICS = ("exact_match,strict-match", "exact_match,flexible-extract", "exact_match,none", "acc,none")
#: How long an accuracy round's eval may take, in seconds: the whole task, at the campaign's concurrency.
EVAL_SECONDS = 3600
READINGS_DIR = "readings"
# What a held server's folder records of it, beside the suite's own record of the server.
HELD_FILE = "held.json"
# The suite's word, in a round's report, for a round that found no server of its own to run on.
NO_SERVER = "reuse_not_owned"
#: How long a reading's server may take to come up, in seconds.
BOOT_SECONDS = 1800
#: What the front door puts into the server's environment for the engine pack's own bench: no part of a launch.
_BENCH_KNOBS = ("ISL", "OSL", "NUM_GPUS")
COMPLETED, NOT_MEASURED, REFUSED = 0, 1, 2


@dataclass(frozen=True)
class Reading:
    """What one reading measured. ``exit_code``: 0 measured, 1 the round did not measure, 2 refused before it ran."""

    exit_code: int
    #: Where the reading's files are; ``None`` when it was refused.
    run_dir: Path | None = None
    #: The launch and the tree it was of, and its point.
    of: dict[str, Any] = field(default_factory=dict)
    #: The round's figures under the names a campaign's bench uses; ``status`` says why when it did not measure.
    figures: dict[str, Any] = field(default_factory=dict)
    refused: tuple[str, ...] = ()

    @property
    def measured(self) -> bool:
        return self.exit_code == COMPLETED

    @property
    def output_throughput(self) -> float | None:
        """The whole server's output throughput, tokens a second; ``None`` when nothing was measured."""
        return self.figures.get("output_throughput_total") if self.measured else None

    @property
    def accuracy(self) -> float | None:
        """An accuracy reading's score; ``None`` for any other reading, and when nothing was scored."""
        return self.figures.get("accuracy") if self.measured else None

    @property
    def graded(self) -> float | None:
        """The figure the session's campaign is graded on: the output throughput, or for an AgentX session the p50
        of normalized interactivity; ``None`` when nothing was measured."""
        if not self.measured:
            return None
        if self.figures.get("workload") == agentx.AGENTX:
            return self.figures.get(agentx.GRADED_ON)
        return self.output_throughput


@dataclass(frozen=True)
class Pair:
    """Two readings in one go: the launch a campaign began with on the tree it began on, and the launch it kept on
    the tree it kept."""

    base: Reading
    candidate: Reading

    @property
    def gain_pct(self) -> float | None:
        """The candidate's graded figure over the base's, in percent (the output throughput, or an AgentX session's
        interactivity); ``None`` unless both measured."""
        before, after = self.base.graded, self.candidate.graded
        return round((after / before - 1.0) * 100.0, 3) if before and after else None


# -- a launch as layers over the base ----------------------------------------------------------------------------------


def _effective(words: Sequence[str]) -> dict[str, list[str]]:
    """Each flag's last group of ``words``: what a server that reads the last of a repeated flag ends up with."""
    return {name: group for name, group in launches.groups(words) if name}


def delta(before: Sequence[str], after: Sequence[str]) -> dict[str, list[str]]:
    """What turns the launch ``before`` into ``after``, as a layer of ``inference_suite``: the flags to take out (one
    that is gone, or whose value changed) and the words to add (one that is new, or its new value)."""
    old, new = _effective(before), _effective(after)
    remove = [name for name in old if name not in new or new[name] != old[name]]
    add = [word for name, group in new.items() if old.get(name) != group for word in group]
    return {"add": add, "remove": remove}


def env_delta(before: Mapping[str, str], after: Mapping[str, str]) -> dict[str, Any]:
    """The same for the environment: what to set and what to unset."""
    return {
        "set": {name: value for name, value in after.items() if before.get(name) != value},
        "unset": sorted(name for name in before if name not in after),
    }


def _launch_env(env: object) -> dict[str, str]:
    held = env if isinstance(env, dict) else {}
    return {str(name): str(value) for name, value in held.items() if name not in _BENCH_KNOBS}


def source_launch(base: Mapping[str, Any], conc: int) -> dict[str, Any] | None:
    """The launch the base's source publishes for ``conc``: its own at ``conc``, else at the nearest higher
    concurrency it publishes (a launch tuned for more concurrency serves less), else at its highest. ``None`` for
    a base whose source publishes no launch for each concurrency."""
    point = base.get("point") if isinstance(base.get("point"), dict) else {}
    held = point.get("source_launches") if isinstance(point.get("source_launches"), list) else []
    published = sorted(
        (each for each in held if isinstance(each, dict) and isinstance(each.get("conc"), int)),
        key=lambda each: each["conc"],
    )
    if not published:
        return None
    return next((each for each in published if each["conc"] >= conc), published[-1])


def point_launches(base: Mapping[str, Any]) -> str:
    """Where the points of ``base`` can take their launch from: ``source`` when its source publishes a launch for
    each concurrency, else ``session``."""
    return SOURCE if source_launch(base, 1) is not None else SESSION


def _over(words: Sequence[str], change: Mapping[str, Sequence[str]]) -> list[str]:
    """``words`` with a layer over them: the flags it takes out are gone, and the words it adds come last."""
    kept = [word for name, group in launches.groups(words) if name not in change["remove"] for word in group]
    return [*kept, *change["add"]]


def _env_over(env: Mapping[str, str], change: Mapping[str, Any]) -> dict[str, str]:
    return {**{name: value for name, value in env.items() if name not in change["unset"]}, **change["set"]}


def layers(
    records: Mapping[str, Any],
    which: str,
    environ: Mapping[str, str],
    *,
    server_args: str = "",
    extra_env: Mapping[str, str] | None = None,
    conc: int | None = None,
    real_acceptance: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The session's launch ``which`` as the two layers a round takes over the base launch: the operator's (``user``:
    what the command line added to the base) and the one under reading (``candidate``: what the campaign kept, for
    ``kept``, and then ``server_args`` and ``extra_env``, the caller's own, which win over both).

    With ``conc``, the launch is moved to that concurrency: the launch the base's source publishes for it stands
    where the base's own did, and what the operator and the campaign changed of the base's own stays on top. So
    a flag they left as the base had it takes the value the source gives ``conc``. A base whose source publishes
    no launch for each concurrency is not moved.

    With ``real_acceptance``, for an accuracy round: every acceptance simulation is taken out of both launches,
    and the layers are over the base without its golden layer, which such a round's config leaves out."""
    base, started, kept = records["base_launch"], records["engine_config"], records["kept"]
    framework = str(started.get("framework") or base.get("framework") or "")
    base_words, _ = launches.record_words(base, framework)
    base_env = launches.record_env(base, environ)
    start_words = launches.split_words(str(started.get("server_flags") or ""))
    start_env = _launch_env(started.get("server_env"))
    user = {"args": delta(base_words, start_words), "env": env_delta(base_env, start_env)}
    read_words, read_env = start_words, start_env
    if which == KEPT and kept:
        read_words = launches.split_words(str(kept.get("server_flags") or ""))
        read_env = _launch_env(kept.get("server_env"))
    read_words = [*read_words, *launches.split_words(server_args)]
    read_env = {**read_env, **{str(name): str(value) for name, value in (extra_env or {}).items()}}
    for mask in launches.GPU_MASKS & set(extra_env or {}):
        raise Refused(f"a reading's environment sets {mask}; the cards a reading sees are the ones its process sees")
    if real_acceptance:
        plain = {**base, "golden_al": None}
        plain_words, _ = launches.record_words(plain, framework)
        plain_env = launches.record_env(plain, environ)
        start_words, start_env = agentx.real_acceptance(start_words, start_env, framework)
        read_words, read_env = agentx.real_acceptance(read_words, read_env, framework)
        return (
            {"args": delta(plain_words, start_words), "env": env_delta(plain_env, start_env)},
            {"args": delta(start_words, read_words), "env": env_delta(start_env, read_env)},
        )
    candidate = {"args": delta(start_words, read_words), "env": env_delta(start_env, read_env)}
    at = source_launch(base, conc) if conc is not None else None
    if at is None:
        return user, candidate
    # The source's launch at this concurrency, read as the base's own is (under the base's golden layer).
    seeded = {**base, "args": at.get("args") or [], "env": at.get("env") or {}}
    at_words, _ = launches.record_words(seeded, framework)
    at_env = launches.record_env(seeded, environ)
    start_at, start_env_at = _over(at_words, user["args"]), _env_over(at_env, user["env"])
    read_at, read_env_at = _over(start_at, candidate["args"]), _env_over(start_env_at, candidate["env"])
    return (
        {"args": delta(base_words, start_at), "env": env_delta(base_env, start_env_at)},
        {"args": delta(start_at, read_at), "env": env_delta(start_env_at, read_env_at)},
    )


# -- the session's records ---------------------------------------------------------------------------------------------


def _read(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def records(session_dir: Path) -> dict[str, Any]:
    """What a reading takes from a session. Refuses a directory that holds no session a reading can be made of."""
    manifest = _read(session_dir / session.MANIFEST)
    if manifest.get("schema") != session.MANIFEST_SCHEMA:
        raise Refused(f"{session_dir} holds no Hyperloom 2.0 session")
    held = {
        "manifest": manifest,
        "campaign": dict(manifest.get("campaign") or {}),
        "base_launch": _read(session_dir / session.BASE_LAUNCH),
        "engine_config": _read(session_dir / session.ENGINE_CONFIG),
        "kept": _read(session_dir / session.ENGINE_DIR / "workspace_config.json").get("workspace_config") or {},
    }
    if not held["base_launch"] or not held["engine_config"]:
        raise Refused(f"{session_dir} has no base launch or no engine config: its campaign never reached its start")
    return held


# -- the tree ----------------------------------------------------------------------------------------------------------


def brief(words: object, most: int = 300) -> str:
    """What went wrong, for a report: the first line of ``words``, and no more than ``most`` characters of it. A
    round that failed names its cause in its first line and may carry a server's traceback after it; the whole
    is in the round's folder."""
    line = str(words or "").strip().splitlines()[0].strip() if str(words or "").strip() else ""
    return line if len(line) <= most else line[: most - 1].rstrip() + "…"


def _git(tree: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=False)


def _head(tree: Path) -> str:
    """The commit ``tree`` is at; "" for a tree that is in no repository."""
    return _git(tree, "rev-parse", "--verify", "--quiet", "HEAD").stdout.strip()


class _Tree:
    """The served tree at a commit for the length of a reading, then as it was."""

    def __init__(self, tree: Path, commit: str, began_on: str = "") -> None:
        self.tree, self.commit, self.began_on, self.back = tree, commit, began_on, ""

    def resolve(self) -> tuple[str, str]:
        """The commit the reading is of and the commit the tree is at, with nothing moved; "" twice for a tree that
        is in no repository."""
        head = _head(self.tree)
        if not head:
            # A tree as installed, as in another container of the same image: it is the tree a session begins on,
            # and it holds no commit to check out.
            if self.commit in (FIRST, STANDING):
                return "", ""
            raise Refused(f"{self.tree} is no git repository here, so it has no commit {self.commit!r}")
        if self.commit == STANDING:
            return head, head
        wanted = self.commit
        if wanted == FIRST:
            # The commit the session's manifest recorded; for a session made before it recorded one, the root.
            known = _git(self.tree, "rev-parse", "--verify", "--quiet", f"{self.began_on}^{{commit}}").stdout.strip()
            wanted = (known if self.began_on else "") or (
                _git(self.tree, "rev-list", "--max-parents=0", "HEAD").stdout.split()[-1:] or [""]
            )[0]
        resolved = _git(self.tree, "rev-parse", "--verify", "--quiet", f"{wanted}^{{commit}}").stdout.strip()
        if not resolved:
            raise Refused(f"{self.tree} has no commit {self.commit!r}")
        return resolved, head

    def __enter__(self) -> str:
        """Check the commit out when it is not the one the tree is at; returns the commit the reading is of, or ""
        for a tree that is in no repository."""
        resolved, head = self.resolve()
        if resolved == head:
            return head
        if _git(self.tree, "status", "--porcelain", "--untracked-files=no").stdout.strip():
            raise Refused(
                f"{self.tree} has changes that are not committed: a reading of another commit would lose them"
            )
        branch = _git(self.tree, "symbolic-ref", "--quiet", "--short", "HEAD").stdout.strip()
        self.back = branch or head
        done = _git(self.tree, "checkout", "--quiet", "--detach", resolved)
        if done.returncode != 0:
            self.back = ""
            raise Refused(f"cannot check {resolved[:12]} out in {self.tree}: {done.stderr.strip()}")
        return resolved

    def __exit__(self, *exc: object) -> None:
        if self.back:
            _git(self.tree, "checkout", "--quiet", self.back)


# -- a reading ---------------------------------------------------------------------------------------------------------


def round_config(
    held: Mapping[str, Any], which: str, *, session_dir: Path, cache: Path, manifest_sha256: str, digest: str,
    port: int, point: Mapping[str, int], environ: Mapping[str, str], server_args: str = "",
    extra_env: Mapping[str, str] | None = None, lifecycle: Mapping[str, Any] | None = None,
    point_launch: str = SESSION, eval_only: Mapping[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The config of a reading's round: the campaign's round config with a server of its own and the launch as layers.
    For an AgentX session the round is a replay of the campaign's corpus, for the campaign's own window.
    ``lifecycle`` is the suite's, for a round of a series: ``boot`` or ``reuse`` with the series' ``pid_dir``.
    ``point_launch`` is ``source`` for the launch the base's source publishes for the point's concurrency.
    ``eval_only`` (with ``limit``, the number of the task's questions, or ``None`` for all) makes it an accuracy
    round: no load, the suite's eval alone, and the launch with its real acceptance."""
    campaign = held["campaign"]
    moved = point["conc"] if point_launch == SOURCE else None
    user, candidate = layers(
        held, which, environ, server_args=server_args, extra_env=extra_env, conc=moved,
        real_acceptance=eval_only is not None,
    )  # fmt: skip
    cards = int(campaign.get("tp") or 1)
    conc, isl, osl = point["conc"], point["isl"], point["osl"]
    flags = str((held["kept"] if which == KEPT and held["kept"] else held["engine_config"]).get("server_flags") or "")
    flags = f"{flags} {server_args}"
    made: dict[str, Any] = {
        "schema": "inference-suite-config/1",
        "server": {
            "base": {"path": str(session_dir / session.BASE_LAUNCH), "digest": digest},
            "user": user,
            "candidate": candidate,
            "model_path": str(campaign.get("model") or ""),
            "served_model_name": str(held["engine_config"].get("model_name") or ""),
            "host": "127.0.0.1",
            "port": port,
            "gpus": list(range(cards)),
            "framework_python": sys.executable,
            "env": {"inherit": []},
        },
        "workload": {"kind": "fixed"},
        "fixed": {
            "concurrency": conc,
            "isl": isl,
            "osl": osl,
            "random_range_ratio": 1.0,
            "num_prompts": bench.prompts(conc, isl, osl),
            "num_warmups": min(conc, 8),
            "seed": 0,
            "warmup_seed": 1,
            "tokenizer_mode": "auto",
            "trust_remote_code": "--trust-remote-code" in launches.split_words(flags),
        },
        "profile": {"enabled": False},
        "eval": {
            "enabled": False,
            "num_fewshot": 5,
            "concurrency": conc,
            "probe": {"enabled": False, "min_samples": 128, "length_ratio": 0.75},
        },
        # Off as written: an accuracy round has no measured window. A measured round's recorder is turned on
        # where it is run (``bench.measure``).
        "telemetry": {"gpu": {"enabled": False, "interval_sec": 1.0}, "kv": {"enabled": False}},
        "lifecycle": dict(lifecycle) if lifecycle else {"mode": "own", "pid_dir": None},
        "deadlines": {"boot_sec": BOOT_SECONDS, "round_sec": bench.ROUND_SECONDS, "eval_sec": 600, "silence_sec": 600},
        "paths": {
            "run_dir": str(session_dir / READINGS_DIR),
            "tool_cache": str(cache),
            "tool_manifest_sha256": manifest_sha256,
        },
    }
    if campaign.get("workload") == agentx.AGENTX:
        seconds = int(campaign.get("duration_sec") or agentx.DEFAULT_DURATION_SEC)
        del made["fixed"]
        made["workload"] = {"kind": agentx.AGENTX}
        made["agentx"] = agentx.section(conc, seconds, str(campaign.get("dataset") or ""), held["base_launch"])
        made["deadlines"]["round_sec"] = agentx.round_seconds(conc, seconds)
    if eval_only is not None:
        made.pop("fixed", None)
        made.pop("agentx", None)
        made["workload"] = {"kind": "none"}
        made["eval"] = {
            "enabled": True,
            "limit": eval_only.get("limit"),
            "num_fewshot": 5,
            "concurrency": conc,
            "probe": {"enabled": True, "min_samples": 128, "length_ratio": 0.75},
        }
        made["deadlines"]["eval_sec"] = EVAL_SECONDS
        if isinstance(held["base_launch"].get("golden_al"), dict):
            made["server"]["golden"] = "exclude"  # the eval scores the model's own text
    return made


def reading(
    session_dir: Path | str,
    *,
    launch: str = KEPT,  # the word the caller uses
    tree: str | None = None,
    conc: int | None = None,
    isl: int | None = None,
    osl: int | None = None,
    server_args: str = "",
    extra_env: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
    point_launch: str = SESSION,
) -> Reading:
    """Measure one round of the session's tree with one of its launches. Never raises for a reading that was refused.

    ``launch`` is ``kept`` (what the campaign ended on) or ``start`` (what it began with). ``server_args`` and
    ``extra_env`` are added on top of it, as ``hyperloom optimize``'s ``--server-args`` and ``--extra-env`` are
    added to a base launch: a flag given again wins.

    ``tree`` is ``None`` for the tree that goes with the launch: the tree the session began on for ``start``, the
    served tree as it stands for ``kept``. So a reading of ``start`` after a campaign, in the place the campaign ran,
    is of the tree before it and not of what the campaign left. ``first`` and ``standing`` name those two, and any
    commit of the served tree may be named. The point is the campaign's unless ``conc``, ``isl`` or ``osl`` is given.

    ``point_launch`` says what is launched at another concurrency: ``session``, the session's own launch as it
    is, or ``source``, the launch the base's source publishes for that concurrency with the session's changes on
    top (the session's own where the source publishes none).
    """
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    try:
        ready = _ready(session_dir, launch, tree, environ, point_launch)
        point = _point(ready, conc, isl, osl)
        with _Tree(ready["served"], ready["tree"], ready["began_on"]) as commit:
            return _measure(session_dir, launch, ready, commit, point, server_args, extra_env, environ)
    except Refused as refused:
        return Reading(exit_code=REFUSED, refused=tuple(refused.lines))


def _ready(
    session_dir: Path, launch: str, tree: str | None, environ: Mapping[str, str], point_launch: str = SESSION,
    eval_only: Mapping[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """What every round of a reading needs, read once; refuses what cannot be read at all."""
    if launch not in (KEPT, START):
        raise Refused(f"a reading is of the launch `{KEPT}` or `{START}`, not {launch!r}")
    if point_launch not in (SESSION, SOURCE):
        raise Refused(f"a point's launch is `{SESSION}` or `{SOURCE}`, not {point_launch!r}")
    held = records(session_dir)
    cache, manifest_sha256 = bench.tool_cache(session.workspace_root(environ), environ)
    served = Path(str(held["manifest"].get("workspace_root") or ""))
    if not served.is_dir():
        raise Refused(f"the session's served tree, {served}, is not here")
    wanted = tree if tree is not None else (FIRST if launch == START else STANDING)
    if wanted != FIRST and as_installed(served):
        # The campaign ran in another container, and the tree it kept is laid in before it is served.
        jobs.lay_in(session_dir, environ)
    elif tree is None and launch == KEPT:
        # One container may hold one framework tree and several sessions: the tree that goes with the kept launch
        # is this session's only while no other campaign has run on it since.
        why = jobs.not_the_kept_tree(session_dir, served)
        if why:
            raise Refused(
                why,
                f'name the tree to read the kept launch on: tree="{STANDING}" for the tree as it stands, or a commit',
            )
    return {
        "held": held,
        "cache": cache,
        "manifest_sha256": manifest_sha256,
        "digest": bench.base_digest(held["base_launch"]),
        "served": served,
        "tree": wanted,
        "began_on": str(held["manifest"].get("tree_commit") or ""),
        "point_launch": point_launch,
        "eval_only": eval_only,
    }


def as_installed(served: Path) -> bool:
    """Whether the served tree is not the campaign's yet: it is in no repository, as in another container of the
    same image, or in one whose lay-in was cut."""
    return trees.unfinished(served) or not trees.is_repository(served)


def _point(ready: Mapping[str, Any], conc: int | None, isl: int | None, osl: int | None) -> dict[str, int]:
    """The point of a round: the campaign's, or the one given. An AgentX session takes a concurrency alone."""
    campaign = ready["held"]["campaign"]
    if campaign.get("workload") == agentx.AGENTX and (isl or osl):
        raise Refused("a reading of an AgentX session replays its corpus: it has no sequence lengths to give")
    return {
        "conc": int(conc or campaign["conc"]),
        "isl": int(isl or campaign["isl"]),
        "osl": int(osl or campaign["osl"]),
    }


def _measure(
    session_dir: Path, launch: str, ready: Mapping[str, Any], commit: str, point: Mapping[str, int], server_args: str,
    extra_env: Mapping[str, str] | None, environ: Mapping[str, str], lifecycle: Mapping[str, Any] | None = None,
) -> Reading:  # fmt: skip
    """One round on the tree as it is checked out, in a folder of its own, and what it measured."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    what = ACCURACY if ready["eval_only"] is not None else f"c{point['conc']}"
    name = f"{stamp}-{launch}-{what}-{commit[:8] or 'tree'}"
    out, number = session_dir / READINGS_DIR / name, 1
    while out.exists():  # two readings in one second
        number += 1
        out = session_dir / READINGS_DIR / f"{name}.{number}"
    out.mkdir(parents=True)
    written = out / "reading.yaml"
    written.write_text(
        json.dumps(
            round_config(
                ready["held"],
                launch,
                session_dir=session_dir,
                cache=ready["cache"],
                manifest_sha256=ready["manifest_sha256"],
                digest=ready["digest"],
                port=config.port(environ),
                point=point,
                environ=environ,
                server_args=server_args,
                extra_env=extra_env,
                lifecycle=lifecycle,
                point_launch=ready["point_launch"],
                eval_only=ready["eval_only"],
            ),  # fmt: skip
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if ready["eval_only"] is not None:
        figures = _scored(written, config.port(environ), out, environ)
    else:
        figures = bench.measure(written, config.port(environ), out, environ)
    of = {"launch": launch, "tree": commit, **point}
    if ready["held"]["campaign"].get("workload") == agentx.AGENTX:
        of = {"launch": launch, "tree": commit, "conc": point["conc"], "workload": agentx.AGENTX}
    if ready["eval_only"] is not None:
        of = {
            "launch": launch,
            "tree": commit,
            "conc": point["conc"],
            "workload": ACCURACY,
            "limit": ready["eval_only"].get("limit"),
        }
    if server_args.strip() or extra_env:
        of["server_args"], of["extra_env"] = server_args.strip(), sorted(extra_env or {})
    if ready["point_launch"] == SOURCE and source_launch(ready["held"]["base_launch"], point["conc"]) is not None:
        of["point_launch"] = SOURCE
    (out / "reading.json").write_text(json.dumps({"of": of, "figures": figures}, indent=2) + "\n", encoding="utf-8")
    return Reading(
        exit_code=COMPLETED if figures.get("status") == "ok" else NOT_MEASURED, run_dir=out, of=of, figures=figures
    )


def accuracy_result(report: Mapping[str, Any] | None, exit_code: int) -> dict[str, Any]:
    """What an accuracy round scored. ``status`` is ``ok`` only for a completed round whose eval left a score
    under one of ``ACCURACY_METRICS``; any other word says why not, and then no score is given."""
    report = report or {}
    held = report.get("eval") if isinstance(report.get("eval"), dict) else {}
    scores = held.get("scores") if isinstance(held.get("scores"), dict) else {}
    name = next(
        (
            n
            for n in ACCURACY_METRICS
            if isinstance(scores.get(n), (int, float)) and not isinstance(scores.get(n), bool)
        ),
        None,
    )
    probe = held.get("probe") if isinstance(held.get("probe"), dict) else {}
    why = None
    if not report:
        why = f"the round left no report (inference_suite exited {exit_code})"
    elif exit_code != 0 or report.get("run_status") != "completed":
        detail = ": ".join(str(report[key]) for key in ("failed_step", "failure_detail") if report.get(key))
        why = f"the round ended {report.get('run_status')!r} (exit {exit_code})" + (f": {detail}" if detail else "")
    elif probe.get("tripped"):
        why = "the eval's answers were cut short (its truncation probe tripped)"
    elif name is None:
        why = "the round's report holds no score of the eval"
    if why is not None:
        return {"status": f"failed: {why}", "source": "inference_suite", "workload": ACCURACY}
    return {
        "status": "ok",
        "source": "inference_suite",
        "workload": ACCURACY,
        "accuracy": float(scores[name]),
        "metric": name,
        "task": held.get("task"),
        "definition_digest": held.get("definition_digest"),
        "scores": {key: value for key, value in scores.items() if isinstance(value, (int, float))},
    }


def _scored(config_path: Path, port: int, out: Path, environ: Mapping[str, str]) -> dict[str, Any]:
    """One accuracy round, run as ``bench.measure`` runs a measured one: the config with this port and this
    environment, run into ``out``, and its score written to ``out/bench.json``."""
    document = json.loads(config_path.read_text(encoding="utf-8"))
    document["server"]["port"] = port
    document["server"]["env"] = {"inherit": bench.inherited(environ, hub_token=bench.from_the_hub(document))}
    this_round = out / "round_config.yaml"
    this_round.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    exit_code = bench.run_round(this_round, out / bench.ROUND_DIR, out / "suite.log", environ)
    try:
        report = json.loads((out / bench.ROUND_DIR / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = None
    scored = accuracy_result(report if isinstance(report, dict) else None, exit_code)
    (out / bench.BENCH_FILE).write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
    return scored


def accuracy_reading(
    session_dir: Path | str,
    *,
    launch: str = KEPT,
    tree: str | None = None,
    limit: int | None = None,
    environ: Mapping[str, str] | None = None,
) -> Reading:
    """Score one of the session's launches on its tree: a round with no load and the suite's eval alone (GSM8K),
    on a server of its own, with every acceptance simulation taken out of the launch. Never raises for a reading
    that was refused.

    ``launch`` and ``tree`` are a reading's. ``limit`` is the number of the task's questions to score; ``None``
    scores them all. The eval runs at the campaign's concurrency. The score is ``Reading.accuracy``.
    """
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    try:
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
            raise Refused(f"an accuracy reading's limit is a whole number of 1 or more, or none, not {limit!r}")
        ready = _ready(session_dir, launch, tree, environ, eval_only={"limit": limit})
        point = _point(ready, None, None, None)
        with _Tree(ready["served"], ready["tree"], ready["began_on"]) as commit:
            return _measure(session_dir, launch, ready, commit, point, "", None, environ)
    except Refused as refused:
        return Reading(exit_code=REFUSED, refused=tuple(refused.lines))


def stop_held(pid_dir: Path, environ: Mapping[str, str]) -> int:
    """Stop the server a series left running, by the suite's own command; nothing to do when it left none.
    Returns the command's exit code: 0 when nothing of the server is left, 1 while a process of it outlives the stop."""
    here = str(Path(__file__).resolve().parents[2])
    env = dict(environ)
    env["PYTHONPATH"] = os.pathsep.join(part for part in (here, environ.get("PYTHONPATH", "")) if part)
    done = subprocess.run(
        [sys.executable, "-m", "inference_suite", "stop", "--pid-dir", str(pid_dir)],
        env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    return done.returncode


def _held(folder: Path) -> dict[str, Any]:
    """What ``folder`` records of the server it holds; nothing where it holds none."""
    try:
        state = json.loads((folder / HELD_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _hold(folder: Path, state: Mapping[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    scratch = folder / f"{HELD_FILE}.tmp"
    scratch.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(scratch, folder / HELD_FILE)


def release(folder: Path | str, environ: Mapping[str, str] | None = None) -> int:
    """Stop the server ``folder`` holds, and put its tree back as it was before the first reading there. Nothing to
    do for a folder that records no hold. Returns the stop's exit code: 0 when nothing of the server is left.

    The tree is put back only from where the folder's readings left it: a tree that has moved since is left as it is.
    While a process of the server outlives the stop, the folder keeps its record, and a later release stops it again.
    """
    environ = os.environ if environ is None else environ
    folder = Path(folder)
    state = _held(folder)
    if not state:
        return 0
    code = stop_held(folder, environ)
    served = Path(str(state.get("served") or ""))
    if state.get("back") and _head(served) == state.get("commit"):
        _git(served, "checkout", "--quiet", str(state["back"]))
    if code:
        _hold(folder, {**state, "back": "", "runs": None})
    else:
        (folder / HELD_FILE).unlink(missing_ok=True)
    return code


def _taken(folder: Path, launch: str, ready: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    """What ``folder`` holds, for a round of ``launch`` on ``ready``'s tree, with the tree at that round's commit.

    The record of the rounds before it there stands when they were of this launch and this tree, and the tree is
    where they left it. Anything else the folder holds is released first, and a hold is begun here."""
    served = ready["served"]
    state = _held(folder)
    if state:
        same = (state.get("launch"), state.get("tree"), state.get("served")) == (launch, ready["tree"], str(served))
        if same and _head(served) == state.get("commit"):
            return state
        release(folder, environ)
    tree_at = _Tree(served, ready["tree"], ready["began_on"])
    commit = tree_at.__enter__()
    state = {
        "launch": launch,
        "tree": ready["tree"],
        "served": str(served),
        "commit": commit,
        "back": tree_at.back,
        "runs": None,
    }
    _hold(folder, state)
    return state


def _no_server(got: Reading) -> bool:
    """Whether a round that was to find a server found none: the suite refused it before any load."""
    if got.run_dir is None:
        return False
    try:
        report = json.loads((got.run_dir / bench.ROUND_DIR / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(report, dict) and report.get("failed_step") == NO_SERVER


def _on_held(
    session_dir: Path, folder: Path, launch: str, ready: Mapping[str, Any], point: Mapping[str, int],
    server_args: str, extra_env: Mapping[str, str] | None, environ: Mapping[str, str],
) -> Reading:  # fmt: skip
    """One round on the server ``folder`` holds. The folder's record says which launch the server it may hold was
    booted with, so the round finds that server or boots one, in this process or in a later one."""
    state = _taken(folder, launch, ready, environ)
    moved = point["conc"] if ready["point_launch"] == SOURCE else None
    launched = layers(ready["held"], launch, environ, server_args=server_args, extra_env=extra_env, conc=moved)
    runs = hashlib.sha256(json.dumps(launched, sort_keys=True).encode("utf-8")).hexdigest()
    live = bool(state.get("runs"))
    if live and state["runs"] != runs:  # the source launches this concurrency another way
        stop_held(folder, environ)
        live = False
    # Recorded before the round: a round that is cut leaves a server that the next one finds, or finds gone.
    _hold(folder, {**state, "runs": runs})
    got = None
    for mode in ("reuse", "boot") if live else ("boot",):
        lifecycle = {"mode": mode, "pid_dir": str(folder)}
        got = _measure(session_dir, launch, ready, state["commit"], point, server_args, extra_env, environ, lifecycle)
        if got.measured or mode == "boot" or not _no_server(got):
            break
        # The server went with the process, the job or the container that booted it: what is left of it is cleared.
        stop_held(folder, environ)
    if not got.measured:  # a round that did not measure leaves no server to trust
        stop_held(folder, environ)
        _hold(folder, {**state, "runs": None})
    return got


def held_reading(
    session_dir: Path | str,
    folder: Path | str,
    *,
    conc: int | None = None,
    launch: str = KEPT,
    tree: str | None = None,
    isl: int | None = None,
    osl: int | None = None,
    server_args: str = "",
    extra_env: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
    point_launch: str = SESSION,
) -> Reading:
    """One reading on the server ``folder`` holds, which outlives the call. Never raises for a refused reading.

    The first reading there checks the reading's tree out, boots the server and leaves both as they are. A later
    one, in this process or in another, finds the server and measures on it. ``release`` stops the server and puts
    the tree back. What is held is on disk, in the folder:

    - a reading of another launch, of another tree, or with the launch its concurrency's source gives when that
      differs (``point_launch="source"``) has what the folder holds stopped, and boots its own;
    - a reading that finds the server gone (it went with the job that booted it) boots one;
    - a round that did not measure leaves no server to trust: it is stopped, and the next reading boots one.

    The other arguments are a reading's. One folder holds one server: two processes do not read there at once.
    """
    environ = os.environ if environ is None else environ
    session_dir, folder = Path(session_dir), Path(folder)
    try:
        ready = _ready(session_dir, launch, tree, environ, point_launch)
        point = _point(ready, conc, isl, osl)
        return _on_held(session_dir, folder, launch, ready, point, server_args, extra_env, environ)
    except Refused as refused:
        return Reading(exit_code=REFUSED, refused=tuple(refused.lines))


def series(
    session_dir: Path | str,
    *,
    concs: Sequence[int],
    launch: str = KEPT,  # the word the caller uses
    tree: str | None = None,
    isl: int | None = None,
    osl: int | None = None,
    server_args: str = "",
    extra_env: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
    point_launch: str = SESSION,
):
    """One launch read at each of ``concs``, in that order, on one server: a reading at a time, as it is measured.

    The first round boots the server and leaves it running, each later round finds it, and it is stopped when the
    series ends, is closed, or is dropped: the readings are ``held_reading``'s, in a folder of the series' own,
    released at its end. A round that did not measure leaves no server to trust: it is stopped, and the next round
    boots one. With ``point_launch="source"`` a point whose launch is not the one the server runs has the server
    stopped and boots its own. A series that cannot be read at all gives one refused reading, and so does one
    whose round is refused on the way, which ends it.
    """
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    try:
        ready = _ready(session_dir, launch, tree, environ, point_launch)
        points = [_point(ready, conc, isl, osl) for conc in concs]
        commit, _ = _Tree(ready["served"], ready["tree"], ready["began_on"]).resolve()
    except Refused as refused:
        yield Reading(exit_code=REFUSED, refused=tuple(refused.lines))
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = session_dir / READINGS_DIR / f"{stamp}-{launch}-held-{commit[:8] or 'tree'}"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for point in points:
            try:
                got = _on_held(session_dir, folder, launch, ready, point, server_args, extra_env, environ)
            except Refused as refused:  # what a round's config refuses, it refuses at every concurrency
                yield Reading(exit_code=REFUSED, refused=tuple(refused.lines))
                return
            yield got
    finally:
        release(folder, environ)


def readings(session_dir: Path | str, **named: Any) -> list[Reading]:
    """``series`` as a list: every concurrency read, then the server stopped."""
    return list(series(session_dir, **named))


def pair(
    session_dir: Path | str,
    *,
    conc: int | None = None,
    isl: int | None = None,
    osl: int | None = None,
    environ: Mapping[str, str] | None = None,
) -> Pair:
    """Two readings in one go, on this machine, one after the other: the launch the campaign began with on the tree
    before the campaign, then the launch it kept on the tree as it stands."""
    base = reading(session_dir, launch=START, tree=FIRST, conc=conc, isl=isl, osl=osl, environ=environ)
    candidate = reading(session_dir, launch=KEPT, tree=STANDING, conc=conc, isl=isl, osl=osl, environ=environ)
    return Pair(base=base, candidate=candidate)


__all__ = [
    "FIRST",
    "ACCURACY",
    "ACCURACY_METRICS",
    "KEPT",
    "SESSION",
    "SOURCE",
    "STANDING",
    "START",
    "Pair",
    "Reading",
    "accuracy_reading",
    "accuracy_result",
    "as_installed",
    "brief",
    "delta",
    "env_delta",
    "held_reading",
    "layers",
    "pair",
    "point_launches",
    "reading",
    "readings",
    "release",
    "round_config",
    "series",
    "source_launch",
    "stop_held",
]
