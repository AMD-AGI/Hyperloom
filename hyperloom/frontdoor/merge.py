# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What one campaign kept, merged onto what another kept: one call, for a flow's merge step.

``merge(onto, add, session_dir=...)`` names three sessions: the one whose kept tree is the base, the one whose kept
work is added, and the merge's own, which it makes. The engine does the work in one run: it lays the base into the
served tree, adds the other campaign's kept work, measures the result against the base on this machine, keeps it
or puts the base back, and leaves the merged tree as something the next step starts from. Nothing of an export is
read here, and no path of one is taken or given: the engine finds each below its session.

The order. Everything that can refuse comes before anything is made:

1. the three sessions' manifests, held to each other (``_held``);
2. the merge's session: its manifest, the base's own base launch, a config and the engine's folder. Its campaign
   is the addition's at the point asked, and the launch it begins with is the one the base kept;
3. the served tree as a repository, for the engine to lay the base into;
4. the engine, once, until it ends;
5. what became of the addition (the engine's one record), the manifest, and the reports.

The session is left as a campaign's is at its end: a reading, a sweep and an accuracy check read it, and a
campaign starts from it. The same call on a session that holds this merge takes it up again.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import (
    Refused,
    agentx,
    bench,
    config,
    deliver,
    engine,
    export,
    flags,
    hostenv,
    jobs,
    launch,
    session,
    tree,
)

#: The manifest's key for a merge, the engine's record of what became of the addition, and of where a session began.
MERGE = "merge"
OUTCOME_FILE = "merge.json"
START_FILE = "start.json"
#: ``merge``'s own exit code: the served tree could not be put back, and nothing may be served from this container.
UNSAFE = 4
#: What two sessions of one merge must agree in: what makes the tree they ran on and the thing they measured.
_SAME: tuple[tuple[str, str], ...] = (
    ("model", "the model"),
    ("framework", "the framework"),
    ("workload", "the workload"),
    ("workspace_root", "the served tree's place"),
)
_SAME_OF_THE_CAMPAIGN: tuple[tuple[str, str], ...] = (
    ("framework_path", "the framework's path"),
    ("tp", "the tensor-parallel size"),
)


def _say(text: str) -> None:
    print(f"[hyperloom] {text}", flush=True)


@dataclass(frozen=True)
class Merge:
    """How one merge ended. ``exit_code``: 0 done, whatever became of the addition; 1 failed; 2 refused; 3 another
    process holds the session; 4 the served tree could not be put back; 75 cut at the job's hand-off time."""

    exit_code: int
    #: The merge's own session; ``None`` when it was refused before one was made.
    session_dir: Path | None = None
    #: Why it was refused, one line each; empty when it ran.
    refused: tuple[str, ...] = ()
    #: What became of the addition, as the engine booked it: ``outcome`` (``kept``, ``dropped``, ``conflict``,
    #: ``unmeasured``, ``not_integrated``, ``nothing_to_add``), its ``reason``, and the comparison's figures when
    #: the two trees were measured. ``None`` when the engine wrote none.
    outcome: dict[str, Any] | None = None

    @property
    def finished(self) -> bool:
        """Whether the merge ran to its end. The addition may have been kept or not: ``outcome`` says."""
        return self.exit_code == engine.COMPLETED

    @property
    def handed_over(self) -> bool:
        """Whether the merge was cut at its job's hand-off time: the same call takes it up in the next job."""
        return self.exit_code == engine.HANDED_OVER

    @property
    def unsafe(self) -> bool:
        """Whether the served tree could not be put back: it is neither the base's nor the merged one."""
        return self.exit_code == UNSAFE


def _read(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def _began(document: Mapping[str, Any]) -> str:
    """The tree a session's work began on, by its hash; "" for a session that recorded none. A merge's session
    counts as begun where its base's campaign began: what it holds is that campaign's work with more on it."""
    held = document.get(MERGE) if isinstance(document.get(MERGE), dict) else {}
    return str(held.get("began") or document.get("tree") or "")


def _held(onto: dict[str, Any], add: dict[str, Any]) -> None:
    """Hold the base's session and the addition's to each other: the addition is measured on the base's tree, so
    both must have run the same thing on the same tree. The point, the hours and the targets may differ."""
    differ = [name for key, name in _SAME if onto.get(key) != add.get(key)]
    ours, theirs = onto.get("campaign") or {}, add.get("campaign") or {}
    differ += [name for key, name in _SAME_OF_THE_CAMPAIGN if ours.get(key) != theirs.get(key)]
    if (onto.get("recorded") or {}).get("precision") != (add.get("recorded") or {}).get("precision"):
        differ.append("the precision")
    if (onto.get("bench") or {}).get("by") != (add.get("bench") or {}).get("by"):
        differ.append("the bench that measures")
    if differ:
        raise Refused(
            "the base's campaign and the addition's differ in " + ", ".join(differ) + ": what one kept is "
            "measured on the other's tree, so both must have run the same thing",
        )
    began = [_began(document) for document in (onto, add)]
    if all(began) and began[0] != began[1]:
        raise Refused(
            "the base's campaign and the addition's began on different trees: there is no one tree what they "
            "kept can be merged against",
            "give each campaign the same start: the tree as installed, or the same session",
        )


def _campaign(add: Mapping[str, Any], point: Mapping[str, int | None], benchmark: Path | None) -> flags.Campaign:
    """The merge's campaign: the addition's, at the point asked, with nothing of its own launch: the merge begins
    with the launch the base kept."""
    held = dict(add.get("campaign") or {})
    names = {field.name for field in dataclasses.fields(flags.Campaign)}
    values = {name: value for name, value in held.items() if name in names}
    of_agentx = values.get("workload") == agentx.AGENTX
    if of_agentx and (point.get("isl") or point.get("osl")):
        raise Refused("a merge of AgentX campaigns replays their corpus: it has no sequence lengths to give")
    values.update({name: value for name, value in point.items() if value})
    values.update(
        server_args="", extra_env={}, reference_script=None, target_tput=None, target_gain=None,
        target_roofline=None, kernel_forge=False, no_source_changes=False, max_power_w=None,
        max_per_gpu_power_w=None, benchmark_config=str(benchmark) if benchmark is not None else None,
    )  # fmt: skip
    try:
        return flags.Campaign(**values)
    except TypeError as error:
        raise Refused(f"the addition's session records no campaign this version reads ({error})") from error


def _kept_launch(onto_dir: Path, tp: int) -> launch.Launch:
    """The launch the base kept, as the launch the merge begins with: what its campaign ended on, else what it
    began with. The harness's own variables are left out: the merge's point gives them."""
    started = _read(onto_dir / session.ENGINE_CONFIG)
    kept = _read(onto_dir / session.ENGINE_DIR / "workspace_config.json").get("workspace_config") or started
    base = _read(onto_dir / session.BASE_LAUNCH)
    if not base or not started:
        raise Refused(
            f"the base, {onto_dir}, has no base launch or no engine config: its campaign never reached its start"
        )
    env = {str(k): str(v) for k, v in (kept.get("server_env") or {}).items() if k not in session.BENCH_ENV}
    return launch.Launch(flags=str(kept.get("server_flags") or ""), env=env, tp=tp, document=base, kind=MERGE)


def _place(session_dir: Path | str, environ: Mapping[str, str]) -> Path:
    target = Path(session_dir).expanduser()
    root = session.workspace_root(environ)
    if not target.is_absolute():
        raise Refused(f"the merge's session, {session_dir!r}, is not an absolute path")
    try:
        inside = target.resolve().relative_to(root.resolve()) != Path(".")
    except ValueError:
        inside = False
    if not inside:
        raise Refused(f"the merge's session, {session_dir!r}, is not a directory below ${session.ENV_WORKSPACE}={root}")
    return target.resolve()


def _named(onto: Path, add: Path, start: Path | None, point: Mapping[str, int | None]) -> dict[str, Any]:
    return {"onto": str(onto), "add": str(add), "start": str(start) if start is not None else None,
            "point": {name: value for name, value in point.items() if value}}  # fmt: skip


def _new(
    target: Path, named: dict[str, Any], manifests: tuple[dict, dict], environ: Mapping[str, str], engine_root: Path
) -> dict[str, Any]:
    """Make the merge's session in ``target``, and return its manifest."""
    onto, add = manifests
    onto_dir, add_dir = Path(named["onto"]), Path(named["add"])
    benchmark = add_dir / session.BENCHMARK
    campaign = _campaign(add, named["point"], target / session.BENCHMARK if benchmark.is_file() else None)
    began = _kept_launch(onto_dir, int((onto.get("campaign") or {}).get("tp") or 1))
    workspace = Path(str(onto.get("workspace_root") or ""))
    if not workspace.is_dir():
        raise Refused(f"the sessions' served tree, {workspace}, is not here")
    tree.writable(workspace)
    given = staged = None
    if bench.which(environ) == bench.SUITE:
        staged = bench.tool_cache(session.workspace_root(environ), environ)
    # The first thing made is the tree's repository: if that fails, no session is left behind.
    tree.make_repository(workspace, environ)
    session.create(target, began)
    if benchmark.is_file():
        session.keep_benchmark(target, str(benchmark))
    if staged:
        round_config = bench.round_config(
            campaign, began, session_dir=target, cache=staged[0], manifest_sha256=staged[1],
            digest=str(bench.base_digest(began.document)), port=config.port(environ),
        )  # fmt: skip
        given = bench.component(bench.write_round_config(round_config, target), campaign)
    words = ["merge", "--onto", named["onto"], "--add", named["add"]]
    words += ["--start", named["start"]] if named["start"] else []
    document = session.manifest(
        target,
        flags.Settings(recorded=dict(add.get("recorded") or {})),
        campaign,
        began,
        workspace=workspace,
        engine={"root": str(engine_root), "commit": engine.commit(engine_root)},
        argv=words,
        environ=environ,
        bench=(
            {"by": "inference_suite", "tool_cache": str(staged[0]), "tool_manifest_sha256": staged[1]}
            if staged
            else {"by": "engine"}
        ),
    )
    document[MERGE] = {**named, "state": "started", "began": _began(onto)}
    session.write_manifest(target, document)
    config.write(
        config.build(campaign, began, session_dir=target, engine_root=engine_root, workspace=workspace,
                     environ=environ, bench=given),
        target,
    )  # fmt: skip
    return document


def _taken_up(target: Path, named: dict[str, Any]) -> dict[str, Any]:
    """The manifest of the merge ``target`` holds, with this start added. Refuses a session that is not this merge."""
    document = _read(target / session.MANIFEST)
    held = document.get(MERGE) if isinstance(document.get(MERGE), dict) else None
    if document.get("schema") != session.MANIFEST_SCHEMA or held is None:
        raise Refused(f"the merge's session, {target}, already holds a session that is no merge")
    same = all(held.get(key) == named[key] for key in ("onto", "add", "start", "point"))
    if not same:
        raise Refused(
            f"the merge's session, {target}, holds another merge: of {held.get('add')} onto {held.get('onto')}",
            "a merge that was changed gets a session of its own",
        )
    document.setdefault("starts", []).append(session.start(document["starts"][0]["argv"]))
    return document


def _deadline(environ: Mapping[str, str]) -> str:
    """This job's hand-off time for the engine's merge, which takes a deadline of its own; ``none`` with none."""
    job = jobs.flags(environ)
    return job[job.index("--until") + 1] if "--until" in job else "none"


def _exit_code(code: int, end: Mapping[str, Any] | None) -> int:
    if code == engine.ENGINE_TREE_NOT_PUT_BACK:
        return UNSAFE
    return engine.exit_code(code, end)


def _merge(
    onto: Path, add: Path, session_dir: Path | str, start: Path | None, point: Mapping[str, int | None],
    environ: Mapping[str, str],
) -> Merge:  # fmt: skip
    environ, _ = hostenv.under(environ)
    onto, add = onto.expanduser().resolve(), add.expanduser().resolve()
    start = start.expanduser().resolve() if start is not None else None
    if onto == add:
        raise Refused(f"the base and the addition are one session, {onto}: a tree is not added to itself")
    manifests = (export.held(onto, "the base"), export.held(add, "the addition"))
    if start is not None:
        export.held(start, "the start")
    _held(*manifests)
    target = _place(session_dir, environ)
    engine_root = engine.root(environ)
    named = _named(onto, add, start, point)
    if (target / session.MANIFEST).exists():
        document = _taken_up(target, named)
    else:
        document = _new(target, named, manifests, environ, engine_root)
    session.write_manifest(target, document)

    workspace = Path(str(document["workspace_root"]))
    tree.make_repository(workspace, environ)  # a merge taken up in another container: the tree is as installed
    engine_session = target / session.ENGINE_DIR
    log = target / session.RUNS_DIR / f"merge-{len(document['starts']):03d}.log"
    command = engine.merge_command(
        target / session.ENGINE_CONFIG, onto=onto / session.ENGINE_DIR, add=add / session.ENGINE_DIR,
        start=start / session.ENGINE_DIR if start is not None else None, deadline=_deadline(environ),
    )  # fmt: skip
    env = engine.environment(engine_root, environ, tree.identity(workspace, environ))
    code = engine.run(command, env, log)
    result = _exit_code(code, engine.ended(engine_session))
    outcome = _read(engine_session / OUTCOME_FILE) or None
    where = _read(engine_session / START_FILE)
    if where.get("head"):
        # Where the session began: the base as the engine laid it, by its commit here and by its tree anywhere.
        document.update(tree_commit=str(where["head"]), tree=str(where.get("tree") or ""))
    document[MERGE] = {**document[MERGE], "state": "ended" if result == engine.COMPLETED else "not ended",
                       "engine_exit": code, "outcome": outcome}  # fmt: skip
    if result == engine.COMPLETED:
        # The engine's merge exports what it leaves, as a campaign's close does.
        document[export.KEY] = export.mark(target, code)
    session.write_manifest(target, document)
    became = (outcome or {}).get("outcome") or "no record of it"
    _say(f"the merge ended: the engine exited {code}; the addition: {became}"
         + (f" ({outcome['reason']})" if outcome and outcome.get("reason") else ""))  # fmt: skip
    try:
        deliver.write(target)
    except Exception as error:  # noqa: BLE001 - what the merge left stands whatever the reports' writing does
        _say(f"the session's reports were not written ({type(error).__name__}: {error})")
    if result == UNSAFE:
        _say(f"the served tree, {workspace}, could not be put back: serve nothing from this container")
    if result == engine.HANDED_OVER:
        _say("the merge was cut at this job's hand-off time: the same call takes it up in the next job")
    _say(f"session: {target}")
    return Merge(exit_code=result, session_dir=target, outcome=outcome)


def merge(
    onto: Path | str,
    add: Path | str,
    *,
    session_dir: Path | str,
    start: Path | str | None = None,
    conc: int | None = None,
    isl: int | None = None,
    osl: int | None = None,
    environ: Mapping[str, str] | None = None,
) -> Merge:
    """Merge what the campaign of the session ``add`` kept onto what the campaign of ``onto`` kept, in the session
    ``session_dir``, and return how it ended. Never raises for a merge that was refused.

    ``start`` is the session both campaigns started from; ``None`` when they started from the tree as installed.
    The addition is measured at the point its own campaign ran at unless ``conc``, ``isl`` or ``osl`` is given.
    """
    point = {"conc": conc, "isl": isl, "osl": osl}
    try:
        for name, value in point.items():
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise Refused(f"the merge's point gives `{name}` as {value!r}, which is no whole number of 1 or more")
        return _merge(
            Path(onto), Path(add), session_dir, Path(start) if start is not None else None, point,
            os.environ if environ is None else environ,
        )  # fmt: skip
    except Refused as refused:
        return Merge(exit_code=engine.INVALID, refused=tuple(refused.lines))


__all__ = ["MERGE", "Merge", "UNSAFE", "merge"]
