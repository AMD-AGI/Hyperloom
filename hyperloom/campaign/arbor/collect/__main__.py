# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""python3 -m arbor.collect check | project | realtime | knowledge | records | kb

    check      can this host reach the share and upload to it (ssh, the share root, an upload)
    project    the project, user and campaign a session would be filed under
    realtime   snapshot a campaign's live state to <out>/status.json, and push it; loops
    knowledge  stage what a campaign learned under <out>/<type>/, and push it
    records    stage how a campaign was started, run and steered under <out>/, without its bulk, and push it
    kb         store the campaign's decisions in Hyperloom's Experience KB (arbor/collect/kb/)

Every command that pushes runs `check` first and, when it fails, keeps the
local copy and says what to fix. Exit status: 0 when everything asked for was
done, 1 when the share could not be reached or written (local output still
written), 2 for bad arguments.

A command imports its collectors when it is asked for. A copy of Arbor can carry `kb` and `knowledge` without
the share and the collectors that push to it: `kb` runs there, `knowledge` stages what it is asked for and
cannot push, and any other command says which collector the copy does not carry and exits 2.
"""

from __future__ import annotations

import argparse
import getpass
import importlib
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Callable, NamedTuple

RECHECK_EVERY = 10  # intervals between pushes while the share is unreachable
#: The folder of a session that the collectors write under, each in a folder of its kind.
OUT = "collector"
#: How a push that failed is said, before its error.
_FAILED = "FAILED: "
# argparse's actions for an option that is a flag, and for one that can be given more than once.
_FLAG, _REPEATABLE = "store_true", "append"


#: The collectors a command can need: modules of this package, each imported when a command that needs it is asked for.
SHARE, PROJECT, REALTIME, KNOWLEDGE, RECORDS = "share", "project", "realtime", "knowledge", "records"


class NotInThisCopy(Exception):
    """A command needs a collector this copy of Arbor does not carry. Its text is the collector's module."""


def _collector(name: str):
    """``arbor.collect.<name>``, imported now that a command asks for it."""
    module = f"{__package__}.{name}"
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise  # the collector is here and a module it imports is not: a fault, not a smaller copy
        raise NotInThisCopy(module) from None


def _load_json(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def identify(args: argparse.Namespace) -> dict:
    """Project, user and campaign for a session: the share path's three names."""
    session = Path(args.session)
    config = _load_json(Path(args.config) if args.config else None)
    state = _load_json(session / "session.json")
    names = _collector(PROJECT)
    project, source = names.resolve_project(
        args.project or os.environ.get("ARBOR_PROJECT") or config.get("project"),
        [
            ("config model_name", config.get("model_name")),
            ("pack", state.get("pack_name") or config.get("pack")),
            ("session", session.name),
            ("identity", state.get("identity") or config.get("identity")),
        ],
    )
    return {
        "project": names.component(project),
        "project_source": source,
        "user": names.component(args.user or os.environ.get("ARBOR_USER") or getpass.getuser()),
        "campaign": names.component(args.campaign or session.name),
        "host": socket.gethostname(),
    }


def _share_to_push(command: str):
    """The share ``command`` pushes to; None, and said, in a copy of Arbor that does not carry it."""
    try:
        return _collector(SHARE).Share()
    except NotInThisCopy as exc:
        print(
            f"[collect] `{command}` cannot push from this copy of Arbor: it needs {exc}, which the copy does not "
            "carry; what it staged stays where it is",
            file=sys.stderr,
        )
        return None


def _print_check(result: dict) -> None:
    for s in result["steps"]:
        print(f"[collect] share {s['step']}: {'ok' if s['ok'] else 'FAILED'} ({s['detail']})")
    if not result["ok"]:
        print(f"[collect] share unavailable: {result.get('fix', '')}")


def cmd_check(args: argparse.Namespace) -> int:
    share = _collector(SHARE).Share()
    component = _collector(PROJECT).component
    result = share.check(component(args.user or os.environ.get("ARBOR_USER") or getpass.getuser()))
    _print_check(result)
    return 0 if result["ok"] else 1


def cmd_project(args: argparse.Namespace) -> int:
    ident = identify(args)
    share = _collector(SHARE).Share()
    where = share.campaign_dir(ident["project"], ident["user"], ident["campaign"]) if share.root else None
    print(json.dumps({**ident, "share_dir": where}, indent=1))
    return 0


def _snapshot(args: argparse.Namespace, session: Path, config: dict) -> dict:
    """One snapshot of the campaign's live state, from what the command was told."""
    return _collector(REALTIME).snapshot(
        session,
        Path(args.log) if args.log else None,
        config,
        Path(args.results) if args.results else None,
        Path(args.events) if args.events else None,
        args.slurm_job,
    )


def _share_state(share, ident: dict, push: bool) -> dict:
    """What is known of the share at the start: checked, and said, when the command pushes."""
    state: dict = {"share_ok": None, "pushed_at": None, "last_error": None}
    if push:
        result = share.check(ident["user"])
        _print_check(result)
        state["share_ok"] = result["ok"]
        state["last_error"] = None if result["ok"] else result.get("fix")
    return state


def _push_snapshot(share, out: Path, remote: str, state: dict) -> None:
    """Push the snapshot and its meta; say when the share comes or goes, and note the push in ``state``."""
    ok, err = share.push([(out / "status.json", remote + "/status.json"), (out / "meta.json", remote + "/meta.json")])
    if ok != state["share_ok"]:
        print(f"[collect] realtime push {'ok' if ok else _FAILED + err}", flush=True)
    state.update(
        share_ok=ok,
        last_error=None if ok else err,
        pushed_at=_collector(REALTIME).now_iso() if ok else state["pushed_at"],
    )


def cmd_realtime(args: argparse.Namespace) -> int:
    realtime, records = _collector(REALTIME), _collector(RECORDS)
    session = Path(args.session)
    ident = identify(args)
    share = _collector(SHARE).Share()
    remote = share.campaign_dir(ident["project"], ident["user"], ident["campaign"]) + "/realtime"
    out = Path(args.out) if args.out else session / OUT / "realtime"
    config = _load_json(Path(args.config) if args.config else None)
    if args.stdout:
        # The dashboard's local mode: one snapshot on stdout, and nothing
        # written, so a dashboard polling beside a running collector never
        # replaces the collector's status.json between its write and its push.
        snap = _snapshot(args, session, config)
        snap["share"] = {
            **ident,
            "share_host": None,
            "destination": None,
            "share_ok": None,
            "pushed_at": None,
            "last_error": None,
        }
        print(json.dumps(snap, default=str))
        return 0
    push = not args.no_push
    state = _share_state(share, ident, push)
    print(
        f"[collect] realtime: {ident['project']}/{ident['user']}/{ident['campaign']} -> "
        f"{out}{' and ' + share.host + ':' + remote if push else ''}"
    )
    n, rc = 0, 0
    while True:
        snap = _snapshot(args, session, config)
        snap = records.redact_doc(snap)[0]  # the log's tail goes to the share: no credential with it
        snap["share"] = {
            **ident,
            "share_host": share.host if push else None,
            "destination": remote if push else None,
            **state,
        }
        meta = {
            **ident,
            "session_dir": str(session),
            "collector_version": realtime.COLLECTOR_VERSION,
            "updated_at": snap["collected_at"],
            "pushed_at": state["pushed_at"],
        }
        realtime.write_json(out / "status.json", snap)
        realtime.write_json(out / "meta.json", meta)
        if push and (state["share_ok"] or n % RECHECK_EVERY == 0):
            _push_snapshot(share, out, remote, state)
        rc = 0 if (not push or state["share_ok"]) else 1
        if args.once:
            return rc
        n += 1
        time.sleep(args.interval)


def cmd_knowledge(args: argparse.Namespace) -> int:
    knowledge = _collector(KNOWLEDGE)
    session = Path(args.session)
    ident = identify(args)
    out = Path(args.out) if args.out else session / OUT / "knowledge"
    types = tuple(t.strip() for t in args.types.split(",")) if args.types else knowledge.TYPES
    unknown = [t for t in types if t not in knowledge.TYPES]
    if unknown:
        print(f"[collect] unknown types {unknown}; known: {list(knowledge.TYPES)}", file=sys.stderr)
        return 2
    given = knowledge.Given(Path(args.dossier) if args.dossier else None, [Path(p) for p in args.profiles or []])
    manifest = knowledge.stage(session, out, ident, given, types)
    by_type: dict[str, int] = {}
    for f in manifest["files"]:
        by_type[f["path"].split("/")[0]] = by_type.get(f["path"].split("/")[0], 0) + 1
    print(f"[collect] knowledge staged in {out}: {by_type}; skipped {len(manifest['skipped'])}")
    if args.no_push:
        return 0
    share = _share_to_push(args.cmd)  # only a push needs the share: staging is what a campaign's own step asks
    if share is None:
        return 1
    result = share.check(ident["user"])
    _print_check(result)
    if not result["ok"]:
        return 1
    remote = share.campaign_dir(ident["project"], ident["user"], ident["campaign"]) + "/knowledge"
    ok, err = share.push(knowledge.files_for_push(out, remote))
    print(f"[collect] knowledge push to {share.host}:{remote}: {'ok' if ok else _FAILED + err}")
    return 0 if ok else 1


def cmd_records(args: argparse.Namespace) -> int:
    records = _collector(RECORDS)
    session = Path(args.session)
    ident = identify(args)
    out = Path(args.out) if args.out else session / OUT / "records"
    try:
        taking = records.take_classes(args.take)
    except ValueError as e:
        print(f"[collect] {e}", file=sys.stderr)
        return 2
    if args.logs == records.WHOLE and records.LOG not in taking:
        print("[collect] --logs whole does nothing here: logs are not among what is taken (--take logs, or all)")
    try:
        manifest = records.stage(session, out, ident, [Path(p) for p in args.log or []], args.take, args.logs)
    except records.Refused as e:
        print(f"[collect] refused: {e}", file=sys.stderr)
        return 2
    totals = manifest["totals"]
    print(
        f"[collect] records staged in {out}: {totals['taken_files']} files, {totals['taken_bytes']:,} bytes; "
        f"left {totals['left_files']} files, {totals['left_bytes']:,} bytes (manifest.json says which)"
    )
    unknown = totals["by_class"].get(records.UNKNOWN, {}).get("left_files", 0)
    if unknown:
        print(f"[collect] {unknown} files are of no class the collector knows: left, and named in manifest.json")
    if args.no_push:
        return 0
    share = _collector(SHARE).Share()
    if not share.root:
        # No share is no failure here: the records are files, and whatever uploads them reads the manifest.
        print(f"[collect] no share root is set (ARBOR_SHARE_ROOT): the records stay in {out}")
        return 0
    result = share.check(ident["user"])
    _print_check(result)
    if not result["ok"]:
        return 1
    remote = share.campaign_dir(ident["project"], ident["user"], ident["campaign"]) + "/records"
    ok, err = share.push(records.files_for_push(out, remote))
    print(f"[collect] records push to {share.host}:{remote}: {'ok' if ok else _FAILED + err}")
    return 0 if ok else 1


def _not_the_campaigns_end() -> str | None:
    """Run as an ``end`` callback on a command that handed over, paused or can be resumed: what to say, since the
    campaign has not ended. ``end`` fires at every command's end since arbor.host 2.3 (arbor/interface.py)."""
    from arbor.interface import campaign_ended

    if os.environ.get("ARBOR_EVENT") != "end":
        return None
    try:
        entry = json.loads(os.environ.get("ARBOR_EVENT_JSON") or "{}")
    except ValueError:
        return None
    if not isinstance(entry, dict) or campaign_ended(entry):
        return None
    return f"this command's end is {entry.get('outcome')} ({entry.get('reason')}), not the campaign's: nothing exported"


def _root_pair(value: str) -> tuple[Path | None, Path]:
    """``FROM=TO`` as two paths; ``DIR`` (no ``=``) as no FROM and the folder to look in by file name."""
    source, sep, target = value.partition("=")
    if not sep:
        return None, Path(value)
    if not source or not target:
        raise ValueError(f"--transcript-root takes DIR or FROM=TO, not {value!r}")
    return Path(source), Path(target)


def cmd_kb(args: argparse.Namespace) -> int:
    from arbor.collect import kb

    session = args.session or os.environ.get("ARBOR_SESSION")
    if not session:
        raise ValueError("kb needs --session, or ARBOR_SESSION from a lifecycle callback")
    skip = _not_the_campaigns_end()
    if skip:
        print(f"[collect kb] {skip}")
        return 0
    out = Path(args.out) if args.out else Path(session) / OUT / "kb"
    sources = kb.Sources(
        pack_roots=[Path(p) for p in args.pack_root or []],
        campaign_logs=[Path(p) for p in args.campaign_log or []],
        validator_roots=[Path(p) for p in args.validator_root or []],
        transcript_roots=[_root_pair(v) for v in args.transcript_root or []],
    )
    summary = kb.run(
        Path(session),
        out,
        sources,
        dry_run=args.dry_run,
        stated={"bench": args.bench, "gpu": args.gpu, "precision": args.precision},
    )
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    for warning in summary.get("warnings") or []:
        print(f"[collect kb] WARNING: {warning}", file=sys.stderr)
    status = summary["collect"]["status"]
    best = (summary.get("checks") or {}).get("final_best_metric") or {}
    return 1 if status in ("error", "skipped") or best.get("agree") is False else 0


def _naming(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--session", required=True, help="the campaign's session directory")
    sp.add_argument("--config", help="the campaign config (names the model, states the target)")
    sp.add_argument("--project", help="override the project (still normalized)")
    sp.add_argument("--user", help="override the user (default: ARBOR_USER, then the login name)")
    sp.add_argument("--campaign", help="override the campaign (default: the session directory's name)")
    sp.add_argument("--out", help="local output directory (default: <session>/collector/<kind>)")
    sp.add_argument("--no-push", action=_FLAG, help="collect locally only")


def _args_check(c: argparse.ArgumentParser) -> None:
    c.add_argument("--user")


def _args_realtime(r: argparse.ArgumentParser) -> None:
    _naming(r)
    r.add_argument("--log", help="the campaign's stdout log ([arbor] lines)")
    r.add_argument("--results", help="a directory of *baseline*.json records")
    r.add_argument("--events", help="an event log to tail")
    r.add_argument(
        "--slurm-job",
        help="the campaign's Slurm job name, when its driver runs in one: "
        "the job's state, not a local process, says whether it runs",
    )
    r.add_argument("--interval", type=float, default=60.0, help="seconds between snapshots (default 60)")
    r.add_argument("--once", action=_FLAG, help="one snapshot, then exit")
    r.add_argument(
        "--stdout",
        action=_FLAG,
        help="print one snapshot as JSON on stdout and exit, writing and pushing nothing (the dashboard's local mode)",
    )


def _args_knowledge(k: argparse.ArgumentParser) -> None:
    _naming(k)
    k.add_argument("--dossier", help="the dossier directory to share")
    k.add_argument(
        "--profiles",
        action=_REPEATABLE,
        help="a profile directory (repeatable; <session>/profiles/* are always included)",
    )
    k.add_argument("--types", help=f"comma-separated subset of {','.join(_collector(KNOWLEDGE).TYPES)}")


def _args_records(rec: argparse.ArgumentParser) -> None:
    records = _collector(RECORDS)
    _naming(rec)
    rec.add_argument(
        "--log",
        action=_REPEATABLE,
        help="a log of the campaign outside its session (its stdout); its harness lines are taken (repeatable)",
    )
    rec.add_argument(
        "--take",
        help="the classes to take, comma-separated: "
        f"{', '.join(records.TAKE_NAMES)}, or all (default: records,metrics,evidence)",
    )
    rec.add_argument(
        "--logs",
        choices=records.LOG_FORMS,
        default=records.REDUCED,
        help="with --take logs, a log's form: reduced (its start, its end and its error lines; the "
        "hook trace's calls, with each prompt, each result and each long string of an input as "
        "its size and hash) or whole (compressed; it can hold a prompt). Default: reduced",
    )


def _args_kb(b: argparse.ArgumentParser) -> None:
    b.add_argument("--session", help="the session directory (default: ARBOR_SESSION, as a callback gets it)")
    b.add_argument("--out", help="where the export goes (default: <session>/collector/kb)")
    b.add_argument("--pack-root", action=_REPEATABLE, help="a directory holding the session's pack copy (repeatable)")
    b.add_argument(
        "--campaign-log", action=_REPEATABLE, help="the campaign's stdout log ([arbor] lines; repeatable, in order)"
    )
    b.add_argument("--dry-run", action=_FLAG, help="project and validate every record; publish nothing")
    b.add_argument(
        "--validator-root",
        action=_REPEATABLE,
        help="a directory holding validators the session pinned outside its pack's folder (repeatable): "
        "a file counts only with the pinned file's name and its sha256",
    )
    b.add_argument(
        "--transcript-root",
        action=_REPEATABLE,
        metavar="DIR|FROM=TO",
        help="where to read a transcript the trace names on a disk this host cannot read: DIR, the one "
        "file of its name anywhere below DIR (an unpacked archive), its sub-agents' folder beside "
        "it; or FROM=TO, the same place under TO as under FROM; repeatable. The record says it "
        "(provenance.extra transcripts_mapped); nothing of the session is edited",
    )
    b.add_argument(
        "--bench",
        help="the benchmark, for records whose identity string and config give none (a runner's "
        "own run name): stated by you, marked so in each record (provenance.extra identity_stated), and "
        "kept for good: check it with --dry-run first",
    )
    b.add_argument(
        "--gpu",
        help="the GPU's short name (mi355x), for records whose config, identity string and bench "
        "summary give none; stated and marked as --bench is",
    )
    b.add_argument(
        "--precision",
        help="the weights' precision (fp4, fp8, bf16), for records whose server_env and "
        "identity string give none; stated and marked as --bench is",
    )


class Command(NamedTuple):
    """One command: its line in the help, the collectors it needs (its own first), its options, and what runs."""

    help: str
    needs: tuple[str, ...]
    arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]


#: The commands, in the help's order. ``kb`` needs none of the other collectors: its package is imported in its run.
#: ``knowledge`` needs the share only to push, and asks for it then.
COMMANDS = {
    "check": Command(
        help="can this host reach the share and upload to it",
        needs=(SHARE, PROJECT),
        arguments=_args_check,
        run=cmd_check,
    ),
    "project": Command(
        help="the names a session would be filed under", needs=(PROJECT, SHARE), arguments=_naming, run=cmd_project
    ),
    "realtime": Command(
        help="snapshot a campaign's live state and push it",
        needs=(REALTIME, RECORDS, PROJECT, SHARE),
        arguments=_args_realtime,
        run=cmd_realtime,
    ),
    "knowledge": Command(
        help="stage what a campaign learned and push it",
        needs=(KNOWLEDGE, PROJECT),
        arguments=_args_knowledge,
        run=cmd_knowledge,
    ),
    "records": Command(
        help="stage how a campaign was started, run and steered, and push it",
        needs=(RECORDS, PROJECT, SHARE),
        arguments=_args_records,
        run=cmd_records,
    ),
    "kb": Command(
        help="store the campaign's decisions in Hyperloom's Experience KB", needs=(), arguments=_args_kb, run=cmd_kb
    ),
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    p = argparse.ArgumentParser(
        prog="python3 -m arbor.collect", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    asked = next((a for a in argv if not a.startswith("-")), None)
    try:
        for name, command in COMMANDS.items():
            sp = sub.add_parser(name, help=command.help)
            if name == asked:  # the one command that will be read: its collectors, then its options
                for needed in command.needs:
                    _collector(needed)
                command.arguments(sp)
    except NotInThisCopy as exc:
        print(
            f"[collect] `{asked}` is not in this copy of Arbor: it needs {exc}, which the copy does not carry",
            file=sys.stderr,
        )
        return 2
    args = p.parse_args(argv)
    try:
        return COMMANDS[args.cmd].run(args)
    except ValueError as exc:
        print(f"[collect] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
