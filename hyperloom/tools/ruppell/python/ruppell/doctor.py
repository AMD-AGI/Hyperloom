# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`ruppell doctor`: the preflight. Is this environment ready to be traced, before a server is started in it?

    python -m ruppell doctor [--build DIR] [--out DIR] [--no-smoke] [--allow-untested] [--json]

Run it where the traced program will run: in its image, with its Python. It starts no server. It looks at what
`ruppell run` would look at, and then runs a short traced program with a graph replay, because a build that
compiles says little: a trace can still fail at its first graph replay.

| Check | What it looks at |
| --- | --- |
| `build` | the libraries are there, are this package's build, and are as `ruppell build` left them |
| `platform` | the platform's versions, and whether ruppell has been run on them |
| `switches` | every `RUPPELL_` switch in the environment has a value its reader takes |
| `workarounds` | each workaround's decision here |
| `frameworks` | the serving frameworks installed, and how each would load its adapter |
| `analysis` | what the analysis commands need (they may run elsewhere) |
| `records` | the directory records would go to can be written, and has room |
| `smoke` | the graph probe under `ruppell run`: it ends, its records are complete, none dropped. A program that dies of a signal is run again, three times at most: one that then passes is a warning |
| `smoke_torch` | the same with a PyTorch graph, when the environment has torch |

A check is `ok`, `warn` (tracing works; something is worth knowing), `fail` (a trace here would fail, or be
wrong without saying so) or `not run`. Exit status 0 without a `fail`, 1 with one. `--json` prints the checks
as JSON (`ruppell.doctor/1`), and with `--out` they are also written to OUT/doctor.json: `ok`, and `checks`,
each with `id`, `result` (one of the four words), `found` and `action`. The names are check.json's, where a
criterion has an `id` and an `action`; `result` is not check.json's `status`, which is a sentence.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from ruppell import _lib, build, formats, switches, versions, workarounds
from ruppell.refusal import Refusal

log = logging.getLogger(__name__)

#: the checks' names, in the order they run
CHECK_BUILD = "build"
CHECK_PLATFORM = "platform"
CHECK_SWITCHES = "switches"
CHECK_ANALYSIS = "analysis"
CHECK_RECORDS = "records"
CHECK_SMOKE = "smoke"
CHECK_SMOKE_TORCH = "smoke_torch"

OK, WARN, FAIL, NOT_RUN = "ok", "warn", "fail", "not run"
FILE = "doctor.json"
#: free space below which the records check warns: a served model's sampled run writes tens of gigabytes
ROOM_BYTES = 10 << 30
#: the graph probe's steps in the smoke run: a second of work, a graph replay in each
PROBE_STEPS = 200
SMOKE_TIMEOUT_S = 300
#: a smoke program that dies of a signal is run again, this many times in all: a crash that comes and goes is
#: told as a warning, one that always comes as a failure
SMOKE_TRIES = 3
#: the analysis commands' needs: (module, the least version, what is lost below it)
ANALYSIS = (
    ("numpy", None, None),
    ("pyarrow", None, None),
    ("duckdb", (2, 0), "the database commands run many times slower on an older DuckDB"),
)


def _check(name: str, status: str, found: str, do: str = "", **more: Any) -> Dict[str, Any]:
    """One check's record, with a criterion's names in check.json: ``id`` the check's stable name, ``result``
    one of ok, warn, fail and not run, ``found`` what was seen, ``action`` what to do about it."""
    return {"id": name, "result": status, "found": found, "action": do, **more}


def _dist_version(name: str) -> Optional[str]:
    """an installed distribution's version, without importing it (a serving framework's import is heavy)"""
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:  # not installed, or no metadata
        log.debug("no version in a package's metadata", exc_info=True)
        return None


def _plugins_registered() -> Dict[str, bool]:
    """whether each framework's entry-point group has ruppell's plugin (an installed ruppell declares them)"""
    from importlib import metadata

    from ruppell import cli

    out = {}
    for group, target in cli.PLUGINS.items():
        try:
            eps = metadata.entry_points()
            found = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, [])
            out[group] = any(ep.value == target for ep in found)
        except Exception:
            log.debug("the entry points were not read", exc_info=True)
            out[group] = False
    return out


def check_build(build_dir: str, commit: Optional[str]) -> Dict[str, Any]:
    tool, marker = (os.path.join(build_dir, n) for n in build.LAUNCH)
    missing = [p for p in (tool, marker) if not os.path.exists(p)]
    if missing:
        return _check(
            CHECK_BUILD,
            FAIL,
            f"{missing[0]} not found",
            f"build the runtime: python -m ruppell build --out {build_dir}",
        )
    mark = _lib.built(tool)
    stale = _lib.another_build(mark, commit)
    if stale:
        return _check(
            CHECK_BUILD,
            FAIL,
            f"{tool} is not this package's build: {stale}",
            f"build it again from this tree: python -m ruppell build --out {build_dir}",
            tool=mark,
        )
    try:
        m = build.manifest(build_dir)
        changed = build.differs(build_dir, build.ARTIFACTS)
    except Refusal as e:
        return _check(CHECK_BUILD, FAIL, str(e), f"python -m ruppell build --out {build_dir}", tool=mark)
    if changed:
        return _check(
            CHECK_BUILD,
            FAIL,
            f"{build_dir} is not as `ruppell build` left it: {', '.join(changed)} changed since ({build.MANIFEST})",
            f"build again: python -m ruppell build --out {build_dir}",
            tool=mark,
            changed=changed,
        )
    what = f"version {mark['version']}, commit {(mark['commit'] or 'unknown')[:12]}, C API {mark['abi']}"
    if not (mark["commit"] and commit):
        return _check(
            CHECK_BUILD,
            WARN,
            f"{what}; this package's commit: {commit or 'unknown'}: only the number of "
            "the C API could be held against the package",
            "build from a tree that knows its commit (a git checkout, or an archive made by git archive)",
            tool=mark,
        )
    if m is None:
        return _check(
            CHECK_BUILD,
            OK,
            f"{what}; no {build.MANIFEST} (built by runtime/build.sh alone): the other "
            "files were not held against a build",
            tool=mark,
        )
    return _check(
        CHECK_BUILD,
        OK,
        f"{what}; {len(m['artifacts'])} files as built ({build.MANIFEST})",
        tool=mark,
        artifacts=sorted(m["artifacts"]),
    )


def check_platform(env: Dict[str, str], platform: str, tool: str) -> Dict[str, Any]:
    found = versions.at_launch(env, platform, tool)
    sup = versions.supported(found, platform)
    said = "; ".join(versions.describe(found))
    if sup["run_on"] is None:
        return _check(CHECK_PLATFORM, FAIL, f"{platform}: not a platform ruppell runs on", "", versions=found)
    span = versions.span(sup["run_on"])
    if sup["supported"] is True:
        return _check(
            CHECK_PLATFORM,
            OK,
            f"{sup['run_on']['component']} {sup['version']}, which ruppell has been run on ({span}); {said}",
            versions=found,
            supported=sup,
        )
    if sup["supported"] is False:
        return _check(
            CHECK_PLATFORM,
            WARN,
            f"{sup['run_on']['component']} {sup['version']} is not a version ruppell "
            f"has been run on ({span}): a trace there is untested; {said}",
            "`ruppell run` asks before it traces there: pass --allow-untested (or set "
            "RUPPELL_ALLOW_UNTESTED=1), and check the run with `ruppell check`",
            versions=found,
            supported=sup,
        )
    if platform == "rocm":
        return _check(
            CHECK_PLATFORM,
            WARN,
            f"ROCm's version could not be read ({found['rocm']['source']}), so nothing "
            f"says whether ruppell has been run on it ({span}); {said}",
            "set ROCM_PATH to the ROCm the program runs on (ROCm installed as Python packages: `rocm-sdk path --root`)",
            versions=found,
            supported=sup,
        )
    return _check(
        CHECK_PLATFORM,
        OK,
        f"{sup['run_on']['component']}: its version is not known before a launch (ruppell "
        f"has been run on {span}); the smoke run shows what the tool finds; {said}",
        versions=found,
        supported=sup,
    )


def check_switches(env: Dict[str, str]) -> Dict[str, Any]:
    e = dict(env)
    names = sorted(k for k in e if k.startswith("RUPPELL_"))
    try:
        said = switches.check(e)
    except Refusal as r:
        return _check(CHECK_SWITCHES, FAIL, str(r), "give the switch a value its reader takes (README, the switches)")
    if said:
        return _check(CHECK_SWITCHES, WARN, "; ".join(said), "say the value as the switch's own words, to be sure")
    return _check(CHECK_SWITCHES, OK, f"{len(names)} set" + (f": {', '.join(names)}" if names else ""))


def check_workarounds(env: Dict[str, str], platform: str, versions_found: Dict[str, Any]) -> Dict[str, Any]:
    try:
        decisions = workarounds.decide_all(dict(env), versions_found, platform)
    except Refusal as r:
        return _check("workarounds", FAIL, str(r), "see `ruppell workarounds`")
    rows = {n: d.as_dict() for n, d in decisions.items()}
    on = sorted(n for n, d in rows.items() if d.get("applied"))
    return _check(
        "workarounds", OK, f"{len(on)} of {len(rows)} apply here" + (f": {', '.join(on)}" if on else ""), decisions=rows
    )


def check_frameworks() -> Dict[str, Any]:
    have = {n: _dist_version(n) for n in versions.FRAMEWORKS}
    have = {n: v for n, v in have.items() if v}
    if not have:
        return _check(
            "frameworks",
            OK,
            "no serving or training framework ruppell has an adapter for is installed: a "
            "program is traced with the scopes it opens itself",
        )
    reg = _plugins_registered()
    groups = {"vllm": "vllm.general_plugins", "sglang": "sglang.srt.plugins"}
    parts = []
    for n, v in have.items():
        g = groups.get(n)
        if g is None:
            parts.append(f"{n} {v}")
        elif reg.get(g):
            parts.append(f"{n} {v} (ruppell's plugin is registered: an installed ruppell)")
        else:
            parts.append(
                f"{n} {v} (ruppell's plugin is not registered here: `ruppell run` declares it for its "
                "command; a host that starts the server itself takes `ruppell env --plugins`)"
            )
    return _check(
        "frameworks",
        OK,
        "; ".join(parts),
        "`ruppell check` on a run fails when an adapter did not attach (adapters attached)",
        installed=have,
        plugins_registered=reg,
    )


def check_analysis() -> Dict[str, Any]:
    missing, old, have = [], [], []
    for mod, least, lost in ANALYSIS:
        if importlib.util.find_spec(mod) is None:
            missing.append(mod)
            continue
        v = _dist_version(mod) or "?"
        have.append(f"{mod} {v}")
        got = versions.parse(v)
        if least and got and got[: len(least)] < least:
            old.append(f"{mod} {v} is older than {'.'.join(map(str, least))}: {lost}")
    here = f"Python {sys.version_info[0]}.{sys.version_info[1]}"
    if missing:
        return _check(
            CHECK_ANALYSIS,
            WARN,
            f"{here}; not installed: {', '.join(missing)}. Tracing needs none of them; "
            "`ruppell check`, `db`, `birdeye`, `sql` and `rules` do",
            "install them here (pip install duckdb pyarrow numpy), or analyse the run somewhere that has them",
            missing=missing,
        )
    if old:
        return _check(CHECK_ANALYSIS, WARN, f"{here}; {'; '.join(old)}", "upgrade it (DuckDB 2 needs Python 3.11)")
    return _check(CHECK_ANALYSIS, OK, f"{here}; {', '.join(have)}")


def check_records(out: str) -> Dict[str, Any]:
    d = out
    while d and not os.path.isdir(d):
        d = os.path.dirname(d)
    d = d or "."
    if not os.access(d, os.W_OK):
        return _check(
            CHECK_RECORDS,
            FAIL,
            f"{d} cannot be written by uid {os.getuid()}",
            "give --out a directory the traced program's user can write, on a local disk",
        )
    free = shutil.disk_usage(d).free
    gb = free / (1 << 30)
    if free < ROOM_BYTES:
        return _check(
            CHECK_RECORDS,
            WARN,
            f"{d}: {gb:.1f} GiB free",
            "a served model's records run to tens of GiB: sample (RUPPELL_DETAIL=K/N), or give --out a larger disk",
            free_bytes=free,
        )
    return _check(CHECK_RECORDS, OK, f"{d} can be written; {gb:.0f} GiB free", free_bytes=free)


def _metas(run: str) -> List[Dict[str, Any]]:
    out = []
    for p in sorted(glob.glob(os.path.join(run, "*", "meta.json"))):
        try:
            with open(p) as f:
                out.append(json.load(f))
        except (OSError, ValueError):
            out.append({"unreadable": p})
    return out


def died_of(rc: int) -> Optional[int]:
    """The signal a command died of, from its exit status as `ruppell run` passes it on (a child's -N leaves
    the wrapper as 256-N) or as a shell does (128+N); None when it exited by itself."""
    if rc < 0:
        return -rc
    if rc > 192:
        return 256 - rc
    if rc > 128:
        return rc - 128
    return None


def judge_smoke(name: str, rc: int, run: str, output: str) -> Dict[str, Any]:
    """A smoke run's verdict from its exit status and its records: it ended, a process recorded kernel
    dispatches, every process's records are complete, and none was dropped or failed to be written."""
    last = (output.strip().splitlines() or [""])[-1][:300]
    if rc != 0:
        how = f"died of signal {died_of(rc)}" if died_of(rc) else f"exited {rc}"
        return _check(
            name,
            FAIL,
            f"the traced program {how}: {last}",
            "run it without ruppell: if it passes untraced, report the pair of versions above",
            rc=rc,
        )
    metas = _metas(run)
    kernels = [m for m in metas if (m.get("records") or {}).get("dispatch", 0) > 0]
    if not kernels:
        return _check(
            name,
            FAIL,
            f"the program ran, and no kernel dispatch was recorded ({len(metas)} traced processes): {last}",
            "the tool did not start in the program: see its lines above",
            rc=rc,
        )
    bad = [
        m
        for m in metas
        if not m.get("final") or m.get("dropped_records") or m.get("flush_failures") or m.get("write_errors")
    ]
    if bad:
        m = bad[0]
        return _check(
            name,
            FAIL,
            f"records incomplete: final {m.get('final')}, dropped {m.get('dropped_records')}, "
            f"failed flushes {m.get('flush_failures')}, write errors {m.get('write_errors')}",
            "give --out a faster, local disk",
            rc=rc,
        )
    n = sum(m["records"]["dispatch"] for m in kernels)
    untested = [m for m in metas if m.get("sdk_tested") is False]
    facts = {
        k: kernels[0].get(k) for k in ("platform", "sdk_version", "runtime_version", "sdk_tested") if k in kernels[0]
    }
    if untested:
        return _check(
            name,
            WARN,
            f"{n} kernel dispatches recorded, complete; the tool has not been tested with what it found: {facts}",
            "check a real run with `ruppell check`",
            dispatches=n,
            tool_found=facts,
            rc=rc,
        )
    return _check(
        name,
        OK,
        f"{n} kernel dispatches recorded, complete, none dropped; the tool found {facts}",
        dispatches=n,
        tool_found=facts,
        rc=rc,
    )


class Launch(NamedTuple):
    """How a smoke run is launched: the build it runs under, the folder its runs go into, its environment, and
    whether an SDK that was not tested is allowed."""

    build_dir: str
    work: str
    env: Dict[str, str]
    allow_untested: bool = False


def smoke(
    name: str, command: List[str], launch: Launch, once: Optional[Callable[..., Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """``command`` under `ruppell run`, SMOKE_TRIES times at most while it dies of a signal. A program that
    passes after it died is a warning: tracing can crash it here, not every time. ``once``: one try (a test's
    stand-in)."""
    once = once or _smoke_once
    died = []
    for attempt in range(1, SMOKE_TRIES + 1):
        c = once(name, command, launch._replace(work=os.path.join(launch.work, f"try{attempt}")))
        sig = died_of(c["rc"]) if c.get("rc") is not None else None
        if sig is None:
            break
        died.append(sig)
    c["tries"] = attempt
    if died and c["result"] in (OK, WARN):
        c["result"] = WARN
        c["found"] = (
            f"the traced program died of signal {died[0]} in {len(died)} of {attempt} tries, then passed: " + c["found"]
        )
        c["action"] = (
            "tracing can crash this program here, not every time. If a served run dies the same way, run it "
            "untraced to compare, and report the platform's versions above"
        )
    elif died:
        c["found"] = f"in each of {attempt} tries: " + c["found"]
    return c


def _smoke_once(name: str, command: List[str], launch: Launch) -> Dict[str, Any]:
    """``command`` under `ruppell run`, into the launch's folder, ``name``. The launch's refusals are a verdict
    too."""
    run = os.path.join(launch.work, name)
    e = dict(launch.env)
    e.pop("RUPPELL_FAIL_OPEN", None)  # a refusal here must show, not run untraced
    e["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + (
        os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else ""
    )
    args = [sys.executable, "-m", "ruppell", "run", "--build", launch.build_dir, "--out", run]
    if launch.allow_untested:
        args.append("--allow-untested")
    try:
        r = subprocess.run(
            args + ["--"] + command,
            env=e,
            capture_output=True,
            text=True,
            timeout=SMOKE_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return _check(
            name,
            FAIL,
            f"the traced program did not end in {SMOKE_TIMEOUT_S} s",
            "run it without ruppell: if it ends untraced, report the pair of versions above",
            rc=None,
        )
    output = (r.stdout or "") + (r.stderr or "")
    if r.returncode == 2 and "ruppell run:" in output and not os.path.isdir(run):
        line = next(ln for ln in output.splitlines() if "ruppell run:" in ln)
        return _check(name, FAIL, f"the launch refused: {line[:400]}", "what the line says; docs/refusals.md", rc=2)
    return judge_smoke(name, r.returncode, run, output)


def run(
    build_dir: str,
    out: Optional[str] = None,
    do_smoke: bool = True,
    allow_untested: bool = False,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Every check, in order. Returns {"file_format", "ok", "checks": [...]}."""
    from ruppell import cli

    env = dict(os.environ if env is None else env)
    build_dir = os.path.abspath(build_dir)
    checks = [check_build(build_dir, cli._commit())]
    built = checks[0]["result"] != FAIL
    platform = cli._platform(build_dir)
    tool = os.path.join(build_dir, build.LAUNCH[0])
    p = check_platform(env, platform, tool if built else None)
    checks.append(p)
    checks.append(check_switches(env))
    checks.append(check_workarounds(env, platform, p.get("versions") or {}))
    checks.append(check_frameworks())
    checks.append(check_analysis())
    checks.append(check_records(os.path.abspath(out) if out else tempfile.gettempdir()))
    probe = os.path.join(build_dir, "graph_probe")
    demo = os.path.join(build.REPO, "examples", "torch_graph_demo.py")
    if not do_smoke:
        checks.append(_check(CHECK_SMOKE, NOT_RUN, "--no-smoke"))
    elif not built:
        checks.append(_check(CHECK_SMOKE, NOT_RUN, "no usable build"))
    else:
        work = tempfile.mkdtemp(prefix="ruppell-doctor-")
        launch = Launch(build_dir, work, env, allow_untested)
        try:
            if os.path.exists(probe):
                checks.append(smoke(CHECK_SMOKE, [probe, str(PROBE_STEPS)], launch))
            else:
                checks.append(
                    _check(
                        CHECK_SMOKE,
                        NOT_RUN,
                        f"{probe} not built (a build without the probes)",
                        "build with the probes for a preflight: python -m ruppell build",
                    )
                )
            if importlib.util.find_spec("torch") is None:
                checks.append(_check(CHECK_SMOKE_TORCH, NOT_RUN, "no torch in this Python"))
            elif not os.path.exists(demo):
                checks.append(
                    _check(CHECK_SMOKE_TORCH, NOT_RUN, "this ruppell has no examples beside it (an installed package)")
                )
            else:
                checks.append(smoke(CHECK_SMOKE_TORCH, [sys.executable, demo], launch))
        finally:
            shutil.rmtree(work, ignore_errors=True)
    result = {formats.KEY: formats.of(FILE), "ok": not any(c["result"] == FAIL for c in checks), "checks": checks}
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, FILE), "w") as f:
            json.dump(result, f, indent=2, default=str)
            f.write("\n")
    return result


def cmd(a) -> int:
    res = run(a.build, out=a.out, do_smoke=not a.no_smoke, allow_untested=a.allow_untested)
    if a.json:
        print(json.dumps(res, indent=2, default=str))
    else:
        for c in res["checks"]:
            print(f"{c['result']:8}{c['id']}: {c['found']}")
            if c["action"] and c["result"] in (WARN, FAIL):
                print(f"        do: {c['action']}")
        count = {s: sum(1 for c in res["checks"] if c["result"] == s) for s in (OK, WARN, FAIL, NOT_RUN)}
        print(
            f"ruppell doctor: {'ok' if res['ok'] else 'FAILED'} ({count[OK]} ok, {count[WARN]} with a warning, "
            f"{count[FAIL]} failed, {count[NOT_RUN]} not run)"
        )
    return 0 if res["ok"] else 1
