# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of what a host reads (docs/hosts.md), no GPU.

    PYTHONPATH=python python3 tests/test_hosts_contract_offline.py

A host reads ruppell's files without knowing its version. On synthetic serving runs of two ranks (one recorded
in full and checked with a client file, one recorded with detail sampling), and on launches by `ruppell env`
against stand-in builds, checks that:
- each JSON file a host reads names its format under `file_format` (ruppell.formats), and the census summary
  names its two companions, which are written beside it;
- every criterion of check.json has an id, the ids are the ones docs/hosts.md lists, a process's own criteria
  name their process, and an id is found once in the run or once in each process;
- `ruppell version --json` says what this ruppell writes: the formats the files carry, the database's schema
  number as a database built here has it, the records' versions and the tool library's API number;
- the stable list (ruppell.contract) is what is written: every field of every file, the columns of the
  database's views, the options of the commands, how the lines of `check`'s summary begin, the files' names,
  and the columns of the tables of birdeye a host reads, as the registry declares them and as the CSV files
  have them; and docs/hosts.md names every one of them.
"""

import csv
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, "..", "python"))
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

from test_offline import make, make_sampled
from test_tool_contract_offline import standin_build
from test_workarounds_offline import fake_rocm

PASSED, FAILED = [], []
ENV = {**os.environ, "PYTHONPATH": PYTHON_DIR}


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def ruppell(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", "ruppell", *args], env=env or ENV, capture_output=True, text=True, timeout=600
    )


def load(*path):
    path = os.path.join(*path)
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def files_of(tmp):
    """The files a host reads, each written by the command that writes it, in every state the stable list
    speaks of. Returns {file name: its documents}, the first of each a plain one; the run directory; the two
    birdeye directories (whole, and cut to a window); and what `check` and `birdeye --window` printed."""
    from ruppell import _lib
    from ruppell.birdeye import run as birdeye

    docs = {
        k: []
        for k in (
            "check.json",
            "report.json",
            "census_summary.json",
            "census.jsonl",
            "run.json",
            "birdeye.json",
            "profile.json",
        )
    }
    said = []

    def checked(run, *args):
        p = ruppell("check", run, *args)
        said.append(p.stdout)
        docs["check.json"].append(load(run, "check.json"))

    # a run recorded in full: checked alone, with the client's phases, and against one rank too many (it fails)
    run = os.path.join(tmp, "serve")
    for r in (0, 1):
        make(os.path.join(run, f"host-10{r}"), rank=r, engine=True, side_late=True)
    checked(run, "--expect-ranks", "2")
    for name in ("report.json", "census_summary.json"):
        docs[name].append(load(run, name))
    # step r begins on the host at sdk ns 99940 + 8200 r, and sdk = realtime + 1e9 (test_offline's clock)
    begin = [(99940 + 8200 * r - 10**9) / 1e9 for r in range(5)]
    client = os.path.join(tmp, "client.json")
    with open(client, "w") as f:
        json.dump(
            {
                "phases": {
                    "aiperf_profiling": [[begin[0] - 1e-8, begin[0] + 4e-6], [begin[2] - 1e-8, begin[2] + 4e-6]]
                },
                "in_flight_time_weighted": {"aiperf_profiling": 2.0},
            },
            f,
        )
    checked(run, "--expect-ranks", "2", "--aiperf", client)
    docs["census_summary.json"].append(load(run, "census_summary.json"))
    with open(os.path.join(run, "census.jsonl"), encoding="utf-8") as f:
        docs["census.jsonl"] = [json.loads(x) for x in f]
    checked(run, "--expect-ranks", "3")
    # a run recorded with detail sampling: a criterion warns
    sampled = os.path.join(tmp, "sampled")
    for pdir in make_sampled(sampled).values():
        # each rank records the detail rule its adapter applied, as a traced process does in its context
        with open(os.path.join(pdir, "defs.tsv"), "a") as f:
            f.write(
                "0\tcontext\tdetail_rule\t"
                + json.dumps(
                    {
                        "value": {
                            "detail": [3, 12],
                            "covers": ["decode"],
                            "kinds": {},
                            "skip": ["prefill", "mixed", "empty"],
                        }
                    }
                )
                + "\n"
            )
    checked(sampled, "--expect-ranks", "2")

    whole = birdeye(run, out=os.path.join(tmp, "birdeye"))["out"]
    docs["birdeye.json"].append(load(whole, "birdeye.json"))
    docs["profile.json"].append(load(whole, "profile.json"))
    cut = os.path.join(tmp, "birdeye-window")
    p = ruppell("birdeye", run, "--window", "+0:", "--out", cut)
    printed = json.JSONDecoder().raw_decode(p.stdout)[0] if p.returncode == 0 else {}  # then a line: REPORT.md's path
    docs["birdeye.json"].append(load(cut, "birdeye.json"))
    docs["profile.json"].append(load(cut, "profile.json"))
    # a report of the sampled run: the check it carries warns
    of_sampled = birdeye(sampled, out=os.path.join(tmp, "birdeye-sampled"))["out"]
    docs["birdeye.json"].append(load(of_sampled, "birdeye.json"))
    docs["profile.json"].append(load(of_sampled, "profile.json"))

    # launches: on a version ruppell has been run on, on one it has not (confirmed by the flag), and with a
    # library of another build under RUPPELL_FAIL_OPEN=1 (the command runs untraced)
    base = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("RUPPELL_", "ROCP_", "DEBUG_CLR_")) and k not in ("PYTHONPATH", "LD_PRELOAD")
    }
    for name, version, abi, flags, extra in (
        ("plain", "7.2.4-1", _lib.ABI, (), {}),
        ("untested", "7.3.1", _lib.ABI, ("--allow-untested",), {}),
        ("untraced", "7.2.4-1", _lib.ABI + 1, (), {"RUPPELL_FAIL_OPEN": "1"}),
    ):
        rocm, build, out = (os.path.join(tmp, f"{x}-{name}") for x in ("rocm", "build", "launched"))
        fake_rocm(rocm, rocm=version)
        standin_build(build, abi=abi)
        with open(os.path.join(build, "PLATFORM"), "w") as f:
            f.write("rocm\n")
        p = ruppell(
            "env",
            *flags,
            "--out",
            out,
            "--",
            "python3",
            "-c",
            "pass",
            env={**base, "PYTHONPATH": PYTHON_DIR, "ROCM_PATH": rocm, "RUPPELL_BUILD": build, **extra},
        )
        check(
            p.returncode == 0,
            f"`ruppell env` writes a run.json against a stand-in build, {name} ({p.stderr.strip()[-160:]})",
        )
        docs["run.json"].append(load(out, "run.json"))
    return docs, run, (whole, cut), said, printed


def at(doc, path):
    """A field's values in a document, and how many of the places it belongs in lack it. ``<x>`` is any key,
    ``[]`` each element of a list."""
    nodes, lacking = [doc], 0
    for part in path.split("."):
        each, key, found = part.endswith("[]"), part[:-2] if part.endswith("[]") else part, []
        for n in nodes:
            if not isinstance(n, dict) or not (n if key.startswith("<") else key in n):
                lacking += 1
                continue
            for v in n.values() if key.startswith("<") else [n[key]]:
                found.extend(v if each and isinstance(v, list) else [v])
        nodes = found
    return nodes, lacking


def main():
    from ruppell import contract, formats

    with tempfile.TemporaryDirectory() as tmp:
        docs, run, (whole, cut), said, printed = files_of(tmp)
        first = {name: d[0] if d else None for name, d in docs.items() if name != "census.jsonl"}
        check(
            all(d is not None for v in docs.values() for d in v) and all(docs.values()),
            f"every file is written ({sorted(k for k, v in docs.items() if not v or None in v)} missing)",
        )
        named = {name: (d or {}).get(formats.KEY) for name, d in first.items()}
        check(
            all(named[name] == formats.of(name) for name in first),
            f"each JSON file a host reads names its format ({named})",
        )
        check(
            all(v.startswith("ruppell.") and v.rsplit("/", 1)[1].isdigit() for v in formats.FILES.values())
            and len(set(formats.FILES.values())) == len(formats.FILES),
            "a format is ruppell.<name>/<number>, and no two files share one",
        )
        companions = (first["census_summary.json"] or {}).get("files")
        check(
            companions == {n: formats.of(n) for n in ("census.jsonl", "census_scopes.npz")}
            and all(os.path.exists(os.path.join(run, n)) for n in companions or {"missing": 1}),
            f"the census summary names its companions, which are beside it ({companions})",
        )

        # a criterion's id and process: what a host finds it by, where its name is prose
        from ruppell.validate import run_check

        crit = first["check.json"]["criteria"]
        ids = [cid for _, cid in run_check.IDS]
        check(
            len(set(ids)) == len(ids) and all(cid and cid == cid.lower() and " " not in cid for cid in ids),
            "the ids are distinct lower-case words",
        )
        check(
            {"merge", "schema", "census", "witness"} <= set(ids),
            "the four criteria named by one word keep that word as their id",
        )
        check(
            all(v.get("id") in ids for v in crit.values()),
            f"every criterion has an id ({sorted(k for k, v in crit.items() if v.get('id') not in ids)} without)",
        )
        own = {k: v for k, v in crit.items() if "process" in v}
        check(
            own
            and all(k.startswith(v["process"] + ": ") for k, v in own.items())
            and {v["process"] for v in own.values()} == {"rank 0 (worker)", "rank 1 (worker)"},
            f"a process's own criteria name their process ({len(own)} of {len(crit)})",
        )
        seen = [(v.get("process"), v["id"]) for v in crit.values()]
        check(len(set(seen)) == len(seen), "an id is found once in the run, or once in each process")
        by_id = {v["id"]: k for k, v in crit.items() if "process" not in v}
        check(
            by_id.get("merge") == "merge"
            and by_id.get("workers") == "worker_processes_with_engine_steps"
            and by_id.get("load", "").startswith("running requests")
            and by_id.get("census") == "census"
            and by_id.get("traced_steps", "").startswith("traced steps:")
            and "token_cadence" in by_id,
            "the run's criteria by id: workers, merge, load, census, traced_steps, token_cadence",
        )
        page = open(os.path.join(HERE, "..", "docs", "hosts.md"), encoding="utf-8").read()
        check(
            all(f"`{cid}`" in page for cid in ids),
            f"docs/hosts.md lists every id ({[c for c in ids if f'`{c}`' not in page]} missing)",
        )
        check(
            all(run_check.criterion_id(k) == v["id"] for k, v in crit.items())
            and run_check.criterion_id("no such criterion") is None,
            "an id comes from the criterion's name, and a name no one knows has none",
        )

        # one call tells a host what this ruppell writes
        import ruppell as package
        from ruppell import _lib, db

        p = ruppell("version", "--json")
        info = json.loads(p.stdout) if p.returncode == 0 else {}
        check(
            p.returncode == 0
            and info.get("version") == package.__version__
            and info.get("file_formats") == formats.FILES,
            f"`ruppell version --json`: the version and the files' formats ({info.get('version')})",
        )
        built = db.info(run)["meta"].get("schema_version")
        check(
            str(info.get("database_schema")) == built
            and info.get("tool_abi") == _lib.ABI
            and set(info.get("record_version", {})) == {"rocm"},
            f"and the database's schema number as a database built here has it ({built}), the records' versions, the tool's API number",
        )
        check(
            set(info)
            == {"version", "commit", "file_formats", "database_schema", "record_format", "record_version", "tool_abi"},
            f"its keys ({sorted(info)})",
        )
        q = ruppell("version")
        check(
            q.returncode == 0 and q.stdout.strip().startswith(f"ruppell {package.__version__}"),
            "`ruppell version`: one line",
        )

        # ---- the stable list: what is written is what ruppell.contract names ---------------------------------
        check(
            set(contract.FIELDS) == set(docs)
            and set(contract.FIELDS) <= set(formats.FILES)
            and all(v[0] == formats.KEY for k, v in contract.FIELDS.items() if k != "census.jsonl"),
            "the list covers the files a host reads, and each JSON file's first stable field is its format",
        )
        for name, fields in contract.FIELDS.items():
            always = [f for f in fields if not f.endswith("?")]
            bad = sorted({f for f in always for d in docs[name] if d is not None and (at(d, f)[1] or not at(d, f)[0])})
            check(
                not bad,
                f"{name}: every stable field is in every one written, wherever it belongs "
                f"({len(always)} fields, {len(docs[name])} written; {bad} not)",
            )
            sometimes = [f[:-1] for f in fields if f.endswith("?")]
            never = [f for f in sometimes if not any(at(d, f)[0] for d in docs[name] if d is not None)]
            if sometimes:
                check(
                    not never,
                    f"{name}: every field that is there only when it has something to say is seen "
                    f"({len(sometimes)} fields; {never} never)",
                )
        v = docs["run.json"]
        check(
            len(v) == 3
            and all(v)
            and "untested" not in v[0]
            and "untraced" not in v[0]
            and v[1].get("untested", {}).get("version") == "7.3.1"
            and v[2].get("mode") == "off"
            and v[2].get("untraced"),
            "run.json says `untested` and `untraced` only on the launch that is",
        )
        w = (docs["birdeye.json"][1] or {}).get("window") or {}
        check(
            printed.get("window") == w
            and len(w.get("steps") or ()) == 2
            and w.get("steps_in_window", 0) > 0
            and not (docs["birdeye.json"][0] or {}).get("window"),
            f"a report cut to a window says so in birdeye.json and in what `ruppell birdeye` prints, and a whole one does not ({w})",
        )
        carried = [(d or {}).get("check") or {} for d in docs["birdeye.json"]]
        check(
            all(c.get("of") == "the whole run" and c.get("ok") is False and c.get("from") for c in carried)
            and printed.get("check") == carried[1]
            and [x["id"] for x in carried[2].get("warnings", [])] == ["traced_steps"],
            "a run's report carries the run's check, in birdeye.json and in what `ruppell birdeye` prints",
        )

        con = db.connect(run)
        try:
            for view, cols in contract.VIEWS.items():
                has = [r[0] for r in con.execute(f"DESCRIBE {view}").fetchall()]
                check(
                    set(cols) <= set(has),
                    f"the view {view} has the columns a host names ({sorted(set(cols) - set(has))} missing)",
                )
        finally:
            con.close()

        for cmd, options in contract.COMMANDS.items():
            text = ruppell(cmd, "--help").stdout
            lacks = [o for o in options if not re.search(r"(?<![\w-])" + re.escape(o) + r"(?![\w-])", text)]
            check(not lacks, f"`ruppell {cmd}` takes {', '.join(options)} ({lacks} not in its --help)")

        lines = [x for out in said for x in out.splitlines() if x.strip() and not x.endswith("check.json")]
        begins = contract.SUMMARY_LINES
        check(
            lines
            and all(x.startswith(begins) for x in lines)
            and all(any(x.startswith(b) for x in lines) for b in begins)
            and all(out.startswith(begins[0]) for out in said),
            f"every line of `check`'s summary begins one of the ways listed, and each way is seen ({len(lines)} lines of {len(said)} checks)",
        )
        result = {
            "ok": False,
            "criteria": {
                "a": {"pass": False, "status": "s", "action": "do it"},
                "b": {"pass": None, "warning": True, "status": "s", "action": "do it"},
            },
        }
        check(
            run_check.summary(result).splitlines()[1:]
            == ["  failed: a", "    why: s", "    do: do it", "  warning: b", "    why: s", "    do: do it"],
            "and under a criterion that failed or warns: its name, why, what to do",
        )

        check(
            all(os.path.exists(os.path.join(run, n)) for n in contract.RUN_FILES)
            and all(os.path.exists(os.path.join(d, n)) for d in (whole, cut) for n in contract.BIRDEYE_FILES),
            "the files a host looks for by name are in the run directory and in a birdeye directory",
        )

        from ruppell.birdeye import tables

        declared = {t["name"]: t["columns"] for t in tables.describe()}
        gone = {n: [c for c in cols if c not in declared.get(n, ())] for n, cols in contract.TABLES.items()}
        check(
            not any(gone.values()),
            f"birdeye declares every table and column a host reads "
            f"({len(contract.TABLES)} tables, {sum(map(len, contract.TABLES.values()))} columns; "
            f"{ {n: c for n, c in gone.items() if c} } not)",
        )
        written = {}
        for n, cols in contract.TABLES.items():
            path = os.path.join(whole, n + ".csv")
            if os.path.exists(path):
                with open(path, encoding="utf-8", newline="") as f:
                    header = next(csv.reader(f))
                written[n] = [c for c in cols if c not in header]
        check(
            len(written) >= 9 and not any(written.values()),
            f"and the tables written have them as their CSV's header ({len(written)} written; { {n: c for n, c in written.items() if c} } not)",
        )
        check(
            all(n[:-4] in contract.TABLES for n in contract.BIRDEYE_FILES if n.endswith(".csv")),
            "a table a host looks for by its file's name is one whose columns are held",
        )

        # ---- docs/hosts.md names everything in the list -------------------------------------------------------
        want = [f.rstrip("?") for v in contract.FIELDS.values() for f in v]
        want += list(contract.FIELDS) + list(contract.RUN_FILES) + list(contract.BIRDEYE_FILES)
        want += list(contract.VIEWS) + [c for v in contract.VIEWS.values() for c in v]
        want += [f"ruppell {c}" for c in contract.COMMANDS] + [o for v in contract.COMMANDS.values() for o in v]
        want += [b.strip() for b in contract.SUMMARY_LINES] + list(contract.TABLES)
        check(
            all(f"`{x}`" in page for x in want),
            f"docs/hosts.md names every stable field, file, view, column, command, option and table "
            f"({len(set(want))} names; {sorted({x for x in want if f'`{x}`' not in page})} missing)",
        )
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
