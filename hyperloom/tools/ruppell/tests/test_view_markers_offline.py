# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The viewer's markers, offline (ruppell/view/markers.py): notes on the timeline, kept with the run.

    PYTHONPATH=python python3 tests/test_view_markers_offline.py

The store:
- a marker added, listed, changed and removed, with absolute times in the file and times from the origin on
  the wire, and the fields it refuses;
- a stale revision refused, with the marker as it is now;
- two viewers adding at once, from threads and from processes: every marker kept, with its own id;
- a lock left by a dead viewer broken, and a live one waited for;
- a run directory that cannot be written: markers kept in memory, and the API saying so;
- a file it cannot read left as it is.

On the viewer's synthetic run (ruppell/view/synth.py):
- `ruppell index` run again keeps the markers;
- the HTTP API answers GET, POST, PATCH and DELETE, and refuses a write from another origin or not in JSON;
- the page has the Markers tab and its module.
"""

import json
import logging
import multiprocessing
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from ruppell.view import index as vindex, markers as vmarkers, synth
from ruppell.view.markers import MarkerError, Markers

log = logging.getLogger(__name__)

PASS = FAIL = 0
ORIGIN = 1_800_000_000_123_456_789


def check(ok, what):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ok   {what}")
    else:
        FAIL += 1
        print(f"  FAIL {what}")


def refused(fn, status, what):
    try:
        fn()
    except MarkerError as e:
        check(e.status == status, f"{what}: {status} ({e})")
        return e
    check(False, f"{what}: refused")
    return None


def store(tmp):
    print("the store")
    vd = os.path.join(tmp, "store", "view")
    os.makedirs(vd)
    st = Markers(vd, ORIGIN, {"rank0": 5, "rank1": 5}, user="alice")
    r = st.add(
        {
            "kind": "range",
            "t0": 1_000,
            "t1": 5_000,
            "label": "  slow step ",
            "note": "**why**",
            "proc": "rank1",
            "track": 2,
            "links": {"step": 12},
        }
    )["marker"]
    check(
        r["id"] == 1
        and r["rev"] == 1
        and r["t0"] == 1_000
        and r["t1"] == 5_000
        and r["label"] == "slow step"
        and r["by"] == "alice"
        and r["author"] == "user",
        "add: id 1, times from the origin, the label trimmed, by alice",
    )
    with open(os.path.join(vd, "markers.json")) as f:
        doc = json.load(f)
    check(
        doc["format"] == "ruppell.markers/1"
        and doc["markers"][0]["start_ns"] == ORIGIN + 1_000
        and doc["markers"][0]["end_ns"] == ORIGIN + 5_000
        and "t0" not in doc["markers"][0],
        "the file holds absolute ns",
    )
    p = st.add({"t0": 7_000, "label": "point"})["marker"]
    check(p["kind"] == "point" and p["t1"] == 7_000, "without t1, a point")
    a = st.add({"t0": 1, "t1": 2, "label": "agent's"}, author="agent", user="carol")["marker"]
    check(
        a["author"] == "agent" and a["by"] == "carol" and a["kind"] == "range", "an agent's marker, for whoever asked"
    )
    for bad, what in [
        ({"kind": "range", "t0": 5, "t1": 1, "label": "x"}, "a range that ends before it starts"),
        ({"t0": 1, "label": "  "}, "an empty label"),
        ({"t0": 1, "label": "x" * 201}, "a label over 200"),
        ({"t0": 1, "label": "x", "note": "y" * 20001}, "a note over 20000"),
        ({"t0": 1, "label": "x", "proc": "rank9"}, "a process the run has not"),
        ({"t0": 1, "label": "x", "proc": "rank0", "track": 5}, "a track the process has not"),
        ({"t0": 1, "label": "x", "track": 0}, "a track without its process"),
        ({"t0": 1, "label": "x", "color": "red"}, "an unknown field"),
        ({"t0": "1", "label": "x"}, "a time as a string"),
        ({"t0": True, "label": "x"}, "a time as a boolean"),
        ({"t0": float("nan"), "label": "x"}, "a time as NaN"),
        ({"label": "x"}, "no t0"),
        ({"t0": 1, "label": "x", "kind": "box"}, "an unknown kind"),
        ({"t0": 1, "label": "x", "links": {"url": "x"}}, "an unknown link"),
    ]:
        refused(lambda: st.add(bad), 400, f"refused: {what}")
    refused(lambda: st.add({"t0": 1, "label": "x"}, author="root"), 400, "refused: an unknown author")

    u = st.update(1, {"label": "slower step", "rev": 1}, user="bob")["marker"]
    check(
        u["rev"] == 2
        and u["label"] == "slower step"
        and u["by"] == "alice"
        and u["edited_by"] == "bob"
        and u["t0"] == 1_000
        and u["note"] == "**why**",
        "update: revision 2, edited by bob, the rest kept",
    )
    e = refused(lambda: st.update(1, {"label": "lost", "rev": 1}), 409, "a stale revision")
    check(
        e is not None and e.current and e.current["label"] == "slower step",
        "a conflict returns the marker as it is now",
    )
    u = st.update(1, {"proc": None, "track": None, "rev": 2})["marker"]
    check("proc" not in u and "track" not in u and u["rev"] == 3, "update: null removes the process and track")
    u = st.update(2, {"kind": "range", "t1": 9_000})["marker"]
    check(u["kind"] == "range" and u["t1"] == 9_000, "update without a revision: a point becomes a range")
    refused(lambda: st.update(1, {"t1": -5}), 400, "refused: an update that turns the range backwards")
    refused(lambda: st.update(99, {"label": "x"}), 404, "update: no such marker")

    refused(lambda: st.remove(1, rev=1), 409, "remove at a stale revision")
    st.remove(1, rev=3)
    check([m["id"] for m in st.list()["markers"]] == [2, 3], "remove")
    refused(lambda: st.remove(1), 404, "remove: no such marker")
    check(st.add({"t0": 1, "label": "after"})["marker"]["id"] == 4, "ids are not reused")
    lst = st.list()
    again = st.list(since=lst["version"])
    check(
        again.get("unchanged") and "markers" not in again and again["version"] == lst["version"],
        "list since the current version: unchanged, no markers sent",
    )
    check(lst["saved"] and lst["who"] == "alice" and "unsaved" not in lst, "list: saved, and whose")
    check(
        not os.path.exists(st.lock_path) and not [f for f in os.listdir(vd) if f.endswith(".tmp")],
        "no lock or temporary file left behind",
    )


def _adds(vd, who, n, out):
    st = Markers(vd, 0, {}, user=who)
    errs = 0
    for i in range(n):
        try:
            st.add({"t0": i, "label": f"{who} {i}"})
        except Exception:
            # an add that fails for any reason is what this counts
            log.debug("an add failed in a process", exc_info=True)
            errs += 1
    out.put(errs)


def together(tmp):
    print("several viewers at once")
    vd = os.path.join(tmp, "together", "view")
    os.makedirs(vd)
    a, b = Markers(vd, 0, {}, user="a"), Markers(vd, 0, {}, user="b")
    errs = []

    def work(st, k):
        for i in range(15):
            try:
                st.add({"t0": i, "label": f"{k} {i}"})
            except Exception as e:
                log.debug("an add failed in a thread", exc_info=True)
                errs.append(e)

    ths = [threading.Thread(target=work, args=(st, f"{st.who}{j}")) for st in (a, b) for j in range(4)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    ms = a.list()["markers"]
    check(
        not errs and len(ms) == 120 and len({m["id"] for m in ms}) == 120 and len({m["label"] for m in ms}) == 120,
        f"two viewers, 8 threads: 120 markers kept, each with its own id ({len(ms)}, errors {len(errs)})",
    )
    ctx = multiprocessing.get_context("fork")
    q = ctx.Queue()
    ps = [ctx.Process(target=_adds, args=(vd, f"p{k}", 20, q)) for k in range(3)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    errs = sum(q.get() for _ in ps)
    ms = b.list()["markers"]
    check(
        errs == 0 and len(ms) == 180 and len({m["id"] for m in ms}) == 180,
        f"three processes adding 20 each: 180 markers, ids unique ({len(ms)}, errors {errs})",
    )

    with open(a.lock_path, "w") as f:
        f.write("999999 dead\n")
    old = time.time() - 120
    os.utime(a.lock_path, (old, old))
    a.add({"t0": 1, "label": "after a dead viewer"})
    check(len(a.list()["markers"]) == 181 and not os.path.exists(a.lock_path), "a lock left by a dead viewer is broken")
    with open(a.lock_path, "w") as f:
        f.write("1 alive\n")
    wait = vmarkers.LOCK_WAIT_S
    vmarkers.LOCK_WAIT_S = 0.2
    try:
        refused(lambda: a.add({"t0": 1, "label": "x"}), 503, "a live lock is waited for, then refused")
    finally:
        vmarkers.LOCK_WAIT_S = wait
        os.unlink(a.lock_path)
    check(len(a.list()["markers"]) == 181, "the refused add left nothing")


def unwritable(tmp):
    print("a run directory that cannot be written")
    vd = os.path.join(tmp, "ro", "view")
    os.makedirs(vd)
    st = Markers(vd, 0, {}, user="u")
    st.add({"t0": 1, "label": "on disk"})

    def no(doc):
        raise PermissionError(13, "Permission denied")

    st._write = no
    r = st.add({"t0": 2, "label": "in memory"})
    lst = st.list()
    with open(st.path) as f:
        disk = json.load(f)
    check(
        r["marker"]["id"] == 2
        and not lst["saved"]
        and "cannot be written" in lst.get("unsaved", "")
        and [m["label"] for m in lst["markers"]] == ["on disk", "in memory"]
        and len(disk["markers"]) == 1,
        "a failed write keeps the markers in memory, says so, and leaves the file as it was",
    )
    st.update(1, {"label": "changed in memory"})
    check(
        st.list()["markers"][0]["label"] == "changed in memory" and not os.path.exists(st.lock_path),
        "after that, changes stay in memory without the lock",
    )
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        vd2 = os.path.join(tmp, "ro2", "view")
        os.makedirs(vd2)
        os.chmod(vd2, 0o555)
        try:
            st2 = Markers(vd2, 0, {}, user="u")
            st2.add({"t0": 1, "label": "x"})
            lst = st2.list()
            check(
                not lst["saved"] and len(lst["markers"]) == 1 and not os.listdir(vd2),
                "a read-only view directory: in memory, nothing written",
            )
        finally:
            os.chmod(vd2, 0o755)
    vd3 = os.path.join(tmp, "bad", "view")
    os.makedirs(vd3)
    with open(os.path.join(vd3, "markers.json"), "w") as f:
        f.write("{ not json")
    st3 = Markers(vd3, 0, {}, user="u")
    refused(lambda: st3.list(), 500, "a file it cannot read: refused")
    refused(lambda: st3.add({"t0": 1, "label": "x"}), 500, "and not overwritten by an add")
    with open(os.path.join(vd3, "markers.json")) as f:
        check(f.read() == "{ not json", "the file is left as it is")


def call(base, method, path, body=None, headers=None):
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    data = body if isinstance(body, bytes) else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(base + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def served(tmp):
    print("on the viewer's synthetic run")
    from http.server import ThreadingHTTPServer

    from ruppell.view.server import Handler, Run

    d = os.path.join(tmp, "run")
    synth.make(d, ranks=2, steps=30, layers=2, ops=False, seed=3)
    vindex.build(d, log=lambda *_: None)
    Handler.run = run = Run(d)
    procs = list(run.procs)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # the static files: each with its type from a fixed table, and nothing from beside the directory
        from ruppell.view import server as vserver

        def static(path):
            try:
                with urllib.request.urlopen(base + path) as r:
                    return r.status, r.headers.get("Content-Type")
            except urllib.error.HTTPError as e:
                return e.code, e.headers.get("Content-Type")

        got = {p: static(p) for p in ("/", "/app.js", "/style.css")}
        check(
            got == {"/": (200, "text/html"), "/app.js": (200, "text/javascript"), "/style.css": (200, "text/css")},
            f"the page, a script and the style sheet, each with its content type ({got})",
        )
        every = {os.path.splitext(n)[1] for n in os.listdir(vserver.STATIC)}
        check(every <= set(vserver.STATIC_TYPES), f"every static file's extension has a type ({sorted(every)})")
        # a copy of the static directory with a directory beside it whose name begins the same
        real, there = vserver.STATIC, os.path.join(tmp, "site", "static")
        shutil.copytree(real, there)
        os.makedirs(there + "_beside")
        for p in (os.path.join(there + "_beside", "x.js"), os.path.join(tmp, "site", "above.js")):
            with open(p, "w") as f:
                f.write("1")
        vserver.STATIC = there
        try:
            got = [static(p)[0] for p in ("/app.js", "/../static_beside/x.js", "/../above.js")]
        finally:
            vserver.STATIC = real
        check(got == [200, 404, 404], f"a file beside the static directory, or above it, is not served ({got})")
        s, r = call(base, "GET", "/api/markers")
        check(s == 200 and r["markers"] == [] and r["version"] == 0 and r["saved"], "GET: no markers yet")
        s, r = call(
            base,
            "POST",
            "/api/markers",
            {"kind": "range", "t0": 2_000_000, "t1": 3_500_000, "label": "slow", "proc": procs[1], "track": 0},
        )
        check(
            s == 200 and r["marker"]["id"] == 1 and r["marker"]["proc"] == procs[1] and r["version"] == 1,
            "POST adds one",
        )
        s, r = call(base, "GET", "/api/markers?since=1")
        check(s == 200 and r.get("unchanged"), "GET since the version: unchanged")
        s, r = call(base, "PATCH", "/api/markers/1", {"note": "a note", "rev": 1})
        check(s == 200 and r["marker"]["rev"] == 2 and r["marker"]["note"] == "a note", "PATCH changes it")
        s, r = call(base, "PATCH", "/api/markers/1", {"note": "lost", "rev": 1})
        check(s == 409 and r["marker"]["note"] == "a note", "PATCH at a stale revision: 409 with the marker")
        s, r = call(base, "POST", "/api/markers", {"t0": 1, "label": "x"}, {"Origin": "http://elsewhere.example"})
        check(s == 403, "a write from another origin: 403")
        s, r = call(base, "POST", "/api/markers", {"t0": 1, "label": "x"}, {"Origin": base})
        check(s == 200 and r["marker"]["id"] == 2, "a write from the viewer's own origin")
        s, r = call(base, "POST", "/api/markers", b'{"t0": 1, "label": "x"}', {"Content-Type": "text/plain"})
        check(s == 415, "a write not in JSON: 415")
        s, r = call(base, "POST", "/api/markers", {"t0": 1, "label": ""})
        check(s == 400 and "label" in r["error"], "an invalid marker: 400, naming the field")
        s, r = call(base, "PATCH", "/api/markers/abc", {"label": "x"})
        check(s == 404, "PATCH on no marker id: 404")
        s, r = call(base, "DELETE", "/api/markers/2?rev=1", headers={"Origin": "http://elsewhere.example"})
        check(s == 403, "DELETE from another origin: 403")
        s, r = call(base, "DELETE", "/api/markers/2?rev=1")
        check(s == 200 and r["removed"] == 2, "DELETE removes one")
        s, r = call(base, "GET", "/api/markers")
        check([m["id"] for m in r["markers"]] == [1], "one marker left")
        with urllib.request.urlopen(base + "/") as f:
            page = f.read().decode()
        with urllib.request.urlopen(base + "/markers.js") as f:
            mod = f.read().decode()
        check(
            'data-tab="markers"' in page and 'id="tab-markers"' in page and "export class Markers" in mod,
            "the page has the Markers tab and its module",
        )
    finally:
        srv.shutdown()
    t0 = run.markers.list()["markers"][0]["t0"]
    vindex.build(d, log=lambda *_: None)
    again = Run(d).markers.list()["markers"]
    check(
        len(again) == 1 and again[0]["t0"] == t0 and again[0]["label"] == "slow",
        "ruppell index again keeps the markers",
    )


def main():
    with tempfile.TemporaryDirectory() as tmp:
        store(tmp)
        together(tmp)
        unwritable(tmp)
        served(tmp)
    print(f"{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
