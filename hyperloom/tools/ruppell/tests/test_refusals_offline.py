# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A refusal is one line, and docs/refusals.md lists every one.

- A command that cannot do what was asked prints `ruppell <command>: <message>` on stderr and exits 2, with no
  traceback; RUPPELL_TRACEBACK=1 shows the traceback.
- Every message raised as a Refusal or a MissingDependency in python/ruppell is in docs/refusals.md: the longest
  fixed part of each message is looked for in the page.
"""

import ast
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
PYTHON_DIR = os.path.join(REPO, "python")
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

from test_offline import make

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def ruppell(*args, **env):
    return subprocess.run(
        [sys.executable, "-m", "ruppell", *args],
        env={**os.environ, "PYTHONPATH": PYTHON_DIR, **env},
        capture_output=True,
        text=True,
        timeout=600,
    )


def fixed_parts(node):
    """The fixed text of a message expression: a string, an f-string's literal parts, or the left of a `+`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        return [v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
    if isinstance(node, ast.BinOp):
        return fixed_parts(node.left) + fixed_parts(node.right)
    return []


def raised_messages():
    """(file, line, the longest fixed part) of every `raise Refusal(...)` and `raise MissingDependency(...)`."""
    out = []
    for path in sorted(glob.glob(os.path.join(PYTHON_DIR, "ruppell", "**", "*.py"), recursive=True)):
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.Raise)
                and isinstance(n.exc, ast.Call)
                and isinstance(n.exc.func, ast.Name)
                and n.exc.func.id in ("Refusal", "MissingDependency")
                and n.exc.args
            ):
                parts = [" ".join(p.split()) for p in fixed_parts(n.exc.args[0])]
                out.append((os.path.relpath(path, REPO), n.lineno, max(parts, key=len) if parts else ""))
    return out


def main():
    page = Path(REPO, "docs", "refusals.md").read_text(encoding="utf-8")
    page = " ".join(page.replace("`", "").split())
    sites = raised_messages()
    check(len(sites) >= 35, f"the refusals are found in the code ({len(sites)} sites)")
    missing = [(f, ln, m) for f, ln, m in sites if len(m.strip()) < 6 or m.replace("`", "").strip() not in page]
    for f, ln, m in missing:
        print(f"     not in docs/refusals.md: {f}:{ln}: {m!r}")
    check(not missing, "every refusal's message is in docs/refusals.md")

    with tempfile.TemporaryDirectory() as tmp:
        run = os.path.join(tmp, "run")
        make(run)
        empty = os.path.join(tmp, "empty")
        os.mkdir(empty)
        # what `ruppell run` leaves when it starts its command without the runtime (RUPPELL_FAIL_OPEN=1)
        untraced = os.path.join(tmp, "untraced")
        os.mkdir(untraced)
        with open(os.path.join(untraced, "run.json"), "w") as f:
            f.write(
                '{"mode": "off", "untraced": "it was built from commit aaaaaaaaaaaa and this package is commit bbbbbbbbbbbb"}'
            )
        cases = [
            (("birdeye", os.path.join(tmp, "nothing")), "birdeye", "no such file or directory"),
            (("birdeye", empty), "birdeye", "no ruppell records"),
            (("db", empty), "db", "no ruppell records"),
            (("check", empty), "check", "no process records under"),
            (("census", empty), "census", "no process records under"),
            (
                ("check", untraced),
                "check",
                "was not traced: its command was started without the runtime (it was built from",
            ),
            (("census", untraced), "census", "was not traced: its command was started without the runtime"),
            (("birdeye", untraced), "birdeye", "was not traced: its command was started without the runtime"),
            (("db", untraced), "db", "was not traced: its command was started without the runtime"),
            (("birdeye", run, "--window", "abc"), "birdeye", "--window abc: START:END in seconds"),
            (("birdeye", run, "--window", "+0:", "--steps", "1:2"), "birdeye", "--steps and --window: give one"),
            (("birdeye", run, "--steps", "900000:900001"), "birdeye", "no activity in steps 900000:900001"),
            (("birdeye", run, "--rank", "7"), "birdeye", "no rank 7: ranks are"),
            # a schema's name goes into SQL as it is given: one that is more than a name is refused, unbuilt
            (
                ("sql", run, run, "-e", "SELECT 1", "--names", "a,b; DROP SCHEMA a"),
                "sql",
                "connect: a schema's name is letters, digits and underscores, and begins with no digit: 'b; DROP SCHEMA a'",
            ),
        ]
        for args, cmd, text in cases:
            p = ruppell(*args)
            err = [ln for ln in p.stderr.splitlines() if ln.startswith(f"ruppell {cmd}: ") and text in ln]
            check(
                p.returncode == 2 and len(err) == 1 and "Traceback" not in p.stderr,
                f"`ruppell {' '.join(os.path.basename(a) for a in args)}` refuses in one line, exit 2",
            )
        # the launch refuses as every command does: one line, exit 2
        for args, cmd, text, env in (
            (("run", "--out", os.path.join(tmp, "l1")), "run", "no command given", {}),
            (
                ("env", "--out", os.path.join(tmp, "l2"), "--build", empty),
                "env",
                "not found; build first (runtime/build.sh)",
                {},
            ),
            (
                ("workarounds", "--build", empty),
                "workarounds",
                "expected on, off or auto",
                {"RUPPELL_WA_HIP_GRAPH_PACKET_CAPTURE": "maybe"},
            ),
        ):
            p = ruppell(*args, **env)
            err = [ln for ln in p.stderr.splitlines() if ln.startswith(f"ruppell {cmd}: ") and text in ln]
            check(
                p.returncode == 2 and len(err) == 1 and "Traceback" not in p.stderr,
                f"`ruppell {cmd}` refuses in one line, exit 2: {text} ({p.returncode}: {p.stderr.strip()[-160:]})",
            )
        p = ruppell("birdeye", empty, RUPPELL_TRACEBACK="1")
        check(
            p.returncode == 2
            and "Traceback" in p.stderr
            and "Refusal" in p.stderr
            and p.stderr.strip().splitlines()[-1].startswith("ruppell birdeye: "),
            "RUPPELL_TRACEBACK=1 shows the traceback, and the refusal still ends in its one line with exit 2",
        )
        # an error nobody foresaw is not a refusal and not a failed check: a status of its own (docs/hosts.md)
        crash = (
            "import sys; from ruppell import cli; cli.version_info = lambda: 1 / 0; "
            "sys.exit(cli.main(['version', '--json']))"
        )
        p = subprocess.run(
            [sys.executable, "-c", crash],
            env={**os.environ, "PYTHONPATH": PYTHON_DIR},
            capture_output=True,
            text=True,
            timeout=120,
        )
        last = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ""
        check(
            p.returncode == 70
            and "Traceback" in p.stderr
            and "ZeroDivisionError" in p.stderr
            and last.startswith("ruppell version: an error nobody foresaw"),
            f"a crash exits 70, with its traceback and a last line that says so ({p.returncode})",
        )
        from ruppell import cli

        check((cli.EXIT_REFUSED, cli.EXIT_CRASHED) == (2, 70), "the two statuses, by name")

    from ruppell.refusal import MissingDependency, Refusal

    check(
        issubclass(Refusal, ValueError) and issubclass(MissingDependency, RuntimeError),
        "a Refusal is still a ValueError, and a missing dependency a RuntimeError, for code that caught those",
    )
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
