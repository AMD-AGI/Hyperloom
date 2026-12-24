# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the ROCm tool's rule for the profiler SDK it runs under, no GPU and no SDK.

    PYTHONPATH=python python3 tests/test_sdk_version_offline.py

runtime/src/sdk_version.h holds the SDK a tool runs under against the one it was built against. It needs
no SDK header, so the rule is compiled here (with a C++ compiler; skipped without one) and asked:
- the SDK it was built against, run on before: tested, and no line;
- another patch of it: the same;
- a tested minor other than the one it was built against: it traces, and the line names both;
- a minor ruppell has not been run on: it traces, untested, and the line says so;
- another major: another ABI, not tracing.
And tool.cpp uses the rule where the SDK configures it, before it registers.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))

PASSED, FAILED = [], []

MAIN = r"""
#include "sdk_version.h"
#include <cstdlib>
int main(int argc, char** argv)
{
    if(argc < 3) return 2;
    const uint32_t running = std::strtoul(argv[1], nullptr, 10), built = std::strtoul(argv[2], nullptr, 10);
    const auto     v       = sdk_version::judge(running, built);
    std::printf("%d|%s\n", (int) v, sdk_version::line(v, running, built).c_str());
    return 0;
}
"""
TESTED, OTHER_MINOR, UNTESTED, OTHER_ABI = 0, 1, 2, 3


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def main():
    header = Path(REPO, "runtime", "src", "sdk_version.h").read_text()
    m = re.search(r"TESTED\[\]\s*=\s*\{([^}]*)\}", header)
    tested = [int(x) for x in m.group(1).split(",")] if m else []
    check(
        tested == sorted(set(tested)) and len(tested) >= 3,
        f"the tested versions are listed once each, in order ({tested})",
    )
    tool = Path(REPO, "runtime", "src", "tool.cpp").read_text()
    body = tool[tool.index("rocprofiler_configure(uint32_t version") :]
    check(
        body.index("sdk_version::judge(version, SDK_BUILT)") < body.index("return nullptr") < body.index("&tool_init"),
        "tool.cpp judges the SDK's version where the SDK configures it, and does not register under another ABI",
    )

    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        print("skip the compiled rule: no C++ compiler")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            src, exe = os.path.join(tmp, "t.cpp"), os.path.join(tmp, "t")
            with open(src, "w") as f:
                f.write(MAIN)
            subprocess.run(
                [
                    cxx,
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    os.path.join(REPO, "runtime", "src"),
                    src,
                    "-o",
                    exe,
                ],
                check=True,
            )

            def ask(running, built):
                out = subprocess.run([exe, str(running), str(built)], capture_output=True, text=True, check=True).stdout
                verdict, _, line = out.strip().partition("|")
                return int(verdict), line

            hi = tested[-1]  # 100 * major + minor
            built = (hi // 100) * 10000 + (hi % 100) * 100 + 2  # that version, patch 2
            check(ask(built, built) == (TESTED, ""), "the SDK it was built against: tested, and nothing said")
            check(ask(built + 3, built) == (TESTED, ""), "another patch of it: the same")
            lo = tested[0]
            other = (lo // 100) * 10000 + (lo % 100) * 100
            v, line = ask(other, built)
            check(
                v == OTHER_MINOR and "tracing" in line and "built against" in line and line.count(".") >= 4,
                f"a tested minor other than the one it was built against: it traces, and both are named ({line})",
            )
            free = next(n for n in range(1, 99) if (hi // 100) * 100 + n not in tested)
            v, line = ask((hi // 100) * 10000 + free * 100, built)
            check(
                v == UNTESTED and "has not been run on" in line and "tracing, untested" in line,
                f"a minor ruppell has not been run on: it traces, untested ({line})",
            )
            v, line = ask(built + 10000, built)
            check(
                v == OTHER_ABI and "another ABI" in line and "not tracing" in line,
                f"another major: not tracing ({line})",
            )
            check(
                all(ln.startswith("[ruppell] ") for ln in (ask(other, built)[1], ask(built + 10000, built)[1])),
                "each line starts as the tool's lines do",
            )

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
