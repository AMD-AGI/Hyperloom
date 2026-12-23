# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""S4 in the harness: the switches a KEEP lands, served on (arbor/measure/switches.py)."""

from __future__ import annotations

import json

import pytest

from arbor.execute.workspace import HOST
from arbor.measure import switches as sw

# A KEEP's shape: a JIT decode GEMM behind a new switch.
DIFF = """\
diff --git a/vllm/_aiter_ops.py b/vllm/_aiter_ops.py
--- a/vllm/_aiter_ops.py
+++ b/vllm/_aiter_ops.py
@@ -10,3 +10,6 @@
-    use_osk = False
+    use_osk = os.environ.get("HL_OSK_DECODE", "0") == "1"
+    if envs.VLLM_ROCM_USE_AITER and "HL_OSK_SPLITS" in os.environ:
+        pass
diff --git a/tests/test_osk.py b/tests/test_osk.py
+++ b/tests/test_osk.py
+    os.environ["HL_TEST_ONLY"] = "1"
diff --git a/arbor/eval/check_osk.py b/arbor/eval/check_osk.py
+++ b/arbor/eval/check_osk.py
+    os.getenv("HL_PROBE_ONLY")
diff --git a/README.md b/README.md
+++ b/README.md
+    os.getenv("HL_DOCS_ONLY")
"""


def never(_name):
    return False


# ── which switches ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "out, want",
    [
        ("DONE: osk\nSWITCH: HL_OSK_DECODE=1", {"HL_OSK_DECODE": "1"}),
        ("**SWITCH:** `VLLM_MY_KERNEL`", {"VLLM_MY_KERNEL": "1"}),
        ("- SWITCH: VLLM_X=on\nSWITCH: VLLM_X=2", {"VLLM_X": "2"}),
        ("Switch: off by default", {}),
        ("the SWITCH: lower_case=1", {}),
    ],
)
def test_the_agent_declares_a_switch_and_the_value_that_turns_it_on(out, want):
    assert sw.declared(out) == want


def test_the_reads_are_the_served_trees_added_python():
    assert sw.env_reads(DIFF) == {"HL_OSK_DECODE", "VLLM_ROCM_USE_AITER", "HL_OSK_SPLITS"}


def test_an_undeclared_new_switch_left_unset_refuses_the_keep():
    found, why = sw.landed("DONE: osk", DIFF, {}, {}, lambda n: n == "VLLM_ROCM_USE_AITER")
    assert found == {}
    assert [w.split(",")[0] for w in why] == [
        "the change starts to read HL_OSK_DECODE",
        "the change starts to read HL_OSK_SPLITS",
    ]
    assert "SWITCH: HL_OSK_DECODE=<on value>" in why[0]


def test_a_declared_switch_a_setting_and_a_name_the_tree_knew_are_not_refused():
    found, why = sw.landed(
        "SWITCH: HL_OSK_DECODE=1", DIFF, {"HL_OSK_SPLITS": "4"}, {}, lambda n: n == "VLLM_ROCM_USE_AITER"
    )
    assert (found, why) == ({"HL_OSK_DECODE": "1"}, [])
    assert sw.landed("", DIFF, {}, {"HL_OSK_DECODE": "0", "HL_OSK_SPLITS": "4"}, lambda n: True) == ({}, [])


ON_BY_DEFAULT = """\
+++ b/vllm/ops.py
+    fast = os.getenv("HL_FAST_PATH", "1") == "1"
+    splits = int(os.environ.get("HL_SPLITS", 4))
+    osk = os.environ.get("HL_OSK_DECODE", "0") == "1"
+    osk = os.environ.get("HL_OSK_DECODE", "false")
"""


def test_the_codes_own_default_is_read():
    assert sw.code_defaults(ON_BY_DEFAULT) == {"HL_FAST_PATH": "1", "HL_SPLITS": "4", "HL_OSK_DECODE": "0"}


def test_a_new_read_the_code_turns_on_is_no_switch_but_a_declared_one_must_land_off():
    """The arm's own run served a path whose default is on; a declared switch must still be off."""
    found, why = sw.landed("", ON_BY_DEFAULT, {}, {}, never)
    assert found == {} and [w.split(",")[0] for w in why] == ["the change starts to read HL_OSK_DECODE"]
    defaults = sw.code_defaults(ON_BY_DEFAULT)
    assert sw.default_on({"HL_FAST_PATH": "1", "HL_OSK_DECODE": "1"}, {}, {}, defaults) == [
        "HL_FAST_PATH is not off by default: the code reads it as '1' when it is unset"
    ]


def test_a_switch_lands_off():
    assert sw.default_on({"HL_X": "1"}, {"HL_X": "0"}, {}) == []
    assert sw.default_on({"HL_X": "1"}, {}, {"HL_X": "false"}) == []
    assert sw.default_on({"HL_X": "1"}, {"HL_X": "1"}, {}) == ["HL_X is not off by default: the arm sets HL_X=1"]
    assert sw.default_on({"HL_X": "1"}, {}, {"HL_X": "on"}) == [
        "HL_X is not off by default: the campaign's launch sets HL_X=on"
    ]


def test_turning_on_a_switch_a_keep_landed_is_named(tmp_path):
    sw.remember(tmp_path, 7, {"switches": {"HL_OSK_DECODE": "1"}, "verdict": "pass", "reasons": []})
    assert sw.load(tmp_path)["HL_OSK_DECODE"] == {"on": "1", "iteration": 7, "verdict": "pass", "reasons": []}
    assert sw.turned_on(tmp_path, {}, {"HL_OSK_DECODE": "1"}) == ["HL_OSK_DECODE"]
    assert sw.turned_on(tmp_path, {"HL_OSK_DECODE": "1"}, {"HL_OSK_DECODE": "1"}) == []
    assert sw.turned_on(tmp_path, {}, {"VLLM_OTHER": "1"}) == []
    assert sw.turned_on(tmp_path / "none", {}, {"HL_OSK_DECODE": "1"}) == []


# ── the checks on the served log and caches ─────────────────────────────────


@pytest.mark.parametrize(
    "log, tp, ok, says",
    [
        ("INFO HL_OSK_DECODE dispatch N=5120", 1, True, "1 line(s)"),
        ("(VllmWorker TP0 pid=1) HL_OSK_DECODE on\n(Worker_TP1 pid=2) HL_OSK_DECODE on", 2, True, "ranks 0, 1"),
        ("[12:00:00 TP0] HL_OSK_DECODE on", 2, False, "rank(s) 0 of 2"),
        ("WARNING Unknown vLLM environment variable detected: HL_OSK_DECODE", 1, False, "no server log line"),
        ("HL_OSK_DECODE on\nHL_OSK_DECODE on", 2, True, "2 line(s)"),
        ("HL_OSK_DECODE on", 2, False, "fewer than the 2 ranks"),
        ("nothing", 1, False, "log it where the kernel dispatches"),
    ],
)
def test_dispatch_is_a_line_naming_the_switch_from_every_rank(log, tp, ok, says):
    got, why = sw.dispatch(log, "HL_OSK_DECODE", tp)
    assert got is ok and says in why


def test_the_jit_caches_follow_the_servers_env(tmp_path):
    roots = sw.jit_roots({"TRITON_CACHE_DIR": str(tmp_path / "triton")})
    assert roots[0] == str(tmp_path / "triton") and "$HOME/.aiter/jit" in roots
    (tmp_path / "triton" / "ab").mkdir(parents=True)
    (tmp_path / "triton" / "ab" / "k.hsaco").write_text("x")
    import subprocess

    out = subprocess.run(
        ["bash", "-c", sw.jit_command([str(tmp_path / "triton"), str(tmp_path / "absent")])],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0 and out.stdout.split() == [str(tmp_path / "triton" / "ab" / "k.hsaco")]


# ── serving the switches on ─────────────────────────────────────────────────


class Server:
    """The harness's server helpers, faked: what started with which env, the log, the caches."""

    def __init__(self, healthy=True, log="HL_OSK_DECODE dispatch N=5120", compiles=()):
        self.healthy_ok, self.log, self.compiles = healthy, log, list(compiles)
        self.started, self.stops, self.cache = [], 0, {"/c/old.hsaco"}

    def start(self, config, env):
        self.started.append(env)
        return 1234

    def healthy(self, config, timeout):
        return self.healthy_ok

    def stop(self, config):
        self.stops += 1

    def jit_files(self, config):
        files = set(self.cache)
        self.cache |= set(self.compiles)  # the eval runs between the two listings
        return files

    def kw(self, run):
        return dict(
            start=self.start,
            healthy=self.healthy,
            stop=self.stop,
            run=run,
            jit_files=self.jit_files,
            read_log=lambda cfg: self.log,
        )


def scored(score, passed=True):
    def run(config, out_dir, extra_env=None, cap=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        doc = {"passed": passed, "score": score, "limit": (extra_env or {}).get("GSM8K_LIMIT")}
        (out_dir / "correctness_output.json").write_text(json.dumps(doc))
        return doc

    return run


CONFIG = {
    "docker_container": HOST,
    "server_env": {"GSM8K_MIN": "0.5"},
    "tp": 1,
    "baseline_record": {"correctness_full": {"score": 0.945}},
}


def check(tmp_path, server, run, gsm8k=True, config=CONFIG):
    return sw.check(
        config, tmp_path / "iter_7", {"HL_OSK_DECODE": "1"}, sw.Rule(gsm8k, 0.015), sw.Harness(**server.kw(run))
    )


def test_served_on_with_the_full_set_no_jit_and_a_dispatch_line_passes(tmp_path):
    s = Server()
    rec = check(tmp_path, s, scored(0.944))
    assert rec["verdict"] == "pass" and rec["reasons"] == []
    assert s.started == [{"HL_OSK_DECODE": "1"}] and s.stops == 2  # the arm's server, then its own
    assert rec["accuracy"]["score"] == 0.944 and rec["accuracy"]["by"] == ["switch HL_OSK_DECODE on"]
    out = tmp_path / "iter_7" / "switches"
    assert json.loads((out / "accuracy" / "correctness_output.json").read_text())["limit"] == "1319"
    assert json.loads((out / "switches.json").read_text())["verdict"] == "pass"


def test_a_keep_that_reads_zero_with_the_switch_on_fails_it(tmp_path):
    """A keep served with HL_OSK_DECODE=1 that reads GSM8K 0.000 against a 0.945 baseline fails."""
    rec = check(tmp_path, Server(), scored(0.0))
    assert rec["verdict"] == "fail"
    assert rec["reasons"] == [
        "accuracy with HL_OSK_DECODE on: 0.0 < 0.945 − 0.015 (the baseline's full GSM8K (baseline_record)), full GSM8K"
    ]


def test_a_kernel_compiled_while_serving_fails_it(tmp_path):
    rec = check(tmp_path, Server(compiles=["/root/.aiter/jit/osk_gemm.so"]), scored(0.944))
    assert rec["verdict"] == "fail" and rec["jit"] == ["/root/.aiter/jit/osk_gemm.so"]
    assert (
        "1 file(s) of a kernel no cache held before compiled into a JIT cache while serving with HL_OSK_DECODE=1"
    ) in rec["reasons"][0]


def test_the_tree_s_own_kernels_compiling_again_under_the_switch_s_key_are_recorded_and_not_refused(tmp_path):
    # A served tree's caches are keyed by its environment and its code, and its kernels compile lazily. With the
    # switch on, the attention kernel the tree had always used was written again under a new key, and a correct S4
    # was refused three times, until an earlier attempt had warmed that key.
    server = Server(
        compiles=[
            "/h/.cache/vllm/torch_aot_compile/9ae9/triton/0/7IPR/__grp__kernel_unified_attention_2d.json",
            "/h/.cache/vllm/torch_aot_compile/9ae9/triton/0/7IPR/kernel_unified_attention_2d.hsaco",
            "/tmp/torchinductor_u/ab/c8f3a91b2d4e6f7a8b9c.py",
        ]
    )
    server.cache |= {"/h/.cache/vllm/torch_aot_compile/0fb2/triton/0/4PL4/__grp__kernel_unified_attention_2d.json"}
    rec = check(tmp_path, server, scored(0.944))
    assert rec["verdict"] == "pass" and rec["jit"] == [] and rec["reasons"] == []
    assert rec["jit_tree"]["files"] == 2 and "kernel_unified_attention_2d" in rec["jit_tree"]["first"]
    assert rec["jit_unnamed"] == {"files": 1, "first": "/tmp/torchinductor_u/ab/c8f3a91b2d4e6f7a8b9c.py"}
    assert {"jit_tree", "jit_unnamed"} <= set(sw.brief(rec))
    # The switch's own kernel beside them is still what fails it.
    server = Server(
        compiles=[
            "/h/.triton/cache/AAAA/__grp__kernel_unified_attention_2d.json",
            "/h/.triton/cache/BBBB/gemm_qkv_async.hsaco",
        ]
    )
    server.cache |= {"/h/.triton/cache/CCCC/kernel_unified_attention_2d.hsaco"}
    rec = check(tmp_path, server, scored(0.944))
    assert rec["verdict"] == "fail" and rec["jit"] == ["/h/.triton/cache/BBBB/gemm_qkv_async.hsaco"]
    assert rec["jit_tree"]["files"] == 1


def test_a_cache_file_s_kernel_is_its_name_and_a_hash_names_none():
    assert sw.kernel_name("/c/x/__grp__kernel_unified_attention_2d.json") == "kernel_unified_attention_2d"
    assert sw.kernel_name("/c/x/kernel_unified_attention_2d.hsaco") == "kernel_unified_attention_2d"
    assert sw.kernel_name("/root/.aiter/jit/osk_gemm.so") == "osk_gemm"
    assert sw.kernel_name("/root/.aiter/jit/module_gemm.cpython-312.so") == "module_gemm"
    assert sw.kernel_name("/tmp/torchinductor_u/ab/c8f3a91b2d4e6f7a8b9c.py") is None
    assert sw.kernel_name("/c/4PL4EYREHSGV5O4QOY4DQUVA5OQO4VH36DY6LUVSMLMVFY3RG7MQ/") is None
    assert sw.attribute(
        ["/c/k2/new_kernel.so", "/c/k2/old.hsaco", "/c/0123456789abcdef0123.so"], ["/c/k1/old.hsaco"]
    ) == (["/c/k2/new_kernel.so"], ["/c/k2/old.hsaco"], ["/c/0123456789abcdef0123.so"])


def test_no_dispatch_line_fails_it(tmp_path):
    rec = check(tmp_path, Server(log="ready"), scored(0.944))
    assert rec["verdict"] == "fail" and rec["reasons"][0].startswith("dispatch: no server log line names")


def test_a_tree_that_does_not_serve_with_it_on_fails_it(tmp_path):
    s = Server(healthy=False)
    rec = check(tmp_path, s, scored(0.944))
    assert rec["verdict"] == "fail" and rec["served"] is False and s.stops == 2


def test_another_workload_runs_the_packs_own_check(tmp_path):
    rec = check(tmp_path, Server(), scored(None, passed=True), gsm8k=False)
    assert rec["verdict"] == "pass" and rec["correctness"] == {"passed": True, "score": None}
    rec = check(tmp_path, Server(), scored(None, passed=False), gsm8k=False)
    assert rec["verdict"] == "fail" and rec["reasons"][0].startswith("correctness with HL_OSK_DECODE on")


def test_an_eval_with_no_score_refuses_nothing(tmp_path):
    def broken(config, out_dir, extra_env=None, cap=None):
        return {"passed": False, "score": 0.0, "error": "lm_eval crashed"}

    rec = check(tmp_path, Server(), broken)
    assert rec["verdict"] == "not_run"
    assert rec["reasons"] == ["accuracy with HL_OSK_DECODE on: the eval did not run (lm_eval crashed)"]


def test_no_time_left_refuses_nothing(tmp_path):
    cfg = {
        **CONFIG,
        "mode": "component",
        "session_root": str(tmp_path),
        "component": {"host": "t", "deadline": 1, "root": "r", "phase_minutes": {"server": 0}},
    }
    s = Server()
    rec = check(tmp_path, s, scored(0.944), config=cfg)
    assert rec["verdict"] == "not_run" and s.started == []
    assert rec["reasons"] == ["no time is left to serve the switches on"]


def test_the_brief_is_what_the_row_and_the_snapshot_carry(tmp_path):
    rec = check(tmp_path, Server(), scored(0.944))
    assert set(sw.brief(rec)) == {"switches", "verdict", "reasons", "accuracy", "jit", "dispatch"}
    assert sw.brief(None) is None


OPT_OUT = """\
+++ b/vllm/model_executor/models/minimax_m3/amd/_aiter_ops.py
+    if not os.environ.get("AITER_CONFIG_FMOE"):
+        tables.append(TUNED)
+    if not os.environ.get("MM3_DISABLE_TUNED_FMOE"):
+        tables.append(TUNED)
"""


def test_an_opt_out_declared_default_on_is_not_refused():
    """Unset runs the new path, which the arm served: no off position for S4 to serve."""
    found, why = sw.landed(
        "DONE: tuned table\n**DEFAULT_ON:** MM3_DISABLE_TUNED_FMOE", OPT_OUT, {}, {}, lambda n: n == "AITER_CONFIG_FMOE"
    )
    assert (found, why) == ({}, [])
    _, why = sw.landed("DONE: tuned table", OPT_OUT, {}, {}, lambda n: n == "AITER_CONFIG_FMOE")
    assert len(why) == 1 and "DEFAULT_ON: MM3_DISABLE_TUNED_FMOE" in why[0]


def test_a_variable_another_editable_package_reads_is_not_a_new_switch(tmp_path):
    import subprocess

    from arbor.execute.workspace import HOST, run_in

    ws = tmp_path / "vllm"
    ws.mkdir()

    def git(*a):
        return subprocess.run(
            ["git", "-C", str(ws), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True
        )

    git("init", "-q")
    (ws / "a.py").write_text("import os\nX = os.getenv('VLLM_OLD')\n")
    git("add", "-A"), git("commit", "-qm", "base")
    (ws / "a.py").write_text("import os\nX = os.getenv('VLLM_OLD')\nY = os.getenv('AITER_CONFIG_FMOE')\n")
    git("commit", "-qam", "change")
    aiter = tmp_path / "aiter" / "jit"
    aiter.mkdir(parents=True)
    (aiter / "core.py").write_text("import os\nCFG = os.getenv('AITER_CONFIG_FMOE', '')\n")
    existed = sw.existed_in(run_in, HOST, str(ws), [str(ws), str(tmp_path / "aiter")])
    assert existed("VLLM_OLD") and existed("AITER_CONFIG_FMOE") and not existed("HL_NEW_SWITCH")
    alone = sw.existed_in(run_in, HOST, str(ws), [str(ws)])  # the workspace only, as before
    assert alone("VLLM_OLD") and not alone("AITER_CONFIG_FMOE")
