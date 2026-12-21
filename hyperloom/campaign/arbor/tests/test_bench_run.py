# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The bench run itself (arbor/execute/bench.py ``run_bench``), on an ``@host`` script: what the pack's bench is given,
and how what it leaves is read. Every way a bench can fail must come back as ``status: failed`` with why, never as a
reading: the gate trusts a reading. test_workspace.py runs one bench that works and one that exits non-zero; this file
holds the rest."""

from __future__ import annotations

import pytest

from arbor.execute import bench
from arbor.execute.workspace import HOST


def _config(tmp_path, script: str, **extra) -> dict:
    path = tmp_path / "bench.sh"
    path.write_text(script)
    return {
        "docker_container": HOST,
        "bench_script": str(path),
        "model_name": "m",
        "model_path": "/models/m",
        "port": 8123,
        **extra,
    }


def test_the_bench_is_given_the_operating_point_and_the_arm_s_env(tmp_path):
    script = (
        'python3 -c "import json, os; json.dump({k: os.environ.get(k) for k in '
        "('PORT', 'MODEL_PATH', 'MODEL_NAME', 'CONCURRENCY', 'NUM_PROMPTS', 'ISL', 'OSL', 'ARM_X')}, "
        "open(os.environ['BENCH_OUTPUT'], 'w'))\"\n"
    )
    config = _config(tmp_path, script, concurrency=8, num_prompts=40, server_env={"ARM_X": "1", "ISL": "256"})
    out = bench.run_bench(config, tmp_path / "iter_1")
    assert out == {
        "PORT": "8123",
        "MODEL_PATH": "/models/m",
        "MODEL_NAME": "m",
        "CONCURRENCY": "8",
        "NUM_PROMPTS": "40",
        "ISL": "256",
        "OSL": None,
        "ARM_X": "1",
        "status": "ok",
    }, "the server's env says the input length: it is the bench's, and a length nobody states is the script's own"
    again = bench.run_bench(config, tmp_path / "iter_2", extra_env={"CONCURRENCY": "2"})
    assert again["CONCURRENCY"] == "2", "the caller's extra env wins"


POINTS = [
    # (the config's top-level keys, its server_env, the point every bench is told)
    ({}, {}, {"CONCURRENCY": "14", "NUM_PROMPTS": "640"}),
    (
        {"concurrency": 32, "num_prompts": 96},
        {"ISL": "32768", "OSL": "1024"},
        {"CONCURRENCY": "32", "NUM_PROMPTS": "96", "ISL": "32768", "OSL": "1024"},
    ),  # the shipped templates' form
    ({"isl": 8192, "osl": 512}, {}, {"CONCURRENCY": "14", "NUM_PROMPTS": "640", "ISL": "8192", "OSL": "512"}),
    (
        {"isl": 8192, "concurrency": 8},
        {"ISL": "4096", "CONCURRENCY": "16", "NUM_PROMPTS": "50"},
        {"CONCURRENCY": "16", "NUM_PROMPTS": "50", "ISL": "4096"},
    ),  # the server's env wins
]


@pytest.mark.parametrize("top,server_env,point", POINTS)
def test_an_iteration_s_bench_and_an_ab_s_bench_are_told_one_operating_point(tmp_path, top, server_env, point):
    """A round end's reading ran at input length 1024 where the campaign's iterations ran 32768: the A/B's bench set
    the lengths from the config's top-level keys after the server's env, with defaults of its own, and the
    iteration's took the server's env last. The reading was averaged into the bar, and nothing could reach it."""
    from arbor.policy import claude_loop

    script = (
        'python3 -c "import json, os; json.dump({k: os.environ.get(k) for k in '
        "('CONCURRENCY', 'NUM_PROMPTS', 'ISL', 'OSL')}, open(os.environ['BENCH_OUTPUT'], 'w'))\"\n"
    )
    config = _config(tmp_path, script, server_env=server_env, **top)
    assert bench.point_env(config, server_env) == point
    ab_s = bench.run_bench(config, tmp_path / "arm")
    iteration_s = claude_loop._bench_env(config, 8123, str(tmp_path / "bench_output.json"))
    for var in bench.POINT_VARS:
        assert ab_s.get(var) == iteration_s.get(var) == point.get(var), var


@pytest.mark.parametrize(
    "script,why",
    [
        ("exit 3\n", None),
        (
            'echo \'{"tput": 120.0}\' > "$BENCH_OUTPUT"; echo "the client crashed late" >&2; exit 2\n',
            "the client crashed late",
        ),  # a number written, then a failure: not a reading
        ("echo started\n", "bench script did not write output"),
        ('echo "{not json" > "$BENCH_OUTPUT"\n', "invalid JSON"),
    ],
)
def test_a_bench_that_fails_is_never_a_reading(tmp_path, script, why):
    out = bench.run_bench(_config(tmp_path, script), tmp_path / "iter_1")
    assert out["status"] == "failed" and "tput" not in out
    if why:
        assert why in out["error"]


def test_a_failed_bench_keeps_what_its_tool_said_on_stdout(tmp_path):
    """A bench that writes its progress to stderr (``set -x``, an install) and whose failing tool prints on stdout: the
    row kept stderr alone, so it never said why the bench failed (on a GPU run, InferenceX's replay wrote no
    results, and the reason was nowhere). Both are kept: stderr, then the end of stdout."""
    script = 'echo "+ installing the client" >&2; echo "replay: ValueError: no trace fits 8192 tokens"; exit 1\n'
    out = bench.run_bench(_config(tmp_path, script), tmp_path / "iter_1")
    assert out["status"] == "failed"
    assert "+ installing the client" in out["error"] and "no trace fits 8192 tokens" in out["error"]
    only = bench.run_bench(_config(tmp_path, 'echo "the client crashed" >&2; exit 2\n'), tmp_path / "iter_2")
    assert only["error"] == "the client crashed\n", "one stream: as it was"
    blank = bench.run_bench(
        _config(tmp_path, 'printf "  \\n" >&2; echo "replay: no traces"; exit 1\n'), tmp_path / "iter_3"
    )
    assert blank["error"] == "replay: no traces\n", "a stderr of whitespace alone says nothing: stdout is the error"


def test_a_bench_past_its_time_is_stopped_and_failed(tmp_path):
    out = bench.run_bench(_config(tmp_path, "sleep 5\n", bench_timeout=1), tmp_path / "iter_1")
    assert out == {"status": "failed", "error": "bench script timed out"}


def test_a_bench_s_own_status_is_kept(tmp_path):
    script = 'echo \'{"tput": 0.0, "status": "incomplete: 3/16 requests completed"}\' > "$BENCH_OUTPUT"\n'
    out = bench.run_bench(_config(tmp_path, script), tmp_path / "iter_1")
    assert out["status"] == "incomplete: 3/16 requests completed"


def test_a_bench_json_with_an_error_and_no_status_is_a_failed_bench(tmp_path):
    """R8 (bench.read_result): a bench that writes an error and no status did not measure; without the error, no
    status still reads as ok."""
    script = 'echo \'{"error": "the client crashed"}\' > "$BENCH_OUTPUT"\n'
    out = bench.run_bench(_config(tmp_path, script), tmp_path / "iter_1")
    assert out == {"error": "the client crashed", "status": "failed"}
    script = 'echo \'{"tput": 1.0}\' > "$BENCH_OUTPUT"\n'
    assert bench.run_bench(_config(tmp_path, script), tmp_path / "iter_2") == {"tput": 1.0, "status": "ok"}


def test_a_config_without_a_bench_is_failed_not_run(tmp_path):
    assert bench.run_bench({"docker_container": HOST}, tmp_path / "x")["status"] == "failed"
    assert bench.run_bench({"bench_script": "b.sh"}, tmp_path / "y")["status"] == "failed"


def _live(monkeypatch, ws_env: dict) -> dict:
    """A campaign whose static server_env serves TP4 on four cards, and a workspace whose live config says ``ws_env``."""
    from arbor.execute import workspace

    monkeypatch.setattr(workspace, "read_workspace_config", lambda container, root: {"server_env": ws_env})
    return {
        "docker_container": "c",
        "workspace_root": "/w",
        "model_name": "m",
        "model_path": "/models/m",
        "concurrency": 16,
        "server_env": {"GPU_COUNT": "4", "TP": "4", "DURATION": "300", "ISL": "4096"},
    }


def test_the_bench_is_told_the_live_layout_a_keep_served(monkeypatch):
    """A KEEP moved the launch to two TP4 replicas (GPU_COUNT 4 -> 8 in the live config); the next iteration's bench
    was still told the campaign's 4, so its per-GPU figure doubled. The served layout's keys are the live config's."""
    from arbor.policy import claude_loop

    config = _live(monkeypatch, {"GPU_COUNT": "8", "DP_SIZE": "2", "TP": "4", "EP_SIZE": "2"})
    env = claude_loop._bench_env(config, 8123, "/out.json")
    assert (env["GPU_COUNT"], env["DP_SIZE"], env["TP"], env["EP_SIZE"]) == ("8", "2", "4", "2")


def test_the_live_config_cannot_change_what_the_bench_measures(monkeypatch):
    """The agent edits the live config; it must not move the measurement: the run's length, the operating point, the
    client's settings stay the campaign's, whatever the live config says."""
    from arbor.policy import claude_loop

    config = _live(
        monkeypatch,
        {
            "DURATION": "30",
            "CONCURRENCY": "64",
            "ISL": "128",
            "NUM_PROMPTS": "8",
            "AIPERF_MAX_CONTEXT_LENGTH": "1024",
            "GPU_COUNT": "8",
        },
    )
    env = claude_loop._bench_env(config, 8123, "/out.json")
    assert (env["DURATION"], env["CONCURRENCY"], env["ISL"]) == ("300", "16", "4096")
    assert env["NUM_PROMPTS"] != "8" and "AIPERF_MAX_CONTEXT_LENGTH" not in env
    assert env["GPU_COUNT"] == "8", "the layout alone follows"


def _served(monkeypatch, line: str, source: str, framework: str = "sglang", tp=None) -> dict:
    """The served layout of a server whose flags are ``line``, read from ``source``: "process", the arm check's
    capture of the live process's command line (the live config then says another launch, which must not be asked),
    or "launch", the command the harness builds from the live config's flags."""
    from arbor.execute import workspace
    from arbor.measure import scope
    from arbor.measure.armcheck import flags_of

    config = {
        "docker_container": "c",
        "workspace_root": "/w",
        "framework": framework,
        "server_flags": "--tp 32",
        "model_path": "/m",
        "model_name": "m",
        **({"tp": tp} if tp else {}),
    }
    live = "--tp 64 --dp 64" if source == "process" else line
    monkeypatch.setattr(workspace, "read_workspace_config", lambda container, root: {"server_flags": live})
    if source == "launch":
        return scope.served_layout(config)
    argv = ["python3", "-m", "the.server", "--model-path", "/m", "--port", "8006", *line.split()]
    return scope.served_layout(config, {"pid": 7, "argv": argv, "flags": flags_of(argv)})


def _off(var: str, told, served: int) -> dict:
    return {var: {"told": told, "served": served}}


_NO_FILE = "the server takes more arguments from a --config file"


S, V = "sglang", "vllm"


@pytest.mark.parametrize("source", ["process", "launch"])
@pytest.mark.parametrize(
    "server,flags,told,off",
    [
        (V, "--tensor-parallel-size 4", {"GPU_COUNT": "1", "TP": "4"}, _off("GPU_COUNT", 1, 4)),  # the review's probe
        (S, "--tp 4 --dp 2", {"GPU_COUNT": "4"}, _off("GPU_COUNT", 4, 8)),
        (S, "--tp 4 --dp 2", {"GPU_COUNT": "8", "DP_SIZE": "2", "TP": "4"}, None),
        (S, "--tp 4 --dp 2", {"GPU_COUNT": "16"}, _off("GPU_COUNT", 16, 8)),  # more cards than served: off too
        (S, "--tp 4 --dp 2", {"GPU_COUNT": "8", "DP_SIZE": "1"}, _off("DP_SIZE", 1, 2)),
        (S, "--tp 8 --dp 8 --enable-dp-attention", {"GPU_COUNT": "8"}, None),  # DP attention: inside the TP cards
        (V, "-tp 2 -pp 2", {"GPU_COUNT": "4", "PP_SIZE": "2"}, None),
        (V, "-tp 2 -pp 2", {"GPU_COUNT": "2"}, _off("GPU_COUNT", 2, 4)),
        (S, "--tp-size 2 --pp-size 2", {"GPU_COUNT": "2"}, _off("GPU_COUNT", 2, 4)),
        (V, "-tp 2 -pcp 2", {"GPU_COUNT": "2"}, _off("GPU_COUNT", 2, 4)),
        (V, "-tp 2 -pcp 2", {"GPU_COUNT": "4", "PCP_SIZE": "1"}, _off("PCP_SIZE", 1, 2)),
        (S, "--tp 4", {"TP": "2"}, _off("TP", 2, 4)),
        (S, "--tp 4", {"GPU_COUNT": "four"}, _off("GPU_COUNT", "four", 4)),
        (S, "--tp 4", {}, None),  # the bench is told no layout
        # As the server's parser reads its command line: the last spelling of a size is the one it keeps.
        (V, "--tensor-parallel-size 4 -tp 8", {"GPU_COUNT": "4"}, _off("GPU_COUNT", 4, 8)),
        (V, "--tensor-parallel-size 4 -tp 8", {"GPU_COUNT": "8", "TP": "8"}, None),
        (S, "--tp 8 --tp-size 2 --dp-size 2 --dp 1", {"GPU_COUNT": "8"}, _off("GPU_COUNT", 8, 2)),
        (V, "--tensor-parallel 8", {"GPU_COUNT": "4"}, _off("GPU_COUNT", 4, 8)),  # an option cut short is the option
        (V, "--tensor_parallel_size=8", {"GPU_COUNT": "4"}, _off("GPU_COUNT", 4, 8)),  # vLLM: _ in a name is -
        (
            V,
            "--tensor-parallel-size 4 -t 8",
            {"GPU_COUNT": "4"},
            _off("GPU_COUNT", 4, 8),
        ),  # a short option cut short too
        (V, "-tp 2 -pc 2", {"GPU_COUNT": "2"}, _off("GPU_COUNT", 2, 4)),
        (S, "--tp 4 --t 8", {"GPU_COUNT": "4"}, _off("GPU_COUNT", 4, 8)),  # however short the cut
        (S, "--tp 4 -- 8 - 8", {"GPU_COUNT": "4"}, None),  # a bare -- or - names no option
        # Each server's own spellings, and no other's: what one parser reads as a size the other reads as another option.
        (V, "-tp 4 -pp 2 --pp 1", {"GPU_COUNT": "4"}, _off("GPU_COUNT", 4, 8)),  # vLLM: --pp is not its PP size
        (V, "-tp 4 -pp 2 --pp 1", {"GPU_COUNT": "8", "PP_SIZE": "2"}, None),
        (V, "-tp 4 -dp 2 --dp 1 --tp 1", {"GPU_COUNT": "8"}, None),  # nor --dp its DP, --tp its TP
        (S, "--tp 4 -tp 8 -dp 2 -pp 2 -pcp 2", {"GPU_COUNT": "4"}, None),  # SGLang has no short options
        (S, "--tp 4 --prefill-context-parallel-size 2", {"GPU_COUNT": "4"}, None),  # and no prefill-context size
        (
            V,
            "-tp 8 -dp 8 --enable-dp-attention",
            {"GPU_COUNT": "8"},
            _off("GPU_COUNT", 8, 64),
        ),  # DP attention is SGLang's
        # A size the command line does not name is the server's default, 1.
        (S, "--dp 4", {"GPU_COUNT": "1", "TP": "1"}, _off("GPU_COUNT", 1, 4)),
        (S, "--max-running-requests 64", {"GPU_COUNT": "1", "TP": "1"}, None),
        (V, "--max-num-seqs 64", {"GPU_COUNT": "4"}, _off("GPU_COUNT", 4, 1)),
        # A layout that cannot be read is not checked, so a bench told one is not run.
        (S, "--tp 4 --config /w/more.yaml", {"GPU_COUNT": "4"}, {"unread": _NO_FILE, "told": {"GPU_COUNT": "4"}}),
        (V, "-tp 4 --config /w/more.yaml", {"GPU_COUNT": "4"}, {"unread": _NO_FILE, "told": {"GPU_COUNT": "4"}}),
        (
            S,
            "--tp 4 --dp",
            {"GPU_COUNT": "4"},
            {"unread": "its dp size has no number above 0", "told": {"GPU_COUNT": "4"}},
        ),
        (S, "--tp 0", {"TP": "0"}, {"unread": "its tp size has no number above 0", "told": {"TP": "0"}}),
        (S, "--tp 4 --config /w/more.yaml", {}, None),
    ],
)
def test_the_layout_a_bench_is_told_is_held_to_the_served_launch(monkeypatch, source, server, flags, told, off):
    """The live config is the agent's: a GPU_COUNT lower than the launch serves raises the per-GPU figure (a live
    "1" under TP4 gave four times the figure, and the TP-only divisor guard passed it). The served layout is the
    live process's when the arm check read it, and it is read as the server's parser reads it: with
    ``--tensor-parallel-size 4 -tp 8`` read as 4 cards, a bench told 4 ran on a launch of 8."""
    from arbor.measure import scope

    got = scope.layout_mismatch(told, _served(monkeypatch, flags, source, server))
    assert got == (None if off is None else {**off, "from": source})
    if got:
        said = scope.layout_said(got)
        assert said.startswith("the bench would be told ") and "nothing is booked" in said
        assert ("the live server's own flags" if source == "process" else "the launch's flags") in said


def test_the_launch_s_layout_is_the_command_the_adapter_builds(monkeypatch):
    """Not read from a process, the layout is the command line the launch builds: vLLM's adapter writes the
    config's ``tp`` before the flags, SGLang's writes no size, and an unknown framework name is launched as SGLang."""
    from arbor.measure import scope

    cards = lambda line, framework, tp=None: _served(monkeypatch, line, "launch", framework, tp)["cards"]  # noqa: E731
    assert cards("--max-num-seqs 64", "vllm", tp=4) == 4, "the adapter's --tensor-parallel-size <tp>"
    assert cards("-tp 8", "vllm", tp=4) == 8, "the flags come after it"
    assert cards("--max-num-seqs 64", "vllm") == 1
    assert cards("--max-running-requests 64", "sglang", tp=4) == 1, "SGLang's launch does not pass the config's tp"
    assert cards("--dp 4", "sglang", tp=4) == 4
    assert cards("--tp 2 --dp 2", "another") == 4, "launched as SGLang, read as SGLang"
    assert cards("--tp 2 --dp 2", "vllm", tp=4) == 4, "and not as vLLM, whose launch names its TP itself"
    # A capture with flags alone (no argv) is the process still; one that read no process is not.
    config = {"docker_container": "c", "workspace_root": "/w", "server_flags": "--tp 32"}
    assert scope.served_layout(config, {"flags": {"--tp": "4", "--dp": "2"}}) == {
        "tp": 4,
        "dp": 2,
        "pp": 1,
        "pcp": 1,
        "cards": 8,
        "from": "process",
    }
    assert scope.served_layout(config, {"error": "no process matches"})["from"] == "launch"
    # A launch whose live flags cannot be read at all is not one whose layout is known.
    monkeypatch.setattr("arbor.execute.bench._live_flags", lambda config: 1 / 0)
    unread = scope.served_layout(config)
    assert unread == {"unread": "the launch's command cannot be built (ZeroDivisionError)", "from": "launch"}
    assert scope.layout_mismatch({"GPU_COUNT": "4"}, unread)["told"] == {"GPU_COUNT": "4"}
    assert scope.layout_said(scope.layout_mismatch({"GPU_COUNT": "4", "TP": "4"}, unread)).startswith(
        "the bench would be told GPU_COUNT 4, TP 4, and the served layout cannot be read from the launch's flags"
    )


def test_an_ab_or_round_bench_told_another_layout_is_not_run(tmp_path, monkeypatch):
    """run_bench (an A/B's arm, a round's bench) let the live config win before this check too: a told layout the
    served launch does not make fails the bench with bench_divisor, and its script does not run."""
    from arbor.execute import workspace

    monkeypatch.setattr(
        workspace,
        "read_workspace_config",
        lambda container, root: {"server_env": {"GPU_COUNT": "2"}, "server_flags": "-tp 4"},
    )
    config = _config(tmp_path, 'touch "$BENCH_OUTPUT.ran"; exit 1\n', framework="vllm", workspace_root="/w")
    out = bench.run_bench(config, tmp_path / "arm")
    assert out["status"] == "failed" and out["cause"] == "bench_divisor"
    assert out["layout"] == {"GPU_COUNT": {"told": 2, "served": 4}, "from": "launch"}
    assert not (tmp_path / "arm" / "bench_output.json.ran").exists(), "the bench did not run"
    # The arm's own capture of the live process is asked first: it serves 8, whatever the live config's flags say.
    import json

    argv = ["vllm", "serve", "/models/m", "--tensor-parallel-size", "4", "-tp", "8"]
    for told, runs in (("4", False), ("8", True)):
        arm = tmp_path / f"arm_{told}"
        arm.mkdir()
        (arm / "effective_config.json").write_text(json.dumps({"pid": 7, "argv": argv, "flags": {"-tp": "8"}}))
        monkeypatch.setattr(
            workspace,
            "read_workspace_config",
            lambda container, root, told=told: {"server_env": {"GPU_COUNT": told}, "server_flags": "--tp 4"},
        )
        out = bench.run_bench(config, arm)
        assert (arm / "bench_output.json.ran").exists() is runs
        assert out.get("layout") == (None if runs else {"GPU_COUNT": {"told": 4, "served": 8}, "from": "process"})


def test_no_bench_runs_for_a_campaign_whose_own_config_is_off_whatever_the_live_config_says(tmp_path, monkeypatch):
    """The campaign's own config tells the bench 8 cards under its own launch of 4: its bar is on that scale. After
    the live config was corrected to 4, an A/B's arm or a round end's reading would be divided by 4 against it.
    run_bench holds the campaign's own config first, and the reason asks the person who wrote it."""
    from arbor.execute import workspace

    monkeypatch.setattr(
        workspace,
        "read_workspace_config",
        lambda container, root: {"server_env": {"GPU_COUNT": "4"}, "server_flags": ""},
    )
    config = _config(
        tmp_path,
        'touch "$BENCH_OUTPUT.ran"; exit 1\n',
        framework="vllm",
        workspace_root="/w",
        tp=4,
        server_env={"GPU_COUNT": "8"},
    )
    out = bench.run_bench(config, tmp_path / "arm")
    assert (out["status"], out["cause"]) == ("failed", "bench_divisor")
    assert out["layout"] == {"GPU_COUNT": {"told": 8, "served": 4}, "from": "launch"}
    assert "The campaign's own config tells the bench this under its own launch" in out["error"]
    assert not (tmp_path / "arm" / "bench_output.json.ran").exists(), "the bench did not run"
