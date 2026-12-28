# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One way to run a command a launcher hands Arbor (arbor/measure/commands.py, ``arbor.host`` 2.11): three forms, one
placeholder syntax, a timeout, and the status journaled, never the arguments; an A/B hook written for str.format read
as before for one release."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from arbor import host, interface, lifecycle
from arbor.measure import commands
from arbor.measure.commands import ARGV, SHELL, STRING, Command


def test_a_command_is_a_list_a_string_split_as_a_shell_would_or_a_declared_shell_line():
    assert commands.parse(["python3", "-m", "x"]) == Command(ARGV, argv=("python3", "-m", "x"))
    assert commands.parse("notify --kind 'a b'") == Command(STRING, argv=("notify", "--kind", "a b"))
    assert commands.parse({"shell": " a | b "}) == Command(SHELL, line="a | b")
    assert commands.parse("a | b", shell=True) == Command(SHELL, line="a | b"), "a key whose command is a shell line"
    for bad in ([], [""], ["a", 1], "", "  ", "echo 'open", {"shell": ""}, {"shell": "x", "env": {}}, {"sh": "x"}, 3):
        assert commands.parse(bad) is None, bad
    assert commands.parse({"shell": "a | b"}).args() == ["bash", "-c", "a | b"]
    assert commands.errors(["x"], "round_ab.command") == []
    assert commands.errors({"shell": "x"}, "where", forms=(ARGV,)) == [
        "where must be a list of arguments, run as it is: {'shell': 'x'}"
    ]


def test_one_placeholder_syntax_fills_known_names_and_keeps_every_other_brace():
    values = {"port": 8006, "out": "/tmp/a dir"}
    shell = commands.fill(
        Command(SHELL, line='bench --port {port} --out {out} --meta \'{"k": {"v": 1}}\' {nope}'), values
    )
    assert shell.line == "bench --port 8006 --out '/tmp/a dir' --meta '{\"k\": {\"v\": 1}}' {nope}", (
        "a shell line's values are quoted for the shell; JSON and unknown names stay"
    )
    argv = commands.fill(commands.parse(["run", "--out={out}", "{out}", "{{out}}"]), values)
    assert argv.argv == ("run", "--out=/tmp/a dir", "/tmp/a dir", "{/tmp/a dir}"), "an argument's text, unquoted"
    assert commands.unfilled(commands.parse("x {out} {dedline} {nope} {nope}"), values) == ["{dedline}", "{nope}"]


def test_the_bench_command_is_filled_as_before():
    from arbor import component

    cmd = 'vllm bench serve --port {port} --result-dir {out} --metadata \'{"a":{"b":1}}\''
    assert component.fill_bench(cmd, 8006, "/x/out dir") == (
        "vllm bench serve --port 8006 --result-dir '/x/out dir' --metadata '{\"a\":{\"b\":1}}'"
    )


def test_an_a_b_hook_for_str_format_is_read_as_before_for_one_release_with_a_warning():
    said: list[str] = []
    old = commands.fill_hook("ab --out {out} --json '{{\"x\": 1}}'", {"out": "/o", "deadline": 5}, say=said.append)
    assert old.argv == ("ab", "--out", "/o", "--json", '{"x": 1}') and "str.format" in said[0]
    new = commands.fill_hook(["ab", "--out", "{out}", "--deadline", "{deadline}"], {"out": "/o", "deadline": 5})
    assert new.argv == ("ab", "--out", "/o", "--deadline", "5")
    said.clear()
    nested = commands.fill_hook('ab --out {out} --json \'{"a": {"b": 1}}\'', {"out": "/o"}, say=said.append)
    assert nested.argv == ("ab", "--out", "/o", "--json", '{"a": {"b": 1}}') and said == [], (
        "a JSON argument's own doubled braces are not str.format's: the new form, its braces kept"
    )


def test_a_command_runs_to_its_end_its_status_journaled_never_its_arguments(tmp_path):
    process = commands.Process
    ok = commands.run(
        commands.parse([sys.executable, "-c", "print('secret-token-in-argv')"]),
        name="probe",
        process=process(timeout=60, capture=True),
        session=tmp_path,
    )
    failed = commands.run(
        commands.parse({"shell": "exit 3"}), name="probe", process=process(timeout=60), session=tmp_path
    )
    slow = commands.run(
        commands.parse([sys.executable, "-c", "import time; time.sleep(5)"]),
        name="probe",
        process=process(timeout=0.5),
        session=tmp_path,
    )
    missing = commands.run(
        commands.parse(["/no/such/program"]), name="probe", process=process(timeout=5), session=tmp_path
    )

    assert (ok.rc, ok.stdout.strip(), failed.rc, slow.rc, slow.timed_out) == (0, "secret-token-in-argv", 3, None, True)
    assert missing.rc is None and "FileNotFoundError" in missing.error
    runs = [e for e in host.events(tmp_path) if e["kind"] == "command"]
    exe = Path(sys.executable).name
    assert [(e["name"], e["form"], e["program"], e["rc"], e["timed_out"]) for e in runs] == [
        ("probe", "argv", exe, 0, False),
        ("probe", "shell", "bash", 3, False),
        ("probe", "argv", exe, None, True),
        ("probe", "argv", "program", None, False),
    ]
    assert "secret-token" not in (tmp_path / lifecycle.JOURNAL).read_text(), "never its arguments"
    assert all(interface.check_record("event", e) == [] for e in runs)


def test_a_command_s_runner_can_be_replaced_as_the_roll_s_tests_do(tmp_path):
    calls = []

    def runner(argv, **kw):
        calls.append((argv, kw))
        if kw.get("timeout") == 1:
            raise subprocess.TimeoutExpired(argv, 1)
        return subprocess.CompletedProcess(argv, 0, "4242\n", "")

    got = commands.run(
        commands.Command(SHELL, line="sbatch x"),
        name="roll_submit",
        process=commands.Process(timeout=120, capture=True, runner=runner),
    )
    assert (got.rc, got.stdout) == (0, "4242\n") and calls[0][0] == ["bash", "-c", "sbatch x"]
    assert calls[0][1]["capture_output"] is True and calls[0][1]["timeout"] == 120
    assert commands.run(
        commands.Command(SHELL, line="x"), name="n", process=commands.Process(timeout=1, runner=runner)
    ).timed_out


@pytest.mark.parametrize("name", list(commands.COMMANDS))
def test_each_launcher_command_says_where_it_is_set_its_forms_placeholders_and_timeout(name):
    spec = commands.COMMANDS[name]
    assert set(spec) == {"set", "forms", "placeholders", "timeout", "waits", "status"}
    assert set(spec["forms"]) <= set(commands.FORMS)
    assert interface.contract()["launcher_commands"]["each"][name]["forms"] == spec["forms"]
