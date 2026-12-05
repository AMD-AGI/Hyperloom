# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the rendered launch script: a shell starts the server it states, the operator's launch file reads the
same launch from it, and a launch a session does not freeze from that file is written with the reason."""

from __future__ import annotations

import dataclasses
import hashlib
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from inference_suite import LaunchScriptError, parse_user_file, render_launch_script, scriptable_base
from inference_suite.contracts import (
    BaseLaunch,
    ClientLaunch,
    ImageFacts,
    LaunchModel,
    LaunchPoint,
    LaunchQuery,
    LaunchSource,
    Redacted,
    RunnerOwned,
    SourceKind,
    Topology,
    VersionBasis,
    Workload,
)
from inference_suite.recipe.model import TopologySpelling
from inference_suite.frameworks import Framework

ARGS = ("--tp", "2", "--chat-template-kwargs", '{"enable_thinking": false, "tools": ["a b"]}', "--trust-remote-code")
ENV = {"SGLANG_USE_AITER": "1", "AITER_NOTE": "it's $HOME"}


def _base(
    framework: str = "sglang", entrypoint: tuple[str, ...] = ("python3", "-m", "sglang.launch_server")
) -> BaseLaunch:
    return BaseLaunch(
        query=LaunchQuery("org/model", framework, "mi355x", Workload.FIXED, (32,), isl=1024, osl=1024),
        source=LaunchSource(kind=SourceKind.USER_FILE, path="launch.sh", files={"launch.sh": "c" * 64}),
        point=LaunchPoint(conc=32, exact=True),
        image=ImageFacts(run=None, recipe=None, framework_version=None, version_basis=VersionBasis.NOT_APPLICABLE),
        framework=framework,
        entrypoint=entrypoint,
        model=LaunchModel("org/model", "/models/a model"),
        topology=Topology(tp=2),
        args=(),
        env={},
        client=ClientLaunch(tool="aiperf", commit="d" * 40),
        resolved_unix=1_700_000_000,
        runner_owned=RunnerOwned(args=("--enable-metrics",), env=("CUDA_VISIBLE_DEVICES",)),
    )


def _read(text: str, framework: str = "sglang"):
    return parse_user_file("launch.sh", text.encode(), framework=framework).launch


def test_a_shell_starts_the_entrypoint_with_each_argument_whole_and_the_exports_set(tmp_path: Path) -> None:
    script = tmp_path / "launch.sh"
    script.write_text(render_launch_script(_base(), ARGS, ENV).text)
    stub = tmp_path / "bin" / "python3"
    stub.parent.mkdir()
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@" "$SGLANG_USE_AITER" "$AITER_NOTE" > "$OUT"\n')
    stub.chmod(0o755)
    out = tmp_path / "argv"

    subprocess.run(["bash", str(script)], env={"PATH": f"{stub.parent}:/usr/bin:/bin", "OUT": str(out)}, check=True)

    started = ["-m", "sglang.launch_server", "--model-path", "/models/a model", *ARGS]
    assert out.read_text().splitlines() == [*started, "1", "it's $HOME"]


def test_a_launch_file_reads_the_launch_back_as_written() -> None:
    script = render_launch_script(_base(), ARGS, ENV)

    read = _read(script.text)

    assert script.unread == "" and "takes it as --reference-script" in script.text
    assert (read.args, read.env, read.model) == (ARGS, ENV, "/models/a model")
    assert (read.unresolved_flags, read.unresolved_env, read.stripped) == ((), (), ())


@pytest.mark.parametrize(
    ("topology", "flags"),
    [
        (Topology(tp=2), ("--tensor-parallel-size", "2")),
        (Topology(tp=2, ep=4), ("--tensor-parallel-size", "2", "--ep-size", "4")),
    ],
)
def test_args_that_spell_no_topology_get_the_bases_as_flags(topology: Topology, flags: tuple[str, ...]) -> None:
    base = dataclasses.replace(_base(), topology=topology)

    read = _read(render_launch_script(base, ("--trust-remote-code",), {}).text)

    assert read.args == ("--trust-remote-code", *flags)
    assert TopologySpelling.of(Framework.SGLANG).read(read.args) == topology


def test_a_native_server_is_started_by_its_program_and_takes_no_topology_flag() -> None:
    base = dataclasses.replace(_base("llamacpp", ("llama-server",)), topology=Topology(tp=1))

    script = render_launch_script(base, ("--n-gpu-layers", "99"), {})

    assert script.text.splitlines()[-3:] == ["llama-server \\", "  --model '/models/a model' \\", "  --n-gpu-layers 99"]
    assert (_read(script.text, "llamacpp").args, script.unread) == (("--n-gpu-layers", "99"), "")


def test_a_credential_is_named_without_its_value_and_is_not_read_back() -> None:
    env = {"HF_TOKEN": Redacted(hashlib.sha256(b"hf_held").hexdigest()), "OPENAI_API_KEY": "sk-clear", "A": "1"}

    script = render_launch_script(_base(), ARGS, env)

    assert "sk-clear" not in script.text and script.unread == ""
    comments = [line for line in script.text.splitlines() if line.startswith("# export ")]
    assert [line.split("=")[0] for line in comments] == ["# export HF_TOKEN", "# export OPENAI_API_KEY"]
    assert _read(script.text).env == {"A": "1"}


@pytest.mark.parametrize(
    ("args", "why"),
    [
        (("--tp", "2", "--cuda-graph-bs", "1", "2", "4"), "reads one value after a flag .* so it drops 2 4"),
        (("--tp", "2", "--chat-template", "a$b"), r"takes the '\$' in --chat-template for a shell variable"),
        (("--tp", "2", "--port", "8000"), "none of the runner's own flags, so it drops --port 8000"),
        (("--tp", "2", "--enable-metrics"), "a base launch holds none of the runner's own --enable-metrics"),
    ],
    ids=["a flag of several values", "a value with a dollar", "a runner flag the file strips", "one it keeps"],
)
def test_a_launch_the_file_does_not_read_back_is_written_whole_and_says_why(args: tuple[str, ...], why: str) -> None:
    script = render_launch_script(_base(), args, {})

    assert re.search(why, script.unread)
    head = [line for line in script.text.splitlines() if line.startswith("# ")]
    assert head == [f"# Not a --reference-script as written: {script.unread}."]
    command = script.text.split("\n\n", 1)[1].replace("\\\n", " ")
    assert shlex.split(command)[-len(args) :] == list(args)


def test_an_export_no_base_launch_holds_is_written_and_says_why() -> None:
    """A GPU mask is the runner's; ``TMPDIR`` is one the session taking the script names as refused."""
    env = {"CUDA_VISIBLE_DEVICES": "0,1", "TMPDIR": "/scratch", "A": "1"}

    script = render_launch_script(_base(), ARGS, env, refused_env=["TMPDIR", "HOME"])

    assert script.unread == (
        "a base launch holds none of the runner's own CUDA_VISIBLE_DEVICES; "
        "a session refuses a base launch that sets TMPDIR"
    )
    assert f"# Not a --reference-script as written: {script.unread}." in script.text.splitlines()
    assert _read(script.text).env == env


def test_each_note_is_one_comment_line() -> None:
    script = render_launch_script(_base(), ARGS, {}, ["of commit abc", "unexpressed: a wheel\nrm -rf /"])

    assert script.text.splitlines()[:3] == ["#!/usr/bin/env bash", "# of commit abc", "# unexpressed: a wheel rm -rf /"]
    assert _read(script.text).args == ARGS


def test_a_topology_the_framework_has_no_flags_for_is_refused() -> None:
    base = dataclasses.replace(_base("vllm", ("vllm", "serve")), topology=Topology(tp=2, ep=4))

    with pytest.raises(LaunchScriptError, match="vllm its experts span all 2 TP ranks"):
        render_launch_script(base, (), {})


def test_a_scriptable_base_has_no_server_to_launch(tmp_path: Path) -> None:
    run = tmp_path / "run.sh"
    run.write_text("#!/bin/sh\n")
    query = LaunchQuery("org/model", "custom", "mi355x", Workload.SCRIPTABLE, (1,))
    base = scriptable_base(query, str(run), LaunchModel("org/model"), Topology(tp=1))

    with pytest.raises(LaunchScriptError, match="runs a script, not a server"):
        render_launch_script(base, (), {})
