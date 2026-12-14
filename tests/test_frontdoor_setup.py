# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom setup``: what it installs, what it stages, what it only verifies. Every command it would run is
recorded and not run."""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the same parser, under the name it had before 3.11
    import tomli as tomllib

import pytest

from hyperloom.frontdoor import bench, check, engine, setup

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def host(tmp_path, stand_in, monkeypatch):
    """A host with a framework, the engine, git and a credential, nothing staged, and every package but those in
    ``lacking``. ``commands`` holds each command setup ran; ``codes`` maps a word of a command to its exit code."""
    held = type("Host", (), {})()
    held.commands, held.codes, held.lacking = [], {}, set()
    held.workspace = tmp_path / "workspace"
    held.environ = {engine.ENV_ROOT: str(stand_in), "USER_DATA_PATH": str(held.workspace), "ANTHROPIC_API_KEY": "k"}

    def run_command(argv, env):
        held.commands.append((list(argv), dict(env)))
        code = next((code for word, code in held.codes.items() if word in argv), 0)
        if code == 0 and argv[1:3] == ["-m", "venv"]:
            (Path(argv[3]) / "bin").mkdir(parents=True)
            (Path(argv[3]) / "bin" / "python").write_text("")
        if code == 0 and "stage" in argv:
            cache = Path(argv[argv.index("--tool-cache") + 1])
            cache.mkdir(parents=True)
            (cache / "staging_manifest.json").write_text("{}")
        return code

    monkeypatch.setattr(setup, "run_command", run_command)
    # The check that KernelForge starts is a command of its own, with its output kept: its exit code is `probe`.
    held.probes = []
    monkeypatch.setattr(
        setup, "run_quiet", lambda argv, env: held.probes.append((list(argv), dict(env))) or held.codes.get("probe", 0)
    )
    monkeypatch.setattr(check, "_has", lambda module: module not in held.lacking)
    monkeypatch.setattr(setup.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(setup, "externally_managed", lambda: False)
    return held


def _lines(capsys) -> str:
    return capsys.readouterr().out


def test_a_first_run_stages_the_tools_with_a_python_of_their_own_and_ends_ready(host, capsys):
    assert setup.run([], host.environ) == 0
    venv = host.workspace / "runtime" / "stage-venv"
    cache = host.workspace / "runtime" / "tool-cache"
    made, pip, stage = (argv for argv, _ in host.commands)
    assert made == [sys.executable, "-m", "venv", str(venv)]
    assert pip == [str(venv / "bin" / "python"), "-m", "pip", "install", "--no-input", "--disable-pip-version-check",
                   "PyYAML>=6.0", "packaging"]  # fmt: skip
    assert stage == [str(venv / "bin" / "python"), "-m", "inference_suite", "stage", "--tool-cache", str(cache)]
    # The staging Python imports the suite from where this one does.
    assert host.commands[2][1]["PYTHONPATH"].split(":")[0] == str(ROOT)
    out = _lines(capsys)
    assert f"the bench's tools: staged at {cache}" in out and "this host is ready" in out
    assert "next: hyperloom check <model directory>" in out and "NOT READY" not in out


def test_a_second_run_finds_everything_and_runs_nothing(host, capsys):
    assert setup.run([], host.environ) == 0
    host.commands.clear()
    assert setup.run(["--yes", "--install-framework", "none"], host.environ) == 0
    assert host.commands == []
    assert "the packages the engine and the bench import are here" in _lines(capsys)


def test_what_this_python_lacks_is_installed_into_it(host, monkeypatch, capsys):
    host.lacking = {"claude_agent_sdk", "lm_eval"}
    assert setup.run([], host.environ) == 0
    assert host.commands[0][0] == [sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check",
                                   "claude-agent-sdk>=0.2.110", "lm_eval[api]==0.4.13"]  # fmt: skip
    # The system's own Python is changed only when pip is told it may be.
    host.commands.clear()
    monkeypatch.setattr(setup, "externally_managed", lambda: True)
    assert setup.run([], host.environ) == 0
    assert "--break-system-packages" in host.commands[0][0]


def test_the_pins_are_the_extras(host):
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    listed = set(extras["llm"]) | set(extras["runner"]) | set(extras["forge"])
    assert {requirement for _, requirement in setup.PACKAGES} <= listed
    assert set(setup.STAGE_PACKAGES) <= listed
    # Everything `hyperloom check` asks of this Python is something setup installs.
    assert {module for module, _ in (*check.ENGINE_NEEDS, *check.BENCH_NEEDS)} <= {
        module for module, _ in setup.PACKAGES
    }


def test_check_only_changes_nothing_and_says_all_that_is_missing(host, capsys):
    host.lacking = {"lm_eval"}
    assert setup.run(["--check-only"], host.environ) == 1
    assert host.commands == [] and not host.workspace.exists()
    out = _lines(capsys)
    assert f"NOT READY: {sys.executable} lacks lm_eval[api]==0.4.13" in out
    assert f"NOT READY: the bench's tools are not staged at {host.workspace / 'runtime' / 'tool-cache'}" in out
    assert "this host is not ready" in out


def test_dry_run_says_each_command_and_runs_none(host, capsys):
    host.lacking = {"yaml"}
    assert setup.run(["--dry-run"], host.environ) == 0
    assert host.commands == [] and not host.workspace.exists()
    out = _lines(capsys)
    assert f"would run: {sys.executable} -m pip install" in out and "PyYAML>=6.0" in out
    assert "would make a venv for staging at" in out and "-m inference_suite stage --tool-cache" in out
    assert "done (dry run: nothing was changed)" in out


def test_a_python_named_for_staging_is_used_and_no_venv_is_made(host, tmp_path, capsys):
    python = tmp_path / "py"
    python.write_text("")
    python.chmod(0o755)
    assert setup.run([], {**host.environ, setup.ENV_STAGE_PYTHON: str(python)}) == 0
    assert [argv[0] for argv, _ in host.commands] == [str(python)]
    assert (
        setup.run(["--user-data-path", str(tmp_path / "other")], {**host.environ, setup.ENV_STAGE_PYTHON: "/no/python"})
        == 1
    )
    assert "$HYPERLOOM_STAGE_PYTHON=/no/python is not a Python that can be run" in _lines(capsys)


def test_staging_is_tried_three_times_and_a_failure_is_not_ready(host, capsys):
    host.codes = {"stage": 2}
    assert setup.run([], host.environ) == 1
    assert sum("stage" in argv for argv, _ in host.commands) == 3
    out = _lines(capsys)
    assert "staging did not finish (try 3 of 3)" in out and "could not be staged" in out


def test_a_venv_or_a_package_that_cannot_be_made_is_not_ready(host, capsys):
    host.codes = {"venv": 1}
    assert setup.run([], host.environ) == 1
    assert "name a Python that has PyYAML and packaging with $HYPERLOOM_STAGE_PYTHON" in _lines(capsys)
    host.codes, host.lacking = {"pip": 1}, {"yaml"}
    assert setup.run([], host.environ) == 1
    assert f"pip could not install PyYAML>=6.0 into {sys.executable}" in _lines(capsys)


def test_the_engine_s_own_bench_and_tools_staged_elsewhere_need_no_staging(host, tmp_path, capsys):
    assert setup.run([], {**host.environ, bench.ENV_BENCH: "engine"}) == 0
    assert host.commands == [] and "no tools are staged" in _lines(capsys)
    elsewhere = tmp_path / "tools"
    elsewhere.mkdir()
    (elsewhere / "staging_manifest.json").write_text("{}")
    assert setup.run([], {**host.environ, bench.ENV_TOOL_CACHE: str(elsewhere)}) == 0
    assert host.commands == [] and f"staged at {elsewhere}" in _lines(capsys)


def test_no_framework_no_engine_no_git_and_no_credential_are_each_not_ready(host, monkeypatch, tmp_path, capsys):
    host.lacking = {"vllm", "sglang"}
    assert setup.run(["--check-only"], host.environ) == 1
    assert "imports none of vllm, sglang" in _lines(capsys)
    host.lacking = set()
    assert setup.run(["--check-only"], {**host.environ, engine.ENV_ROOT: str(tmp_path / "none")}) == 1
    assert "is not the engine's checkout" in _lines(capsys)
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    assert setup.run(["--check-only"], host.environ) == 1
    assert "git is not on PATH" in _lines(capsys)
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/git")
    bare = {name: value for name, value in host.environ.items() if name != "ANTHROPIC_API_KEY"}
    assert setup.run(["--check-only"], bare) == 1
    out = _lines(capsys)
    assert "no LLM credential is in the environment" in out and "setup keeps no credential" in out


def test_setup_says_why_a_credential_is_missing_a_backend_a_campaign_refuses_and_what_is_not_used(host, capsys):
    environ = {**host.environ, bench.ENV_BENCH: "engine"}
    assert (
        setup.run(["--check-only"], {**environ, "INFERENCE_OPTIMIZER_AGENT_BACKEND": "codex", "CODEX_MODEL": "m"}) == 1
    )
    out = _lines(capsys)
    assert "an LLM credential is in the environment" in out
    assert "NOT READY: $INFERENCE_OPTIMIZER_AGENT_BACKEND=codex: 2.0's agents run on the Claude backend only" in out
    assert "note: CODEX_MODEL is set: 2.0 does not use it" in out
    bare = {name: value for name, value in environ.items() if name != "ANTHROPIC_API_KEY"}
    assert setup.run(["--check-only"], {**bare, "ANTHROPIC_BASE_URL": "https://gateway.example"}) == 1
    out = _lines(capsys)
    assert "no LLM credential is in the environment (ANTHROPIC_BASE_URL is set with no key for it): export" in out
    assert "gateway.example" not in out


def test_a_tensorizer_that_fails_at_import_beside_vllm_is_not_ready_and_the_command_is_said(host, monkeypatch, capsys):
    """vLLM's requirements install it, vLLM serves without it, and a vLLM server may end at its start on one that
    fails at import: seen after a build from source under Python 3.14."""
    environ = {**host.environ, bench.ENV_BENCH: "engine"}
    asked = []
    monkeypatch.setattr(setup, "fails_at_import", lambda module, env: asked.append(module) or True)
    assert setup.run(["--check-only"], environ) == 1
    out = _lines(capsys)
    assert f"NOT READY: tensorizer is installed in {sys.executable} and fails at import" in out
    assert f"{sys.executable} -m pip uninstall -y tensorizer" in out
    assert asked == ["tensorizer"]
    # Nothing is asked where vLLM is not: SGLang does not take the package.
    host.lacking = {"vllm"}
    assert setup.run(["--check-only"], environ) == 0
    assert "tensorizer is installed" not in _lines(capsys) and asked == ["tensorizer"]
    # One that imports, or is not installed, is not a line at all.
    host.lacking = set()
    monkeypatch.setattr(setup, "fails_at_import", lambda module, env: False)
    assert setup.run(["--check-only"], environ) == 0
    assert "tensorizer is installed" not in _lines(capsys)


def test_a_module_fails_at_import_only_when_it_is_installed_and_its_import_fails(tmp_path, monkeypatch):
    """The question is asked of a process of this Python's own, with the modules this one finds."""
    import importlib

    for name, body in (("a_made_up_broken", "raise KeyError('a name its library lacks')\n"), ("a_made_up_whole", "")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text(body)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    environ = {"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin"}
    assert setup.fails_at_import("a_made_up_broken", environ)
    assert not setup.fails_at_import("a_made_up_whole", environ)
    assert not setup.fails_at_import("a_made_up_module_that_is_nowhere", environ)


def test_a_workspace_given_by_flag_is_made_and_the_export_is_said(host, tmp_path, capsys):
    other = tmp_path / "another workspace"
    assert setup.run(["--user-data-path", str(other)], host.environ) == 0
    assert (other / "runtime" / "tool-cache" / "staging_manifest.json").is_file()
    assert f"before a run: export USER_DATA_PATH='{other}'" in _lines(capsys)


def test_1x_s_words_after_the_separator_are_taken_and_what_2_0_does_not_do_is_refused(host, capsys):
    assert (
        setup.run(
            ["--check-only", "--", "--install-framework", "none", "--yes"], {**host.environ, bench.ENV_BENCH: "engine"}
        )
        == 0
    )
    assert (
        setup.run(
            ["--", "--install-framework", "atom", "--framework-env", "isolated", "--deps-root", "/d"], host.environ
        )
        == 2
    )
    err = capsys.readouterr().err.splitlines()
    assert [line.split(" is refused")[0] for line in err] == [
        "hyperloom setup: --install-framework atom", "hyperloom setup: --framework-env", "hyperloom setup: --deps-root",
    ]  # fmt: skip
    assert host.commands == [] and not host.workspace.exists()
    with pytest.raises(SystemExit) as exit_:
        setup.run(["--no-such-flag"], host.environ)
    assert exit_.value.code == 2


def test_the_frameworks_looked_for_are_the_ones_listed_and_each_of_them_when_required(host, capsys):
    environ = {**host.environ, bench.ENV_BENCH: "engine"}
    host.lacking = {"sglang"}
    assert setup.run(["--check-only", "--frameworks", "vllm, SGLang"], environ) == 0  # one of them serves
    assert f"the serving framework: vllm, in {sys.executable}" in _lines(capsys)
    assert setup.run(["--check-only", "--frameworks", "vllm,sglang", "--require-frameworks"], environ) == 1
    assert "does not import sglang, and --require-frameworks asks for each" in _lines(capsys)
    assert setup.run(["--check-only", "--frameworks", "sglang"], {**environ, "FRAMEWORK": "vllm"}) == 1  # the list wins
    assert "imports none of sglang" in _lines(capsys)
    for words, said in (
        (["--frameworks", "vllm,atom"], "--frameworks atom is refused: 2.0 serves vllm and sglang"),
        (["--frameworks", " , "], "--frameworks is refused: it names no framework"),
    ):
        assert setup.run(words, environ) == 2
        assert said in capsys.readouterr().err
    assert host.commands == []


def test_skipping_a_base_check_that_does_not_run_is_said(host, capsys):
    assert setup.run(["--check-only", "--skip-base-check"], {**host.environ, bench.ENV_BENCH: "engine"}) == 0
    assert "--skip-base-check: no base check runs without --install-framework or --apply-hotfix" in _lines(capsys)
    assert host.commands == []
