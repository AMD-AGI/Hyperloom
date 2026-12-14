# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""KernelForge in a campaign's kernel work: the switch a run asks with, what the engine is told, what setup prepares
and what check says. No forge runs here."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from frontdoor_run import argv as _argv
from frontdoor_run import session_of, the_engine
from hyperloom.frontdoor import (
    Refused,
    bench,
    check,
    config,
    engine,
    flags,
    forge,
    launch,
    optimize,
    session,
    setup,
    tree,
)
from hyperloom.frontdoor.card import Card

ROOT = Path(__file__).resolve().parents[1]
CARD = Card(label="testcard", gfx="gfx950", memory_mib=1000, count=8)
ASKED = {forge.ENV_ORDER: "forge"}


def _campaign(environ, *argv):
    return flags.campaign(
        flags.parse(["-m", "/models/my-model", "--gpu-type", "testcard", "--framework", "vllm", *argv], {}), environ
    )


# -- the switch --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,asked,others",
    [("", False, []), ("forge", True, []), (" Forge ", True, []), ("geak,forge", True, ["geak"]), ("forge;geak", True, ["geak"]),
     ("geak", False, ["geak"])],
)  # fmt: skip
def test_1x_s_variable_asks_for_the_forge_when_it_names_it(value, asked, others):
    environ = {forge.ENV_ORDER: value}
    assert (forge.asked(environ), forge.others(environ)) == (asked, others)
    assert forge.asked({}) is False


def test_a_forge_gets_two_hours_unless_the_run_says_another_time_that_one_can_start_with():
    assert forge.minutes({}) == 120 and forge.minutes({forge.ENV_MINUTES: "70"}) == 70
    for given in ("69", "0", "two", "90.5", "-120"):
        with pytest.raises(Refused, match="a forge needs a whole number of minutes, 70 or more"):
            forge.minutes({forge.ENV_MINUTES: given})


def test_a_campaign_takes_the_forge_only_when_asked_and_never_with_no_kernel():
    assert (_campaign({}).kernel_forge, _campaign({}).forge_minutes) == (False, 0)
    asked = _campaign({**ASKED, forge.ENV_MINUTES: "180"})
    assert (asked.kernel_forge, asked.forge_minutes) == (True, 180)
    assert asked.document(1)["kernel_forge"] is True
    with pytest.raises(Refused, match="--no-kernel is given and \\$KERNEL_OPT_BACKEND_ORDER asks for KernelForge"):
        _campaign(ASKED, "--no-kernel")
    assert _campaign({forge.ENV_ORDER: "geak"}, "--no-kernel").kernel_forge is False
    with pytest.raises(Refused, match="--no-source-changes is given and .* asks for KernelForge"):
        _campaign(ASKED, "--no-source-changes")
    assert _campaign({}, "--no-source-changes").no_source_changes is True


# -- what the engine is told -------------------------------------------------------------------------------------------


def _config(suite, tmp_path, environ, *, given=None):
    campaign = _campaign(environ)
    base = launch.resolve(campaign, {}, card=CARD)
    return config.build(
        campaign,
        base,
        session_dir=tmp_path / "s",
        engine_root=Path("/engine"),
        workspace=tmp_path / "tree",
        environ={},
        bench=given,
    )


def test_the_engine_s_config_turns_the_forge_on_and_gives_the_agent_s_phase_its_time(suite, tmp_path):
    plain = _config(suite, tmp_path, {})
    assert "forge" not in plain and "policy" not in plain and "component" not in plain
    made = _config(suite, tmp_path, ASKED)
    # A forge runs only inside the engine's kernel lane, which is off unless asked: the switch asks for both.
    assert made["policy"] == {"kernel_lane": "turns", "kernel_forge": "auto"} and made["forge"] == {"minutes": 120}
    assert made["component"] == {"phase_minutes": {"agent": 130}}  # the forge is told ten minutes less than its bound
    # Beside a bench the front door gives, the phase's time joins the bench's keys.
    given = bench.component(tmp_path / "s" / "suite_round.yaml")
    made = _config(suite, tmp_path, {**ASKED, forge.ENV_MINUTES: "90"}, given=given)
    assert made["component"]["bench_command"] == given["bench_command"]
    assert made["component"]["phase_minutes"] == {"agent": 100} and made["forge"] == {"minutes": 90}


@pytest.mark.skipif(
    the_engine() is None, reason="no engine checkout here (HYPERLOOM_TEST_ENGINE_ROOT, or the submodule)"
)
@pytest.mark.parametrize("with_bench", [True, False])
def test_the_engine_s_own_check_accepts_a_config_with_the_forge_on(
    tmp_path, served, environ, suite, monkeypatch, with_bench
):
    """The engine refuses a forge whose time could never start one: its own ``launch --check`` takes this config."""
    pytest.importorskip("yaml", reason="the engine needs pyyaml")
    real = the_engine()
    assert real is not None
    monkeypatch.setenv(engine.ENV_ROOT, str(real))
    model = tmp_path / "models" / "my-model"
    model.mkdir(parents=True)
    campaign = flags.campaign(
        flags.parse(
            ["-m", str(model), "--gpu-type", "testcard", "--framework", "vllm", "--framework-path", str(served)], {}
        ),
        {**ASKED, forge.ENV_MINUTES: "70"},
    )
    base = launch.resolve(campaign, {}, card=CARD)
    tree.make_repository(served, dict(os.environ))
    session_dir = tmp_path / "workspace" / "s"
    session.create(session_dir, base)
    made = config.build(
        campaign, base, session_dir=session_dir, engine_root=real, workspace=served, environ={},
        bench=bench.component(session_dir / "suite_round.yaml") if with_bench else None,
    )  # fmt: skip
    path = config.write(made, session_dir)
    done = subprocess.run(
        engine.command(path, check=True), env=engine.environment(real, {**os.environ, "PYTHONPATH": forge.module_path(os.environ)}),
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]


# -- a run -------------------------------------------------------------------------------------------------------------


def test_a_run_that_asks_tells_the_engine_and_puts_kernelforge_on_its_path(
    tmp_path, served, environ, monkeypatch, capfd
):
    monkeypatch.setenv(forge.ENV_ORDER, "geak,forge")
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    assert optimize.main(_argv(served)) == 0
    session_dir = session_of(tmp_path)
    seen = json.loads((session_dir / "engine" / "seen-1.json").read_text())
    assert seen["config"]["policy"] == {"kernel_lane": "turns", "kernel_forge": "auto", "map_max_rounds": 1}
    assert seen["config"]["forge"] == {"minutes": 120}
    # The engine's own root comes first, then this tree's, where `kernelforge` is, then what was there.
    parts = seen["PYTHONPATH"].split(os.pathsep)
    assert parts[1:] == [str(ROOT), "/somewhere/else"] and (Path(parts[1]) / "kernelforge" / "__init__.py").is_file()
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["campaign"]["kernel_forge"] is True and manifest["campaign"]["forge_minutes"] == 120
    out = capfd.readouterr().out
    assert "$KERNEL_OPT_BACKEND_ORDER asks for KernelForge: the campaign works a planned kernel rewrite in turns" in out
    assert "120 minutes each" in out
    assert "also names geak: Hyperloom 2.0 has no such kernel agent" in out

    # A resume is the same campaign: the path is given again, whatever the variable says by then.
    monkeypatch.delenv(forge.ENV_ORDER)
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    again = json.loads((session_dir / "engine" / "seen-2.json").read_text())
    assert again["PYTHONPATH"].split(os.pathsep)[1] == str(ROOT)


def test_a_run_that_does_not_ask_says_nothing_of_it(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served)) == 0
    seen = json.loads((session_of(tmp_path) / "engine" / "seen-1.json").read_text())
    # The policy says only how many rounds the campaign works: nothing of a lane or a forge.
    assert "forge" not in seen["config"] and seen["config"]["policy"] == {"map_max_rounds": 1}
    assert str(ROOT) not in seen["PYTHONPATH"].split(os.pathsep)[1:]
    assert "KernelForge" not in capfd.readouterr().out


def test_a_time_no_forge_could_start_with_refuses_the_run_before_anything_is_made(
    tmp_path, served, environ, monkeypatch, capfd
):
    monkeypatch.setenv(forge.ENV_ORDER, "forge")
    monkeypatch.setenv(forge.ENV_MINUTES, "30")
    assert optimize.main(_argv(served)) == 2
    assert "$HYPERLOOM_FORGE_MINUTES=30 is refused" in capfd.readouterr().err
    assert not (tmp_path / "workspace").exists()


# -- setup and check ---------------------------------------------------------------------------------------------------


@pytest.fixture
def host(tmp_path, stand_in, monkeypatch):
    held = type("Host", (), {})()
    held.commands, held.probes, held.code, held.lacking = [], [], 0, set()
    held.environ = {engine.ENV_ROOT: str(stand_in), "USER_DATA_PATH": str(tmp_path / "workspace"), "ANTHROPIC_API_KEY": "k",
                    bench.ENV_BENCH: "engine"}  # fmt: skip
    monkeypatch.setattr(setup, "run_command", lambda argv, env: held.commands.append(list(argv)) or 0)
    monkeypatch.setattr(setup, "run_quiet", lambda argv, env: held.probes.append((list(argv), dict(env))) or held.code)
    monkeypatch.setattr(check, "_has", lambda module: module not in held.lacking)
    monkeypatch.setattr(setup.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(setup, "externally_managed", lambda: False)
    return held


def test_setup_installs_what_kernelforge_imports_and_checks_that_it_starts(host, capsys):
    host.lacking = {"click", "pydantic"}
    assert setup.run([], host.environ) == 0
    assert host.commands == [[sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check",
                              "click>=8.0", "pydantic>=2.0"]]  # fmt: skip
    host.lacking = set()
    assert setup.run([], host.environ) == 0
    ((argv, env),) = host.probes
    assert argv == [sys.executable, "-m", "kernelforge.cli", "forge-loop", "--help"]
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(ROOT)
    assert "KernelForge starts under this Python" in capsys.readouterr().out


def test_a_kernelforge_that_does_not_start_is_not_ready_and_a_dry_run_only_says_the_check(host, capsys):
    host.code = 1
    assert setup.run([], host.environ) == 1
    out = capsys.readouterr().out
    assert (
        "NOT READY: KernelForge does not start under this Python; to see why:" in out
        and "kernelforge.cli forge-loop --help" in out
    )
    host.probes.clear()
    assert setup.run(["--dry-run"], host.environ) == 0
    assert host.probes == [] and "would check that KernelForge starts" in capsys.readouterr().out
    # With its packages missing, check-only says the packages, once, and does not try the command.
    host.lacking = {"pydantic"}
    assert setup.run(["--check-only"], host.environ) == 1
    out = capsys.readouterr().out
    assert host.probes == [] and "lacks pydantic>=2.0" in out and "KernelForge does not start" not in out


def test_the_real_command_starts_here():
    """The command setup checks is the one the engine runs for a forge; with this tree on the path it answers."""
    for module, _ in forge.PACKAGES:
        pytest.importorskip(module, reason="KernelForge's own packages are not in this Python")
    done = subprocess.run(
        forge.probe(), env={**os.environ, "PYTHONPATH": forge.module_path({})}, capture_output=True, text=True, check=False,
        cwd="/",
    )  # fmt: skip
    assert done.returncode == 0 and "forge-loop" in done.stdout, done.stderr[-1500:]


def test_check_says_a_line_for_the_forge_only_when_the_run_asks(tmp_path, stand_in, monkeypatch, capsys):
    monkeypatch.setattr(check, "_has", lambda module: True)
    assert check._kernel_forge({}) is True and capsys.readouterr().out == ""
    assert check._kernel_forge(ASKED) is True
    assert capsys.readouterr().out == "kernel_forge_ok=KERNEL_OPT_BACKEND_ORDER=forge\n"
    monkeypatch.setattr(check, "_has", lambda module: module != "pydantic")
    assert check._kernel_forge(ASKED) is False
    assert capsys.readouterr().out == "kernel_forge_missing=pydantic>=2.0\n"
    assert check._kernel_forge({forge.ENV_ORDER: "geak"}) is True and capsys.readouterr().out == ""
