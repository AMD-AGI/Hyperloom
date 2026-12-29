# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor's own Experience KB records: the copy of Hyperloom-KB Arbor carries (arbor/collect/kb/install.py, vendor/),
the config's ``kb``, and the callback that collects a campaign into the global KB (arbor/collect/kb/service.py)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from arbor import component, master, triggers
from arbor.policy import prompts
from arbor.collect.kb import install, service
from arbor.tests.test_iteration_safety import Turn, run, stub, world

HOSTED = {"mode": "component", "component": {}}
#: Arbor's public tree leaves the copy out (.gitattributes).
NEEDS_COPY = pytest.mark.skipif(
    not install.carried(),
    reason="this tree does not carry Hyperloom-KB's client (arbor/collect/kb/vendor/, left out of the public tree)",
)
GLOBAL_URL, GLOBAL_TOKEN = "https://kb.example", "global-token-value"


@pytest.fixture()
def kb_on(monkeypatch):
    monkeypatch.setattr(service, "DEFAULT_ON", True)


@pytest.fixture()
def shared(monkeypatch):
    monkeypatch.setenv(service.GLOBAL[0], GLOBAL_URL)
    monkeypatch.setenv(service.GLOBAL[1], GLOBAL_TOKEN)


# ── the copy Arbor carries ───────────────────────────────────────────────────────────────────────────────────────────


@NEEDS_COPY
def test_the_copy_records_the_commit_it_was_taken_at():
    assert re.search(r"^commit: [0-9a-f]{40}$", (install.VENDOR / "VENDOR.md").read_text(), re.MULTILINE)


@NEEDS_COPY
def test_the_copy_keeps_hyperloom_kbs_own_licence():
    assert (install.VENDOR / "LICENSE").read_text().startswith("MIT License\n")
    said = {
        line
        for p in (install.VENDOR / "hyperloom_kb").rglob("*")
        if p.suffix in (".py", ".yaml")
        for line in p.read_text().splitlines()[:3]
        if "SPDX-License-Identifier" in line
    }
    # REUSE-IgnoreStart: this SPDX string is test data, not this file's license notice.
    assert said == {"# SPDX-License-Identifier: MIT"}
    # REUSE-IgnoreEnd


@NEEDS_COPY
def test_arbor_imports_the_copy_it_carries_before_any_installed_one(tmp_path):
    installed = tmp_path / "site" / "hyperloom_kb"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("")
    code = (
        "from arbor.collect.kb import install; install.add_to_path(); install.add_to_path(); "
        "import sys, hyperloom_kb, hyperloom_kb.remote, hyperloom_kb.collect; "
        "print(hyperloom_kb.__file__, sys.path.count(str(install.VENDOR)))"
    )

    loaded = subprocess.run(
        [sys.executable, "-c", code],
        cwd=service.ARBOR_ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(installed.parent)},
        timeout=60,
    )

    assert loaded.returncode == 0, loaded.stderr
    assert loaded.stdout.split() == [str(install.VENDOR / "hyperloom_kb" / "__init__.py"), "1"]


@NEEDS_COPY
def test_the_copy_is_hyperloom_kbs_client_side_alone():
    package = install.VENDOR / "hyperloom_kb"
    held = {p.relative_to(package).with_suffix("").as_posix() for p in package.rglob("*.py")}

    assert held == {
        "__init__",
        "config",
        "files",
        "identity",
        "observability",
        "remote",
        "runtime",
        "schema",
        "transitions",
        "collect/__init__",
        "collect/engine",
        "collect/expressions",
        "collect/mapping",
        "collect/sensitive",
    }, "no server, database, sync, local service, CLI, search or Distills"


@NEEDS_COPY
def test_the_copys_default_schema_is_arbors_own():
    from arbor.collect.kb import DECLARATION

    install.add_to_path()
    from hyperloom_kb.config import PACKAGED_DECLARATION

    assert PACKAGED_DECLARATION.samefile(DECLARATION)


def test_importing_arbor_loads_none_of_the_copy():
    code = (
        "import sys, arbor.driver, arbor.master, arbor.component, arbor.triggers, arbor.cli.check, arbor.interface, "
        "arbor.collect.kb; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'hyperloom_kb'))"
    )

    loaded = subprocess.run(
        [sys.executable, "-c", code], cwd=service.ARBOR_ROOT, capture_output=True, text=True, timeout=60
    )

    assert loaded.returncode == 0, loaded.stderr
    assert loaded.stdout.strip() == "[]", "only the collector's own process loads it"


# ── the config's kb ──────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "config, on",
    [
        ({}, True),
        ({"kb": False}, False),
        ({"kb": True}, True),
        (HOSTED, False),
        ({**HOSTED, "kb": True}, True),
    ],
)
def test_the_kb_is_on_unless_the_config_turns_it_off_or_a_host_gates_the_keeps(kb_on, config, on):
    assert service.enabled(config) is on


@pytest.mark.parametrize("value", ["on", 1, None, {"push": True}, {"enabled": True}])
def test_a_kb_value_that_is_not_true_or_false_refuses_the_start_in_either_mode(value):
    for config in ({"kb": value}, {**HOSTED, "kb": value}):
        assert [e for e in component.config_errors(config) if e.startswith("config: kb")], config


def test_kb_and_agent_turn_errors_are_both_reported_in_either_mode():
    for mode in ({}, {"mode": "component", "component": {}}):
        errors = component.config_errors({**mode, "kb": "on", "agent_turn_minutes": 5})
        assert any(e.startswith("config: kb") for e in errors)
        assert any(e.startswith("agent_turn_minutes") for e in errors)


# ── a campaign's start and end ───────────────────────────────────────────────────────────────────────────────────────


def _started(tmp_path, monkeypatch, **config) -> tuple[int, list[str]]:
    """A one-iteration stubbed campaign: its exit code, and the commands its end started that collect into a KB."""
    cfg, session, ws = world(tmp_path)
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), **config}))
    seen: list = []
    monkeypatch.setattr(triggers, "SPAWN", lambda argv, **kw: seen.append((kw["env"]["ARBOR_EVENT"], argv)))
    stub(monkeypatch, ws, session, [Turn()])
    rc = run(cfg, 1)
    return rc, [" ".join(argv) for event, argv in seen if event == "end" and "arbor.collect kb" in " ".join(argv)]


@NEEDS_COPY
def test_with_the_global_kb_set_the_start_says_so_and_the_end_collects_into_it(
    kb_on, shared, tmp_path, monkeypatch, capsys
):
    rc, [line] = _started(tmp_path, monkeypatch)

    out = capsys.readouterr().out
    assert rc == 0 and "[arbor] kb: this campaign's records go to the global KB at its end" in out
    assert GLOBAL_URL not in out
    assert line.startswith(f'bash -c ({service.URL}="${service.GLOBAL[0]}" {service.TOKEN}="${service.GLOBAL[1]}" ')
    assert GLOBAL_TOKEN not in line and GLOBAL_URL not in line, "the callback names the variables, never their values"
    assert " cd " not in line, "it runs where the campaign does: a relative session path still names the session"
    assert f"-m arbor.collect kb --pack-root {tmp_path / 'arbor' / 'packs'})" in line, (
        "the pack, wherever the session is"
    )
    assert line.endswith(f"/{service.LOG} 2>&1")


@NEEDS_COPY
def test_without_the_global_kb_the_start_says_so_and_nothing_collects(kb_on, tmp_path, monkeypatch, capsys):
    rc, collectors = _started(tmp_path, monkeypatch)

    assert rc == 0 and collectors == []
    assert (
        "[arbor] kb: not shared; HYPERLOOM_GLOBAL_KB_URL and HYPERLOOM_GLOBAL_KB_TOKEN are not set"
        in capsys.readouterr().out
    )


def test_a_tree_without_the_copy_says_so_once_and_shares_nothing(kb_on, shared, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(install, "VENDOR", tmp_path / "no-vendor")

    assert _started(tmp_path, monkeypatch) == (0, [])
    said = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[arbor] kb:")]
    assert said == ["[arbor] kb: not shared; this tree does not carry Hyperloom-KB's client (arbor/collect/kb/vendor/)"]


@pytest.mark.parametrize("unset", service.GLOBAL)
def test_a_url_without_its_token_or_a_token_without_its_url_shares_nothing(kb_on, shared, unset, tmp_path, monkeypatch):
    monkeypatch.delenv(unset)

    assert _started(tmp_path, monkeypatch) == (0, [])


def test_with_the_kb_off_the_start_says_nothing_and_nothing_collects(kb_on, shared, tmp_path, monkeypatch, capsys):
    assert _started(tmp_path, monkeypatch, kb=False) == (0, [])
    assert "[arbor] kb:" not in capsys.readouterr().out


def test_a_config_that_already_collects_at_its_end_gets_no_second_collector(kb_on, shared, tmp_path, monkeypatch):
    own = "cd /arbor && python3 -m arbor.collect kb"

    assert _started(tmp_path, monkeypatch, callbacks={"end": [{"shell": own}]}) == (0, [f"bash -c {own}"])


@NEEDS_COPY
def test_the_collector_is_arbors_own_callback_and_leaves_the_configs_digest_as_it_was(kb_on, shared):
    campaign = SimpleNamespace(config={"pack": "serve-pack"})
    digest = prompts.config_digest(campaign.config)

    master.start_kb(campaign)
    master.start_kb(campaign)

    assert prompts.config_digest(campaign.config) == digest and "callbacks" not in campaign.config
    assert [c.line for c in triggers.callbacks(campaign.config, "end")] == [service.end_callback()["shell"]]
