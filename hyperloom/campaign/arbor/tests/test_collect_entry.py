# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The collectors' entry (arbor/collect/__main__.py) and the names a session is filed under (arbor/collect/project.py),
as every copy of Arbor has them: also a copy that carries neither the share nor the collectors that push to it
(``realtime``, ``records``). A command imports its collectors when it is asked for, and one whose collector the copy
does not carry says so. What needs one of those collectors itself is held with them (test_collect.py)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import arbor.collect
from arbor.collect.__main__ import main
from arbor.collect.project import PROJECTS_FILE, component, load_table, resolve_project
from arbor.tests.test_collect_knowledge import campaign  # noqa: F401 - the fixture

# -- project names -----------------------------------------------------------


def test_every_example_resolves_to_its_project():
    table = load_table()
    for entry in json.loads(PROJECTS_FILE.read_text())["projects"]:
        for example in entry["examples"]:
            assert resolve_project(None, [("x", example)], table)[0] == entry["project"], example


def test_project_precedence_and_fallback():
    table = load_table()
    # Given wins, and is normalized.
    assert resolve_project("DeepSeek R1", [("pack", "dlrm-v4")], table)[0] == "deepseek-r1"
    # The first candidate the table knows, not the first candidate.
    name, how = resolve_project(None, [("model", "/model_weights"), ("pack", "agentx-dsr1-6")], table)
    assert name == "deepseek-r1" and how.startswith("pack")
    # Unknown: a slug of the first non-empty candidate, and it says so.
    name, how = resolve_project(None, [("model", None), ("session", "Widget 9 Turbo")], table)
    assert name == "widget-9-turbo" and "no known project" in how
    assert resolve_project(None, [], table)[0] == "unassigned"


def test_component_is_safe():
    assert component("Jane Doe") == "jane-doe"
    assert component("model-a-c32-v2.1-trace") == "model-a-c32-v2.1-trace"
    with pytest.raises(ValueError):
        component("../..")


def test_a_sites_own_projects_are_read_first(tmp_path, monkeypatch):
    site = tmp_path / "projects.json"
    site.write_text(
        json.dumps(
            {
                "projects": [
                    {"project": "model-x", "match": "modelx"},
                    {"project": "deepseek-r1-ours", "match": "(deepseek|ds)r1"},
                ]
            }
        )
    )
    monkeypatch.delenv("ARBOR_PROJECTS", raising=False)
    assert resolve_project(None, [("model", "Model-X-1T")])[0] == "model-x-1t"  # unknown: a slug
    monkeypatch.setenv("ARBOR_PROJECTS", str(site))
    assert resolve_project(None, [("model", "Model-X-1T")])[0] == "model-x"
    assert resolve_project(None, [("model", "DeepSeek-R1")])[0] == "deepseek-r1-ours"  # the site's wins
    monkeypatch.setenv("ARBOR_PROJECTS", str(tmp_path / "gone.json"))
    assert resolve_project(None, [("model", "DeepSeek-R1")])[0] == "deepseek-r1"  # no file: the built-ins


# -- a command imports its collectors when it is asked for ---------------------

#: The collectors a copy of Arbor can go without: the share and the two that push to it. The knowledge base's
#: records (arbor/collect/kb) are always carried, and so is what a campaign's own step runs: ``knowledge``, which a
#: dossier's update round stages its outcomes and findings with, and ``project``, which names a session for it.
OTHER_COLLECTORS = ("realtime", "records", "share")
PACKAGE = Path(arbor.collect.__file__).resolve().parents[1]


def _collect(root: Path, *argv: str) -> subprocess.CompletedProcess:
    """``python3 -m arbor.collect`` with the ``arbor`` package of ``root``, and nothing of this run's environment."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ARBOR_")}
    return subprocess.run(
        [sys.executable, "-m", "arbor.collect", *argv],
        cwd=root,
        env={**env, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        timeout=120,
    )


def _imported(root: Path, *argv: str) -> list[str]:
    """The collectors a command's run imported, by name."""
    code = (
        "import sys\nfrom arbor.collect.__main__ import main\n"
        f"try:\n    main({list(argv)!r})\nexcept SystemExit:\n    pass\n"
        "print('IMPORTED', *sorted(m.rsplit('.', 1)[1] for m in sys.modules if m.startswith('arbor.collect.')))"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    [line] = [line for line in r.stdout.splitlines() if line.startswith("IMPORTED")]
    return [name for name in line.split()[1:] if name != "__main__"]


def test_a_command_every_copy_has_imports_its_own_collectors_and_no_other():
    # The commands of the collectors a copy can go without are asked the same of in test_collect.py.
    root = PACKAGE.parent
    assert _imported(root, "kb", "--help") == [], "kb's help needs no collector, and not the knowledge base either"
    assert _imported(root, "--help") == []
    assert _imported(root, "knowledge", "--help") == ["knowledge", "project"], "no share and no realtime's clock"


@pytest.fixture(scope="module")
def smaller_copy(tmp_path_factory) -> Path:
    """Arbor's package without the other collectors and the dashboard: a folder to run ``-m arbor.collect`` from. A
    copy of Arbor that is itself without them gives the same folder."""
    gone = {PACKAGE / "collect" / f"{name}.py" for name in OTHER_COLLECTORS}
    gone |= {PACKAGE / "dashboard", PACKAGE / "tests"}
    root = tmp_path_factory.mktemp("smaller")
    shutil.copytree(
        PACKAGE,
        root / "arbor",
        ignore=lambda folder, names: [n for n in names if Path(folder) / n in gone or n == "__pycache__"],
    )
    return root


def test_a_copy_without_the_other_collectors_still_has_kb(smaller_copy: Path, tmp_path: Path):
    top = _collect(smaller_copy, "--help")
    assert top.returncode == 0 and "{check,project,realtime,knowledge,records,kb}" in top.stdout, top.stderr
    helped = _collect(smaller_copy, "kb", "--help")
    assert helped.returncode == 0 and "--dry-run" in helped.stdout, helped.stderr
    assert _imported(smaller_copy, "kb", "--help") == []
    # A run reaches the knowledge base's own code, and no import fails: a session with nothing to read is skipped.
    session = tmp_path / "s"
    session.mkdir()
    ran = _collect(smaller_copy, "kb", "--session", str(session), "--dry-run")
    assert ran.returncode == 1 and "Traceback" not in ran.stderr, ran.stderr
    summary = json.loads(ran.stdout)
    assert summary["units"] == 0 and summary["collect"]["status"] == "skipped"


def test_a_copy_without_the_share_stages_what_a_campaign_learned(smaller_copy: Path, campaign: Path, tmp_path: Path):
    """What a dossier's update round runs: ``knowledge --no-push`` for the outcomes and the findings. It needs
    neither the share nor the collectors that push; asked to push, it stages all the same and says why it cannot."""
    out = tmp_path / "staged"
    argv = ("knowledge", "--session", str(campaign), "--types", "outcomes,findings", "--out", str(out))
    staged = _collect(smaller_copy, *argv, "--no-push")
    assert staged.returncode == 0 and "knowledge staged in" in staged.stdout, staged.stderr
    assert (out / "outcomes" / "OUTCOMES.md").is_file() and (out / "findings" / "FINDINGS.md").is_file()
    assert _imported(smaller_copy, *argv, "--no-push") == ["knowledge", "project"]
    pushing = _collect(smaller_copy, *argv)
    assert pushing.returncode == 1 and "knowledge staged in" in pushing.stdout
    assert pushing.stderr.strip() == (
        "[collect] `knowledge` cannot push from this copy of Arbor: it needs "
        "arbor.collect.share, which the copy does not carry; what it staged stays "
        "where it is"
    )


@pytest.mark.parametrize(
    "command, lacks", [("check", "share"), ("project", "share"), ("realtime", "realtime"), ("records", "records")]
)
def test_a_command_whose_collector_a_copy_lacks_says_so_and_exits_2(smaller_copy: Path, command: str, lacks: str):
    for argv in ((command,), (command, "--help"), (command, "--session", "s", "--no-push")):
        r = _collect(smaller_copy, *argv)
        assert r.returncode == 2 and r.stdout == "", (argv, r.stdout, r.stderr)
        assert r.stderr.strip() == (
            f"[collect] `{command}` is not in this copy of Arbor: it needs "
            f"arbor.collect.{lacks}, which the copy does not carry"
        ), argv


def test_only_a_commands_run_turns_a_value_error_into_a_usage_error(monkeypatch, capsys):
    from arbor.collect import __main__ as entry

    monkeypatch.delenv("ARBOR_SESSION", raising=False)
    assert main(["kb"]) == 2, "the run's own ValueError: one line and a usage error, as before"
    assert capsys.readouterr().err.strip() == "[collect] kb needs --session, or ARBOR_SESSION from a lifecycle callback"

    def broken(sp):
        raise ValueError("an option that cannot be built")

    # ``knowledge``: a command whose collectors every copy carries, so its options are reached in every copy.
    monkeypatch.setitem(entry.COMMANDS, "knowledge", entry.COMMANDS["knowledge"]._replace(arguments=broken))
    with pytest.raises(ValueError):  # a fault while the options are built keeps its traceback
        main(["knowledge"])
