# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Points and plugins (arbor/plugins.py): a campaign's config names modules that register functions at named
places; every lifecycle event is one a function may listen at; a start is refused for one that does not load; and
the make-up, the journal and ``version --json`` say what a campaign's plugins are and did."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import interface, lifecycle, master, plugins, triggers, version
from arbor.cli import check, review
from arbor.lifecycle import makeup
from arbor.launcher import prepare as launcher_prepare
from arbor.pack import load_campaign
from arbor.tests.test_component_mode import _fake_iterations, _run, _world
from arbor.tests.test_review_gate import _human

LISTENER = """
from arbor.plugins import Plugin

PLUGIN = Plugin("{name}", version="0.3")
SEEN = []


@PLUGIN.listen("keep")
@PLUGIN.listen("end")
def note(event):
    SEEN.append((event["name"], event.get("iteration"), event["session"], dict(PLUGIN.options)))
"""


@pytest.fixture(autouse=True)
def _a_fresh_process(monkeypatch):
    """Each test is a process of its own to the module: nothing loaded, and no set fixed by an earlier start."""
    monkeypatch.setattr(plugins, "_CACHE", {})
    monkeypatch.setattr(plugins, "_STARTED", [])


@pytest.fixture
def modules(tmp_path, monkeypatch):
    """Write plugin modules under a directory that is on the import path: ``write(name, source)``."""
    home = tmp_path / "plugin"
    home.mkdir()
    monkeypatch.syspath_prepend(str(home))
    made: list[str] = []

    def write(name: str, source: str) -> str:
        path = home / Path(*name.split("."))
        if source is None:  # a package: the directory and its __init__
            path.mkdir(parents=True)
            return name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".py").write_text(source)
        made.append(name)
        return name

    yield write
    for name in list(sys.modules):
        if name.split(".")[0] in {m.split(".")[0] for m in made}:
            del sys.modules[name]


def _journal(session: Path) -> list[dict]:
    return [json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines()]


# ── the config's key ────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_config_names_modules_or_modules_with_options():
    found, wrong = plugins.entries({"plugins": ["a.b", {"module": "c", "options": {"q": 1}}]})
    assert (found, wrong) == ([("a.b", {}), ("c", {"q": 1})], [])
    assert plugins.entries({}) == ([], []) and plugins.entries(None) == ([], [])


def test_the_keys_first_name_is_refused_and_never_read_as_no_plugins():
    """The key had another name before any release. Read as an unknown key, a config that still says it would run
    its campaign without the code it names: a start and a check refuse it, with or without `plugins` beside it."""
    first = plugins.OLD_KEY
    assert plugins.entries({first: ["a.b"]}) == (
        [],
        [f"`{first}` is `plugins` now: rename the key (the campaign would run without what it names)"],
    )
    assert plugins.refusals({first: ["a.b"]}) and plugins.refusals({}) == []  # the two are not one cached answer
    found, wrong = plugins.entries({first: ["a.b"], "plugins": ["c"]})
    assert found == [("c", {})] and len(wrong) == 1


@pytest.mark.parametrize(
    "value, says",
    [
        ("a.b", "must be a list"),
        ([3], "`plugins[0]` must be a module path"),
        ([{"options": {}}], "`plugins[0]` must be a module path"),
        ([{"module": "a", "options": []}], "`plugins[0]` must be a module path"),
        ([{"module": "a", "points": ["keep"]}], "keys Arbor does not read: points"),
    ],
)
def test_a_malformed_key_is_said_and_nothing_is_imported(value, says):
    loaded = plugins.load({"plugins": value})
    assert loaded.plugins == [] and len(loaded.refused) == 1 and says in loaded.refused[0]


# ── loading ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_plugin_loads_with_its_options_its_uses_and_a_hash_of_its_file(modules):
    modules("ext_one", LISTENER.format(name="one"))

    loaded = plugins.load({"plugins": [{"module": "ext_one", "options": {"queue": "gpu"}}]})

    assert loaded.refused == []
    (active,) = loaded.plugins
    assert active.plugin.options == {"queue": "gpu"}
    record = active.record()
    assert (record["name"], record["version"], record["module"], record["files"]) == ("one", "0.3", "ext_one", 1)
    assert sorted(u["point"] for u in record["points"]) == ["end", "keep"]
    assert all(u["grade"] == plugins.LISTEN and u["key"] is None for u in record["points"])
    assert len(record["sha256"]) == 64


def test_the_hash_moves_with_the_file_and_covers_a_package(modules, tmp_path):
    modules("ext_pkg", None)
    modules("ext_pkg.__init__", LISTENER.format(name="pkg"))
    modules("ext_pkg.helper", "X = 1\n")
    first = plugins.load({"plugins": ["ext_pkg"]}).plugins[0]
    assert first.record()["files"] == 2

    (tmp_path / "plugin" / "ext_pkg" / "helper.py").write_text("X = 2\n")
    again = plugins.load({"plugins": ["ext_pkg"]}).plugins[0]

    assert again.sha256 != first.sha256


@pytest.mark.parametrize(
    "source, says",
    [
        (None, "cannot be imported: ModuleNotFoundError"),
        ("raise RuntimeError('no')\n", "cannot be imported: RuntimeError: no"),
        ("PLUGIN = 3\n", "holds no `PLUGIN`"),
        (
            "from arbor.plugins import Plugin\nPLUGIN = Plugin('x')\n@PLUGIN.listen('no_such_event')\ndef f(e): ...\n",
            "names the point `no_such_event`, which this Arbor does not have",
        ),
        (
            "from arbor.plugins import Plugin\nPLUGIN = Plugin('x')\n@PLUGIN.hold('keep')\ndef f(e): ...\n",
            "would hold at `keep`, which is a listen point",
        ),
        (
            "from arbor.plugins import Plugin\nPLUGIN = Plugin('x')\n@PLUGIN.replace('keep', key='k')\ndef f(e): ...\n",
            "would replace at `keep`, which is a listen point",
        ),
        ("from arbor.plugins import Plugin\nPLUGIN = Plugin('x')\nPLUGIN.listen('keep')(3)\n", "cannot be called"),
    ],
)
def test_a_plugin_that_does_not_load_is_refused_in_words(modules, source, says):
    if source is not None:
        modules("ext_bad", source)

    loaded = plugins.load({"plugins": ["ext_bad"]})

    assert loaded.plugins == []
    assert len(loaded.refused) == 1 and says in loaded.refused[0], loaded.refused


def test_two_plugins_of_one_name_are_refused_and_the_first_stays(modules):
    modules("ext_a", LISTENER.format(name="same"))
    modules("ext_b", LISTENER.format(name="same"))

    loaded = plugins.load({"plugins": ["ext_a", "ext_b"]})

    assert [a.module for a in loaded.plugins] == ["ext_a"]
    assert len(loaded.refused) == 1 and "share the name `same`" in loaded.refused[0]


REPLACER = """
from arbor.plugins import Plugin

PLUGIN = Plugin("{name}")


@PLUGIN.replace("{point}"{key})
def step(*args): return "{name}"
"""


def test_a_replace_point_is_taken_once_and_a_keyed_one_once_a_key(modules):
    """No such point is declared yet: the rule is held on a table of the test's own."""
    table = {
        "measure": plugins.Point("measure", plugins.REPLACE),
        "worker": plugins.Point("worker", plugins.REPLACE, True),
    }
    modules("m_one", REPLACER.format(name="m1", point="measure", key=""))
    modules("m_two", REPLACER.format(name="m2", point="measure", key=""))
    modules("w_forge", REPLACER.format(name="w1", point="worker", key=', key="forge"'))
    modules("w_swap", REPLACER.format(name="w2", point="worker", key=', key="swap"'))
    modules("w_forge2", REPLACER.format(name="w3", point="worker", key=', key="forge"'))
    modules("w_nokey", REPLACER.format(name="w4", point="worker", key=""))
    modules("m_key", REPLACER.format(name="m3", point="measure", key=', key="x"'))

    loaded = plugins.load({"plugins": ["m_one", "m_two", "w_forge", "w_swap", "w_forge2", "w_nokey", "m_key"]}, table)

    assert [a.plugin.name for a in loaded.plugins] == ["m1", "w1", "w2"]
    said = "\n".join(loaded.refused)
    assert "plugin m2 (m_two) and plugin m1 (m_one) both replace `measure`" in said
    assert "plugin w3 (w_forge2) and plugin w1 (w_forge) both replace `worker` for `forge`" in said
    assert "gives no key at `worker`, a keyed point" in said
    assert "gives the key `x` at `measure`, which has no keys" in said
    assert len(loaded.refused) == 4


# ── listening ───────────────────────────────────────────────────────────────────────────────────────────────────────


def test_every_lifecycle_event_is_a_listen_point_and_the_version_lists_them():
    assert list(plugins.POINTS) == list(lifecycle.EVENT_NAMES)
    assert {s.grade for s in plugins.POINTS.values()} == {plugins.LISTEN}
    listed = version.info()["plugin_points"]
    assert [s["name"] for s in listed] == list(lifecycle.EVENT_NAMES)
    assert listed[0] == {"name": lifecycle.EVENT_NAMES[0], "grade": "listen", "keyed": False, "version": 1}


def test_a_listener_is_told_of_its_events_in_the_configs_order_and_journaled(modules, tmp_path):
    modules("ext_first", LISTENER.format(name="first"))
    modules("ext_second", LISTENER.format(name="second"))
    config = {"plugins": [{"module": "ext_first", "options": {"n": 1}}, "ext_second"]}
    session = tmp_path / "session"
    session.mkdir()
    campaign = SimpleNamespace(pack=None, config=config)

    entry = triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "keep", 4, change="x")
    triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "revert", 5)

    assert sys.modules["ext_first"].SEEN == [("keep", 4, str(session), {"n": 1})]
    assert sys.modules["ext_second"].SEEN == [("keep", 4, str(session), {})]
    told = [e for e in _journal(session) if e["kind"] == plugins.JOURNAL_KIND]
    assert [(e["name"], e["point"], e["grade"], e["status"], e["seq_of"], e["iteration"]) for e in told] == [
        ("first", "keep", "listen", "told", entry["seq"], 4),
        ("second", "keep", "listen", "told", entry["seq"], 4),
    ]
    assert all(interface.check_record("event", e) == [] for e in _journal(session))


def test_a_listener_that_raises_is_journaled_and_the_next_is_told(modules, tmp_path):
    modules(
        "ext_breaks",
        "from arbor.plugins import Plugin\nPLUGIN = Plugin('breaks')\n"
        "@PLUGIN.listen('keep')\ndef f(event): raise ValueError('boom')\n",
    )
    modules("ext_after", LISTENER.format(name="after"))
    session = tmp_path / "session"
    session.mkdir()
    campaign = SimpleNamespace(pack=None, config={"plugins": ["ext_breaks", "ext_after"]})

    entry = triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "keep", 2)

    assert entry["name"] == "keep" and len(sys.modules["ext_after"].SEEN) == 1
    told = {e["name"]: e for e in _journal(session) if e["kind"] == plugins.JOURNAL_KIND}
    assert (told["breaks"]["status"], told["breaks"]["error"]) == ("failed", "ValueError: boom")
    assert told["after"]["status"] == "told" and "error" not in told["after"]


EXITS = (
    "import sys\nfrom arbor.plugins import Plugin\nPLUGIN = Plugin('exits')\n"
    "@PLUGIN.listen('keep')\ndef f(event): sys.exit(3)\n"
)


def test_a_listener_that_exits_is_journaled_and_the_next_is_told(modules, tmp_path):
    """A listener that calls a command's ``main()`` ends in ``sys.exit``: a ``SystemExit`` is no ``Exception``, and
    uncaught it stopped the master at its first event, on every resume."""
    modules("ext_exits", EXITS)
    modules("ext_after", LISTENER.format(name="after"))
    session = tmp_path / "session"
    session.mkdir()
    campaign = SimpleNamespace(pack=None, config={"plugins": ["ext_exits", "ext_after"]})

    entry = triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "keep", 2)

    assert entry["name"] == "keep" and len(sys.modules["ext_after"].SEEN) == 1
    told = {e["name"]: e for e in _journal(session) if e["kind"] == plugins.JOURNAL_KIND}
    assert (told["exits"]["status"], told["exits"]["error"]) == ("failed", "SystemExit: 3")
    assert told["after"]["status"] == "told"


def test_a_whole_run_goes_on_past_a_listener_that_exits_at_every_event(modules, tmp_path, monkeypatch):
    modules(
        "ext_exits",
        "import sys\nfrom arbor import lifecycle\nfrom arbor.plugins import Plugin\n"
        "PLUGIN = Plugin('exits')\n"
        "def f(event): sys.exit(3)\n"
        "for name in lifecycle.EVENT_NAMES: PLUGIN.listen(name)(f)\n",
    )
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _root, session, _ = _world(tmp_path, plugins=["ext_exits"])

    assert _run(cfg, "--max-iters", "1") == 0

    assert ran == [1], "the iteration ran: the exits at session_start and after stopped nothing"
    failed = [e for e in _journal(session) if e["kind"] == plugins.JOURNAL_KIND]
    assert failed and all(e["status"] == "failed" and e["error"] == "SystemExit: 3" for e in failed)


def test_a_module_that_exits_when_imported_is_refused_and_the_check_still_answers(modules, tmp_path):
    modules("ext_bad", "raise SystemExit(0)\n")
    cfg, _root, _session, _ = _world(tmp_path, plugins=["ext_bad"])

    doc = check.check(cfg)

    assert not doc["ok"] and any("plugin ext_bad cannot be imported: SystemExit" in r for r in doc["refused"])


def test_a_listener_cannot_change_what_the_next_one_or_the_journal_gets(modules, tmp_path):
    modules(
        "ext_edits",
        "from arbor.plugins import Plugin\nPLUGIN = Plugin('edits')\n"
        "@PLUGIN.listen('keep')\ndef f(event):\n    event['metric']['value'] = 0\n    event['name'] = 'x'\n",
    )
    modules(
        "ext_reads",
        "from arbor.plugins import Plugin\nPLUGIN = Plugin('reads')\nSEEN = []\n"
        "@PLUGIN.listen('keep')\ndef f(event): SEEN.append((event['name'], event['metric']['value']))\n",
    )
    session = tmp_path / "session"
    session.mkdir()
    campaign = SimpleNamespace(pack=None, config={"plugins": ["ext_edits", "ext_reads"]})

    entry = triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "keep", 2, metric={"value": 108.0})

    assert sys.modules["ext_reads"].SEEN == [("keep", 108.0)]
    assert entry["name"] == "keep" and entry["metric"] == {"value": 108.0}


def test_the_listeners_are_those_of_the_config_the_process_started_with(modules, tmp_path):
    """The loop reads the campaign's config again as it runs. A plugin a changed config adds was checked by no
    start and is in no make-up: it is not imported, and the start's own set goes on being told."""
    modules("ext_first", LISTENER.format(name="first"))
    modules("ext_late", LISTENER.format(name="late"))
    session = tmp_path / "session"
    session.mkdir()
    started = {"plugins": ["ext_first"]}
    assert plugins.refusals(started) == []

    changed = SimpleNamespace(pack=None, config={"plugins": ["ext_late", "ext_missing"]})
    triggers.fire(lifecycle.Scene(changed, session, tmp_path, "/cfg.json"), "keep", 3)

    assert [name for name, *_ in sys.modules["ext_first"].SEEN] == ["keep"]
    assert "ext_late" not in sys.modules
    assert [e["name"] for e in _journal(session) if e["kind"] == plugins.JOURNAL_KIND] == ["first"]


EVERY_EVENT = """
from arbor import lifecycle
from arbor.plugins import Plugin

PLUGIN = Plugin("{name}", version="0.3")
SEEN = []


def note(event):
    SEEN.append(event["name"])


for _name in lifecycle.EVENT_NAMES:
    PLUGIN.listen(_name)(note)
"""


@pytest.mark.parametrize("reviewed, told", [(["ext_b"], {"b"}), (None, set())])
def test_a_review_that_changes_the_plugins_changes_who_is_told(modules, tmp_path, monkeypatch, reviewed, told):
    """A start asks for the plugins' refusals twice in one process: before the review gate, and for the config
    as the reviewer left it. The reviewed config's plugins are the ones told: one the reviewer took out hears
    nothing, and one the reviewer put in hears every event from the approval on. Both listen at every event: the
    approval itself, ``review_decided``, is the session's first, and on a node it was told to the one taken out."""
    modules("ext_a", EVERY_EVENT.format(name="a"))
    modules("ext_b", EVERY_EVENT.format(name="b"))
    cfg, _root, session, _ = _world(tmp_path, plugins=["ext_a"])
    monkeypatch.setenv(review.ENV, "1")

    def decide(s):
        config = json.loads(cfg.read_text())
        if reviewed is None:
            del config["plugins"]
        else:
            config["plugins"] = reviewed
        cfg.write_text(json.dumps(config))
        assert review.approve(s, by="tester") == []

    _human(monkeypatch, session, decide)
    _fake_iterations(monkeypatch, [])

    assert _run(cfg, "--max-iters", "1") == 0

    assert sys.modules["ext_a"].SEEN == [], "the plugin the reviewer took out was told nothing"
    assert {e["name"] for e in _journal(session) if e["kind"] == plugins.JOURNAL_KIND} == told
    events = [e["name"] for e in _journal(session) if e["kind"] == "event"]
    assert events[0] == "review_decided"
    if reviewed:
        assert sys.modules["ext_b"].SEEN == events, "the reviewed plugin heard every event, the approval first"


def test_a_rejection_is_heard_by_the_campaign_as_it_started(modules, tmp_path, monkeypatch):
    """A rejected review loads nothing again: the plugins of the config as it started hear the decision."""
    modules("ext_a", EVERY_EVENT.format(name="a"))
    cfg, _root, session, _ = _world(tmp_path, plugins=["ext_a"])
    monkeypatch.setenv(review.ENV, "1")
    _human(monkeypatch, session, lambda s: review.reject(s, note="wrong target", by="tester"))
    _fake_iterations(monkeypatch, [])

    assert _run(cfg, "--max-iters", "1") == 0

    assert sys.modules["ext_a"].SEEN[0] == "review_decided" and not (session / "session.json").exists()


def test_a_keyboard_interrupt_in_a_listener_passes(modules, tmp_path):
    """The one thing a listener raises that is not kept from the session: a person's own stop."""
    modules(
        "ext_stop",
        "from arbor.plugins import Plugin\nPLUGIN = Plugin('stop')\n"
        "@PLUGIN.listen('keep')\ndef f(event): raise KeyboardInterrupt\n",
    )
    session = tmp_path / "session"
    session.mkdir()

    with pytest.raises(KeyboardInterrupt):
        plugins.tell({"plugins": ["ext_stop"]}, "keep", {"name": "keep"}, session)


def test_an_exit_from_the_telling_itself_stops_no_event(tmp_path, monkeypatch):
    """``fire`` holds the telling as it holds a skill's start: an exit raised there, outside any listener, is
    journaled as the event's error and the entry is still returned."""

    def exits(*_a, **_k):
        raise SystemExit(4)

    monkeypatch.setattr(plugins, "tell", exits)
    session = tmp_path / "session"
    session.mkdir()

    entry = triggers.fire(
        lifecycle.Scene(SimpleNamespace(pack=None, config={}), session, tmp_path, "/cfg.json"), "keep", 1
    )

    assert entry["name"] == "keep"
    assert [e["kind"] for e in _journal(session)] == ["event", "event_error"]


def test_a_campaign_without_plugins_journals_nothing_new(tmp_path):
    session = tmp_path / "session"
    session.mkdir()

    triggers.fire(lifecycle.Scene(SimpleNamespace(pack=None, config={}), session, tmp_path, "/cfg.json"), "keep", 1)

    assert [e["kind"] for e in _journal(session)] == ["event"]


# ── the start, the check and the make-up ────────────────────────────────────────────────────────────────────────────


def test_a_start_is_refused_for_a_plugin_that_does_not_load_and_the_check_says_it(modules, tmp_path):
    cfg, root, session, _ = _world(tmp_path, plugins=["ext_missing"])

    refused, _warnings = master.start_refusals(load_campaign(cfg, root), session, write=False)
    doc = check.check(cfg)

    assert any("plugin ext_missing cannot be imported" in r for r in refused)
    assert not doc["ok"] and any("plugin ext_missing cannot be imported" in r for r in doc["refused"])
    assert doc["makeup"]["plugins"] == []
    assert interface.check_record("check", doc) == []
    assert _run(cfg, "--max-iters", "1") == 2 and not (session / "session.json").exists()


def test_the_makeup_lists_a_campaigns_plugins_and_the_table_has_a_row_each(modules, tmp_path):
    modules("ext_one", LISTENER.format(name="one"))
    cfg, root, _session, _ = _world(tmp_path, plugins=["ext_one"])

    doc = check.check(cfg)

    assert doc["ok"], doc["refused"]
    (record,) = doc["makeup"]["plugins"]
    assert (record["name"], record["module"]) == ("one", "ext_one")
    assert interface.check_record("check", doc) == []
    table = makeup.table(doc["makeup"])
    assert f"one 0.3 (ext_one, {record['sha256'][:12]}): listens at " in table
    assert "listens at end, keep" in table or "listens at keep, end" in table


def test_the_tables_row_counts_the_points_past_the_first_few():
    """Found on a node: a plugin that listened at every event printed a row of some 400 characters."""
    record = {
        "name": "all",
        "version": "1",
        "module": "m",
        "sha256": "ab" * 32,
        "points": [{"point": name, "grade": "listen", "key": None} for name in lifecycle.EVENT_NAMES]
        + [{"point": "keep", "grade": "listen", "key": None}, {"point": "worker", "grade": "replace", "key": "forge"}],
    }

    says = makeup._plugin_says(record)

    first = ", ".join(lifecycle.EVENT_NAMES[: makeup.ROW_POINTS])
    assert says == (
        f"all 1 (m, abababababab): listens at {first} and "
        f"{len(lifecycle.EVENT_NAMES) - makeup.ROW_POINTS} more; replaces at worker (forge)"
    )


def test_a_campaign_without_plugins_has_an_empty_list_and_no_row(tmp_path):
    cfg, _root, _session, _ = _world(tmp_path)

    doc = check.check(cfg)

    assert doc["makeup"]["plugins"] == [] and "plugin" not in makeup.table(doc["makeup"])


def test_a_whole_run_tells_its_listener_of_the_end(modules, tmp_path, monkeypatch):
    modules("ext_one", LISTENER.format(name="one"))
    _fake_iterations(monkeypatch, [])
    cfg, _root, session, _ = _world(tmp_path, plugins=["ext_one"])

    assert _run(cfg, "--max-iters", "1") == 0

    seen = sys.modules["ext_one"].SEEN
    assert [name for name, *_ in seen] == ["end"] and seen[0][2] == str(session)
    told = [e for e in _journal(session) if e["kind"] == plugins.JOURNAL_KIND]
    assert [(e["name"], e["point"], e["status"]) for e in told] == [("one", "end", "told")]


def test_the_launchers_config_and_a_dealt_workers_carry_the_key(tmp_path):
    from arbor import slots
    from arbor.tests.test_slots import CONFIG

    doc = {**CONFIG, "time_budget_minutes": 5, "plugins": ["a.b"], "workers": {"count": 2}}
    assert launcher_prepare.component_config(doc)[0]["plugins"] == ["a.b"]
    slot = slots.plan(doc)[0]
    worker = slots.worker_config(doc, slot, slots.order_dir(tmp_path / "campaign", "o-1"), {})
    assert worker["plugins"] == ["a.b"] and "workers" not in worker


def test_what_is_said_of_a_plugin_s_error_holds_no_credential(modules, tmp_path):
    """A plugin that calls a service can raise with an address or a header in its words. The journal's entry of a
    listener that failed, and the refusal of a plugin that cannot be imported, hold them redacted."""
    key = "made-up-key-" + "k3y" * 6
    modules(
        "ext_leaks",
        "from arbor.plugins import Plugin\nPLUGIN = Plugin('leaks')\n"
        f"@PLUGIN.listen('keep')\ndef f(event): raise ValueError('401 with x-api-key: {key}')\n",
    )
    modules("ext_cannot", f"raise RuntimeError('no service at https://host/v1?api_key={key}')\n")
    session = tmp_path / "session"
    session.mkdir()
    campaign = SimpleNamespace(pack=None, config={"plugins": ["ext_leaks"]})

    triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "keep", 2)

    told = {e["name"]: e for e in _journal(session) if e["kind"] == plugins.JOURNAL_KIND}
    assert told["leaks"]["status"] == "failed" and told["leaks"]["error"] == "ValueError: 401 with <redacted>"
    assert key not in (session / lifecycle.JOURNAL).read_text()
    refused = plugins.of({"plugins": ["ext_cannot"]}).refused
    assert len(refused) == 1 and refused[0].startswith("plugin ext_cannot cannot be imported: RuntimeError: no service")
    assert key not in refused[0] and "<redacted>" in refused[0]


def test_a_credential_across_the_cut_of_a_plugin_s_error_is_taken_out_whole(modules, tmp_path):
    """The words are redacted first and cut after: a credential that begins before the limit and ends after it
    leaves nothing of itself, where a cut made first would keep its head as plain text."""
    key = "made-up-key-" + "k3y" * 6
    modules(
        "ext_long",
        "from arbor.plugins import Plugin\nPLUGIN = Plugin('long')\n"
        f"@PLUGIN.listen('keep')\ndef f(event): raise ValueError('w' * 285 + ' x-api-key: {key}')\n",
    )
    modules("ext_long_import", f"raise RuntimeError('w' * 185 + ' api_key={key}')\n")
    session = tmp_path / "session"
    session.mkdir()

    long = SimpleNamespace(pack=None, config={"plugins": ["ext_long"]})
    triggers.fire(lifecycle.Scene(long, session, tmp_path, "/cfg.json"), "keep", 2)

    told = {e["name"]: e for e in _journal(session) if e["kind"] == plugins.JOURNAL_KIND}
    assert told["long"]["error"] == "ValueError: " + "w" * 285 + " <redacted>"
    refused = plugins.of({"plugins": ["ext_long_import"]}).refused
    assert len(refused) == 1 and refused[0].endswith("RuntimeError: " + "w" * 185 + " <redacted>")
    assert "made-up" not in told["long"]["error"] + refused[0]


def _one_redacted_record(caplog, says: str, error: str, key: str) -> None:
    """What a plugin's handler that goes on from an error leaves: one record of the module's logger, at debug
    level (so it shows only where a host turns it on), with the error's frames and words as text through the
    redaction, and no traceback beside the text (which would be written as it is)."""
    import logging

    records = [r for r in caplog.records if r.name == "arbor.plugins"]
    assert [r.levelno for r in records] == [logging.DEBUG], [r.getMessage() for r in records]
    said = records[0].getMessage()
    assert said.startswith(f"{says}: Traceback") and error in said, "with its frames and its words"
    assert key not in said and "<redacted>" in said
    assert records[0].exc_info is None, "a traceback beside the text would be written as it is"


def test_a_plugin_s_failure_is_recorded_once_at_debug_level_through_the_redaction(modules, tmp_path, caplog):
    """A plugin that calls a service can raise with an address or a header in its words, and the line of its file
    that raised can hold them too: the record of a listener that failed, and of a plugin that cannot be imported,
    holds neither."""
    import logging

    key = "made-up-key-" + "k3y" * 6
    modules(
        "ext_breaks2",
        "from arbor.plugins import Plugin\nPLUGIN = Plugin('breaks2')\n"
        f"@PLUGIN.listen('keep')\ndef f(event): raise ValueError('boom with x-api-key: {key}')\n",
    )
    modules("ext_no_import", f"raise RuntimeError('cannot start at https://host/v1?api_key={key}')\n")
    session = tmp_path / "session"
    session.mkdir()
    with caplog.at_level(logging.DEBUG, logger="arbor"):
        breaks = SimpleNamespace(pack=None, config={"plugins": ["ext_breaks2"]})
        triggers.fire(lifecycle.Scene(breaks, session, tmp_path, "/cfg.json"), "keep", 2)
    _one_redacted_record(caplog, "a plugin's listener failed", "ValueError: boom with", key)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="arbor"):
        assert plugins.of({"plugins": ["ext_no_import"]}).refused
    _one_redacted_record(caplog, "a plugin could not be imported", "RuntimeError: cannot start at", key)
