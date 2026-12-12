# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The page in a headless browser against a ``hyperloom run`` session: graph, timeline, tabs, drawer, viewer, diff.

Every test fails on page errors, console errors, HTTP errors and Content Security Policy violations. All are skipped
when ``frontend/inspector`` was not built into ``static/modern/``.

Optional: skipped unless the ``playwright`` package is installed and a Chromium launches. Point
``HYPERLOOM_E2E_CHROMIUM`` at a Chromium binary to skip ``playwright install``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

from hyperloom_multibranch.inspector import server as server_mod
from hyperloom_multibranch.inspector.tests.conftest import FAKE_KEY, copy_of
from hyperloom_multibranch.inspector.tests.test_server import CONFIGS, LOG, _start, _stop, _write
from hyperloom_multibranch.scheduling.layout import SessionLayout

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

pytestmark = [
    pytest.mark.inspector_e2e,
    pytest.mark.skipif(
        server_mod._modern_page() is None, reason="the UI is not built (npm run build in frontend/inspector)"
    ),
]

# Records CSP violations before any page script runs; the console reports them too, but not as reliably.
_CSP_PROBE = """
window.__cspViolations = [];
document.addEventListener("securitypolicyviolation", (e) =>
  window.__cspViolations.push(`${e.violatedDirective} ${e.blockedURI}`));
"""


@dataclass(frozen=True)
class Ui:
    """Where the page keeps the parts the tests drive."""

    node: str
    edge: str
    filter: str
    scheduler: str
    run_end: str
    dr_title: str
    dr_close: str
    drawer: str
    tab: str  # format with the tab name
    tests: str
    decisions: str
    judge_calls: str
    claims_none: str
    conv_prompt: str
    bar: str
    decision_mark: str
    end: str
    art_q: str
    art_link: str
    art_box: str
    art_diff: str
    art_view: str
    diff_table: str


UI = Ui(
    node="[data-testid=graph-node]",
    edge="[data-testid=graph-edge]",
    filter="[data-testid=graph-filter]",
    scheduler="[data-testid=scheduler]",
    run_end="[data-testid=run-end]",
    dr_title="[data-testid=dr-title]",
    dr_close="[data-testid=dr-close]",
    drawer="[data-testid=drawer]",
    tab="[data-testid=tab-{}]",
    tests="[data-testid=tests-table] tbody tr",
    decisions="[data-testid=decisions-table] tbody tr",
    judge_calls="[data-testid=judge-calls] tbody tr",
    claims_none="[data-testid=claims-none]",
    conv_prompt="[data-testid=conv-prompt]",
    bar="[data-testid=tl-bar]",
    decision_mark="[data-testid=tl-decision]",
    end="[data-testid=tl-end]",
    art_q="[data-testid=art-q]",
    art_link="[data-testid=art-file] button.link",
    art_box="[data-testid=art-file] input[type=checkbox]",
    art_diff="[data-testid=art-diff]",
    art_view="[data-testid=art-view]",
    diff_table="[data-testid=diff]",
)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as pw:
        try:
            chromium = pw.chromium.launch(
                executable_path=os.environ.get("HYPERLOOM_E2E_CHROMIUM") or None, args=["--no-sandbox"]
            )
        except sync_api.Error as exc:
            pytest.skip(f"no Chromium for playwright: {str(exc).splitlines()[0]}")
        else:
            yield chromium
            chromium.close()


@pytest.fixture
def session(ran_session, tmp_path) -> Path:
    """The run, with a secret in its last decision and in a log, and two configs to diff."""
    session = copy_of(ran_session, tmp_path)
    decisions = SessionLayout(session).decisions
    last = json.loads(decisions.read_text(encoding="utf-8").splitlines()[-1])
    with decisions.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**last, "reason": f"key {FAKE_KEY}"}) + "\n")
    _write(session / LOG, f"Error: model refused\nANTHROPIC_API_KEY={FAKE_KEY}\n")
    _write(session / CONFIGS[0], "tp: 4\nenv:\n  A: '1'\n")
    _write(session / CONFIGS[1], "tp: 4\nenv:\n  A: '2'\n")
    return session


def _open(browser, session: Path, replay: bool):
    httpd = _start(session, replay=replay)
    page = browser.new_page(viewport={"width": 1600, "height": 1200})
    page.add_init_script(_CSP_PROBE)
    problems: list[str] = []
    page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
    page.on("console", lambda m: problems.append(f"console: {m.text}") if m.type == "error" else None)
    page.on("response", lambda r: problems.append(f"HTTP {r.status} {r.url}") if r.status >= 400 else None)
    response = page.goto(f"http://127.0.0.1:{httpd.server_address[1]}/")
    assert "script-src 'self'" in response.headers["content-security-policy"]
    page.wait_for_selector(UI.node, timeout=10_000)
    return httpd, page, problems


def _close(httpd, page, problems: list[str]) -> None:
    problems += [f"CSP: {v}" for v in page.evaluate("window.__cspViolations")]
    page.close()
    _stop(httpd)
    assert problems == []


@pytest.fixture
def page(browser, session):
    httpd, page, problems = _open(browser, session, replay=False)
    yield page
    _close(httpd, page, problems)


@pytest.fixture
def replay_page(browser, session):
    httpd, page, problems = _open(browser, session, replay=True)
    yield page
    _close(httpd, page, problems)


def test_header_graph_and_timeline_show_the_ended_run(page):
    expect(page.locator(UI.scheduler)).to_have_text("ended")
    expect(page.locator(UI.run_end)).not_to_have_text("still running")
    for name in ("scheduler", "gate", "integrator", "toolbox", "integration", "b01", "b02"):
        expect(page.locator(UI.node, has_text=name).first).to_be_visible()
    assert page.locator(UI.edge).count() >= 1
    assert page.locator(UI.bar).count() >= 1
    assert page.locator(UI.decision_mark).count() >= 1
    expect(page.locator(UI.end)).to_have_count(1)


def test_a_branch_filters_the_tabs_and_opens_its_drawer(page):
    all_tests = page.locator(UI.tests).count()
    page.locator(UI.node, has_text="b01").first.click()
    expect(page.locator(UI.dr_title)).to_contain_text("b01")
    expect(page.locator(UI.filter)).to_contain_text("b01")
    assert 1 <= page.locator(UI.tests).count() < all_tests
    page.click(UI.dr_close)
    page.click(UI.filter)
    expect(page.locator(UI.filter)).to_have_count(0)
    expect(page.locator(UI.tests)).to_have_count(all_tests)


def test_a_test_and_a_decision_open_in_the_drawer_masked(page):
    page.locator(UI.tests).first.click()
    expect(page.locator(UI.drawer)).to_be_visible()
    expect(page.locator(UI.dr_title)).not_to_be_empty()
    page.click(UI.tab.format("decisions"))
    assert page.locator(UI.decisions).count() >= 2
    assert FAKE_KEY not in page.text_content("[data-testid=decisions-table]")
    page.locator(UI.decisions, has_text="key ").first.click()
    assert FAKE_KEY not in page.text_content(UI.drawer)


def test_a_judge_call_shows_its_prompt(page):
    page.click(UI.tab.format("judge"))
    assert page.locator(UI.judge_calls).count() >= 1
    page.locator(UI.judge_calls).first.click()
    expect(page.locator(UI.conv_prompt)).not_to_be_empty()


def test_artifact_viewer_diff_and_redaction(page):
    page.click(UI.tab.format("artifacts"))
    page.fill(UI.art_q, "branch.log")
    page.locator(UI.art_link).first.click()
    expect(page.locator(UI.art_view)).to_contain_text("model refused")
    assert FAKE_KEY not in page.text_content(UI.art_view)
    page.fill(UI.art_q, "launch.yaml")
    boxes = page.locator(UI.art_box)
    expect(boxes).to_have_count(2)
    boxes.nth(0).check()
    boxes.nth(1).check()
    page.click(UI.art_diff)
    expect(page.locator(UI.diff_table)).to_contain_text("'2'")


def test_a_replay_shows_no_claims_and_no_scheduler_state(replay_page):
    expect(replay_page.locator(UI.scheduler)).to_have_text("not read in a replay")
    replay_page.click(UI.tab.format("claims"))
    expect(replay_page.locator(UI.claims_none)).to_contain_text("not kept for past times")
