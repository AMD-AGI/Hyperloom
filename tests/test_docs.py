# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The documentation: every page is in the table of contents, every link leads to a file, and a page's commands
are commands the front door has.

Sphinx builds the site from ``docs/``, and these tests do not run it: the build needs the ROCm documentation's
theme from the network. They hold what a build would stop at, or leave out without a word. A page that has no line
in the table of contents (``docs/sphinx/_toc.yml.in``) is not part of the site; a line that names no page stops the
build; a link to a page that is not there stops it too. A command in a page's code block is what a reader runs, so
it is held to the command table itself (``hyperloom/cli.py``), as ``tests/test_skills.py`` holds the skills.
"""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import pytest

import hyperloom
from hyperloom import cli

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
TOC = DOCS / "sphinx" / "_toc.yml.in"
#: What Sphinx takes for a page.
SUFFIXES = (".md", ".rst")
#: Every page of the site: what is under ``docs/`` but the build's own output.
PAGES = sorted(
    path for path in DOCS.rglob("*") if path.suffix in SUFFIXES and "_build" not in path.relative_to(DOCS).parts
)
#: The pages a reader meets in the source tree, which the site's index sends them to. Held to the rule for links.
READMES = sorted([ROOT / "README.md", *(ROOT / "hyperloom").rglob("README.md")])
_FENCE = re.compile(r"^(```+|~~~+).*?^\1[ \t]*$", re.S | re.M)
_LINK = re.compile(r"\[[^\]\n]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"\n]*\")?\s*\)")
#: Sphinx's own way to name a page: ``{doc}`title <target>``` or ``{doc}`target```, with or without a suffix.
_DOC_ROLE = re.compile(r"\{doc\}`(?:[^`<]*<)?([^`<>]+)>?`")
_ELSEWHERE = ("http://", "https://", "mailto:", "#")


def _name(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _toc_names() -> list[str]:
    """The pages the table of contents names, as it writes them: its root first, then each ``file:``."""
    text = TOC.read_text(encoding="utf-8")
    root = re.search(r"^root:[ \t]*(\S+)[ \t]*$", text, re.M)
    assert root, "the table of contents names no root page"
    return [root.group(1), *re.findall(r"^[ \t]*(?:-[ \t]*)?file:[ \t]*(\S+)[ \t]*$", text, re.M)]


def _page(name: str) -> Path | None:
    """The file a name of the table of contents stands for: Sphinx takes a name with or without its suffix."""
    for candidate in (name, *(name + suffix for suffix in SUFFIXES)):
        if (DOCS / candidate).is_file():
            return DOCS / candidate
    return None


def _prose(text: str) -> str:
    """``text`` without what is code: a link there is an example, not a link."""
    return re.sub(r"`[^`\n]*`", "", _FENCE.sub("", text))


def _code_blocks(text: str) -> list[str]:
    return [found.group(0) for found in _FENCE.finditer(text)]


def test_every_line_of_the_table_of_contents_names_a_page():
    names = _toc_names()
    assert [name for name in names if _page(name) is None] == []
    assert sorted({name for name in names if names.count(name) > 1}) == [], "a page has two places in the site"


def test_every_page_is_in_the_table_of_contents():
    """Sphinx warns of a page no table of contents includes, and a reader of the site never finds it."""
    assert PAGES, "docs/ holds no page"
    placed = {_page(name) for name in _toc_names()}
    assert [_name(page) for page in PAGES if page not in placed] == []


@pytest.mark.parametrize("page", [*PAGES, *READMES], ids=_name)
def test_every_relative_link_leads_to_a_file(page):
    lost = []
    for target in _LINK.findall(_prose(page.read_text(encoding="utf-8"))):
        if target.startswith(_ELSEWHERE):
            continue
        path = target.split("#", 1)[0]
        if not (page.parent / path).exists():
            lost.append(target)
    assert lost == []


@pytest.mark.parametrize("page", PAGES, ids=_name)
def test_every_page_a_page_names_by_role_is_a_page(page):
    """``{doc}`` names a page from the site's root (a leading ``/``) or from the page's own folder. Sphinx only
    warns of one that is not there, and the reader gets text where a link was meant."""
    lost = []
    for target in _DOC_ROLE.findall(page.read_text(encoding="utf-8")):
        target = target.strip()
        name = target.lstrip("/") if target.startswith("/") else (page.parent / target).relative_to(DOCS).as_posix()
        if _page(name) is None:
            lost.append(target)
    assert lost == []


@pytest.mark.parametrize("page", PAGES, ids=_name)
def test_a_command_in_a_page_s_code_block_is_one_the_front_door_has(page):
    """A command 2.0 leaves out answers with one line and exit code 2. A page may say so in its text; a block a
    reader copies must not run one."""
    blocks = "\n".join(_code_blocks(page.read_text(encoding="utf-8")))
    named = set(re.findall(r"(?:-m |^[ \t]*(?:\$ )?)hyperloom ([a-z][a-z-]*)", blocks, re.M))
    assert named <= {*cli._COMMANDS, "session"}, sorted(named - {*cli._COMMANDS, "session"})
    under_session = set(re.findall(r"hyperloom session ([a-z][a-z-]*)", blocks))
    assert under_session <= set(cli._SESSION_COMMANDS), sorted(under_session - set(cli._SESSION_COMMANDS))


def test_what_the_checks_above_rest_on():
    """The readers find what they are for: a link in prose and not in code, a fenced block, a line of the table."""
    text = "See [the page](a/b.md#part) and `[not](a/link.md)`.\n\n```bash\n[nor](this.md)\npython3 -m hyperloom optimize\n```\n"
    assert _LINK.findall(_prose(text)) == ["a/b.md#part"]
    assert len(_code_blocks(text)) == 1 and "hyperloom optimize" in _code_blocks(text)[0]
    roles = "{doc}`Its title </reference/a-page>` and {doc}`another-page`"
    assert _DOC_ROLE.findall(roles) == ["/reference/a-page", "another-page"]
    assert _toc_names()[0] == "index" and _page("index") == DOCS / "index.md"


def test_the_site_states_the_package_s_version():
    """1.x's configuration held a version to be kept in step by hand. This one reads the package's."""
    settings = runpy.run_path(str(DOCS / "conf.py"))  # it imports nothing of Sphinx's
    assert settings["release"] == settings["version"] == hyperloom.__version__
    assert hyperloom.__version__ in settings["html_title"]
    # The table of contents the build reads is written from the one these tests read (its name less ".in").
    assert (DOCS / settings["external_toc_path"]).resolve() == TOC.with_suffix("").resolve()
