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

import ast
import re
import runpy
from pathlib import Path

import pytest

import hyperloom
from hyperloom import cli
from hyperloom.frontdoor import flags, not_carried, setup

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


def test_every_flag_a_page_gives_setup_is_one_setup_takes():
    """A page's code block is copied as it is: a flag setup's own parser lacks would end the command at once."""
    options = {word for action in setup._parser()._actions for word in action.option_strings}
    lost = {}
    for page in PAGES:
        for block in _code_blocks(page.read_text(encoding="utf-8")):
            for line in block.splitlines():
                command = line.split("#", 1)[0]
                if "hyperloom setup" in command:
                    given = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", command.split("hyperloom setup", 1)[1]))
                    if given - options:
                        lost[_name(page)] = sorted(given - options)
    assert lost == {}
    assert {"--check-only", "--install-framework"} <= options, "the reader of setup's parser finds its flags"


# -- the environment variables' page, against the code ----------------------------------------------------------------

VARIABLES = DOCS / "reference" / "environment-variables.md"
#: A variable's name: capitals, digits and underscores, ending in none (a name that ends in one is a prefix).
_VARIABLE = re.compile(r"^[A-Z][A-Z0-9_]*[A-Z0-9]$")
#: A row of the page: the variable, then the file that reads it.
_ROW = re.compile(r"^\| `([A-Z][A-Z0-9_]*)` \| `([^`]+)` \| \S", re.M)
#: What an expression is called when it holds an environment.
_ENVIRONMENT = re.compile(r"(?:^|\.)(?:environ|env)$")
#: The system's own, which every program reads: not settings of Hyperloom.
THE_SYSTEM_S = frozenset({"PATH", "HOME", "PYTHONPATH"})


def _own_sources() -> list[Path]:
    """Hyperloom 2.0's own code: ``hyperloom/`` less its tests and the files it only carries, and the build."""
    skipped = {"tests", "assets", "_engine"}
    found = [path for path in (ROOT / "hyperloom").rglob("*.py") if not skipped & set(path.parts)]
    return sorted([*found, ROOT / "setup.py"])


def _rows() -> dict[str, str]:
    """The page's rows: each variable with the file the page says reads it."""
    rows = _ROW.findall(VARIABLES.read_text(encoding="utf-8"))
    names = [name for name, _ in rows]
    assert sorted({name for name in names if names.count(name) > 1}) == [], "a variable has two rows"
    return dict(rows)


def _variables_the_code_reads() -> dict[str, str]:
    """Every name the code looks up in an environment, with one place it does: ``environ.get(NAME)``,
    ``environ[NAME]``, ``NAME in environ`` and ``os.getenv(NAME)``, where NAME is a literal or a constant of some
    module; and every name a module declares as a variable, by a constant called ``ENV_...`` or ``..._ENV``,
    however it is then read. A name the code builds, or takes from a loop, is not found this way: the page may
    hold more."""
    trees = {path: ast.parse(path.read_text(encoding="utf-8")) for path in _own_sources()}
    constants: dict[str, set[str]] = {}
    read: dict[str, str] = {}
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                for target in node.targets:
                    if isinstance(target, ast.Name) and _VARIABLE.match(node.value.value):
                        constants.setdefault(target.id, set()).add(node.value.value)
                        if target.id.startswith("ENV_") or target.id.endswith("_ENV"):
                            read.setdefault(node.value.value, f"{_name(path)}:{node.lineno}")

    def names(argument: ast.expr) -> set[str]:
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            return {argument.value} if _VARIABLE.match(argument.value) else set()
        if isinstance(argument, ast.Name):
            return constants.get(argument.id, set())
        if isinstance(argument, ast.Attribute):
            return constants.get(argument.attr, set())
        return set()

    for path, tree in trees.items():
        for node in ast.walk(tree):
            found: set[str] = set()
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
                looked_up = node.func.attr in {"get", "pop", "setdefault"} and _ENVIRONMENT.search(
                    ast.unparse(node.func.value)
                )
                if looked_up or node.func.attr == "getenv":
                    found = names(node.args[0])
            elif isinstance(node, ast.Subscript) and _ENVIRONMENT.search(ast.unparse(node.value)):
                found = names(node.slice)
            elif isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)):
                if _ENVIRONMENT.search(ast.unparse(node.comparators[0])):
                    found = names(node.left)
            for name in found:
                read.setdefault(name, f"{_name(path)}:{node.lineno}")
    return {name: where for name, where in read.items() if name not in THE_SYSTEM_S}


def test_every_variable_the_code_reads_has_a_row():
    """A setting a user can give and the page does not name is one nobody finds."""
    read = _variables_the_code_reads()
    assert len(read) > 20, "the reader of the code finds too little to hold the page to"
    rows = _rows()
    assert {name: where for name, where in read.items() if name not in rows} == {}


def test_every_row_names_a_file_that_holds_the_variable():
    """A row is found in the code, not copied from Hyperloom 1.x: the file it names holds the variable's name."""
    lost = {}
    for name, where in _rows().items():
        path = ROOT / where
        if not path.is_file() or not re.search(rf"(?<![A-Z0-9_]){name}(?![A-Z0-9_])", path.read_text(encoding="utf-8")):
            lost[name] = where
    assert lost == {}


# -- the upgrade page, against the front door's own tables ------------------------------------------------------------

UPGRADE = DOCS / "reference" / "upgrade.md"


def _section(text: str, heading: str) -> str:
    """What ``heading`` (a whole heading line) holds: the lines up to the next heading of its level or a higher."""
    level = len(heading) - len(heading.lstrip("#"))
    lines = text.splitlines()
    assert heading in lines, f"the page has no heading: {heading}"
    start = lines.index(heading) + 1
    for end in range(start, len(lines)):
        marks = len(lines[end]) - len(lines[end].lstrip("#"))
        if 0 < marks <= level and lines[end][marks : marks + 1] == " ":
            return "\n".join(lines[start:end])
    return "\n".join(lines[start:])


def _first_cells(section: str) -> list[str]:
    """Every name in code in the first cell of the section's table rows: what the row is about."""
    cells = [row.split("|")[1] for row in section.splitlines() if row.startswith("| `")]
    return [name for cell in cells for name in re.findall(r"`([^`]+)`", cell)]


def test_the_upgrade_page_lists_every_flag_2_0_records_only_notes_or_refuses():
    """A 1.x user's command line is this page's subject. A flag 2.0 stops refusing, or starts to refuse, changes
    what the page must say: the lists are the front door's own tables, whole and with nothing more."""
    text = UPGRADE.read_text(encoding="utf-8")
    refused = [flag for _, group in flags.REFUSED for flag, _ in group]
    for heading, table in (
        ("### Flags 2.0 records", list(flags.RECORDED)),
        ("### Flags 2.0 only notes", list(flags.ACCEPTED)),
        ("### Flags 2.0 refuses", refused),
    ):
        listed = _first_cells(_section(text, heading))
        assert sorted(listed) == sorted(table), heading
    recorded = dict(re.findall(r"^\| `(--[a-z-]+)` \| `([a-z_]+)` \|$", _section(text, "### Flags 2.0 records"), re.M))
    assert recorded == flags.RECORDED


def test_the_upgrade_page_puts_each_refused_flag_with_the_others_of_its_reason():
    """A row is one reason of the front door's table: a flag in another reason's row would be told a wrong way out."""
    rows = [
        row
        for row in _section(UPGRADE.read_text(encoding="utf-8"), "### Flags 2.0 refuses").splitlines()
        if row.startswith("| `")
    ]
    by_row = [sorted(re.findall(r"`([^`]+)`", row.split("|")[1])) for row in rows]
    assert by_row == [sorted(flag for flag, _ in group) for _, group in flags.REFUSED]


def test_the_upgrade_page_names_every_command_2_0_leaves_out_and_the_way_to_1_x():
    section = _section(UPGRADE.read_text(encoding="utf-8"), "## Commands 2.0 does not have")
    named = _first_cells(section)
    assert sorted(named) == sorted([*(f"hyperloom {command}" for command in cli._NOT_CARRIED), "hyperloom-multibranch"])
    assert not_carried.ONE_X in section, "the line a command answers with names this install; the page gives it too"


def test_a_command_the_upgrade_page_says_2_0_adds_is_one_the_front_door_has():
    section = _section(UPGRADE.read_text(encoding="utf-8"), "## A command 2.0 adds")
    added = set(re.findall(r"`hyperloom ([a-z][a-z-]*)", section))
    assert "arbor" in added and added <= set(cli._COMMANDS), sorted(added - set(cli._COMMANDS))


def test_the_upgrade_page_names_the_frameworks_2_0_serves():
    text = UPGRADE.read_text(encoding="utf-8")
    assert [name for name in flags.FRAMEWORKS if f"`{name}`" not in text] == []


# -- the troubleshooting page, against the lines the code prints ------------------------------------------------------

TROUBLESHOOTING = DOCS / "reference" / "troubleshooting.md"
#: A row of the page: the words of a line, then the file that prints it.
_QUOTED = re.compile(r"^\| `([^`]+)` \| `([^`]+\.py)` \| \S", re.M)


def test_every_line_the_troubleshooting_page_quotes_is_one_the_code_prints():
    """A reader finds the line they were given by its words. A message reworded in the code and not on the page
    sends them nowhere, so each row's words must be in the file the row names, as the code writes them."""
    rows = _QUOTED.findall(TROUBLESHOOTING.read_text(encoding="utf-8"))
    assert len(rows) > 25, "the reader of the page finds too few rows to hold"
    lost = []
    for words, where in rows:
        path = ROOT / where
        if not path.is_file() or words not in path.read_text(encoding="utf-8"):
            lost.append((words, where))
    assert lost == []
    assert sorted({words for words, _ in rows if [w for w, _ in rows].count(words) > 1}) == [], "a line has two rows"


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
