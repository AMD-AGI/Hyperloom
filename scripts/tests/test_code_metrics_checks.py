# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of scripts/code_metrics_checks.py: which refusal each check makes, and when it stays quiet.

Every case names the check and the message that fires, so a refusal from another check
(or from a broken parser) cannot stand in for the one under test.
"""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import pytest

import code_metrics_checks as checks
from code_metrics_collect import Units

CJK_CHAR = chr(0x4E2D)


def comment_refusals(source: str, added: set[int] | None = None) -> list[tuple[str, int, str]]:
    text = textwrap.dedent(source)
    rows = set(range(1, len(text.splitlines()) + 1)) if added is None else added
    return [(p.check, p.line, p.message) for p in checks.comment_problems("m.py", text, rows)]


def block(lines: int, start: str = "") -> str:
    return start + "".join(f"# line {i}\n" for i in range(lines))


# --- comments --------------------------------------------------------------------


def test_an_added_comment_block_over_eight_lines_fails() -> None:
    assert comment_refusals(block(9, "x = 1\n")) == [("comments", 2, "adds a 9-line comment block (limit 8)")]
    assert comment_refusals(block(8, "x = 1\n")) == []


def test_only_the_added_lines_of_a_block_count() -> None:
    text = block(12)
    # Four lines added to an existing eight-line block: the change added a 4-line block.
    assert comment_refusals(text, added={9, 10, 11, 12}) == []
    assert comment_refusals(text, added=set(range(3, 12))) == [("comments", 3, "adds a 9-line comment block (limit 8)")]


def test_a_blank_line_or_code_ends_a_block_and_trailing_comments_do_not_join_one() -> None:
    assert comment_refusals(block(5) + "\n" + block(5)) == []
    assert comment_refusals(block(5) + "x = 1  # trailing\n" + block(4)) == []


def test_a_docstring_is_not_a_comment() -> None:
    doc = '"""\n' + "".join(f"line {i} #1234\n" for i in range(12)) + '"""\n'
    assert comment_refusals(doc) == []


@pytest.mark.parametrize(
    ("comment", "shown"),
    [
        ("# fixed in #1812", "#1812"),
        ("# see PR 1811 for the history", "PR 1811"),
        ("# workaround for issue #77", "issue #77"),
        ("# https://github.com/o/r/pull/12", "github.com/o/r/pull/12"),
        ("# same as PR-1812", "PR-1812"),
        ("# tracked in GH-1813", "GH-1813"),
        ("# Workaround for #1812 (no TODO needed)", "#1812"),
    ],
)
def test_an_added_comment_may_not_point_at_a_pr_or_issue(comment: str, shown: str) -> None:
    assert comment_refusals(f"x = 1  {comment}\n") == [("comments", 1, f"comment points at a PR or issue (`{shown}`)")]


@pytest.mark.parametrize(
    ("comment", "shown"),
    [
        ("# guards against the outage we had", "against the outage"),
        ("# added after the 2026-09-21 incident", "after the 2026-09-21 incident"),
        ("# see the postmortem", "postmortem"),
        ("# there was an outage in October", "outage in October"),
        ("# outage 2026-09-21: cache disabled", "outage 2026-09-21"),
    ],
)
def test_an_added_comment_may_not_narrate_an_incident(comment: str, shown: str) -> None:
    assert comment_refusals(f"{comment}\nx = 1\n") == [("comments", 1, f"comment narrates an incident (`{shown}`)")]


@pytest.mark.parametrize(
    "comment",
    [
        "# step #1 of 3",
        "# colour #fff",
        "# colour #000000",
        "# an outage is retried",
        "# not a PR: 1234 widgets",
        "# issues 3 calls",
        "# issue 4 requests in parallel",
        "# may issue 2 probes",
        "# the outage detector",
        "# this outage-prone endpoint",
        "# the incident id is returned",
    ],
)
def test_ordinary_comments_are_not_history(comment: str) -> None:
    assert comment_refusals(f"{comment}\nx = 1\n") == []


def test_a_todo_and_its_issue_link_line_are_exempt() -> None:
    source = "# TODO(ann): drop the shim (#1234)\n# https://github.com/o/r/issues/1234\n# then #1234 again\n"
    assert comment_refusals(source) == [("comments", 3, "comment points at a PR or issue (`#1234`)")]


def test_a_reference_on_an_unchanged_line_is_not_this_changes() -> None:
    assert comment_refusals("# fixed in #1812\nx = 1\n", added={2}) == []


def test_a_comment_the_change_removed_elsewhere_was_moved_not_added() -> None:
    text = "    " + block(9).replace("\n", "\n    ").rstrip(" ") + "    # see #4321\n"
    rows = set(range(1, 11))
    removed = {f"# line {i}" for i in range(9)}
    # Re-indented (or moved) block: its lines were removed elsewhere, so only the new reference counts.
    got = [(p.line, p.message) for p in checks.comment_problems("m.py", text, rows, removed)]
    assert got == [(10, "comment points at a PR or issue (`#4321`)")]
    # Without the removed lines the same text is a new 9-line block.
    got = [p.message for p in checks.comment_problems("m.py", text, rows)]
    assert got[0] == "adds a 10-line comment block (limit 8)"


# --- Broad catch reason ----------------------------------------------------------


BROAD_NOQA = """\
try:
    f()
except Exception:  # noqa: BLE001
    log()
try:
    g()
except Exception:  # noqa: BLE001 - outermost CLI boundary, logged
    log()
try:
    h()
except Exception:  # noqa: E722, BLE001
    log()
try:
    k()
except Exception:  # noqa: BLE001
    log()
"""


def test_an_added_broad_noqa_needs_a_reason_on_its_line() -> None:
    got = [(p.check, p.line) for p in checks.broad_noqa_problems("m.py", BROAD_NOQA, {3, 7, 11})]
    assert got == [(checks.BROAD_NOQA, 3), (checks.BROAD_NOQA, 11)]


def test_a_broad_noqa_the_change_removed_elsewhere_was_moved_not_added() -> None:
    removed = {"except Exception:  # noqa: BLE001"}
    assert checks.broad_noqa_problems("m.py", BROAD_NOQA, {3, 15}, removed) == []


# --- Broad catch that records no traceback ----------------------------------------


BROAD_UNRECORDED = """\
def swallows():
    try:
        f()
    except Exception:
        pass
def logs():
    try:
        f()
    except Exception:
        log.warning("f failed", exc_info=True)
def reraises():
    try:
        f()
    except BaseException:
        cleanup()
        raise
def converts():
    try:
        return f()
    except Exception:
        return None
def narrow():
    try:
        f()
    except ValueError:
        pass
def helper():
    try:
        f()
    except:
        _log(traceback.format_exc())
def nested():
    try:
        f()
    except (OSError, Exception):
        def later():
            log.warning("f failed")
        return later
def raising_helper():
    try:
        f()
    except Exception as exc:
        _raise_failure(exc)
def stored():
    try:
        f()
    except BaseException as exc:
        error = exc
    restore()
    if error is not None:
        raise error
def converted_by_name():
    try:
        f()
    except Exception as exc:
        return _raised(exc), catalog_entry()
def kept_but_never_raised():
    try:
        f()
    except Exception as exc:
        last = exc
    return last
def status_check_is_not_a_raise():
    try:
        f()
    except Exception:
        response.raise_for_status()
def wrapped_later():
    try:
        f()
    except Exception as exc:
        error = exc
    raise RuntimeError("f failed") from error
def message_only():
    try:
        f()
    except Exception as exc:
        log.warning("f failed: %s", exc)
def printed():
    try:
        f()
    except Exception as exc:
        print(exc)
def exception_method():
    try:
        f()
    except Exception:
        log.exception("f failed")
def exc_info_off():
    try:
        f()
    except Exception:
        log.error("f failed", exc_info=False)
"""
_EXCEPT_ROWS = {4, 9, 14, 20, 25, 30, 35, 42, 47, 55, 60, 66, 71, 77, 82, 87, 92}


def test_an_added_broad_handler_must_reraise_or_record_the_traceback() -> None:
    got = [(p.check, p.line) for p in checks.broad_unrecorded_problems("m.py", BROAD_UNRECORDED, _EXCEPT_ROWS)]
    unrecorded = [(checks.BROAD_UNRECORDED, row) for row in (4, 20, 35, 55, 60, 66, 77, 82, 92)]
    assert got == unrecorded


def test_a_broad_handler_whose_body_the_change_did_not_touch_is_not_judged() -> None:
    assert checks.broad_unrecorded_problems("m.py", BROAD_UNRECORDED, {3, 5, 21}) == []
    # Only the comment on the except line changed: its code was removed as it is, the body is untouched.
    assert checks.broad_unrecorded_problems("m.py", BROAD_UNRECORDED, {4}, {"except Exception:  # old note"}) == []


def test_an_added_handler_is_judged_even_when_the_change_removed_the_same_except_line_elsewhere() -> None:
    removed = {"except Exception:  # noqa: BLE001 - another file", "pass"}
    got = checks.broad_unrecorded_problems("m.py", BROAD_UNRECORDED, {4, 5}, removed)
    assert [(p.check, p.line) for p in got] == [(checks.BROAD_UNRECORDED, 4)]
    assert checks.broad_unrecorded_problems("src/tests/test_m.py", BROAD_UNRECORDED, _EXCEPT_ROWS) == []


# --- English only ----------------------------------------------------------------


@pytest.mark.parametrize("char", [chr(c) for c in (0x4E2D, 0x3002, 0xFF01, 0x3400, 0x20001)])
def test_a_cjk_character_in_a_text_file_fails(tmp_path: Path, char: str) -> None:
    (tmp_path / "a.md").write_text(f"ok\nbad {char}\n", encoding="utf-8")
    got = [(p.check, p.where, p.line, p.message) for p in checks.cjk_problems(tmp_path, ["a.md"])]
    assert got == [("english", "a.md", 2, f"CJK character U+{ord(char):04X}")]


def test_non_cjk_non_ascii_text_and_binary_files_pass(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text(
        f"price = '{chr(0x20AC)}5'  # caf{chr(0xE9)} {chr(0x661)}{chr(0x662)}\n", encoding="utf-8"
    )
    (tmp_path / "b.bin").write_bytes(b"\0" + CJK_CHAR.encode())
    (tmp_path / "c.bin").write_bytes(b"\xff\xd8\xff\0" + CJK_CHAR.encode("utf-16-le"))
    assert checks.cjk_problems(tmp_path, ["a.py", "b.bin", "c.bin", "missing.txt"]) == []


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-be"])
def test_utf16_text_with_a_byte_order_mark_is_read(tmp_path: Path, encoding: str) -> None:
    data = ("\ufeff" + f"ok\nbad {CJK_CHAR}\n").encode("utf-16-be") if encoding == "utf-16-be" else None
    (tmp_path / "c.txt").write_bytes(data or f"ok\nbad {CJK_CHAR}\n".encode(encoding))
    got = [(p.check, p.where, p.line, p.message) for p in checks.cjk_problems(tmp_path, ["c.txt"])]
    assert got == [("english", "c.txt", 2, "CJK character U+4E2D")]


def test_the_pull_request_title_body_and_commits_are_checked() -> None:
    pr = checks.PullRequest(7, [], f"t{CJK_CHAR}", "fine", [("a" * 40, "ok"), ("b" * 40, f"s\n\n{CJK_CHAR}")])
    got = [(p.where, p.line) for p in checks.pull_request_cjk(pr)]
    assert got == [("PR title", 1), (f"commit {'b' * 12} message", 3)]


def test_the_tree_is_english_only() -> None:
    root = Path(__file__).resolve().parents[2]
    assert checks.cjk_problems(root, checks.tracked_text_files(root)) == []


# --- production code does not import test code -------------------------------------


def import_refusals(tmp_path: Path, files: dict[str, str]) -> list[tuple[str, int, str]]:
    for path, source in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(source, encoding="utf-8")
    problems = checks.test_import_problems(tmp_path, sorted(files), Units(tmp_path), ["src", "scripts"])
    return [(p.where, p.line, p.message) for p in problems]


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("from pkg.tests.test_x import helper\n", "pkg.tests.test_x"),
        ("import pkg.tests\n", "pkg.tests"),
        ("from pkg import tests\n", "pkg.tests"),
        ("from .tests import helper\n", ".tests"),
        ("from pkg.sub import test_helpers\n", "pkg.sub.test_helpers"),
        ("from pkg.sub.test_helpers import x\n", "pkg.sub.test_helpers"),
        ("import importlib\nm = importlib.import_module('pkg.tests.test_x')\n", "pkg.tests.test_x"),
        ("from importlib import import_module\nm = import_module('pkg.tests')\n", "pkg.tests"),
        ("m = __import__('pkg.sub.test_helpers')\n", "pkg.sub.test_helpers"),
        ("from pkg.conftest import fixture\n", "pkg.conftest"),
        ("from pkg import conftest\n", "pkg.conftest"),
    ],
)
def test_production_code_importing_test_code_fails(tmp_path: Path, source: str, target: str) -> None:
    files = {"src/pkg/mod.py": source, "src/pkg/sub/test_helpers.py": "x = 1\n"}
    got = import_refusals(tmp_path, files)
    line = source.count("\n")
    assert got == [("src/pkg/mod.py", line, f"production code imports `{target}`")]


@pytest.mark.parametrize(
    "source",
    [
        "from package.tools import test\n",
        "import package.tools.test\n",
        "from pkg.sub import test_value\n",
        "from pkg.contest import x\n",
        "from pkg.testing import y\n",
        "import importlib\nm = importlib.import_module(name)\n",
        "m = __import__('pkg.testing')\n",
    ],
)
def test_a_module_merely_named_test_is_not_test_code(tmp_path: Path, source: str) -> None:
    assert import_refusals(tmp_path, {"src/pkg/mod.py": source, "src/pkg/sub/value.py": "x = 1\n"}) == []


def test_test_code_may_import_test_code(tmp_path: Path) -> None:
    source = "from pkg.tests.test_x import helper\n"
    files = {"src/pkg/tests/test_y.py": source, "scripts/test_flow.py": source, "src/pkg/conftest.py": source}
    assert import_refusals(tmp_path, files) == []


def test_scripts_are_production_code(tmp_path: Path) -> None:
    got = import_refusals(tmp_path, {"scripts/tool.py": "from hyperloom.x.tests.test_y import z\n"})
    assert got == [("scripts/tool.py", 1, "production code imports `hyperloom.x.tests.test_y`")]


# --- repeated literals -------------------------------------------------------------


def literal_refusals(before: str | None, after: str) -> list[tuple[int, str]]:
    problems = checks.repeated_literal_problems("m.py", before, textwrap.dedent(after))
    assert all(p.check == "literals" for p in problems)
    return [(p.line, p.message) for p in problems]


def test_adding_the_third_occurrence_of_a_literal_fails() -> None:
    before = 'a = "region"\nb = "region"\n'
    assert literal_refusals(before, before + 'c = "region"\n') == [
        (1, "`'region'` is written 3 times (was 2); name it as a module-level constant")
    ]
    assert literal_refusals("t = 3600\n", "t = 3600\nu = 3600\nv = 3600\n") == [
        (1, "`3600` is written 3 times (was 1); name it as a module-level constant")
    ]
    assert literal_refusals(None, "x = -5\ny = -5\nz = -5\n") == [
        (1, "`-5` is written 3 times (was 0); name it as a module-level constant")
    ]


def test_a_literal_already_repeated_at_the_base_is_backlog() -> None:
    # Only crossing from under 3 to 3+ fails: a table that already repeats a value may gain a row.
    before = 'a = "region"\nb = "region"\nc = "region"\n'
    assert literal_refusals(before, before) == []
    assert literal_refusals(before, before.replace('c = "region"\n', "")) == []
    assert literal_refusals(before, before + 'd = "region"\n') == []
    table = 'KIND = {\n    "a": "technique",\n    "b": "technique",\n    "c": "technique",\n}\n'
    assert literal_refusals(table, table.replace("}", '    "d": "technique",\n}')) == []


def test_a_literal_that_only_moved_between_modules_is_not_added() -> None:
    after = 'a = "region"\nb = "region"\nc = "region"\n'
    moved = checks.moved_literals([("old.py", after), ("m.py", None)], [("old.py", ""), ("m.py", after)])
    assert ("str", "region") in moved
    assert checks.repeated_literal_problems("m.py", None, after, moved) == []
    grown = checks.moved_literals([("old.py", 'a = "region"\n')], [("old.py", ""), ("m.py", after)])
    assert ("str", "region") not in grown
    assert [p.message for p in checks.repeated_literal_problems("m.py", None, after, grown)] == [
        "`'region'` is written 3 times (was 0); name it as a module-level constant"
    ]


def test_bytes_literals_count() -> None:
    assert literal_refusals(None, 'a = b"magic"\nb = b"magic"\nc = b"magic"\n') == [
        (1, "`b'magic'` is written 3 times (was 0); name it as a module-level constant")
    ]


@pytest.mark.parametrize(
    "after",
    [
        'd = {"key": 1}\ne = {"key": 2}\nf = {"key": 3}\n',
        'x["key"]\ny["key"]\nz["key"]\n',
        "f(key=7)\ng(key=8)\nh(key=9)\n",
        'def f():\n    """Same doc."""\ndef g():\n    """Same doc."""\ndef h():\n    """Same doc."""\n',
        'a = f"pre {x} post"\nb = f"pre {y} post"\nc = f"pre {z} post"\n',
        '__all__ = ["name", "name2"]\nname = 1\n__all__ += ["name"]\nv = {"name": 1}\n',
        'a: "Thing" = 1\nb: "Thing" = 2\ndef f(c: "Thing") -> "Thing": ...\n',
        "a = 0\nb = 0\nc = 0\nd = 1\ne = 1\nf = 1\ng = -1\nh = -1\ni = -1\nj = 2\nk = 2\nl = 2\n",
        'a = "ab"\nb = "ab"\nc = "ab"\nd = True\ne = True\nf = True\ng = None\nh = None\ni = None\n',
        'a = p.get("model")\nb = p.pop("model", None)\nc = p.setdefault("model", 1)\n',
        'a = "model" in p\nb = "model" not in p\nc = "model" in q\n',
    ],
)
def test_keys_names_docstrings_fstring_text_all_and_plain_values_do_not_count(after: str) -> None:
    assert literal_refusals(None, after) == []


# --- the diff-only checks in a repository --------------------------------------------


def git(root: Path, *args: str) -> None:
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "-C", str(root), *ident, *args], check=True, capture_output=True)


def test_diff_only_checks_judge_the_change_and_skip_tests(tmp_path: Path) -> None:
    (tmp_path / "src/pkg/tests").mkdir(parents=True)
    old = 'A = "seen"\nB = "seen"\n' + block(9)
    (tmp_path / "src/pkg/old.py").write_text(old, encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    (tmp_path / "src/pkg/old.py").write_text(old + "# see #4321\nC = 'seen'\n", encoding="utf-8")
    (tmp_path / "src/pkg/tests/test_new.py").write_text("x = 'abc'\ny = 'abc'\nz = 'abc'\n" + block(9))
    problems = checks.run_all(tmp_path, ["src"], [], Units(tmp_path), "HEAD")
    got = sorted((p.check, p.where, p.line) for p in problems)
    assert got == [
        ("comments", "src/pkg/old.py", 12),
        ("comments", "src/pkg/tests/test_new.py", 4),
        ("literals", "src/pkg/old.py", 1),
    ]
    # Without a base there is no diff: only the whole-tree checks run.
    assert checks.run_all(tmp_path, ["src"], [], Units(tmp_path), None) == []


def test_show_reads_a_file_and_refuses_a_directory(tmp_path: Path) -> None:
    """A caller writes what ``show`` returns as a file, and ``git show <ref>:<dir>`` prints a tree listing."""
    (tmp_path / "src/pkg").mkdir(parents=True)
    (tmp_path / "src/pkg/a.py").write_text("x = 1\n", encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    assert checks.show(tmp_path, "HEAD", "src/pkg/a.py") == "x = 1\n"
    assert checks.show(tmp_path, "HEAD", "src/pkg") is None
    assert checks.show(tmp_path, "HEAD", "src/pkg/gone.py") is None


def commit_base(root: Path, files: dict[str, str]) -> None:
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")


REPEATS = 'A = "seen"\nB = "seen"\nC = "seen"\nN = 4096\nM = 4096\nO = 4096\n'


def test_a_renamed_module_is_compared_with_the_file_it_came_from(tmp_path: Path) -> None:
    commit_base(tmp_path, {"src/pkg/old.py": REPEATS + block(9)})
    git(tmp_path, "mv", "src/pkg/old.py", "src/pkg/new.py")
    assert checks.run_all(tmp_path, ["src"], [], Units(tmp_path), "HEAD") == []
    # A fourth "seen" grows the total, but the module had three before the rename: backlog.
    (tmp_path / "src/pkg/new.py").write_text(REPEATS + block(9) + "D = 'seen'\n")
    assert checks.run_all(tmp_path, ["src"], [], Units(tmp_path), "HEAD") == []
    # The rename is still judged: an added literal occurrence crossing 3 fails.
    (tmp_path / "src/pkg/new.py").write_text(REPEATS + block(9) + "P = 'twice'\nQ = 'twice'\nR = 'twice'\n")
    got = [(p.check, p.where, p.line) for p in checks.run_all(tmp_path, ["src"], [], Units(tmp_path), "HEAD")]
    assert got == [("literals", "src/pkg/new.py", 16)]


def test_a_module_split_moves_its_literals_and_comments(tmp_path: Path) -> None:
    commit_base(tmp_path, {"src/pkg/big.py": "X = 1\n" + REPEATS + block(9)})
    (tmp_path / "src/pkg/big.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "src/pkg/part.py").write_text(REPEATS + block(9), encoding="utf-8")
    git(tmp_path, "add", "-A")
    assert checks.run_all(tmp_path, ["src"], [], Units(tmp_path), "HEAD") == []


def test_gitattributes_cannot_hide_added_comments(tmp_path: Path) -> None:
    commit_base(tmp_path, {"src/pkg/m.py": "X = 1\n"})
    (tmp_path / ".gitattributes").write_text("*.py -diff\n", encoding="utf-8")
    (tmp_path / "src/pkg/m.py").write_text("X = 1\n" + block(9) + "# see PR 1812\n", encoding="utf-8")
    got = [(p.check, p.line, p.message) for p in checks.run_all(tmp_path, ["src"], [], Units(tmp_path), "HEAD")]
    assert got == [
        ("comments", 2, "adds a 10-line comment block (limit 8)"),
        ("comments", 11, "comment points at a PR or issue (`PR 1812`)"),
    ]


def test_parse_diff_keeps_hunk_lines_apart_from_headers() -> None:
    text = (
        "diff --git a/x.py b/y.py\nsimilarity index 90%\nrename from x.py\nrename to y.py\n"
        "--- a/x.py\n+++ b/y.py\n@@ -3 +3,2 @@\n-    # old\n+++ added line\n+-- also\n"
    )
    diff = checks.parse_diff(text)
    assert diff.added == {"y.py": {3, 4}}
    assert diff.removed == {"# old"}
    assert diff.removed_in == {"y.py": {"# old"}}
    assert diff.renames == {"y.py": "x.py"}


def test_a_widened_except_is_judged_even_when_another_file_lost_the_same_line(tmp_path: Path) -> None:
    before_a = "try:\n    f()\nexcept ValueError:\n    pass\n"
    before_b = "try:\n    g()\nexcept Exception:\n    raise\n"
    commit_base(tmp_path, {"src/pkg/a.py": before_a, "src/pkg/b.py": before_b})
    (tmp_path / "src/pkg/a.py").write_text(before_a.replace("ValueError", "Exception"), encoding="utf-8")
    (tmp_path / "src/pkg/b.py").write_text("g()\n", encoding="utf-8")
    problems = checks.run_all(tmp_path, ["src"], [], Units(tmp_path), "HEAD")
    got = [(p.where, p.line) for p in problems if p.check == checks.BROAD_UNRECORDED]
    assert got == [("src/pkg/a.py", 3)]


def test_parse_added_lines_reads_new_side_hunks() -> None:
    diff = "@@ -1,0 +2,3 @@\n+a\n+b\n+c\n@@ -9 +12 @@\n-x\n+y\n@@ -20,2 +24,0 @@\n-z\n-w\n"
    assert checks.parse_added_lines(diff) == {2, 3, 4, 12}


def test_one_import_statement_is_one_refusal(tmp_path: Path) -> None:
    files = {"src/pkg/mod.py": "from pkg.tests import test_x\n", "src/pkg/tests/test_x.py": "x = 1\n"}
    assert import_refusals(tmp_path, files) == [("src/pkg/mod.py", 1, "production code imports `pkg.tests`")]


def test_a_binary_file_in_the_diff_does_not_stop_the_checks(tmp_path: Path) -> None:
    commit_base(tmp_path, {"src/pkg/m.py": "X = 1\n"})
    (tmp_path / "src/pkg/logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
    git(tmp_path, "add", "-A")
    assert checks.run_all(tmp_path, ["src"], [], Units(tmp_path), "HEAD") == []
