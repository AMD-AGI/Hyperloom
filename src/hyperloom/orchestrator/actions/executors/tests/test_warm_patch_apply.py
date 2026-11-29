"""The warm replay's recipe overlays: landed through one change window, on real trees."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from hyperloom.orchestrator.actions.executors.baseline import BaselineExecutor
from hyperloom.orchestrator.actions.executors.benchmark_run.warm_patches import (
    RECIPE_WINDOW_KEY,
    _apply_warm_patches,
    _stamp_warm_patch_outcome,
)
from hyperloom.orchestrator.delivery import change
from hyperloom.orchestrator.delivery.change import Phase, window_record
from hyperloom.orchestrator.delivery.ledger import load_writes
from hyperloom.orchestrator.phases.warm_replay_stack import rollback_recipe_window
from hyperloom.inference_optimizer.session.session_paths import change_windows_dir
from hyperloom_common.git_safety import GitUnavailable

STOCK = "# fp8 module\noriginal = True\n"
PATCHED = "# fp8 module\noriginal = True\npatched = True\n"

VALID_PATCH = """\
diff --git a/vllm/fp8.py b/vllm/fp8.py
index 0000000..1111111 100644
--- a/vllm/fp8.py
+++ b/vllm/fp8.py
@@ -1,2 +1,3 @@
 # fp8 module
 original = True
+patched = True
"""

MISSING_TARGET_PATCH = """\
diff --git a/missing.py b/missing.py
--- a/missing.py
+++ b/missing.py
@@ -1 +1 @@
-old
+new
"""


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _git_repo(root: Path, rel_path: str, body: str) -> Path:
    """A committed one-file git checkout, standing in for a recorded apply root."""
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init")
    for key, value in (("user.email", "t@t.com"), ("user.name", "T"), ("core.autocrlf", "false")):
        _git(root, "config", key, value)
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "init")
    return root


def _plain_tree(root: Path, rel_path: str = "vllm/fp8.py", body: str = STOCK) -> Path:
    target = root / rel_path
    target.parent.mkdir(parents=True)
    target.write_text(body, encoding="utf-8")
    return root


def _one_line_diff(rel_path: str, before: str, after: str) -> str:
    return (
        f"diff --git a/{rel_path} b/{rel_path}\n--- a/{rel_path}\n+++ b/{rel_path}\n@@ -1 +1 @@\n-{before}\n+{after}\n"
    )


def _timeline(*overlays: tuple[str, str, Path | str]) -> dict:
    return {
        "required_patch_timeline": True,
        "patches": [
            {"patch_file": name, "patch_content": content, "framework_root": str(root)}
            for name, content, root in overlays
        ],
    }


@pytest.fixture
def fake_repo(tmp_path):
    return _git_repo(tmp_path / "inferencex", "vllm/fp8.py", STOCK)


@pytest.fixture
def session_dir(tmp_path):
    return tmp_path / "session"


@pytest.fixture
def output_dir(tmp_path):
    d = tmp_path / "output"
    d.mkdir()
    return d


@pytest.fixture
def replay(output_dir, session_dir):
    """Replay a timeline; ``saved`` collects the window ids handed over for the session state."""

    async def _replay(params, *, save_window=None):
        _replay.saved = saved = []
        return await _apply_warm_patches(
            params, output_dir, session_dir, save_window or (lambda window_id: saved.append(window_id) or True)
        )

    return _replay


def _phase(session_dir: Path, report: dict) -> Phase:
    return window_record(session_dir, report["window"]).phase


def _windows(session_dir: Path) -> list[Path]:
    root = change_windows_dir(session_dir)
    return sorted(root.iterdir()) if root.is_dir() else []


async def test_an_overlay_lands_on_a_checkout_through_an_open_window(fake_repo, replay, session_dir):
    target = fake_repo / "vllm" / "fp8.py"
    seen_at_save = []

    def _save(window_id):
        seen_at_save.append((window_id, target.read_text()))
        return True

    report = await replay(_timeline(("vllm/fp8.py", VALID_PATCH, fake_repo)), save_window=_save)

    assert report["status"] == "prepared"
    assert report["applied"] == [{"patch_file": "vllm/fp8.py", "status": "applied"}]
    assert target.read_text() == PATCHED
    # The id reached the session state while the tree still held what it held.
    assert seen_at_save == [(report["window"], STOCK)]
    assert _phase(session_dir, report) is Phase.OPEN
    row = report["patches"][0]
    assert row["target_repo"] == str(fake_repo)
    assert Path(row["applied_patch"]).read_text() == VALID_PATCH
    assert not {"trees", "pre_sha", "snapshot_manifest", "target_repo"} & set(report)
    # The replay does not set uncommitted work aside, and it does not commit: HEAD and the index are as found.
    assert _git(fake_repo, "status", "--porcelain") == "M vllm/fp8.py"


async def test_overlays_from_two_trees_each_apply_into_their_own(tmp_path, replay):
    """A framework patch and a data-file overlay replay against their own checkouts."""
    sglang = _git_repo(tmp_path / "sglang", "python/sglang/layer.py", "original\n")
    tuning = _git_repo(tmp_path / "tuning", "shapes.csv", "1,2,3\n")

    report = await replay(
        _timeline(
            ("000001/00-sglang.patch", _one_line_diff("python/sglang/layer.py", "original", "patched"), sglang),
            ("000004/00-tuned-csv.patch", _one_line_diff("shapes.csv", "1,2,3", "4,5,6"), tuning),
        )
    )

    assert report["status"] == "prepared"
    assert (sglang / "python" / "sglang" / "layer.py").read_text() == "patched\n"
    assert (tuning / "shapes.csv").read_text() == "4,5,6\n"
    assert [row["target_repo"] for row in report["patches"]] == [str(sglang), str(tuning)]


async def test_one_overlay_failing_restores_every_tree_already_patched(tmp_path, replay, session_dir):
    """The gain came from the whole set, so a partial application is not a smaller win."""
    sglang = _git_repo(tmp_path / "sglang", "python/sglang/layer.py", "original\n")
    tuning = _git_repo(tmp_path / "tuning", "shapes.csv", "1,2,3\n")

    report = await replay(
        _timeline(
            ("000001/00-sglang.patch", _one_line_diff("python/sglang/layer.py", "original", "patched"), sglang),
            # A pre-image the second tree does not hold, so this cannot apply.
            ("000004/00-tuned-csv.patch", _one_line_diff("shapes.csv", "9,9,9", "4,5,6"), tuning),
        )
    )

    assert report["status"] == "failed"
    assert report["failure"] == "git_apply_failed"
    assert report["failed_ref"] == "000004/00-tuned-csv.patch"
    assert report["rolled_back"] is True
    assert report["rollback"]["ok"] is True
    assert [row["status"] for row in report["patches"]] == ["applied", "failed"]
    assert (sglang / "python" / "sglang" / "layer.py").read_text() == "original\n"
    assert (tuning / "shapes.csv").read_text() == "1,2,3\n"
    assert _git(sglang, "status", "--porcelain") == ""
    assert _phase(session_dir, report) is Phase.RESTORED


async def test_two_roots_in_one_checkout_collapse_to_that_checkout(tmp_path, replay, session_dir):
    """A recorded /sglang and /sglang/python/sglang are one tree, not two."""
    outer = _git_repo(tmp_path / "sglang", "python/sglang/layer.py", "original\n")
    inner = outer / "python" / "sglang"
    (inner / "backend.py").write_text("backend\n", encoding="utf-8")
    _git(outer, "add", ".")
    _git(outer, "commit", "-m", "backend")

    report = await replay(
        _timeline(
            ("000001/00-outer.patch", _one_line_diff("python/sglang/layer.py", "original", "patched"), outer),
            ("000001/01-inner.patch", _one_line_diff("python/sglang/backend.py", "backend", "tuned"), inner),
        )
    )

    assert report["status"] == "prepared"
    assert [row["target_repo"] for row in report["patches"]] == [str(outer), str(outer)]
    assert (inner / "layer.py").read_text() == "patched\n"
    assert (inner / "backend.py").read_text() == "tuned\n"

    restore = rollback_recipe_window(session_dir, {RECIPE_WINDOW_KEY: report["window"]})

    assert restore["ok"] is True, restore["errors"]
    assert (inner / "layer.py").read_text() == "original\n"
    assert (inner / "backend.py").read_text() == "backend\n"


async def test_an_absent_recorded_root_fails_the_whole_replay(tmp_path, replay, session_dir):
    """Another host's layout is not this one's, and no other tree stands in for it."""
    sglang = _git_repo(tmp_path / "sglang", "python/sglang/layer.py", "original\n")
    absent = tmp_path / "never-checked-out"

    report = await replay(
        _timeline(
            ("000001/00-sglang.patch", _one_line_diff("python/sglang/layer.py", "original", "patched"), sglang),
            ("000004/00-elsewhere.patch", _one_line_diff("shapes.csv", "1,2,3", "4,5,6"), absent),
        )
    )

    assert report["status"] == "failed"
    assert report["failure"] == "apply_root_absent"
    assert report["target_repo"] == str(absent)
    assert report["rollback"] == {"ok": True, "errors": []}
    # Refused before a window was opened, so there is nothing to unwind.
    assert (sglang / "python" / "sglang" / "layer.py").read_text() == "original\n"
    assert _windows(session_dir) == []
    assert replay.saved == []


async def test_an_overlay_that_records_no_root_among_others_that_do_fails_the_replay(fake_repo, replay):
    params = _timeline(("a.patch", VALID_PATCH, fake_repo), ("b.patch", MISSING_TARGET_PATCH, ""))

    report = await replay(params)

    assert (report["status"], report["failure"]) == ("failed", "apply_root_absent")
    assert (fake_repo / "vllm" / "fp8.py").read_text() == STOCK


async def test_no_root_is_ever_probed_for(tmp_path, output_dir, session_dir, monkeypatch):
    """Nothing is probed for, so an overlay naming no checkout has nowhere to go."""

    def _fail(*_args, **_kwargs):
        raise AssertionError("warm replay must not probe for an apply root")

    monkeypatch.setattr(
        "hyperloom.orchestrator.actions.executors.patching._patch_sources._resolve_framework_root", _fail
    )
    _git_repo(tmp_path / "sglang", "vllm/fp8.py", STOCK)
    params = {
        "required_patch_timeline": True,
        "patches": [{"patch_file": "patch/overlays/000000/00-a.patch", "patch_content": VALID_PATCH}],
    }

    report = await _apply_warm_patches(params, output_dir, session_dir, lambda _id: True)

    assert report["status"] == "failed"
    assert report["failure"] == "missing_target_repo"
    assert _windows(session_dir) == []


async def test_patches_without_a_required_timeline_are_not_replayed(fake_repo, output_dir, session_dir):
    params = {"patches": [{"patch_file": "p.patch", "patch_content": VALID_PATCH, "framework_root": str(fake_repo)}]}
    executor = BaselineExecutor(session_dir=session_dir)

    application = await executor._prepare_round_patches(params, output_dir, None)

    assert application == {}
    assert (fake_repo / "vllm" / "fp8.py").read_text() == STOCK
    assert _windows(session_dir) == []
    result: dict = {"status": "succeeded"}
    _stamp_warm_patch_outcome(result, application, params)
    assert result == {"status": "succeeded"}


async def test_patch_ref_is_read_when_the_entry_carries_no_content(fake_repo, replay, tmp_path):
    ref_file = tmp_path / "my.patch"
    ref_file.write_text(VALID_PATCH)
    params = _timeline(("vllm/fp8.py", "", fake_repo))
    params["patches"][0]["patch_ref"] = str(ref_file)

    report = await replay(params)

    assert report["status"] == "prepared"
    assert (fake_repo / "vllm" / "fp8.py").read_text() == PATCHED


@pytest.mark.parametrize(
    ("content", "patch_ref", "reason"),
    [
        ("", "/nonexistent/path.patch", "missing_artifact"),
        ("", "", "missing_artifact"),
        ("this is not a diff; just prose", "", "unsafe_or_non_text_diff"),
        (
            VALID_PATCH.replace("a/vllm/fp8.py", "/etc/evil").replace("b/vllm/fp8.py", "/etc/evil"),
            "",
            "path_escapes_tree",
        ),
        ("@@ -1 +1 @@\n-patched = False\n+patched = True\n", "", "missing_touched_paths"),
    ],
    ids=["ref-missing", "no-content-no-ref", "not-a-diff", "escapes-tree", "names-no-file"],
)
async def test_an_overlay_that_is_not_one_to_apply_refuses_the_replay(
    fake_repo, replay, session_dir, content, patch_ref, reason
):
    params = _timeline(("vllm/fp8.py", content, fake_repo))
    params["patches"][0]["patch_ref"] = patch_ref

    report = await replay(params)

    assert report["status"] == "failed"
    assert report["failure"] == reason
    assert report["patches"] == [{"patch_ref": "vllm/fp8.py", "status": "failed", "reason": reason}]
    assert report["rollback"] == {"ok": True, "errors": []}
    assert (fake_repo / "vllm" / "fp8.py").read_text() == STOCK
    assert _windows(session_dir) == []


async def test_an_unusable_overlay_later_in_the_timeline_refuses_before_the_first_is_written(fake_repo, replay):
    later = VALID_PATCH.replace("patched = True", "later = True")

    report = await replay(
        _timeline(
            ("first.patch", VALID_PATCH, fake_repo),
            ("bad.patch", "not a diff", fake_repo),
            ("later.patch", later, fake_repo),
        )
    )

    assert report["status"] == "failed"
    assert report["failed_ref"] == "bad.patch"
    assert len(report["patches"]) == 1
    assert (fake_repo / "vllm" / "fp8.py").read_text() == STOCK


async def test_an_overlay_present_only_in_uncommitted_content_joins_the_change(fake_repo, replay, session_dir):
    target = fake_repo / "vllm" / "fp8.py"
    target.write_text(PATCHED)
    _git(fake_repo, "add", "vllm/fp8.py")

    report = await replay(_timeline(("p.patch", VALID_PATCH, fake_repo)))

    assert report["status"] == "prepared"
    assert report["patches"][0]["status"] == "present_in_dirty_worktree"
    assert target.read_text() == PATCHED
    held = load_writes(change_windows_dir(session_dir) / report["window"])
    assert [(write.path, write.landing, write.pre == write.post) for write in held] == [
        ("vllm/fp8.py", change.FOUND, True)
    ]
    # Taking the replay back leaves what it found, found.
    assert rollback_recipe_window(session_dir, {RECIPE_WINDOW_KEY: report["window"]})["ok"] is True
    assert target.read_text() == PATCHED
    assert _git(fake_repo, "status", "--porcelain") == "M  vllm/fp8.py"


async def test_an_overlay_the_commit_already_holds_is_already_present(fake_repo, replay):
    target = fake_repo / "vllm" / "fp8.py"
    target.write_text(PATCHED)
    _git(fake_repo, "commit", "-am", "patch in base")

    report = await replay(_timeline(("p.patch", VALID_PATCH, fake_repo)))

    assert report["status"] == "prepared"
    assert report["applied"] == [{"patch_file": "p.patch", "status": "already_present"}]
    assert _git(fake_repo, "status", "--porcelain") == ""


async def test_a_state_that_cannot_hold_the_window_id_refuses_before_any_write(fake_repo, replay, session_dir):
    report = await replay(_timeline(("p.patch", VALID_PATCH, fake_repo)), save_window=lambda _id: False)

    assert report["status"] == "failed"
    assert report["failure"] == "pending_state_persist_failed"
    assert report["applied"] == []
    assert report["rollback"] == {"ok": True, "errors": [], "restored": []}
    assert report["rolled_back"] is True
    assert (fake_repo / "vllm" / "fp8.py").read_text() == STOCK
    assert _phase(session_dir, report) is Phase.RESTORED


async def test_a_window_that_cannot_be_opened_refuses_before_any_write(fake_repo, replay, session_dir):
    session_dir.write_text("not a directory")

    report = await replay(_timeline(("p.patch", VALID_PATCH, fake_repo)))

    assert report["status"] == "failed"
    assert report["failure"] == "change_window_failed:NotADirectoryError"
    assert report["rollback"] == {"ok": True, "errors": []}
    assert (fake_repo / "vllm" / "fp8.py").read_text() == STOCK
    assert replay.saved == []


@pytest.mark.parametrize("layout", ["unborn-repository", "install-tree", "inside-another-repository"])
async def test_a_tree_no_checkout_tracks_is_written_as_a_plain_tree(tmp_path, replay, session_dir, layout):
    """A pip-installed framework is the tree a KB recipe is usually measured on."""
    root = _plain_tree(tmp_path / "host" / "dist-packages")
    enclosing = tmp_path / "host"
    if layout == "unborn-repository":
        _git(root, "init")
    elif layout == "inside-another-repository":
        (enclosing / "README").write_text("enclosing\n")
        (enclosing / ".gitignore").write_text("dist-packages/\n")
        _git(enclosing, "init")
        for key, value in (("user.email", "t@t.com"), ("user.name", "T")):
            _git(enclosing, "config", key, value)
        _git(enclosing, "add", ".")
        _git(enclosing, "commit", "-m", "enclosing")
    target = root / "vllm" / "fp8.py"

    report = await replay(_timeline(("vllm/fp8.py", VALID_PATCH, root)))

    assert report["status"] == "prepared"
    assert report["applied"] == [{"patch_file": "vllm/fp8.py", "status": "applied_nogit"}]
    assert report["patches"][0]["target_repo"] == str(root)
    assert target.read_text() == PATCHED
    if layout == "inside-another-repository":
        assert _git(enclosing, "status", "--porcelain", "--ignored") == "!! dist-packages/"

    assert rollback_recipe_window(session_dir, {RECIPE_WINDOW_KEY: report["window"]})["ok"] is True
    assert target.read_text() == STOCK


async def test_an_upstream_diff_lands_on_a_wheel_root_at_the_level_that_reaches_it(tmp_path, replay, session_dir):
    """The recorded root is the package directory; the diff names its files from the repository's top."""
    package = _plain_tree(tmp_path / "dist-packages" / "vllm", "fp8.py")

    report = await replay(_timeline(("vllm/fp8.py", VALID_PATCH, package)))

    assert report["applied"] == [{"patch_file": "vllm/fp8.py", "status": "applied_nogit"}]
    assert (package / "fp8.py").read_text() == PATCHED
    [write] = load_writes(change_windows_dir(session_dir) / report["window"])
    assert (write.root, write.path, write.level) == (str(package), "fp8.py", 2)


async def test_a_plain_tree_that_holds_the_overlay_reports_it_already_present(tmp_path, replay):
    root = _plain_tree(tmp_path / "dist-packages", body=PATCHED)

    report = await replay(_timeline(("vllm/fp8.py", VALID_PATCH, root)))

    assert report["status"] == "prepared"
    assert report["applied"] == [{"patch_file": "vllm/fp8.py", "status": "already_present"}]
    assert (root / "vllm" / "fp8.py").read_text() == PATCHED


async def test_a_drifted_overlay_lands_on_a_plain_tree_with_fuzz(tmp_path, replay, session_dir):
    if not shutil.which("patch"):
        pytest.skip("patch CLI unavailable")
    root = _plain_tree(tmp_path / "dist-packages", body="# fp8 module, renamed\noriginal = True\n")

    report = await replay(_timeline(("vllm/fp8.py", VALID_PATCH, root)))

    assert report["applied"] == [{"patch_file": "vllm/fp8.py", "status": "applied_nogit"}]
    assert (root / "vllm" / "fp8.py").read_text() == "# fp8 module, renamed\noriginal = True\npatched = True\n"
    [write] = load_writes(change_windows_dir(session_dir) / report["window"])
    assert write.landing == change.LANDED_FUZZY


async def test_an_overlay_no_rung_takes_on_a_plain_tree_fails_as_nogit(tmp_path, replay):
    root = _plain_tree(tmp_path / "dist-packages")

    report = await replay(_timeline(("vllm/fp8.py", VALID_PATCH, root), ("missing.patch", MISSING_TARGET_PATCH, root)))

    assert (report["status"], report["failure"]) == ("failed", "nogit_apply_failed")
    assert report["patches"][1]["detail"]
    assert report["rolled_back"] is True
    assert (root / "vllm" / "fp8.py").read_text() == STOCK


def _drifted_checkout(root: Path, *, current_line: int) -> tuple[Path, str, list[str]]:
    """A checkout whose committed file moved on after the overlay was taken: the overlay rewrites line 10, the
    commit on top rewrote ``current_line``."""
    base_lines = [f"line-{index}" for index in range(20)]
    repo = _git_repo(root, "file.txt", "\n".join(base_lines) + "\n")
    target = repo / "file.txt"
    patched_lines = list(base_lines)
    patched_lines[10] = "PATCHED"
    target.write_text("\n".join(patched_lines) + "\n")
    overlay = subprocess.run(["git", "diff", "--binary"], cwd=repo, check=True, capture_output=True).stdout.decode()
    current_lines = list(base_lines)
    current_lines[current_line] = "CURRENT"
    target.write_text("\n".join(current_lines) + "\n")
    _git(repo, "commit", "-am", "context drift")
    return repo, overlay, current_lines


async def test_a_stale_overlay_lands_on_a_checkout_as_a_clean_three_way_merge(tmp_path, replay):
    repo, overlay, current_lines = _drifted_checkout(tmp_path / "threeway", current_line=7)

    report = await replay(_timeline(("real.patch", overlay, repo)))

    assert report["status"] == "prepared"
    assert report["patches"][0]["status"] == "applied_3way"
    expected = list(current_lines)
    expected[10] = "PATCHED"
    assert (repo / "file.txt").read_text() == "\n".join(expected) + "\n"


async def test_a_three_way_merge_that_conflicts_fails_and_writes_nothing(tmp_path, replay, session_dir):
    repo, overlay, current_lines = _drifted_checkout(tmp_path / "threeway", current_line=10)

    report = await replay(_timeline(("real.patch", overlay, repo)))

    assert report["status"] == "failed"
    assert report["failure"] == "git_apply_failed"
    assert report["failed_ref"] == "real.patch"
    assert report["rolled_back"] is True
    assert (repo / "file.txt").read_text() == "\n".join(current_lines) + "\n"
    assert _git(repo, "status", "--porcelain") == ""
    assert load_writes(change_windows_dir(session_dir) / report["window"]) == []


async def test_rollback_leaves_unrelated_uncommitted_work_and_what_the_tree_already_held(fake_repo, replay):
    target = fake_repo / "vllm" / "fp8.py"
    notes = fake_repo / "notes.txt"
    notes.write_text("committed\n")
    _git(fake_repo, "add", "notes.txt")
    _git(fake_repo, "commit", "-m", "notes")
    notes.write_text("user dirty work\n")
    scratch = fake_repo / "scratch.log"
    scratch.write_text("untracked\n")
    creates = "--- /dev/null\n+++ b/vllm/new.py\n@@ -0,0 +1 @@\n+added = True\n"

    report = await replay(
        _timeline(
            ("first.patch", VALID_PATCH, fake_repo),
            ("creates.patch", creates, fake_repo),
            ("second.patch", MISSING_TARGET_PATCH, fake_repo),
        )
    )

    assert report["status"] == "failed"
    assert report["rolled_back"] is True
    assert notes.read_text() == "user dirty work\n"
    assert scratch.read_text() == "untracked\n"
    assert target.read_text() == STOCK
    assert not (fake_repo / "vllm" / "new.py").exists()


async def test_rollback_does_not_erase_an_overlay_the_commit_already_held(fake_repo, replay):
    target = fake_repo / "vllm" / "fp8.py"
    target.write_text(PATCHED)
    _git(fake_repo, "commit", "-am", "patch landed upstream")

    report = await replay(
        _timeline(("upstream.patch", VALID_PATCH, fake_repo), ("missing.patch", MISSING_TARGET_PATCH, fake_repo))
    )

    assert report["status"] == "failed"
    assert target.read_text() == PATCHED


async def test_git_that_stops_answering_part_way_fails_the_overlay_and_undoes_the_rest(fake_repo, replay, monkeypatch):
    later = (
        VALID_PATCH.replace("patched = True", "later = True")
        .replace("-1,2 +1,3", "-1,3 +1,4")
        .replace(" original = True\n", " original = True\n patched = True\n")
    )
    real_land = change.ChangeWindow.land
    calls = []

    def _land(self, tree, text, label):
        calls.append(label)
        if len(calls) == 2:
            raise GitUnavailable("git timed out after 30 s")
        return real_land(self, tree, text, label)

    monkeypatch.setattr(change.ChangeWindow, "land", _land)

    report = await replay(_timeline(("first.patch", VALID_PATCH, fake_repo), ("later.patch", later, fake_repo)))

    assert (report["status"], report["failure"]) == ("failed", "git_apply_failed")
    assert "timed out" in report["patches"][1]["detail"]
    assert report["rolled_back"] is True
    assert (fake_repo / "vllm" / "fp8.py").read_text() == STOCK


async def test_files_that_cannot_be_put_back_are_reported_and_the_window_stays_open(
    fake_repo, replay, session_dir, monkeypatch
):
    def _refuse(*_args, **_kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(change, "restore_file", _refuse)

    report = await replay(
        _timeline(("first.patch", VALID_PATCH, fake_repo), ("missing.patch", MISSING_TARGET_PATCH, fake_repo))
    )

    assert report["status"] == "failed"
    assert report["rolled_back"] is False
    assert report["rollback"]["ok"] is False
    assert "read-only file system" in report["rollback"]["errors"][0]
    assert _phase(session_dir, report) is Phase.OPEN


class _Killed(BaseException):
    """The process dying where the test says it does."""


@pytest.mark.parametrize("layout", ["checkout", "plain"])
@pytest.mark.parametrize("killed_at", ["after-the-id-is-saved", "after-the-first-file-is-written"])
async def test_a_replay_killed_part_way_is_taken_back_from_the_saved_window_id(
    tmp_path, replay, session_dir, monkeypatch, layout, killed_at
):
    root = tmp_path / "tree"
    (_git_repo if layout == "checkout" else _plain_tree)(root, "vllm/fp8.py", STOCK)
    (root / "vllm" / "other.py").write_text("other = 1\n")
    if layout == "checkout":
        _git(root, "add", ".")
        _git(root, "commit", "-m", "other")
    two_files = VALID_PATCH + _one_line_diff("vllm/other.py", "other = 1", "other = 2")
    real_place = change.place_file
    placed = []

    def _place(source, target, temp):
        if killed_at == "after-the-id-is-saved" or placed:
            raise _Killed
        placed.append(target)
        real_place(source, target, temp)

    monkeypatch.setattr(change, "place_file", _place)

    with pytest.raises(_Killed):
        await replay(_timeline(("two.patch", two_files, root)))

    monkeypatch.setattr(change, "place_file", real_place)
    assert len(placed) == (0 if killed_at == "after-the-id-is-saved" else 1)
    [window_id] = replay.saved
    restore = rollback_recipe_window(session_dir, {RECIPE_WINDOW_KEY: window_id})

    assert restore["ok"] is True, restore
    assert len(restore["restored"]) == len(placed)
    assert (root / "vllm" / "fp8.py").read_text() == STOCK
    assert (root / "vllm" / "other.py").read_text() == "other = 1\n"
    assert sorted(path.name for path in (root / "vllm").iterdir()) == ["fp8.py", "other.py"]
    assert window_record(session_dir, window_id).phase is Phase.RESTORED
    if layout == "checkout":
        assert _git(root, "status", "--porcelain") == ""


def test_the_round_result_carries_the_replay_report_and_the_kernel_rows(fake_repo):
    application = {
        "required": True,
        "status": "prepared",
        "patches": [{"patch_ref": "p.patch", "status": "applied", "target_repo": str(fake_repo)}],
        "applied": [{"patch_file": "p.patch", "status": "applied"}],
        "window": "replay_warm_recipe-run-1234abcd",
    }
    result: dict = {}

    _stamp_warm_patch_outcome(result, application, {"warm_kernel_apply_results": [{"manifest_path": "m"}]})

    assert result == {
        "warm_patches_applied": application["applied"],
        "warm_patch_result": application,
        "warm_kernel_apply_results": [{"manifest_path": "m"}],
    }
