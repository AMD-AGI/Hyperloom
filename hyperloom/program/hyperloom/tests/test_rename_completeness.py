# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Guard the move that folded ``hyperloom_multibranch`` into ``hyperloom`` and deleted the single-branch packages."""

from __future__ import annotations

import ast
import re
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

_DELETED = ("hyperloom.inference_optimizer", "hyperloom.orchestrator")
#: Every name the move retired, in code and in text: the old package, the process pattern that matched its command
#: line beside the console script's (``hyperloom[-_]multibranch``), the modules that moved out of ``hyperloom`` and
#: ``hyperloom_common``, the deleted packages, the round-library modules only the Coordinator reached, and the
#: single-branch native-build entry, ``launch.session_base``, which shared ``session.base``'s name, and the retired
#: native build check, accuracy round, launch layers, file client and hosted toolbox-inputs module; and the classes,
#: functions, constants and modules later removed or renamed, and the ``INFERENCE_OPTIMIZER_`` environment-variable
#: prefix, now ``HYPERLOOM_`` (the distribution name ``hyperloom-inference_optimizer`` is lowercase). Bare names are word-bounded, so ``MLPERF_CLIENT_SCRIPT`` and ``rulegate``'s
#: ``_guard_holds`` stay allowed, and a scheduling-policy key is quoted (``"MB_BIG_GAIN_BARS"``), which stays allowed.
_PATTERN = re.compile(
    r"\bhyperloom_multibranch\b"
    r"|\[-_\]multibranch"
    r"|\bhyperloom\.(bringup|specialist_prompts|orchestrator|inference_optimizer)\b"
    r"|\bhyperloom/specialist_prompts\b"
    r"|\bhyperloom_common\.(bwrap|hf_cache|proxy_names|kb_store_local|llm\.token_usage)\b"
    r"|\bhyperloom\.rounds\.(accuracy_gate|task_progress|benchmark_config|aiter_shape_lookups)\b"
    r"|\bhyperloom\.rounds\.workload\.(agentx_preflight|agentx_report)\b"
    r"|\bhyperloom\.(frameworks\.native_builds|measure\.runner\.native\.session_engine|rounds\.candidate_builds)\b"
    r"|\bhyperloom[./]launch[./]session_base\b"
    r"|\bhyperloom[./]measure[./]runner[./]native[./]build_check\b"
    r"|\b(check_native_tree|open_native_builds|start_native_builds|NativeBuildsRefused)\b"
    r"|\b(run_accuracy_suite_round|AccuracyRound|accuracy_config)\b"
    r"|\b(RunnerLayer|CLIENT_SCRIPT|CLIENT_ROOT_ENV|INFERENCE_SUITE_CLIENT_ROOT|apply_runner|MB_SECONDS_PER_HOUR)\b"
    r"|\bperf_metric\.guard_holds\b"
    r"|\bhyperloom[./]hosted[./]toolbox_inputs\b|\bgrant_limits_totals\b"
    r"|\b(ExperienceStart|RemoteExperienceSession|NoOpExperienceSession|ReadTrace|trace_sink|RetrievalResult)\b"
    r"|\b(fs_utils\.relative_posix|boot_watch\.building_module)\b"
    r"|\b(parse_unified_diff|GoldenUse|golden_use|amd_smi_query)\b"
    r"|\b(write_)?gpu_metrics_from_report\b|\brequirements/runner[\w.-]*\.lock\b"
    r"|\b(stop_attribution|ORCHESTRATOR_CANCELLED_(CLASS|RETURNCODE)|STOPPED_RETURNCODE)\b"
    r"|\b(ComponentLayout|EnvironmentRef|ResultArchive|SEED_FLAGS|RENDERED_CANONICAL)\b"
    r"|\bhyperloom[./](agent_runtime|agents[./]framework|common[./]github_urls)\b"
    r"|\b(DEFAULT_MCP_TOKEN_ENV|last_heartbeat_unix|LaunchBackend|PER_CANDIDATE_GB|per_candidate_gb)\b"
    r"|(?<![\"'])\bMB_(CLOSE_GRACE_(CAP_SECONDS|FRACTION)|DEFAULT_MAX_HOURS|UNLIMITED_HOURS)\b"
    r"|(?<![\"'])\bMB_(EXPLORE_SHARE|FINAL_SHARE)\b"
    r"|(?<![\"'])\bMB_(BIG_GAIN_BARS|BOTTLENECK_SHIFT_PP|MIN_USEFUL_COLD_STARTS|SIMILARITY_THRESHOLD)\b"
    r"|(?<![\"'])\bMB_(SWEEP_DEGRADATION_PCT|REPRODUCTION_TOLERANCE_PCT|LLM_(CONNECT|READ)_TIMEOUT_SECONDS)\b"
    r"|\bMB_(RESOLVER_MAX_TOKENS|RESOLVER_READ_TIMEOUT_SECONDS|FRAMEWORK_VERSION_ENV|FRAMEWORK_REPO_ENV)\b"
    r"|\b(REJECTION_CODES|LearningRecall|McpServerConfig|SCOPE_SPECIALIST|ScratchHandlerTool|toolbox_grant)\b"
    r"|\b(_exec_multibranch|local_test_isolation|HYPERLOOM_RESOLVED_FRAMEWORK(_PYTHON)?)\b"
    r"|\bhyperloom[./]common[./](round_measurement|agentx_workload|launch_credentials|bringup)\b"
    r"|\bhyperloom[./]rounds[./]rehearsal\b"
    r"|\bINFERENCE_OPTIMIZER_"
)

# Occurrences that are deliberate. Each entry is (path glob, line regex, why).
_ALLOWED: tuple[tuple[str, str, str], ...] = (
    (
        "*",
        r"hyperloom_multibranch\.component_agents",
        "The entry-point group out-of-tree component agents register under; renaming it would orphan every "
        "installed one.",
    ),
    (
        "docs/release-notes.md",
        r".",
        "Release history names the package as it was when each release shipped.",
    ),
    (
        "docs/reference/upgrade.md",
        r".",
        "Upgrade notes name the old module paths so a reader recognises the path that now fails.",
    ),
    (
        ".claude/skills/review-pr/rules.md",
        r"^\*\*Seen in:\*\*",
        "A rule's Seen-in line quotes the PR that taught it, in the code as that PR had it.",
    ),
    (
        "hyperloom/program/hyperloom/tests/test_rename_completeness.py",
        r".",
        "This file names the retired names in order to forbid them.",
    ),
)


def _repo_root() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    return None


@pytest.fixture
def root() -> Path:
    found = _repo_root()
    if found is None:
        pytest.skip("not a source checkout")
    return found


def _tracked(root: Path) -> list[str]:
    return subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True).stdout.split()


def _hits(root: Path) -> list[tuple[str, int, str]]:
    hits: list[tuple[str, int, str]] = []
    for rel in _tracked(root):
        try:
            text = (root / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        hits += [(rel, n, line.strip()) for n, line in enumerate(text.splitlines(), 1) if _PATTERN.search(line)]
    return hits


def _allowed(rel: str, line: str) -> bool:
    return any((glob == "*" or fnmatchcase(rel, glob)) and re.search(line_re, line) for glob, line_re, _ in _ALLOWED)


def test_no_tracked_file_names_a_retired_name(root: Path) -> None:
    stray = [f"{rel}:{n}: {line}" for rel, n, line in _hits(root) if not _allowed(rel, line)]
    assert not stray, (
        "references to a name the move retired (hyperloom_multibranch, a module that moved, a deleted package); "
        "name the module where it lives now, or add a justified entry to _ALLOWED:\n  " + "\n  ".join(stray[:40])
    )


def test_every_allowlist_entry_still_exempts_something(root: Path) -> None:
    """An exemption that matches nothing is a hole nobody is watching."""
    hits = _hits(root)
    dead = [
        f"{glob}  /{line_re}/"
        for glob, line_re, _ in _ALLOWED
        if not any((glob == "*" or fnmatchcase(rel, glob)) and re.search(line_re, line) for rel, _, line in hits)
    ]
    assert not dead, "allowlist entries that exempt nothing -- delete them:\n  " + "\n  ".join(dead)


def test_the_old_package_directory_is_gone(root: Path) -> None:
    assert not (root / "src" / "hyperloom_multibranch").exists()


def test_nothing_imports_the_deleted_single_branch_packages(root: Path) -> None:
    found: list[str] = []
    last_names = {deleted.rpartition(".")[2] for deleted in _DELETED}
    for rel in _tracked(root):
        if not rel.endswith(".py"):
            continue
        source = (root / rel).read_text(encoding="utf-8")
        if not any(name in source for name in last_names):
            continue  # an import of a deleted package spells its last name, so there is nothing to parse for
        try:
            tree = ast.parse(source)
        except SyntaxError:  # a shipped example that is not Python 3 source imports nothing of ours
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            found += [
                f"{rel}:{node.lineno}: {n}" for n in names if any(n == d or n.startswith(d + ".") for d in _DELETED)
            ]
    assert not found, "imports of deleted packages:\n  " + "\n  ".join(found)
