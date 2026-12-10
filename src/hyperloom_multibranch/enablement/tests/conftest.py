# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A fake toolbox's submit log and blob store are kept below pytest's base temporary directory; an installer's
commands run on a :class:`~hyperloom_multibranch.enablement.tests.rig.Shell`."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.agents.framework import isolation
from hyperloom.measure.tests.gpu_free_host import own_test_scratch  # noqa: F401  (autouse fixture)
from hyperloom.orchestrator.enablement.runtime import adapters, build_utils
from hyperloom_multibranch.enablement import installs, rebuild
from hyperloom_multibranch.enablement.tests.rig import Shell, sglang_tree


@pytest.fixture
def shell(monkeypatch: pytest.MonkeyPatch) -> Shell:
    """A shell an installer runs on with no venv, clone or disk check of its own: a trial's venv and a build's
    workspace are empty directories, a build's checkout an SGLang tree, and the server's distributions are read from
    the shell."""
    made = Shell()

    def workspace(candidate: object, *, repo_url: str, work_dir: Path, index: int) -> SimpleNamespace:
        worktree = work_dir / "candidates" / "00" / "worktree"
        sglang_tree(worktree)
        return SimpleNamespace(worktree_dir=worktree, venv_dir=work_dir / "candidates" / "00" / "venv")

    def closure(interpreter: str, **options: object) -> tuple[dict[str, object], dict[str, str]]:
        return {"distributions": dict(made.image)}, {}

    monkeypatch.setattr(adapters, "create_venv", lambda venv: None)
    monkeypatch.setattr(isolation, "prepare_candidate_workspace", workspace)
    monkeypatch.setattr(isolation, "disk_preflight", lambda *args, **options: None)
    monkeypatch.setattr(build_utils, "check_rocm_toolchain_alignment", lambda **options: (True, "ok"))
    monkeypatch.setattr(installs, "probe_environment_closure", closure)
    monkeypatch.setattr(rebuild, "installed_version", made.image.get)
    monkeypatch.setattr(installs.gpu_card, "session_gfx", lambda: "gfx950")
    monkeypatch.setattr(installs, "_providers", lambda component: frozenset({component}))
    return made
