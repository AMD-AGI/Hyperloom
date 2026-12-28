# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A branch's session on Arbor's adapter, end to end on a fake Arbor checkout: its keeps imported, its start's kernel
tables, its end, its resume after a crash, given the lent credential's digest again, and its refusal."""

import asyncio
import hashlib
import json
import os
from pathlib import Path

import pytest

from hyperloom.blackboard.tests.factories import result
from hyperloom.contracts.recipe import ConfigDelta
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.session.base import served_launch
from hyperloom.specialist import arbor_adapter
from hyperloom.specialist.autonomous_session import AGENT_DIR, MANIFEST_FILE, START_TABLES_FILE
from hyperloom.specialist.judging import NOTICE
from hyperloom.specialist.runtime import SessionCrashed, SessionFinished, SessionRefused
from hyperloom.specialist.tests.test_specialist_autonomous_session import (  # noqa: F401  (autouse fixture)
    _imported,
    _rig,
    fast_session,
)
from hyperloom.tests.agent_rig import (
    BRANCH,
    CHAMPION_ROWS,
    CONFIG_FILE,
    SESSION_DIR,
    TABLE_ENV,
    Component,
    _aiter,
    _replayed,
    _until,
)
from hyperloom.tests.arbor_rig import LAUNCH, REASONS, _arbor_repo, install_arbor
from hyperloom.tests.base_records import TOKEN, frozen_credential_base


@pytest.fixture(autouse=True)
def arbor_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Arbor's adapter is the one this install has, without its install commands, which run pip in the sandbox."""

    install_arbor(monkeypatch)
    monkeypatch.setattr(arbor_adapter, "INSTALL", ())


async def test_an_arbor_run_on_the_adapter_s_config_has_its_keeps_imported_end_to_end(tmp_path: Path) -> None:
    agent = Component(keeps=(256, 512), gap=0.1, latest_each=False, tail=0.6)
    rig = await _rig(tmp_path, source=_arbor_repo(tmp_path, agent), start_seconds=0.2)

    await rig.session.preflight()
    running = asyncio.create_task(rig.session.run())
    await _until(lambda: rig.toolbox.requests, "the import")
    await rig.toolbox_blackboard.write_result(result("r1"))
    with pytest.raises(SessionFinished):
        await asyncio.wait_for(running, 10)

    assert rig.sandbox.prompts == [] and rig.sandbox.started == [LAUNCH]
    [request] = rig.toolbox.requests
    assert "+max_num_seqs = 512" in rig.patch(request)
    checkout = tmp_path / BRANCH / "session" / AGENT_DIR / "src"
    assert (checkout / SESSION_DIR / "keeps" / "LATEST").read_text() == "0002"
    assert (await rig.notices())[-1] == f"{NOTICE} the agent finished its run: done"


async def test_arbor_starts_with_the_start_s_kernel_tables_and_a_keep_that_keeps_them_imports_no_table_change(
    tmp_path: Path,
) -> None:
    # The keep runs with the flags MB gave it, the TP MB names on vLLM included.
    agent = Component(keeps=(256,), gap=0.1, flags="--max-num-seqs 128 --tensor-parallel-size 1", tail=0.6)
    start = _replayed(LocalBlobStore(tmp_path / "blobs"))
    source = _arbor_repo(tmp_path, agent)
    rig = await _rig(tmp_path, start=start, start_seconds=0.2, aiter=_aiter(tmp_path), source=source)

    request = await _imported(rig)

    config = json.loads((tmp_path / BRANCH / "session" / AGENT_DIR / "src" / CONFIG_FILE).read_text())
    given = json.loads((tmp_path / BRANCH / "session" / START_TABLES_FILE).read_text())[TABLE_ENV]["value"]
    assert config["server_env"] == {arbor_adapter.ACCURACY_FLOOR_ENV: "0.5", TABLE_ENV: given}
    assert Path(given.split(os.pathsep)[-1]).read_text() == CHAMPION_ROWS
    assert (request.delta.add_kernels, request.delta.remove_kernels) == ((), ())
    assert request.delta.config == ConfigDelta() and "+max_num_seqs = 256" in rig.patch(request)


async def test_an_arbor_started_with_too_little_time_ends_its_branch_as_finished_after_one_start(
    tmp_path: Path,
) -> None:
    agent = Component(keeps=(), tail=0.0, reason="deadline")
    rig = await _rig(tmp_path, source=_arbor_repo(tmp_path, agent), start_seconds=5.0)

    await asyncio.wait_for(rig.session.preflight(), 20)
    with pytest.raises(SessionFinished, match="the agent finished its run: deadline"):
        await asyncio.wait_for(rig.session.run(), 10)

    assert rig.sandbox.started == [LAUNCH]
    assert (await rig.notices())[-1] == f"{NOTICE} the agent finished its run: deadline"


async def test_an_arbor_restarted_after_a_crash_is_resumed_by_its_stored_manifest_without_onboarding_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The branch is served a frozen base that exports a credential: Arbor's config holds its digest, and the stored
    # manifest masks even that.
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    launch = served_launch(frozen_credential_base(tmp_path, monkeypatch), "")
    source = _arbor_repo(tmp_path, Component(keeps=(), exit=3, tail=0.6))
    rig = await _rig(tmp_path, source=source, start_seconds=0.2, spec_fields={"launch": launch})
    config = tmp_path / BRANCH / "session" / AGENT_DIR / "src" / CONFIG_FILE

    await rig.session.preflight()
    written = config.read_text()
    with pytest.raises(SessionCrashed, match="the agent exited 3"):
        await asyncio.wait_for(rig.session.run(), 10)
    await rig.session.stop()
    resumed = rig.restart()
    with pytest.raises(SessionCrashed, match="the agent exited 3"):
        await asyncio.wait_for(resumed.run(), 10)
    await resumed.stop()

    stored = (tmp_path / BRANCH / "session" / MANIFEST_FILE).read_text()
    assert (json.loads(stored)["launch"], json.loads(stored)["resume"]) == (LAUNCH, LAUNCH)
    assert rig.sandbox.started == [LAUNCH, LAUNCH] and rig.sandbox.prompts == []
    assert TOKEN not in stored and TOKEN not in written
    given = json.loads(written)["server_env"]
    assert given["HF_TOKEN"] == {"sha256": hashlib.sha256(TOKEN.encode()).hexdigest()}
    assert config.read_text() == written, "the config Arbor resumes on is the one it was started with"
    # The resumed session takes this for the state before Arbor's first keep: with the credential's value in place of its
    # digest, a retraction of that keep would read as one that changes the credential too.
    assert resumed._manifest is not None and resumed._manifest.config["server_env"] == given
    assert any(note == f"{NOTICE} the agent resumed with `{LAUNCH}`" for note in await rig.notices())


async def test_an_arbor_that_refuses_its_config_ends_the_branch_for_good_with_its_reasons(tmp_path: Path) -> None:
    rig = await _rig(tmp_path, source=_arbor_repo(tmp_path, Component(tail=0.6), REASONS), start_seconds=0.2)

    await rig.session.preflight()
    with pytest.raises(SessionRefused) as refused:
        await asyncio.wait_for(rig.session.run(), 10)
    await rig.session.stop()

    assert str(refused.value) == f"the agent refused its config: {'; '.join(REASONS)}"
    assert isinstance(refused.value, SessionFinished) and not isinstance(refused.value, SessionCrashed)
    assert (await rig.notices())[-1] == f"{NOTICE} {refused.value}"
