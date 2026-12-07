# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The host's side of the shared compiled-code cache: what a signed result says its test compiled is published after the
result is accepted, and only then.

The runner is the fake runner, which stages a contribution below ``/out/jit-cache`` and signs it into its manifest; the host
is the real hosted backend over the local sandbox provider.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from hyperloom.measure import hosted

from hyperloom.measure.hosted_log import STATE_SENT
from hyperloom.measure.jit_kinds import AITER_JIT
from hyperloom.measure.jit.store import DirJitStore
from hyperloom.measure.returncodes import HOSTED_RESULT_REJECTED_RC
from hyperloom.measure.tests.fake_runner import JIT_KEY, JIT_MODULE, JIT_RECEIVED
from hyperloom.measure.tests.hosted_fixtures import Crash, make_call, point_yaml
from hyperloom.measure.tests.test_hosted_backend import _run, rig  # noqa: F401 - the hosted suite's fixture and runner


def _fetch(store: DirJitStore, destination: Path):
    return store.fetch(AITER_JIT, JIT_KEY, destination)


def test_what_an_accepted_result_says_its_test_compiled_is_published_and_the_next_test_can_read_it(
    rig, tmp_path
) -> None:
    store = DirJitStore(tmp_path / "jit-store")
    hosted = rig(jit_store=store)

    _, outcome = _run(hosted, tmp_path, fake_jit="true")

    assert outcome.returncode == 0
    got = _fetch(store, tmp_path / "private")
    assert got.snapshot is not None and got.problems == ()
    assert (tmp_path / "private" / "module_fake.so").read_bytes() == JIT_MODULE


def test_a_host_with_no_cache_configured_accepts_the_result_and_publishes_nothing(rig, tmp_path) -> None:
    hosted = rig()

    _, outcome = _run(hosted, tmp_path, fake_jit="true")

    assert outcome.returncode == 0 and not (tmp_path / "jit-store").exists()


def test_a_staged_list_that_is_not_the_one_the_result_signed_is_not_published_and_the_result_is_still_accepted(
    rig, tmp_path
) -> None:
    store = DirJitStore(tmp_path / "jit-store")
    hosted = rig(jit_store=store)

    _, outcome = _run(hosted, tmp_path, fake_jit="true", fake_jit_swap="true")

    assert outcome.returncode == 0
    assert _fetch(store, tmp_path / "private").snapshot is None and not (tmp_path / "jit-store" / "blobs").exists()


def test_a_result_that_is_not_accepted_publishes_nothing_even_though_the_files_are_staged(rig, tmp_path) -> None:
    """Nothing the runner staged is trusted until its signature has verified: a wrong-key result's cache is not read."""
    store = DirJitStore(tmp_path / "jit-store")
    hosted = rig(jit_store=store)

    _, outcome = _run(hosted, tmp_path, fake_jit="true", fake_mode="wrong_key")

    assert outcome.returncode == HOSTED_RESULT_REJECTED_RC
    assert not (tmp_path / "jit-store").exists()


def test_the_archived_manifest_carries_the_cache_block_the_host_published_from(rig, tmp_path) -> None:
    hosted = rig(jit_store=DirJitStore(tmp_path / "jit-store"))
    _run(hosted, tmp_path, fake_jit="true")

    manifest = json.loads((Path(hosted.record_archive("req-1")) / "manifest.json").read_text())

    (kind,) = manifest["jit_cache"]["kinds"]
    assert kind["kind"] == "aiter_jit" and kind["contribution"]["files"] == 1


def test_a_cache_that_cannot_be_written_never_turns_an_accepted_result_into_a_failure(
    rig, tmp_path, monkeypatch
) -> None:
    def full_disk(*_args, **_kwargs) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(hosted, "publish_contributions", full_disk)
    hosted_backend = rig(jit_store=DirJitStore(tmp_path / "jit-store"))

    _, outcome = _run(hosted_backend, tmp_path, fake_jit="true")

    assert outcome.returncode == 0


def test_a_test_given_the_cache_read_only_publishes_nothing_though_files_lie_staged_and_the_entry_it_read_stays(
    rig, tmp_path
) -> None:
    """A test whose patched code the key does not cover is given the cache read only: the runner signs no contribution
    for it, and whatever its code left below ``/out/jit-cache`` never reaches the store another test's entry is in."""
    store = DirJitStore(tmp_path / "jit-store")
    hosted = rig(jit_store=store)
    _run(hosted, tmp_path, "req-1", fake_jit="true")
    stored = sorted(path.relative_to(store.root) for path in store.root.rglob("*"))
    entry = store.root / "snapshots" / "aiter_jit" / JIT_KEY
    os.utime(entry, (1.0, 1.0))

    _, outcome = _run(hosted, tmp_path, "req-2", fake_jit="read_only")

    assert outcome.returncode == 0
    assert sorted(path.relative_to(store.root) for path in store.root.rglob("*")) == stored, "nothing was added"
    assert _fetch(store, tmp_path / "private").snapshot is not None, "the entry the first test made is still served"
    assert entry.stat().st_mtime > 1.0, "the key the test read is noted as in use, so pruning keeps it"


def test_a_read_only_test_on_an_empty_store_leaves_it_empty(rig, tmp_path) -> None:
    store = DirJitStore(tmp_path / "jit-store")
    hosted = rig(jit_store=store)

    _, outcome = _run(hosted, tmp_path, fake_jit="read_only")

    assert outcome.returncode == 0
    assert _fetch(store, tmp_path / "private").snapshot is None and not (tmp_path / "jit-store" / "blobs").exists()


# -- the warning a session that never found the cache warm gives as it closes -------------------------------------

_NEVER_WARM = "found the cache warm"


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if _NEVER_WARM in record.getMessage()]


def test_a_restarted_session_whose_earlier_results_found_the_cache_warm_closes_without_the_warning(
    rig, tmp_path, caplog
) -> None:
    """The process that closes the session accepted one result, a cold one that published; the results an earlier
    process of the same session accepted were warm, and the archive the judgement reads holds them."""
    store = DirJitStore(tmp_path / "jit-store")
    earlier = rig(jit_store=store)
    assert _run(earlier, tmp_path, "req-1", fake_jit="read_only")[1].returncode == 0
    earlier.backend.close()
    restarted = rig(jit_store=store)

    _, outcome = _run(restarted, tmp_path, "req-2", fake_jit="true")
    restarted.backend.close()

    assert outcome.returncode == 0 and (store.root / "blobs").exists(), "the restarted process published"
    assert _warnings(caplog) == []


def test_a_session_none_of_whose_archived_results_found_the_cache_warm_says_so_with_their_number(
    rig, tmp_path, caplog
) -> None:
    store = DirJitStore(tmp_path / "jit-store")
    earlier = rig(jit_store=store)
    _run(earlier, tmp_path, "req-1", fake_jit="true")
    earlier.backend.close()
    restarted = rig(jit_store=store)
    _run(restarted, tmp_path, "req-2", fake_jit="true")
    caplog.clear()

    restarted.backend.close()

    (warning,) = _warnings(caplog)
    assert f"this process published 1 contribution(s) to {store.root}" in warning
    assert "none of the session's 2 archived test result(s)" in warning, "both processes' results are judged"
    assert "judged over the whole session" in warning


def test_a_journal_that_cannot_be_read_at_close_judges_nothing_and_the_close_goes_on(
    rig, tmp_path, caplog, monkeypatch
) -> None:
    """The judgement is a diagnostic: an I/O error reading the journal (shared storage gone stale, say) is logged and
    never fails the session's teardown."""
    store = DirJitStore(tmp_path / "jit-store")
    hosted = rig(jit_store=store)
    _run(hosted, tmp_path, "req-1", fake_jit="true")

    def unreadable():
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(hosted.backend.journal, "records", unreadable)

    hosted.backend.close()

    assert _warnings(caplog) == []
    assert "the journal cannot be read (OSError); the session's archived results are not judged" in caplog.text


# -- serving the cache to the runner (``jit.serve``) ---------------------------------------------------------------


def _received(call) -> dict:
    return json.loads((Path(call.output_dir) / JIT_RECEIVED).read_bytes())


def test_a_runner_is_served_what_an_earlier_test_published_without_ever_seeing_the_store(rig, tmp_path) -> None:
    """The store is the host's: the runner asks for its key, the host proves and packs the snapshot into the sandbox's
    ``/in``, and the runner's own read of what came finds the module an earlier accepted test compiled."""
    store = DirJitStore(tmp_path / "jit-store")
    hosted = rig(jit_store=store)
    _run(hosted, tmp_path, "req-1", fake_jit="true")

    call, outcome = _run(hosted, tmp_path, "req-2", fake_jit_want="true")

    assert outcome.returncode == 0
    received = _received(call)
    assert received["offered"] is True and received["hit"] is True
    assert received["module"] == JIT_MODULE.decode("latin-1")
    assert any("served by the host" in note and "aiter_jit 2 files" in note for note in received["notes"])


def test_a_runner_on_an_empty_store_is_served_nothing_and_goes_on_cold(rig, tmp_path) -> None:
    hosted = rig(jit_store=DirJitStore(tmp_path / "jit-store"))

    call, outcome = _run(hosted, tmp_path, fake_jit_want="true")

    received = _received(call)
    assert outcome.returncode == 0
    assert received["offered"] is True and received["hit"] is False and received["module"] is None
    assert any("served by the host" in note and "nothing" in note for note in received["notes"])


def test_a_host_with_no_cache_does_not_offer_it_so_the_runner_never_waits(rig, tmp_path) -> None:
    call, outcome = _run(rig(), tmp_path, fake_jit_want="true")

    assert outcome.returncode == 0 and _received(call) == {"offered": False}


@pytest.mark.parametrize("offered", [True, False])
def test_each_sent_line_of_the_journal_says_whether_the_runner_was_offered_the_cache(rig, tmp_path, offered) -> None:
    """A runner that served nothing is told apart from one never offered the cache by the journal alone."""
    hosted = rig(jit_store=DirJitStore(tmp_path / "jit-store")) if offered else rig()

    _, outcome = _run(hosted, tmp_path, fake_jit_want="true")

    assert outcome.returncode == 0
    (sent,) = [record for record in hosted.backend.journal.records() if record.state == STATE_SENT]
    assert sent.extra["jit_offered"] is offered


@pytest.mark.parametrize(("store", "recorded"), [(True, True), (False, None)])
def test_a_resend_after_a_restart_records_the_offer_only_when_it_can_tell(rig, tmp_path, store, recorded) -> None:
    """The process that died may have offered the cache before ``READY``; a resend that offers none cannot read ``/in``
    back, so it does not claim the runner was not offered it."""
    hosted = rig()
    call = make_call(tmp_path, point=point_yaml(tmp_path, "req-1.yaml"))
    dying = hosted.another_backend()
    dying._pool.release = lambda runner: None

    def die(handle, spec):
        raise Crash

    dying._upload_blobs = die
    with pytest.raises(Crash):
        dying.run_test(call)
    resumed = hosted.another_backend(jit_store=DirJitStore(tmp_path / "jit-store") if store else None)

    assert resumed.run_test(call).returncode == 0
    (sent,) = [record for record in hosted.backend.journal.records() if record.state == STATE_SENT]
    assert "jit_offered" in sent.extra and sent.extra["jit_offered"] is recorded
