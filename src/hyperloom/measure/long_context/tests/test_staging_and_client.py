# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The offline entry of a prompt set, the tokenizer files it is keyed by, and the bounded request a check sends."""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import stat
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

from hyperloom.measure.long_context import build, client, staging
from hyperloom.measure.long_context.client import CompletionError, complete_text, discover_model
from hyperloom.measure.long_context.prompts import PromptSetError
from hyperloom.measure.long_context.staging import EVALSETS_DIR, MANIFEST_NAME, cache_root, load_prompt_set
from hyperloom.measure.long_context.tests.support import LENGTH, MODEL, FakeServer, LocalServer, prompt_set, staged_plan
from hyperloom.measure.runner import cache_layout

_INPUTS = {"seed": 1, "length": LENGTH, "tokenizer": {"fake": "0" * 64}}


def _staged_modes(root: Path, umask: int) -> tuple[staging.StagedEntry, dict[str, int]]:
    previous = os.umask(umask)
    try:
        entry = staging.stage_entry(root, prompt_set(), _INPUTS)
    finally:
        os.umask(previous)
    return entry, {
        path.relative_to(root).as_posix(): stat.S_IMODE(path.stat().st_mode)
        for path in (
            entry.path.parent,
            entry.path,
            entry.path / "data",
            entry.path / "manifest",
            entry.path / "data" / "prompts.jsonl",
        )
    }


def test_below_a_shared_root_an_entry_is_readable_by_every_account_whatever_the_umask(tmp_path: Path) -> None:
    """A runner sandbox reads the entry as an account of its own; the next account of a run's group stages beside it."""
    root = tmp_path / "cache"
    root.mkdir()
    root.chmod(0o2775)
    if not root.stat().st_mode & stat.S_ISGID:
        pytest.skip("this filesystem does not keep the setgid bit for the test user")

    entry, modes = _staged_modes(root, 0o077)

    assert modes == {
        "evalsets": 0o2775,
        f"evalsets/{entry.key}": 0o755,
        f"evalsets/{entry.key}/data": 0o755,
        f"evalsets/{entry.key}/manifest": 0o644,
        f"evalsets/{entry.key}/data/prompts.jsonl": 0o644,
    }
    assert [path.name for path in entry.path.parent.iterdir()] == [entry.key], "no half-built entry is left beside it"


@pytest.mark.parametrize(("umask", "directory", "file"), [(0o077, 0o700, 0o600), (0o022, 0o755, 0o644)])
def test_below_a_root_of_one_account_the_umask_decides_an_entrys_modes(tmp_path: Path, umask, directory, file) -> None:
    """Anywhere but shared storage an entry is as private as the account keeps its files: nothing widens it."""
    root = tmp_path / "cache"
    root.mkdir()
    root.chmod(0o755)

    entry, modes = _staged_modes(root, umask)

    assert modes == {
        "evalsets": directory,
        f"evalsets/{entry.key}": directory,
        f"evalsets/{entry.key}/data": directory,
        f"evalsets/{entry.key}/manifest": file,
        f"evalsets/{entry.key}/data/prompts.jsonl": file,
    }


def test_the_cache_directory_is_the_one_the_runner_cache_layout_names() -> None:
    assert (staging.CACHE_ENV, staging.DEFAULT_CACHE_DIR) == (cache_layout.CACHE_ENV, cache_layout.DEFAULT_CACHE_DIR)
    assert str(cache_root({})) == "/runner-cache"


def test_an_entry_whose_prompts_file_was_changed_after_staging_is_refused(tmp_path: Path) -> None:
    plan = staged_plan(tmp_path)
    data = tmp_path / EVALSETS_DIR / plan.prompt_set / "data" / "prompts.jsonl"
    data.write_bytes(data.read_bytes().replace(b"niah_single", b"common_words", 1))

    with pytest.raises(PromptSetError, match="not what its manifest recorded"):
        load_prompt_set(plan, {"HYPERLOOM_RUNNER_CACHE": str(tmp_path)})


def test_an_entry_with_no_manifest_is_unfinished_and_is_not_used(tmp_path: Path) -> None:
    plan = staged_plan(tmp_path)
    (tmp_path / EVALSETS_DIR / plan.prompt_set / MANIFEST_NAME).unlink()

    with pytest.raises(PromptSetError, match="not staged, or unfinished"):
        load_prompt_set(plan, {"HYPERLOOM_RUNNER_CACHE": str(tmp_path)})
    with pytest.raises(PromptSetError, match="not staged, or unfinished"):
        staging.recorded_sha256(tmp_path / EVALSETS_DIR / plan.prompt_set)


def test_the_manifest_records_the_prompts_file_it_names(tmp_path: Path) -> None:
    plan = staged_plan(tmp_path)
    manifest = json.loads((tmp_path / EVALSETS_DIR / plan.prompt_set / MANIFEST_NAME).read_text())

    assert manifest["prompts"]["file"] == "data/prompts.jsonl"
    assert manifest["prompts"]["sha256"] == plan.prompts_sha256


def test_a_model_directory_with_no_tokenizer_files_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PromptSetError, match="none of the tokenizer files"):
        build.tokenizer_hashes(tmp_path)


def test_the_builder_says_so_when_the_tokenizer_library_is_missing(tmp_path: Path, monkeypatch, capsys) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer.json").write_text("{}")
    monkeypatch.setitem(sys.modules, "transformers", None)

    assert build.main(["--model", str(model), "--cache", str(tmp_path / "cache"), "--length", str(LENGTH)]) == 1
    assert "transformers" in capsys.readouterr().err


def test_a_tokenizer_the_library_cannot_load_is_a_prompt_set_error(tmp_path: Path, monkeypatch) -> None:
    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, local_files_only):
            raise ValueError("Unrecognized tokenizer class")

    monkeypatch.setitem(sys.modules, "transformers", type(sys)("transformers"))
    monkeypatch.setattr(sys.modules["transformers"], "AutoTokenizer", AutoTokenizer, raising=False)

    with pytest.raises(PromptSetError, match="ValueError: Unrecognized tokenizer class"):
        build.huggingface_encoder(tmp_path)


class _Trickling(LocalServer):
    """A server that answers a completion one byte every ``trickle_sec``: it never idles for long, yet never finishes."""

    def __init__(self, trickle_sec: float) -> None:
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                return

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                raw = json.dumps({"choices": [{"text": "x" * 64, "finish_reason": "length"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                for byte in raw:
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    time.sleep(trickle_sec)

        super().__init__(Handler)


def test_a_server_that_trickles_its_answer_cannot_hold_a_request_past_its_deadline() -> None:
    with _Trickling(trickle_sec=0.25) as server:
        began = time.monotonic()

        with pytest.raises(CompletionError, match="did not finish within its time"):
            complete_text(server.base_url, MODEL, "a prompt", max_new_tokens=2, timeout_sec=1.0)

        assert time.monotonic() - began < 5, "the socket timeout alone would wait the whole answer"


def test_the_client_reads_the_model_the_server_lists_and_refuses_a_server_that_is_not_there() -> None:
    with FakeServer() as server:
        assert discover_model(server.base_url, 5) == MODEL
    with pytest.raises(CompletionError, match="request failed"):
        complete_text("http://127.0.0.1:1", MODEL, "a prompt", max_new_tokens=4, timeout_sec=1)


def test_a_reply_cut_short_by_a_dying_server_is_a_failed_request(monkeypatch) -> None:
    def cut_short(source, timeout_sec):
        raise http.client.IncompleteRead(b'{"choi', 512)

    monkeypatch.setattr(client, "_read_json", cut_short)

    with pytest.raises(CompletionError, match="request failed: IncompleteRead"):
        complete_text("http://127.0.0.1:1", MODEL, "a prompt", max_new_tokens=4, timeout_sec=1)


@pytest.mark.parametrize("stop", [KeyboardInterrupt, asyncio.CancelledError, SystemExit])
def test_a_stop_raised_on_a_requests_own_thread_reaches_the_caller_as_it_was(monkeypatch, stop) -> None:
    raised = stop()
    ended: list[BaseException | None] = []

    def read(source, timeout_sec):
        raise raised

    monkeypatch.setattr(client, "_read_json", read)
    monkeypatch.setattr(threading, "excepthook", lambda args: ended.append(args.exc_value))

    with pytest.raises(stop) as caught:
        discover_model("http://127.0.0.1:1", 5)

    assert caught.value is raised, "a stop is neither wrapped in a CompletionError nor replaced by a timeout"
    assert ended == [raised], "and the request's own thread does not swallow it"
