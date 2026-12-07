# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""That the long-context check is on by default, with the set staged for the model at its own context limit.

Which tests run it is in ``test_check_triggers.py`` and ``test_check_lines.py``; ``off`` is in
``test_long_context_option.py``."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from hyperloom.measure.long_context.build import DEFAULT_SEED, build_entry
from hyperloom.measure.long_context.plan import LENGTH_BOUND
from hyperloom.measure.long_context.prompts import PromptSetError
from hyperloom.measure.long_context.tests.support import LENGTH, encode
from hyperloom_multibranch.toolbox import long_context as long_context_module
from hyperloom_multibranch.toolbox.long_context import (
    LONG_CONTEXT_ENV,
    LongContextSetup,
    ServedLongContext,
    default_long_context,
    environment_long_context,
)

#: A context limit whose set, less the 128 tokens an answer may have, is the test sets' length.
MODEL_LIMIT = LENGTH + 128


# --- switched on ---------------------------------------------------------------------------------------------------


def _model(tmp_path: Path, limit: int | None = MODEL_LIMIT) -> Path:
    model = tmp_path / "model"
    model.mkdir(parents=True)
    (model / "tokenizer.json").write_bytes(b'{"model": "fake"}')
    (model / "config.json").write_text(json.dumps({} if limit is None else {"max_position_embeddings": limit}))
    return model


def _environ(cache: Path, **values: str) -> dict[str, str]:
    return {"HYPERLOOM_RUNNER_CACHE": str(cache), **values}


def _staged(model: Path, cache: Path, length: int = LENGTH, seed: int = DEFAULT_SEED) -> LongContextSetup:
    entry = build_entry(model, cache, length=length, seed=seed, encode=encode)
    return LongContextSetup(entry.key, entry.prompts_sha256, length, LENGTH_BOUND)


def _default_at(environ: dict[str, str], model: Path | None = None, served: int | None = None) -> object:
    """The set the environment gives a test whose launch serves ``served`` tokens (``None``: it states none)."""
    found = environment_long_context(environ, model)
    assert isinstance(found, ServedLongContext)
    return found.at(served)


def test_nothing_named_turns_the_check_on_with_the_set_built_for_the_model_at_its_own_limit(tmp_path: Path) -> None:
    model, cache = _model(tmp_path), tmp_path / "cache"
    _staged(model, cache, length=LENGTH + 64)  # a set built for another served context is not the default one
    _staged(model, cache, seed=DEFAULT_SEED + 1)
    default = _staged(model, cache)

    assert _default_at(_environ(cache), model) == default
    assert _default_at(_environ(cache, MODEL_PATH=str(model))) == default, "a session's MODEL_PATH"
    assert _default_at(_environ(cache, **{LONG_CONTEXT_ENV: " "}), model) == default


def test_a_model_whose_set_is_not_staged_leaves_the_check_off_saying_so_unless_the_toolbox_stages_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, cache = _model(tmp_path), tmp_path / "cache"
    with caplog.at_level(logging.WARNING):
        assert default_long_context(model, _environ(cache)) is None
    assert "is not staged in the runner cache: the toolbox does not stage it" in caplog.text

    def built(model_dir: Path, root: Path, *, length: int) -> object:
        return build_entry(model_dir, root, length=length, encode=encode)

    monkeypatch.setattr(long_context_module, "build_entry", built)
    staged = default_long_context(model, _environ(cache), stage=True)

    assert staged is not None and staged.length == LENGTH
    assert default_long_context(model, _environ(cache)) == staged, "staged where the runners read it"


def test_a_staging_that_fails_leaves_the_check_off_with_one_warning_that_says_why(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_tokenizer(model_dir: Path, root: Path, *, length: int) -> object:
        raise PromptSetError("the transformers library is needed to read the model's tokenizer")

    monkeypatch.setattr(long_context_module, "build_entry", no_tokenizer)

    with caplog.at_level(logging.INFO, logger=long_context_module.__name__):
        assert default_long_context(_model(tmp_path), _environ(tmp_path / "cache"), stage=True) is None

    [record] = caplog.records
    assert record.levelname == "WARNING" and record.getMessage().endswith(
        "is not staged in the runner cache: staging it failed"
    )
    assert record.exc_info is not None and isinstance(record.exc_info[1], PromptSetError)


@pytest.mark.parametrize(
    ("limit", "tokenizer", "said"),
    [
        (None, True, "the model's tokenizer or context limit cannot be read"),
        (MODEL_LIMIT, False, "the model's tokenizer or context limit cannot be read"),
    ],
    ids=["no-context-limit", "no-tokenizer"],
)
def test_a_model_whose_limit_or_tokenizer_cannot_be_read_leaves_the_check_off_saying_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, limit, tokenizer, said
) -> None:
    model = _model(tmp_path, limit)
    if not tokenizer:
        (model / "tokenizer.json").unlink()

    with caplog.at_level(logging.WARNING):
        assert default_long_context(model, _environ(tmp_path / "cache"), stage=True) is None
    assert said in caplog.text


def test_a_toolbox_of_no_model_runs_no_check(tmp_path: Path) -> None:
    assert environment_long_context(_environ(tmp_path)) is None
