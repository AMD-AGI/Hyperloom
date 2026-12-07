# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Acceptance refuses a candidate whose launch changes the model's weight precision from the session's root recipe,
before anything compiles or queues; intermediates (the KV cache, attention, fusions, env vars) may change."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.contracts.measurement import Purpose
from hyperloom.contracts.recipe import ConfigDelta, LaunchConfig, Recipe, RecipeDelta, apply
from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.toolbox.acceptance import DELTA_NOT_APPLICABLE_CODE
from hyperloom_multibranch.toolbox.tests.helpers import IMAGE, PARENT, FakeRepo, build, req
from hyperloom_multibranch.toolbox.weight_precision import weight_precision_changes

ROOT = "r0"
SAME_PRECISION = "the weight precision of the session cannot change"


def _recipe(server_args: str = "", **launch: object) -> Recipe:
    launch_config = LaunchConfig(server_args=server_args, **launch)  # type: ignore[arg-type]
    return Recipe(base_image_digest=IMAGE, launch=launch_config)


def _repo(root_args: str = "", parent_args: str | None = None) -> FakeRepo:
    """A repository whose root holds ``root_args`` and whose parent ``PARENT`` holds ``parent_args`` (the root's when
    ``None``)."""
    repo = FakeRepo(_recipe(root_args if parent_args is None else parent_args))
    repo.recipes[ROOT] = _recipe(root_args)
    repo.root_commit = ROOT
    return repo


def _delta(server_args: str = "", **config: object) -> RecipeDelta:
    return RecipeDelta(config=ConfigDelta(server_args=server_args, **config))  # type: ignore[arg-type]


async def _refusal(tmp_path: Path, repo: FakeRepo, change: RecipeDelta, **fields: object) -> RequestRejected | None:
    """The refusal of a request carrying ``change`` on ``PARENT``, ``None`` when it is accepted."""
    rig = build(tmp_path, repo=repo)
    try:
        await rig.toolbox.submit_test(req(change=change, **fields))
    except RequestRejected as refused:
        assert rig.planner.calls == [], "a refused request must not reach the compiler"
        assert rig.blackboard._state().requests == {}, "a refused request must write nothing to the blackboard"
        assert rig.toolbox._log.entries() == [], "a refused request must not queue"
        return refused
    finally:
        await rig.toolbox.close()
    return None


async def _refused_naming(tmp_path: Path, repo: FakeRepo, change: RecipeDelta, *changes: str) -> None:
    refused = await _refusal(tmp_path, repo, change)
    assert refused is not None, "a change of the weight precision was accepted"
    assert refused.code == DELTA_NOT_APPLICABLE_CODE
    assert SAME_PRECISION in str(refused)
    assert f"commit {ROOT}" in str(refused)
    for change_named in changes:
        assert change_named in str(refused)


# --- each setting: added, changed, removed ---------------------------------------------------------------------------

MODELOPT_PATHS = ("checkpoint-restore-path", "checkpoint-save-path", "export-path")


# --- a flag in every form its framework reads as it ------------------------------------------------------------------


# --- what is not a change ------------------------------------------------------------------------------------------


async def test_a_quantization_config_given_another_value_is_refused(tmp_path: Path) -> None:
    root = '--quantization-config {"b":1,"a":[2,3]}'
    change = _delta('--quantization-config \'{"a": [2, 4], "b": 1}\'')
    await _refused_naming(
        tmp_path, _repo(root), change, '--quantization-config: {"a":[2,3],"b":1} -> {"a":[2,4],"b":1}'
    )


# --- the root, not the parent --------------------------------------------------------------------------------------


# --- the comparison itself -----------------------------------------------------------------------------------------


def _changes(before: str, after: str) -> list[str]:
    return weight_precision_changes(LaunchConfig(server_args=before), LaunchConfig(server_args=after))


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("--quantization=fp8", "--quantization fp8", []),
        ("-q fp8", "--quantization fp8", []),
        ("-q fp8 --quantization fp8", "--quantization fp8", []),
        ("--dtype bfloat16 --dtype bfloat16", "--dtype bfloat16", []),
        ('--quantization-config {"b":1,"a":2}', '--quantization-config {"a":2,"b":1}', []),
        ("--max-num-seqs 8 --kv-cache-dtype fp8", "--kv-cache-dtype auto", []),
        ("", "--quantization", ["--quantization: (not set) -> (on)"]),
        (
            "--dtype bfloat16",
            "--dtype bfloat16 --dtype float16",
            ["--dtype: bfloat16 -> bfloat16 | float16 (float16 in effect)"],
        ),
        ("--model /a", "--model-path /b", ["the checkpoint: /a -> /b"]),
        ("--quantization-config a.json", "--quantization-config b.json", ["--quantization-config: a.json -> b.json"]),
        ("--quantization-config [1,2]", "--quantization-config [2,1]", ["--quantization-config: [1,2] -> [2,1]"]),
        ("--dtype -1", "--dtype 1", ["--dtype: -1 -> 1"]),
        ("--quantization", "--quantization=", ["--quantization: (on) -> ''"]),
        # A prefix that several settings' spellings begin is each of them: argparse refuses it where the framework
        # has several of those options, and reads it as the one where it has one.
        (
            "",
            "--quantization- x",
            ["--quantization-config: (not set) -> x", "--quantization-param-path: (not set) -> x"],
        ),
        (
            "",
            "--mod /m",
            [
                *(f"--modelopt-{name}: (not set) -> /m" for name in MODELOPT_PATHS),
                "--modelopt-quant: (not set) -> /m",
                "the checkpoint: (not set) -> /m",
            ],
        ),
        ("", "-- --max-num-seqs 8", []),
    ],
)
def test_the_comparison_reads_flags_and_their_values(before: str, after: str, expected: list[str]) -> None:
    assert _changes(before, after) == expected


def test_a_removal_is_read_in_every_form_of_its_flag() -> None:
    removed = LaunchConfig(remove_args=("--quantization_config",))
    assert weight_precision_changes(LaunchConfig(), removed) == ["--quantization-config: (not set) -> <removed>"]


# --- the override flags: what they set under a weight-precision key -------------------------------------------------

HF = "--hf-overrides (compression_config, dtype, quantization_config, torch_dtype)"
JSON_ARGS = "--json-model-override-args (compression_config, dtype, quantization_config, torch_dtype)"

#: A candidate launch that sets a weight-precision key through an override flag, on a root that sets none, and the
#: change it is refused for.
OVERRIDES_ADDED = [
    ('--hf-overrides \'{"torch_dtype": "float16"}\'', f'{HF}: (not set) -> torch_dtype="float16"'),
    ('--hf-overrides \'{"dtype": "float16"}\'', f'{HF}: (not set) -> dtype="float16"'),
    (
        '--hf-overrides \'{"quantization_config": {"quant_method": "fp8"}}\'',
        f'{HF}: (not set) -> quantization_config={{"quant_method":"fp8"}}',
    ),
    # compressed-tensors' key, which vLLM and SGLang read when quantization_config is absent.
    (
        '--hf-overrides \'{"compression_config": {"format": "float-quantized"}}\'',
        f'{HF}: (not set) -> compression_config={{"format":"float-quantized"}}',
    ),
    (
        '--json-model-override-args \'{"compression_config": {"format": "float-quantized"}}\'',
        f'{JSON_ARGS}: (not set) -> compression_config={{"format":"float-quantized"}}',
    ),
    # A null counts too: it drops a compressed-tensors checkpoint's quantization config.
    ("--hf-overrides '{\"compression_config\": null}'", f"{HF}: (not set) -> compression_config=null"),
    (
        '--hf-overrides \'{"text_config": {"compression_config": {"format": "float-quantized"}}}\'',
        f'{HF}: (not set) -> text_config.compression_config={{"format":"float-quantized"}}',
    ),
    (
        "--hf-overrides.compression_config.format float-quantized",
        f'{HF}: (not set) -> compression_config={{"format":"float-quantized"}}',
    ),
    (
        "--hf-overrides.text_config.compression_config.format float-quantized",
        f'{HF}: (not set) -> text_config.compression_config={{"format":"float-quantized"}}',
    ),
    # At any depth of the value, through objects and arrays.
    (
        '--json-model-override-args \'{"text_config": {"quantization_config": {}}}\'',
        f"{JSON_ARGS}: (not set) -> text_config.quantization_config={{}}",
    ),
    (
        '--json-model-override-args \'{"layers": [{"torch_dtype": "float16"}]}\'',
        f'{JSON_ARGS}: (not set) -> layers[0].torch_dtype="float16"',
    ),
    # vLLM's dotted form: its path ends at a key or passes through one, or its JSON value holds one.
    ("--hf-overrides.torch_dtype float16", f'{HF}: (not set) -> torch_dtype="float16"'),
    ("--hf-overrides.torch_dtype=float16", f'{HF}: (not set) -> torch_dtype="float16"'),
    ("--hf_overrides.torch_dtype float16", f'{HF}: (not set) -> torch_dtype="float16"'),
    ("--hf-overrides.text_config.torch_dtype float16", f'{HF}: (not set) -> text_config.torch_dtype="float16"'),
    (
        "--hf-overrides.quantization_config.quant_method fp8",
        f'{HF}: (not set) -> quantization_config={{"quant_method":"fp8"}}',
    ),
    ('--hf-overrides.text_config \'{"dtype": "float16"}\'', f'{HF}: (not set) -> text_config.dtype="float16"'),
    ("--hf-overrides.text_config.dtype+ float16", f'{HF}: (not set) -> text_config.dtype=["float16"]'),
    # A prefix of an override flag is that flag.
    ('--hf-over \'{"torch_dtype": "float16"}\'', f'{HF}: (not set) -> torch_dtype="float16"'),
    ('--json-model \'{"dtype": "float16"}\'', f'{JSON_ARGS}: (not set) -> dtype="float16"'),
    # A value that is not JSON counts by its text when the text names a key.
    ("--hf-overrides torch_dtype=float16", f"{HF}: (not set) -> (unparsed) torch_dtype=float16"),
    (
        "--json-model-override-args {torch_dtype=float16}",
        f"{JSON_ARGS}: (not set) -> (unparsed) {{torch_dtype=float16}}",
    ),
    ("--hf-overrides compression_config=null", f"{HF}: (not set) -> (unparsed) compression_config=null"),
]


@pytest.mark.parametrize(("server_args", "change"), OVERRIDES_ADDED)
async def test_an_override_that_sets_a_weight_precision_key_is_refused(
    tmp_path: Path, server_args: str, change: str
) -> None:
    await _refused_naming(tmp_path, _repo(), _delta(server_args), change)


async def test_an_override_flag_removed_from_the_resolved_launch_is_refused(tmp_path: Path) -> None:
    """What the resolved launch's override sets cannot be read, so neither can what its removal changes."""
    removal = _delta("--max-num-seqs 64", remove_args=("--hf-overrides",))
    await _refused_naming(tmp_path, _repo(), removal, f"{HF}: (not set) -> <removed>")


@pytest.mark.parametrize(
    ("root_args", "server_args"),
    [
        ("", "--hf-overrides '{\"max_position_embeddings\": 65536}'"),
        ("", "--hf-overrides.rope_scaling.factor 2"),
        ("", "--hf-overrides.text_config.max_position_embeddings 4096"),
        ("", '--json-model-override-args \'{"rope_scaling": {"type": "yarn", "factor": 4}}\''),
        # A JSON key that only contains a key's name is not that key; only a value that is not JSON counts by its text.
        ("", '--hf-overrides \'{"kv_cache_dtype": "fp8"}\''),
        ("", "--hf-overrides max_position_embeddings=65536"),
        # vLLM reads a dotted value that is not JSON as its text: these set a string under a key that is none of them.
        ("", "--hf-overrides.text_config torch_dtype=float16"),
        ("", "--hf-overrides.max_position_embeddings dtype"),
        (
            '--hf-overrides \'{"torch_dtype": "bfloat16", "max_position_embeddings": 32768}\'',
            '--hf-overrides \'{"max_position_embeddings": 65536, "torch_dtype": "bfloat16"}\'',
        ),
        ('--hf-overrides \'{"torch_dtype": "bfloat16"}\'', "--hf-overrides.torch_dtype bfloat16"),
        # Given more than once: vLLM merges the dotted occurrences of one spelling, ``_`` read as ``-``, into one value.
        ("--hf-overrides.torch_dtype bfloat16", "--hf-overrides.max_position_embeddings 4096"),
        ("--hf-overrides.torch_dtype bfloat16", "--hf_overrides.max_position_embeddings 4096"),
        # Given more than once, no occurrence sets a key.
        ("--hf-overrides '{\"max_position_embeddings\": 32768}'", "--hf_overrides '{\"rope_theta\": 1000000}'"),
        ("--hf-overrides '{\"max_position_embeddings\": 32768}'", "--hf-overrides.rope_theta 1000000"),
        # Given more than once, every occurrence sets the root's value under the keys.
        (
            '--hf-overrides \'{"torch_dtype": "bfloat16"}\'',
            '--hf_overrides \'{"torch_dtype": "bfloat16", "max_position_embeddings": 4096}\'',
        ),
    ],
)
async def test_an_override_that_keeps_what_the_root_sets_under_the_keys_is_accepted(
    tmp_path: Path, root_args: str, server_args: str
) -> None:
    assert await _refusal(tmp_path, _repo(root_args), _delta(server_args)) is None


# --- an override flag given more than once ---------------------------------------------------------------------------


def test_dotted_occurrences_merge_as_vllm_merges_them() -> None:
    assert _changes("--hf-overrides.a.dtype+ x", "--hf-overrides.a.dtype+ x --hf-overrides.a.dtype+=y") == [
        f'{HF}: a.dtype=["x"] -> a.dtype=["x","y"]'
    ]
    nested = '--hf-overrides \'{"text_config": {"torch_dtype": "bfloat16"}}\''
    assert _changes(nested, "--hf-overrides.text_config.torch_dtype bfloat16") == []
    assert _changes(nested, "--hf-overrides.text_config.torch_dtype bfloat16 --hf-overrides.text_config.x 1") == []


# --- two values of a setting: the one in effect ----------------------------------------------------------------------


def test_a_removal_from_the_resolved_launch_comes_before_the_launch_own_flags() -> None:
    """The launch's own flags come after the resolved launch's, whatever it removes from that: float16 is served, then
    bfloat16."""
    before = LaunchConfig(server_args="--dty bfloat16 --dtyp float16", remove_args=("--dtype",))
    after = LaunchConfig(server_args="--dtyp float16 --dty bfloat16", remove_args=("--dtype",))
    assert weight_precision_changes(before, after) == [
        "--dtype: <removed> | bfloat16 | float16 (float16 in effect) -> "
        "<removed> | bfloat16 | float16 (bfloat16 in effect)"
    ]


# --- vLLM's dotted flag takes the next word as its value, whatever it is ---------------------------------------------


# --- -O<rest> is --optimization-level <rest> -------------------------------------------------------------------------


# --- a launch the frameworks read in two ways ------------------------------------------------------------------------

AMBIGUOUS = "ambiguous between frameworks"


def _composed(repo: FakeRepo, change: RecipeDelta) -> tuple[LaunchConfig, LaunchConfig]:
    """The root's launch and the candidate's, as acceptance composes them."""
    return apply(repo.recipes[ROOT], RecipeDelta()).launch, apply(repo.recipes[PARENT], change).launch


async def _refused_as_ambiguous(
    tmp_path: Path, repo: FakeRepo, change: RecipeDelta, pair: str, **fields: object
) -> None:
    refused = await _refusal(tmp_path, repo, change, **fields)
    assert refused is not None, "a launch the frameworks read in two ways was accepted"
    assert refused.code == DELTA_NOT_APPLICABLE_CODE
    assert AMBIGUOUS in str(refused)
    assert "(--flag.key=value)" in str(refused)
    assert repr(pair) in str(refused), str(refused)


#: A candidate that adds a word that begins with ``-`` and holds a ``.`` but no ``=``, right before a word that begins
#: with ``-``, on a root that does not give the pair, and the pair. The comparison alone accepts each: it reads the pair
#: one way (a dotted flag takes the next word, a number is a value, ``-O3.0`` is ``--optimization-level 3.0``), and a
#: framework that reads it the other way serves another precision.
READ_TWO_WAYS = [
    ("", _delta("--hf-overrides.foo -qfp8"), "--hf-overrides.foo -qfp8"),
    ("", _delta("-cc.custom_ops+ -qfp8"), "-cc.custom_ops+ -qfp8"),
    ("--quantization fp8", _delta("-O3.0 -qfp8", remove_args=("--quantization",)), "-O3.0 -qfp8"),
    ("--dtype float16", _delta("-0.5 --dtype float16", remove_args=("--dtype",)), "-0.5 --dtype"),
    ("--dtype float16", _delta("-0.0 --dtype float16", remove_args=("--dtype",)), "-0.0 --dtype"),
    ("--dtype float16", _delta("-.5 --dtype float16", remove_args=("--dtype",)), "-.5 --dtype"),
    ("--dtype float16", _delta("-1. --dtype float16", remove_args=("--dtype",)), "-1. --dtype"),
    ("--quantization fp8", _delta("--served-model-name a -0.5 -qfp8", remove_args=("--quantization",)), "-0.5 -qfp8"),
    # The composed launch writes ``--flag=-0.5`` as ``--flag -0.5``.
    ("--dtype float16", _delta("--some-flag=-0.5 --dtype float16", remove_args=("--dtype",)), "-0.5 --dtype"),
    # The root gives the word with another word after it, or as its last.
    (
        "--served-model-name a -0.5 --max-num-seqs 32",
        _delta("--enable-x", remove_args=("--max-num-seqs",)),
        "-0.5 --enable-x",
    ),
    ("--some-flag -0.5", _delta("--max-num-seqs 64"), "-0.5 --max-num-seqs"),
]


@pytest.mark.parametrize(("root_args", "change", "pair"), READ_TWO_WAYS)
async def test_a_candidate_that_adds_a_word_read_two_ways_is_refused(
    tmp_path: Path, root_args: str, change: RecipeDelta, pair: str
) -> None:
    repo = _repo(root_args)
    assert weight_precision_changes(*_composed(repo, change)) == [], "the comparison alone refuses this candidate"
    await _refused_as_ambiguous(tmp_path, repo, change, pair)


@pytest.mark.parametrize("purpose", [Purpose.BASELINE, Purpose.INTEGRATION])
async def test_the_root_launch_read_two_ways_is_the_session_own(tmp_path: Path, purpose: Purpose) -> None:
    repo = _repo("--hf-overrides.foo -qfp8 --served-model-name a -0.5 --dtype float16 -O3.0 -qfp8")
    assert await _refusal(tmp_path, repo, RecipeDelta(), purpose=purpose) is None


# --- options of the frameworks that a spelling only begins, or that only begin one ---------------------------------


# --- the load format: a change only among the speed-only ones is none -----------------------------------------------


#: A launch refuses a bare positional word, but takes a number after a flag as one of its values.
@pytest.mark.parametrize(
    "server_args", ["--load-format auto -1", "--load-format safetensors -0.5", "--load-format pt 1"]
)
async def test_a_load_format_of_several_words_is_refused(tmp_path: Path, server_args: str) -> None:
    await _refused_naming(tmp_path, _repo(), _delta(server_args), "--load-format: (not set) -> ")
