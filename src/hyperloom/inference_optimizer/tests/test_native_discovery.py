# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The section that tells a specialist of a checkout-built server how to find its gains."""

from __future__ import annotations

from pathlib import Path


from hyperloom.common.outside_facts import NATIVE_AUX_MODEL_FLAGS, NATIVE_SERVING
from hyperloom.common.tests.handed_names import (
    identifiers_named,
    knob_words_named,
    pull_requests_named,
    server_options_named,
)
from hyperloom.specialist_prompts.native_discovery import OptionList, gpu_kernel_dirs, native_discovery

_CARRIED = "your task ends with them."
_LOGS = "under /session/runs"

#: A line llama-server logged when a request ended, at its default verbosity.
_LLAMA_SERVER_LOG = (
    "10.44.529.863 I slot print_timing: id  0 | task 6888 |        eval time =   15449.58 ms /   512 tokens "
    "(   30.23 ms per token,    33.08 tokens per second)"
)


#: The option list of a session whose server takes 212 options, 15 of them set by its launch.
_OPTIONS = OptionList(Path("/session/server_options.json"), total=212, unset=197)


def _section(options: OptionList | None = None) -> str:
    return native_discovery("llamacpp", carried=_CARRIED, logs=_LOGS, options=options)


def test_the_section_names_the_directories_of_the_files_the_component_s_kernel_knobs_are_set_in():
    dirs = gpu_kernel_dirs("llamacpp")

    assert dirs and all(directory in _section() for directory in dirs)


#: What the rule pack states of the server, which the section repeats.
_STATED = " ".join((*NATIVE_SERVING["llamacpp"].values(), *NATIVE_AUX_MODEL_FLAGS["llamacpp"]))


def test_the_section_names_of_the_server_only_what_the_rule_pack_states_of_it():
    """An option, a kernel constant or a pull request the section named would be the answer handed over."""
    section = _section(_OPTIONS)

    assert server_options_named(section) == server_options_named(_STATED)
    assert identifiers_named(section) <= identifiers_named(_STATED) | {_OPTIONS.file.stem}
    assert not knob_words_named(section) and not pull_requests_named(section)


_FINDINGS = "runtime findings for /s/server.log [llamacpp]" + chr(10) + "    " + _LLAMA_SERVER_LOG
_PATCH_WITH_CARDS = {"worktree_base": "/f", "workspace_path": "/ws/worktree", "allocated_gpu_ids": [3]}


_KNOB_TUNE = "python -m hyperloom.measure.runner.native.knob_tune"
