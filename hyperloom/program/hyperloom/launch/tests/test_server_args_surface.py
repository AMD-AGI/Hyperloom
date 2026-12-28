# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``server_args`` exposes none of the argv semantics that ``inference_suite.argv`` owns."""

from __future__ import annotations

import inspect

import pytest

from hyperloom.launch import server_args
from inference_suite import argv

_PRE_MOVE_PRIVATE_NAMES = ("_split_args_preserving_json", "_reserialize_json_blobs", "_parse_removal_specs")


@pytest.mark.parametrize("name", sorted({*argv.__all__, *_PRE_MOVE_PRIVATE_NAMES}))
def test_moved_name_is_not_on_server_args(name):
    assert not hasattr(server_args, name)


def test_no_server_args_attribute_aliases_an_argv_function():
    owned = {id(obj) for name in argv.__all__ if callable(obj := getattr(argv, name))}
    aliases = [
        name
        for name, obj in vars(server_args).items()
        if not inspect.ismodule(obj) and callable(obj) and id(obj) in owned
    ]
    assert aliases == []
