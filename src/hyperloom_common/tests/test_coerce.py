# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math

import pytest

from hyperloom_common.coerce import (
    first_str,
    optional_positive_float,
    optional_positive_int,
    to_float,
    to_int,
    to_mapping,
    to_str_list,
)


class TestToStrList:
    @pytest.mark.parametrize("value", [None, "   "], ids=["none", "blank_string"])
    def test_none_or_blank_is_empty(self, value):
        assert to_str_list(value) == []

    def test_string_stripped(self):
        assert to_str_list("  a  ") == ["a"]

    def test_iterable_stripped_and_filtered(self):
        assert to_str_list(["a ", " ", "b"]) == ["a", "b"]

    @pytest.mark.parametrize("value,expected", [(42, ["42"]), (False, ["False"])], ids=["int", "falsy_bool"])
    def test_scalar_coerced(self, value, expected):
        assert to_str_list(value) == expected


class TestToFloat:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (1, 1.0),
            (1.5, 1.5),
            ("2.5", 2.5),
            ("  3.0  ", 3.0),
            (-4, -4.0),
        ],
    )
    def test_parses(self, value, expected):
        assert to_float(value) == expected

    @pytest.mark.parametrize("value", [None, True, False, "abc", "", object(), [1]])
    def test_rejects_to_default_none(self, value):
        assert to_float(value) is None

    def test_bool_rejected_even_though_int_subclass(self):
        assert to_float(True) is None
        assert to_float(False) is None

    def test_custom_default(self):
        assert to_float("nope", default=0.0) == 0.0
        assert to_float(None, default=-1.0) == -1.0


class TestToInt:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (1, 1),
            ("2", 2),
            ("  3  ", 3),
            (-4, -4),
        ],
    )
    def test_parses(self, value, expected):
        assert to_int(value) == expected

    @pytest.mark.parametrize("value", [None, True, False, "abc", "", "1.5"])
    def test_non_int_string_and_float_string_reject(self, value):
        # A float string like "1.5" is not a valid int(); a real float truncates.
        assert to_int(value) is None

    def test_real_float_truncates(self):
        assert to_int(2.9) == 2

    def test_custom_default(self):
        assert to_int("nope", default=0) == 0


class TestOptionalPositiveInt:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (5, 5),
            ("10", 10),
            (" 3 ", 3),
        ],
    )
    def test_positive(self, value, expected):
        assert optional_positive_int(value) == expected

    @pytest.mark.parametrize("value", [0, -1, "0", "-5", None, True, "x", ""])
    def test_non_positive_or_invalid_to_default(self, value):
        assert optional_positive_int(value) is None

    def test_custom_default(self):
        assert optional_positive_int(0, default=1) == 1


class TestOptionalPositiveFloat:
    @pytest.mark.parametrize("value,expected", [(5, 5.0), (2.5, 2.5), ("5", 5.0), (" 0.25 ", 0.25)])
    def test_positive(self, value, expected):
        assert optional_positive_float(value) == expected

    @pytest.mark.parametrize(
        "value", [0, 0.0, -1.5, "0", "-2", None, True, False, "x", "", math.inf, -math.inf, math.nan, "inf"]
    )
    def test_non_positive_non_finite_or_invalid_to_default(self, value):
        assert optional_positive_float(value) is None

    def test_custom_default(self):
        assert optional_positive_float(0, default=1.0) == 1.0


class TestFirstStr:
    def test_returns_first_truthy_as_text(self):
        assert first_str(None, "", "a", "b") == "a"

    def test_coerces_a_non_string(self):
        assert first_str(None, 42) == "42"

    @pytest.mark.parametrize("values", [(None, "", 0, False, []), ()], ids=["all_falsy", "no_values"])
    def test_nothing_truthy_is_empty(self, values):
        assert first_str(*values) == ""

    def test_zero_is_skipped_not_returned(self):
        """0 is falsy, so a numeric id of 0 never wins; callers pass ids as strings."""
        assert first_str(0, "fallback") == "fallback"


class TestToMapping:
    def test_mapping_is_copied(self):
        source = {"a": 1}
        result = to_mapping(source)
        assert result == {"a": 1}
        assert result is not source

    def test_non_mapping_is_empty(self):
        for value in (None, [], "a", 42, object()):
            assert to_mapping(value) == {}
