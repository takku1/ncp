"""Tests for the contract schema and type validation (spec section 02)."""

import pytest

from ncp.contracts import Contract, validate_type, SOUND, PARTIAL, HEURISTIC
from ncp.errors import InvalidInputError


def test_validate_plain_types():
    assert validate_type(5, int) is True
    assert validate_type(5, float) is True
    assert validate_type("hi", str) is True
    assert validate_type(True, bool) is True
    assert validate_type(False, bool) is True


def test_bool_is_not_int():
    # Booleans must not be accepted as integers.
    assert validate_type(True, int) is False
    assert validate_type(False, int) is False
    assert validate_type(1, int) is True


def test_validate_list_generic():
    assert validate_type([1, 2, 3], list[int]) is True
    assert validate_type([], list[int]) is True
    assert validate_type([1, "two", 3], list[int]) is False
    assert validate_type("not a list", list[int]) is False
    assert validate_type([1, 2], list) is True  # bare list


def test_validate_dict_generic():
    assert validate_type({"a": 1, "b": 2}, dict[str, int]) is True
    assert validate_type({"a": "x"}, dict[str, int]) is False
    assert validate_type({}, dict[str, int]) is True


def test_contract_validate_input_output():
    c = Contract(
        input_type=list[int],
        output_type=int,
        check=lambda x, y: y == sum(v for v in x if v > 0),
    )
    ok, reason = c.validate_input([1, 2, 3])
    assert ok is True and reason == ""
    ok, reason = c.validate_input([1, "two", 3])
    assert ok is False and "schema" in reason
    ok, reason = c.validate_output([1, 2, 3], 6)
    assert ok is True
    ok, reason = c.validate_output([1, 2, 3], 5)
    assert ok is False


def test_contract_validate_output_type_mismatch():
    c = Contract(
        input_type=list[int],
        output_type=int,
        check=lambda x, y: True,
    )
    ok, reason = c.validate_output([1, 2], "not an int")
    assert ok is False


def test_contract_validation_level_constants():
    assert SOUND == "sound"
    assert PARTIAL == "partial"
    assert HEURISTIC == "heuristic"


def test_applicability_domain():
    c = Contract(
        input_type=list[int],
        output_type=int,
        check=lambda x, y: True,
        applicability_domain=lambda x: len(x) > 0,
    )
    ok, _ = c.validate_input([1, 2])
    assert ok is True
    ok, _ = c.validate_input([])
    assert ok is False


def test_contract_is_frozen():
    c = Contract(
        input_type=int, output_type=int, check=lambda x, y: True
    )
    with pytest.raises(Exception):
        c.input_type = str
