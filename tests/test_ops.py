"""Tests for the registered operators (spec section 03)."""

import pytest

from ncp.actions import Opcode, Ref, Lit
from ncp.ops import register_all
from ncp.registry import Registry


def _reg():
    reg = Registry()
    register_all(reg)
    return reg


def _op(reg, op_id):
    return reg.by_id(op_id)


def test_filter_positive():
    reg = _reg()
    op = _op(reg, "lists.filter")
    class S:
        registry = reg
        ledger = None
    result = op.impl(S(), [-2, 4, 0, 7], "lists.positive")
    assert result == [4, 7]


def test_filter_even():
    reg = _reg()
    op = _op(reg, "lists.filter")
    class S:
        registry = reg
        ledger = None
    result = op.impl(S(), [1, 2, 3, 4], "lists.even")
    assert result == [2, 4]


def test_map_identity():
    reg = _reg()
    op = _op(reg, "lists.map")
    class S:
        registry = reg
        ledger = None
    assert op.impl(S(), [1, 2, 3], "lists.identity") == [1, 2, 3]


def test_map_negate():
    reg = _reg()
    op = _op(reg, "lists.map")
    class S:
        registry = reg
        ledger = None
    assert op.impl(S(), [1, -2, 3], "lists.negate") == [-1, 2, -3]


def test_reduce_sum():
    reg = _reg()
    op = _op(reg, "lists.reduce")
    class S:
        registry = reg
        ledger = None
    assert op.impl(S(), [4, 7], "lists.sum") == 11
    assert op.impl(S(), [-2, 4, 0, 7], "lists.sum") == 9


def test_reduce_empty_raises():
    reg = _reg()
    op = _op(reg, "lists.reduce")
    class S:
        registry = reg
        ledger = None
    with pytest.raises(Exception):
        op.impl(S(), [], "lists.sum")


def test_sort_unique():
    reg = _reg()
    sort_op = _op(reg, "lists.sort")
    unique_op = _op(reg, "lists.unique")
    class S:
        registry = reg
        ledger = None
    assert sort_op.impl(S(), [3, 1, 2]) == [1, 2, 3]
    assert unique_op.impl(S(), [1, 2, 2, 3, 1]) == [1, 2, 3]


def test_arith_add_sub_mul():
    reg = _reg()
    class S:
        registry = reg
        ledger = None
    assert _op(reg, "arith.add").impl(S(), 2, 3) == 5
    assert _op(reg, "arith.sub").impl(S(), 5, 3) == 2
    assert _op(reg, "arith.mul").impl(S(), 4, 7) == 28


def test_compare_select():
    reg = _reg()
    class S:
        registry = reg
        ledger = None
    assert _op(reg, "arith.compare").impl(S(), 5, 5) is True
    assert _op(reg, "arith.compare").impl(S(), 5, 3) is False
    assert _op(reg, "arith.select").impl(S(), True, "a", "b") == "a"
    assert _op(reg, "arith.select").impl(S(), False, "a", "b") == "b"


def test_unknown_predicate_raises():
    reg = _reg()
    op = _op(reg, "lists.filter")
    class S:
        registry = reg
        ledger = None
    with pytest.raises(Exception):
        op.impl(S(), [1, 2], "nonexistent.predicate")


def test_all_opcodes_present():
    reg = _reg()
    for opcode in Opcode:
        ops = reg.operators_for(opcode)
        # Structural ops (non-terminal) should be registered; terminals may not be.
        if opcode not in (Opcode.RETURN, Opcode.ABSTAIN):
            assert len(ops) >= 1, f"{opcode} not registered"
