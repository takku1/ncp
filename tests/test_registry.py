"""Tests for operator registration and legal-action enumeration."""

import pytest

from ncp.actions import Action, Opcode, Ref, Lit
from ncp.contracts import Contract
from ncp.registry import Registry, Operator
from ncp.state import WorkingState
from ncp.budget import Budget, Ledger


def _state(registers):
    s = WorkingState(input_value=registers[0] if registers else None, input_type=list[int])
    s.registers = list(registers)
    s.contract_output_type = int
    return s


def _ledger():
    return Ledger(Budget(steps=100, wall_ms=10000.0, work_units=100000))


def test_register_and_operators_for():
    reg = Registry()
    op = Operator(
        op_id="test.op",
        version="0.1",
        opcode=Opcode.ADD,
        input_types=(int, int),
        output_type=int,
        cost_bound=1,
        impl=lambda s, a, b: a + b,
    )
    reg.register(op)
    assert len(reg.operators_for(Opcode.ADD)) == 1
    assert reg.operators_for(Opcode.FILTER) == []
    assert reg.by_id("test.op") is op


def test_register_lifted_lookup():
    reg = Registry()
    reg.register_lifted("lists.positive", (int,), bool, lambda s, x: x > 0)
    assert reg.by_id("lists.positive") is not None
    assert reg.by_id("lists.positive").opcode is None


def test_legal_actions_include_terminals():
    reg = Registry()
    state = _state([[1, 2]])
    contract = Contract(
        input_type=list[int],
        output_type=int,
        check=lambda x, y: True,
        allowed_ops=frozenset({Opcode.RETURN, Opcode.ABSTAIN}),
    )
    legal = reg.legal_actions(state, contract, _ledger())
    rets = [a for a in legal if a.op is Opcode.RETURN]
    abs_ = [a for a in legal if a.op is Opcode.ABSTAIN]
    assert len(rets) == 1  # one register
    assert len(abs_) == 1


def test_legal_actions_exclude_failed_return():
    reg = Registry()
    # One register, which is banned: RETURN must not be legal.
    state = _state([5])
    state.failed_returns.add(0)
    contract = Contract(
        input_type=int,
        output_type=int,
        check=lambda x, y: True,
        allowed_ops=frozenset({Opcode.RETURN}),
    )
    legal = reg.legal_actions(state, contract, _ledger())
    rets = [a for a in legal if a.op is Opcode.RETURN]
    assert rets == []


def test_legal_actions_list_ops():
    reg = Registry()
    from ncp.ops import register_all

    register_all(reg)
    state = _state([[1, 2, 3]])
    contract = Contract(
        input_type=list[int],
        output_type=int,
        check=lambda x, y: True,
        allowed_ops=frozenset({Opcode.FILTER, Opcode.REDUCE, Opcode.RETURN}),
    )
    legal = reg.legal_actions(state, contract, _ledger())
    filters = [a for a in legal if a.op is Opcode.FILTER]
    reduces = [a for a in legal if a.op is Opcode.REDUCE]
    assert len(filters) > 0
    assert len(reduces) > 0


def test_operator_is_frozen():
    op = Operator(
        op_id="x", version="0.1", opcode=Opcode.ADD,
        input_types=(int, int), output_type=int, cost_bound=1,
        impl=lambda s, a, b: a + b,
    )
    with pytest.raises(Exception):
        op.op_id = "y"
