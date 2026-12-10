"""Tests for the bounded runtime execution loop (spec section 03)."""

import pytest

from ncp import Runtime
from ncp.actions import Action, Opcode, Ref, Lit
from ncp.budget import Budget, Ledger
from ncp.contracts import Contract
from ncp.errors import ExecutionError
from ncp.registry import Registry
from ncp.result import Result, Status
from ncp.state import WorkingState
from ncp.ops import register_all


def _make_rt():
    reg = Registry()
    register_all(reg)
    return Runtime(registry=reg)


def _contract():
    return Contract(
        input_type=list[int],
        output_type=int,
        check=lambda x, y: y == sum(v for v in x if v > 0),
        allowed_ops=frozenset({Opcode.FILTER, Opcode.REDUCE, Opcode.RETURN, Opcode.ABSTAIN}),
    )


class DeterministicPolicy:
    """Follows FILTER-positive, REDUCE-sum, RETURN."""

    def __init__(self, contract):
        self.contract = contract
        self._stage = 0
        self._filtered = False

    def select(self, state, legal, ledger):
        for i, v in enumerate(state.registers):
            if i in state.failed_returns:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if self.contract.check(state.input_value, v):
                    return Action(Opcode.RETURN, (Ref(i),))
        lists = [i for i, v in enumerate(state.registers) if isinstance(v, list)]
        if self._stage == 0 and 0 in lists and not self._filtered:
            self._filtered = True
            return Action(Opcode.FILTER, (Ref(0), "lists.positive"))
        self._stage = 1
        if self._stage == 1:
            for i in reversed(range(len(state.registers))):
                if isinstance(state.registers[i], list) and i != 0:
                    return Action(Opcode.REDUCE, (Ref(i), "lists.sum"))
        return Action(Opcode.ABSTAIN)


def test_runtime_run_success():
    rt = _make_rt()
    pol = DeterministicPolicy(_contract())
    res = rt.run([-2, 4, 0, 7], intent="sum positives", contract=_contract(), policy=pol)
    assert res.status is Status.SUCCESS
    assert res.value == 11
    assert res.trace is not None
    assert res.trace.accepted is True


def test_runtime_run_invalid_input():
    rt = _make_rt()
    res = rt.run("not a list", intent="x", contract=_contract())
    assert res.status is Status.INVALID_INPUT


def test_runtime_run_budget_exceeded():
    rt = _make_rt()
    pol = DeterministicPolicy(_contract())
    res = rt.run(
        [-2, 4, 0, 7], intent="x", contract=_contract(),
        budget=Budget(steps=1), policy=pol,
    )
    assert res.status is Status.BUDGET_EXCEEDED


def test_runtime_run_abstain_no_legal_ops():
    rt = _make_rt()
    contract = Contract(
        input_type=int, output_type=int, check=lambda x, y: True,
        allowed_ops=frozenset(),  # nothing legal
    )
    res = rt.run(5, intent="x", contract=contract)
    assert res.status is Status.ABSTAIN


def test_runtime_guard_rejects_illegal_action():
    rt = _make_rt()
    # A policy returning an action not in `legal` must be rejected and
    # converted to an EXECUTION_ERROR result (not raised as an exception).
    class RoguePolicy:
        def select(self, state, legal, ledger):
            return Action(Opcode.ADD, (Ref(0), Ref(0)))
    contract = Contract(
        input_type=list[int], output_type=int, check=lambda x, y: True,
        allowed_ops=frozenset({Opcode.RETURN}),
    )
    res = rt.run([1, 2], intent="x", contract=contract, policy=RoguePolicy())
    assert res.status is Status.EXECUTION_ERROR
    assert "illegal action" in res.reason


def test_ledger_charge_step_metered():
    rt = _make_rt()
    pol = DeterministicPolicy(_contract())
    res = rt.run([-2, 4, 0, 7], intent="x", contract=_contract(), budget=Budget(steps=10), policy=pol)
    assert res.costs["steps_used"] >= 1


def test_trace_replay_determinism():
    rt = _make_rt()
    pol = DeterministicPolicy(_contract())
    res = rt.run([-2, 4, 0, 7], intent="x", contract=_contract(), policy=pol)
    trace = res.trace
    assert trace is not None
    assert trace.final_value == 11
    # Non-terminal actions are recorded; RETURN is terminal.
    assert [a.op for a in trace.actions] == [Opcode.FILTER, Opcode.REDUCE]
    # The terminal RETURN step is in the events log.
    return_events = [e for e in trace.events if e.opcode == "RETURN"]
    assert len(return_events) == 1
    assert return_events[0].result == 11
