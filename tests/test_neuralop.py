"""Tests for the NeuralOp callable primitive (spec section 02)."""

import pytest

from ncp import Budget, Contract, NeuralOp, Runtime, Status
from ncp.actions import Action, Opcode, Ref
from ncp.errors import (
    AbstainError,
    BudgetExceededError,
    ExecutionError,
    InvalidInputError,
    NcpError,
)
from ncp.ops import register_all
from ncp.registry import Registry
from ncp.result import Result


def _make_op(budget_steps=24, contract=None):
    reg = Registry()
    register_all(reg)
    rt = Runtime(registry=reg)
    if contract is None:
        contract = Contract(
            input_type=list[int],
            output_type=int,
            check=lambda x, y: y == sum(v for v in x if v > 0),
            allowed_ops=frozenset({Opcode.FILTER, Opcode.REDUCE, Opcode.RETURN, Opcode.ABSTAIN}),
            validation_level="sound",
        )

    class DeterministicPolicy:
        def __init__(self, c):
            self.c = c
            self._stage = 0
            self._filtered = False

        def select(self, state, legal, ledger):
            for i, v in enumerate(state.registers):
                if i in state.failed_returns:
                    continue
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if self.c.check(state.input_value, v):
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

    return NeuralOp(runtime=rt, intent="sum positives", contract=contract, budget=Budget(steps=budget_steps), policy=DeterministicPolicy(contract))


def test_neuralop_call_returns_value_on_success():
    op = _make_op()
    assert op([-2, 4, 0, 7]) == 11


def test_neuralop_try_call_returns_result():
    op = _make_op()
    res = op.try_call([-2, 4, 0, 7])
    assert isinstance(res, Result)
    assert res.status is Status.SUCCESS
    assert res.value == 11
    assert res.trace_id


def test_neuralop_call_raises_typed_exception_on_failure():
    op = _make_op()
    # Invalid input raises InvalidInputError.
    with pytest.raises(InvalidInputError):
        op("not a list")
    # Budget exceeded raises BudgetExceededError.
    op_tiny = _make_op(budget_steps=1)
    with pytest.raises(BudgetExceededError):
        op_tiny([-2, 4, 0, 7])


def test_neuralop_try_call_never_raises_for_expected_failures():
    op = _make_op()
    res = op.try_call("not a list")
    assert res.status is Status.INVALID_INPUT
    res2 = _make_op(budget_steps=1).try_call([-2, 4, 0, 7])
    assert res2.status is Status.BUDGET_EXCEEDED


def test_adaptive_cache_replay_on_second_call():
    op = _make_op()
    first = op.try_call([-2, 4, 0, 7])
    assert first.status is Status.SUCCESS and first.value == 11
    # Same shape, different data: cache trace replays and adapts.
    second = op.try_call([-5, 10, 0, 3])
    assert second.status is Status.SUCCESS and second.value == 13  # 10 + 3


def test_neuralop_call_count():
    op = _make_op()
    op.try_call([-2, 4, 0, 7])
    op.try_call([1, 2, 3])
    assert op.call_count == 2


def test_result_status_enum():
    assert Status.SUCCESS.value == "SUCCESS"
    assert Status.ABSTAIN.value == "ABSTAIN"
    assert Status.BUDGET_EXCEEDED.value == "BUDGET_EXCEEDED"
    assert Status.INVALID_INPUT.value == "INVALID_INPUT"
    assert Status.EXECUTION_ERROR.value == "EXECUTION_ERROR"
    assert Result(Status.SUCCESS, value=5).ok is True
    assert Result(Status.ABSTAIN).ok is False


def test_errors_have_reason_and_trace_id():
    try:
        op = _make_op(budget_steps=1)
        op([-2, 4, 0, 7])
    except BudgetExceededError as e:
        assert e.reason
        assert e.trace_id
    except Exception:  # pragma: no cover
        pytest.fail("expected BudgetExceededError")


def test_ncp_error_base():
    err = NcpError("boom", reason="test", trace_id="abc", costs={"steps": 1})
    assert str(err) == "boom"
    assert err.reason == "test"
    assert err.trace_id == "abc"
    assert err.costs == {"steps": 1}
