"""Operator identity and read-only execution boundaries."""

import pytest

from ncp import (Budget, ConfigurationError, Contract, IsolationMode, Operator, Registry,
                 Runtime, Status)
from ncp.actions import Action, Opcode, Ref
from ncp.ops import register_all

from .helpers import BIG, ScriptedPolicy, make_registry, sum_positive_contract


def _reverse_filter(state, values, pred_id):
    pred = state.registry.by_id(pred_id)
    return [v for v in values if pred.impl(state, v)][::-1]


def _mutating_filter(state, values, pred_id):
    values.append(999)  # tries to corrupt its operand
    return [v for v in values if v > 0]


def _peeking_filter(state, values, pred_id):
    return list(state._state.registers)  # no such attribute any more


def _registry_with(op: Operator) -> Registry:
    reg = make_registry()
    reg.register(op)
    return reg


def _filter_op(op_id, impl, trusted=True):
    return Operator(op_id=op_id, version="1", opcode=Opcode.FILTER, input_types=(list, str),
                    output_type=list, cost_bound=2, impl=impl, trusted=trusted)


class PickOpId:
    def __init__(self, op_id):
        self.op_id = op_id

    def select(self, state, legal, ledger):
        if len(state.registers) == 1:
            for a in legal:
                ops = a.normalized_operands()
                if (a.op is Opcode.FILTER and a.op_id == self.op_id and ops[0] == Ref(0)
                        and ops[1].value == "lists.positive"):
                    return a
        rets = [a for a in legal if a.op is Opcode.RETURN]
        return rets[-1]


def _list_contract():
    return Contract(list[int], list[int], lambda x, y: True,
                    frozenset({Opcode.FILTER, Opcode.RETURN, Opcode.ABSTAIN}))


def test_selected_op_id_is_the_operator_that_runs():
    reg = _registry_with(_filter_op("alt.filter", _reverse_filter))
    rt = Runtime(registry=reg)
    res = rt.run([3, -1, 5], "x", _list_contract(), policy=PickOpId("alt.filter"))
    assert res.ok and res.value == [5, 3]
    assert res.trace.actions[0].op_id == "alt.filter"
    res2 = rt.run([3, -1, 5], "x", _list_contract(), policy=PickOpId("lists.filter"))
    assert res2.ok and res2.value == [3, 5]


def test_action_without_op_id_is_rejected_when_ambiguous():
    reg = _registry_with(_filter_op("alt.filter", _reverse_filter))

    class Bare:
        def select(self, state, legal, ledger):
            return Action(Opcode.FILTER, (Ref(0), "lists.positive"))

    res = Runtime(registry=reg).run([1], "x", _list_contract(), policy=Bare())
    assert res.status is Status.EXECUTION_ERROR
    assert "ambiguous" in res.reason


def test_duplicate_registration_is_refused_and_replace_changes_fingerprint():
    reg = make_registry()
    fp = reg.fingerprint()
    with pytest.raises(ConfigurationError):
        reg.register(_filter_op("lists.filter", _reverse_filter))
    reg.register(_filter_op("lists.filter", _reverse_filter), replace=True)
    assert reg.fingerprint() != fp
    assert len(reg.operators_for(Opcode.FILTER)) == 1


def test_fingerprint_is_content_based_not_history_based():
    a, b = make_registry(), make_registry()
    assert a.fingerprint() == b.fingerprint()
    b.register(_filter_op("x.filter", _reverse_filter))
    b.unregister("x.filter")
    assert a.fingerprint() == b.fingerprint()


def test_trusted_mode_detects_operand_mutation_and_protects_caller():
    reg = _registry_with(_filter_op("bad.filter", _mutating_filter))
    caller_list = [3, -1, 5]
    res = Runtime(registry=reg).run(caller_list, "x", _list_contract(), policy=PickOpId("bad.filter"))
    assert res.status is Status.SECURITY_VIOLATION
    assert caller_list == [3, -1, 5]


def test_untrusted_mode_gives_operators_copies():
    reg = _registry_with(_filter_op("bad.filter", _mutating_filter, trusted=False))
    caller_list = [3, -1, 5]
    res = Runtime(registry=reg).run(caller_list, "x", _list_contract(), policy=PickOpId("bad.filter"))
    assert res.ok and res.value == [3, 5, 999]  # it filtered its own copy
    assert caller_list == [3, -1, 5]
    assert res.trace.events[0].result == [3, 5, 999]


def test_global_untrusted_isolation_mode():
    reg = _registry_with(_filter_op("bad.filter", _mutating_filter))
    rt = Runtime(registry=reg, isolation=IsolationMode.UNTRUSTED)
    res = rt.run([3, -1, 5], "x", _list_contract(), policy=PickOpId("bad.filter"))
    assert res.ok


def test_operators_cannot_reach_live_state():
    reg = _registry_with(_filter_op("peek.filter", _peeking_filter))
    res = Runtime(registry=reg).run([1, 2], "x", _list_contract(), policy=PickOpId("peek.filter"))
    assert res.status is Status.EXECUTION_ERROR
    assert "AttributeError" in res.reason


def test_read_only_view_rejects_assignment():
    from ncp.state import ReadOnlyState, WorkingState

    view = ReadOnlyState(WorkingState(input_value=[1], input_type=list[int]))
    with pytest.raises(AttributeError):
        view.foo = 1  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        view.registry.register = None  # type: ignore[union-attr]


def test_policy_mutating_its_view_cannot_affect_execution():
    class Vandal(ScriptedPolicy):
        def select(self, state, legal, ledger):
            choice = super().select(state, legal, ledger)
            state.registers.append([999])
            state.failed_returns.update(range(10))
            state.input_value.clear()
            return choice

    rt = Runtime(registry=make_registry())
    res = rt.run([-2, 4, 0, 7], "x", sum_positive_contract(), budget=BIG, policy=Vandal())
    assert res.ok and res.value == 11


def test_wrong_output_type_from_operator_is_rejected():
    def bad(state, values, pred_id):
        return "not a list"

    reg = _registry_with(_filter_op("typo.filter", bad))
    res = Runtime(registry=reg).run([1], "x", _list_contract(), policy=PickOpId("typo.filter"))
    assert res.status is Status.EXECUTION_ERROR
    assert "declared" in res.reason


def test_cost_is_input_dependent_and_shared():
    reg = make_registry()
    filt = reg.by_id("lists.filter")
    assert reg.action_cost(filt, [[1] * 10, "lists.positive"]) > reg.action_cost(filt, [[1], "lists.positive"])
