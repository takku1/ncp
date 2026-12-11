"""Adaptive trace cache: binding, invalidation, guarded replay."""

from ncp import Budget, NeuralOp, Operator, Provenance, Runtime, Status
from ncp.actions import Opcode

from .helpers import BIG, ScriptedPolicy, make_registry, sum_positive_contract


def _op(**kw):
    rt = kw.pop("runtime", None) or Runtime(registry=make_registry())
    return NeuralOp(rt, kw.pop("intent", "sum positives"), kw.pop("contract", sum_positive_contract()),
                    budget=BIG, policy=ScriptedPolicy(), **kw)


def test_replay_hit_is_reverified_and_marked():
    op = _op()
    assert op.try_call([-2, 4, 0, 7]).provenance is Provenance.POLICY
    second = op.try_call([-5, 10, 0, 3])
    assert second.ok and second.value == 13
    assert second.provenance is Provenance.REPLAY
    assert op.cache_stats["replay_success"] == 1


def test_registry_change_invalidates_cache():
    op = _op()
    op.try_call([-2, 4, 0, 7])
    op.runtime.registry.register_lifted("lists.big", (int,), bool, lambda s, v: v > 100)
    res = op.try_call([-5, 10, 0, 3])
    assert res.ok and res.provenance is Provenance.POLICY
    assert op.cache_stats["hits"] == 0


def test_contract_change_invalidates_cache():
    op = _op()
    op.try_call([-2, 4, 0, 7])
    op.contract = sum_positive_contract(version="9")
    res = op.try_call([-5, 10, 0, 3])
    assert res.provenance is Provenance.POLICY and op.cache_stats["hits"] == 0


def test_intent_change_invalidates_cache():
    op = _op()
    op.try_call([-2, 4, 0, 7])
    op.intent = "something else"
    op.try_call([-5, 10, 0, 3])
    assert op.cache_stats["hits"] == 0


def test_stale_binding_is_refused_even_if_key_collides():
    op = _op()
    op.try_call([-2, 4, 0, 7])
    (bucket,) = op._trace_cache.values()
    bucket[-1].binding["registry"] = "forged"
    res = op.try_call([-5, 10, 0, 3])
    assert res.ok and res.provenance is Provenance.POLICY
    # The binding is covered by the trace's seal, so forging it is caught
    # as tampering before the binding comparison even runs.
    assert op.cache_stats["integrity_violations"] == 1


def test_inapplicable_replay_falls_back_and_evicts():
    op = _op()
    op.try_call([-2, 4, 0, 7])               # trace: FILTER positive -> REDUCE sum
    res = op.try_call([-3, -1, -2])          # FILTER yields [] -> REDUCE not legal
    assert op.cache_stats["replay_failure"] == 1
    assert res.status is Status.ABSTAIN      # fallback ran and honestly abstained
    assert "replay_failure" in res.diagnostics
    assert not any(op._trace_cache.values())


def test_replay_failure_charged_to_same_budget():
    op = _op()
    op.try_call([-2, 4, 0, 7])
    res = op.try_call([-3, -1, -2])
    # replay steps + fallback steps are both on the one ledger
    assert res.costs["steps_used"] >= 2


def test_replay_uses_returned_register_not_last():
    """A trace whose RETURN named an earlier register must replay that one."""

    class ReturnFiltered:
        def select(self, state, legal, ledger):
            from ncp.actions import Action, Ref
            n = len(state.registers)
            if n == 1:
                return next(a for a in legal if a.op is Opcode.FILTER)
            if n == 2:
                return next(a for a in legal if a.op is Opcode.SORT)
            return next(a for a in legal if a.op is Opcode.RETURN and a.operands[0] == Ref(1))

    from ncp import Contract
    c = Contract(list[int], list[int], lambda x, y: y == [v for v in x if v % 2 == 0],
                 frozenset({Opcode.FILTER, Opcode.SORT, Opcode.RETURN}), validation_level="sound")
    reg = make_registry()
    for op_id in list(reg._by_id):
        o = reg.by_id(op_id)
        if o.opcode is None and o.output_type is bool and op_id != "lists.even":
            reg.unregister(op_id)
    op = NeuralOp(Runtime(registry=reg), "evens in order", c, budget=BIG, policy=ReturnFiltered())
    assert op.try_call([4, 1, 2]).value == [4, 2]
    again = op.try_call([6, 3, 0])
    assert again.provenance is Provenance.REPLAY and again.value == [6, 0]
