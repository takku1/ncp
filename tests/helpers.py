"""Shared fixtures for the v0.3.1 regression tests (module-level so they
are picklable for the process-worker tests)."""

from __future__ import annotations

from ncp import Budget, Contract, Registry, Runtime
from ncp.contracts import SOUND
from ncp.actions import Action, Opcode, Ref
from ncp.ops import register_all

SUM_POS_OPS = frozenset({Opcode.FILTER, Opcode.REDUCE, Opcode.RETURN, Opcode.ABSTAIN})


def sum_positive_check(x, y):
    return y == sum(v for v in x if v > 0)


def make_registry() -> Registry:
    reg = Registry()
    register_all(reg)
    return reg


def sum_positive_contract(**kw) -> Contract:
    return Contract(input_type=list[int], output_type=int, check=sum_positive_check,
                    allowed_ops=kw.pop("allowed_ops", SUM_POS_OPS),
                    validation_level=kw.pop("validation_level", SOUND), **kw)


class ScriptedPolicy:
    """FILTER(positive) -> REDUCE(sum) -> RETURN newest; picks only from
    `legal` and never consults the contract (no oracle access)."""

    def select(self, state, legal, ledger):
        n = len(state.registers)
        want = []
        if n == 1:
            want = [Action(Opcode.FILTER, (Ref(0), "lists.positive"))]
        elif n == 2:
            want = [Action(Opcode.REDUCE, (Ref(1), "lists.sum"))]
        want.append(Action(Opcode.RETURN, (Ref(n - 1),)))
        keys = {a.loose_key(): a for a in legal}
        for w in want:
            if w.loose_key() in keys:
                return keys[w.loose_key()]
        return Action(Opcode.ABSTAIN, reason="script exhausted")


def make_runtime(**kw) -> Runtime:
    return Runtime(registry=kw.pop("registry", None) or make_registry(), **kw)


BIG = Budget(steps=64, work_units=100_000, wall_ms=10_000)
