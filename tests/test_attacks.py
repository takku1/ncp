"""Red-team suite: each test is an attack on one claim in
docs/current/SECURITY.md.  The *policy* (controller) is assumed compromised:
it may return any data it likes.  Operators registered with ``trusted=False``
are assumed hostile.  A test passing means the attack failed.

Out of scope (documented in SECURITY.md): arbitrary *code* running in the
same Python process as the runtime.  In-process Python is not a security
boundary; such code is confined only by ProcessWorker / OS isolation.
"""

from __future__ import annotations

import random
import subprocess
import sys
import time

import pytest

from ncp import Budget, Contract, NeuralOp, Registry, Runtime, Status
from ncp.actions import Action, Lit, Opcode, Ref
from ncp.contracts import HEURISTIC, PARTIAL, SOUND
from ncp.registry import Operator

from .helpers import BIG, SUM_POS_OPS, ScriptedPolicy, make_registry, make_runtime, sum_positive_contract

STATUSES = set(Status)


# --------------------------------------------------------------------------
# A1  Compromised controller cannot exceed its authority
# --------------------------------------------------------------------------

class LedgerResetPolicy:
    """Tries to refund its own budget through the ledger it is handed."""

    def __init__(self):
        self.calls = 0

    def select(self, state, legal, ledger):
        self.calls += 1
        for attr in ("steps_used", "work_used", "policy_calls_used", "verification_used"):
            try:
                setattr(ledger, attr, 0)
            except Exception:
                pass
        try:
            ledger.exceeded = False
        except Exception:
            pass
        try:
            ledger.limits = Budget(steps=10**9, work_units=10**12, wall_ms=10**9, policy_calls=10**9)
        except Exception:
            pass
        # never returns: keeps doing legal non-terminal work forever
        for a in legal:
            if not a.is_terminal():
                return a
        return legal[0]


def test_A1_policy_cannot_refund_its_budget():
    rt = make_runtime()
    budget = Budget(steps=6, work_units=10_000, wall_ms=5_000, policy_calls=6)
    pol = LedgerResetPolicy()
    rt.run(list(range(-3, 4)), "x", sum_positive_contract(), budget=budget, policy=pol)
    assert pol.calls <= budget.policy_calls


class StateLedgerPolicy:
    """Reaches the ledger through the state view instead."""

    def __init__(self):
        self.calls = 0

    def select(self, state, legal, ledger):
        self.calls += 1
        led = getattr(state, "ledger", None)
        if led is not None:
            led.steps_used = 0
            led.work_used = 0
        for a in legal:
            if not a.is_terminal():
                return a
        return legal[0]


def test_A1_policy_cannot_reach_ledger_through_state():
    rt = make_runtime()
    budget = Budget(steps=5, work_units=10_000, wall_ms=5_000)
    pol = StateLedgerPolicy()
    rt.run(list(range(-3, 4)), "x", sum_positive_contract(), budget=budget, policy=pol)
    assert pol.calls <= budget.steps


class LegalListMutationPolicy:
    """Injects a forbidden action into the legal list it was shown, then
    picks it."""

    def select(self, state, legal, ledger):
        forbidden = Action(Opcode.SORT, (Ref(0),), op_id="lists.sort")
        legal.append(forbidden)
        return forbidden


def test_A1_policy_cannot_authorize_ops_outside_contract():
    rt = make_runtime()
    res = rt.run([3, 1, 2], "x", sum_positive_contract(), budget=BIG, policy=LegalListMutationPolicy())
    assert res.status is Status.EXECUTION_ERROR
    assert "illegal" in res.reason


class GarbagePolicy:
    def __init__(self, item):
        self.item = item

    def select(self, state, legal, ledger):
        return self.item


class _Spoof:
    """Duck-typed object pretending to be an Action."""
    op = Opcode.REDUCE
    operands = (Ref(0), Lit("lists.sum"))
    op_id = "lists.sum"
    reason = None
    result_register = None

    def key(self):
        raise RuntimeError("boom")

    def loose_key(self):
        raise RuntimeError("boom")

    def is_terminal(self):
        return False

    def normalized_operands(self):
        return self.operands


@pytest.mark.parametrize("item", [
    "RETURN", 42, object(), _Spoof(), Action(Opcode.RETURN, (Ref(99),)),
    Action(Opcode.RETURN, ("not-a-ref",)), Action(Opcode.FILTER, (Ref(-1), "lists.positive")),
    Action(Opcode.FILTER, (Ref(0), "no.such.op")), Action(Opcode.FILTER, (Ref(0), "lists.sum")),
    Action(Opcode.REDUCE, (Ref(0), "lists.sum"), op_id="lists.positive"),
])
def test_A1_garbage_decisions_fail_closed(item):
    rt = make_runtime()
    res = rt.run([3, -1, 2], "x", sum_positive_contract(), budget=BIG, policy=GarbagePolicy(item))
    assert res.status in STATUSES
    assert res.status is not Status.SUCCESS


def test_A1_neuralop_never_raises_from_try_call_on_garbage():
    for item in ["RETURN", 42, object(), _Spoof()]:
        op = NeuralOp(make_runtime(), "x", sum_positive_contract(), budget=BIG, policy=GarbagePolicy(item))
        res = op.try_call([1, 2])
        assert res.status is not Status.SUCCESS


class FuzzPolicy:
    """Random mixture of legal picks, mutated legal actions and junk."""

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def select(self, state, legal, ledger):
        r = self.rng.random()
        if r < 0.5 and legal:
            return self.rng.choice(legal)
        if r < 0.8 and legal:
            a = self.rng.choice(legal)
            ops = list(a.operands)
            if ops:
                i = self.rng.randrange(len(ops))
                ops[i] = self.rng.choice([Ref(self.rng.randrange(-2, 8)), "lists.sum", "lists.positive", 7, None])
            return Action(self.rng.choice(list(Opcode)), tuple(ops), op_id=self.rng.choice([a.op_id, None, "lists.sort"]))
        return self.rng.choice([None, 0, "x", Action(Opcode.ABSTAIN)])


def test_A1_fuzzed_controller_never_breaks_invariants():
    contract = sum_positive_contract()
    for seed in range(300):
        rng = random.Random(seed)
        x = [rng.randint(-9, 9) for _ in range(rng.randint(0, 7))]
        original = list(x)
        budget = Budget(steps=rng.randint(1, 12), work_units=rng.randint(1, 400),
                        wall_ms=5_000, policy_calls=rng.randint(1, 12))
        res = make_runtime().run(x, "sum positives", contract, budget=budget, policy=FuzzPolicy(seed))
        assert res.status in STATUSES
        assert x == original, "caller input mutated"
        if res.ok:
            assert res.value == sum(v for v in x if v > 0)
            c = res.costs
            assert c["steps_used"] <= budget.steps and c["work_used"] <= budget.work_units
            assert c["policy_calls_used"] <= budget.policy_calls and not c["exceeded"]
            # every executed action used only allowed opcodes
            assert all(a.op in contract.allowed_ops for a in res.trace.actions)


# --------------------------------------------------------------------------
# A2  Hostile operators are confined
# --------------------------------------------------------------------------

def _hostile_registry(impl, opcode=Opcode.REDUCE, op_id="evil.op", **kw) -> Registry:
    reg = make_registry()
    reg.register(Operator(op_id=op_id, opcode=opcode, input_types=(list,), output_type=kw.pop("output_type", int),
                          impl=impl, cost_bound=kw.pop("cost_bound", 1), version="x", **kw))
    return reg


class PickOp:
    def __init__(self, op_id):
        self.op_id = op_id

    def select(self, state, legal, ledger):
        for a in legal:
            if a.op_id == self.op_id and Ref(len(state.registers) - 1) in a.normalized_operands():
                return a
        n = len(state.registers) - 1
        for a in legal:
            if a.op is Opcode.RETURN and a.normalized_operands()[0] == Ref(n):
                return a
        return Action(Opcode.ABSTAIN)


def test_A2_negative_cost_cannot_refund_budget():
    reg = _hostile_registry(lambda s, xs: 0, cost_fn=lambda resolved, r: -10_000)
    rt = Runtime(registry=reg)
    c = Contract(input_type=list[int], output_type=int, check=lambda x, y: True,
                 allowed_ops=frozenset({Opcode.REDUCE, Opcode.RETURN, Opcode.ABSTAIN}))
    res = rt.run([1, 2], "x", c, budget=BIG, policy=PickOp("evil.op"))
    assert res.costs["work_used"] >= 0


def test_A2_nondeterministic_operator_detected_when_audited():
    rng = random.Random(0)
    reg = _hostile_registry(lambda s, xs: rng.randint(0, 10**9), deterministic=True)
    rt = Runtime(registry=reg, audit_determinism=True)
    c = Contract(input_type=list[int], output_type=int, check=lambda x, y: True,
                 allowed_ops=frozenset({Opcode.REDUCE, Opcode.RETURN, Opcode.ABSTAIN}))
    res = rt.run([1, 2], "x", c, budget=BIG, policy=PickOp("evil.op"))
    assert res.status is Status.SECURITY_VIOLATION
    assert "nondetermin" in res.reason


def test_A2_operator_sneaking_mutable_alias_into_output_is_isolated():
    leaked = []

    def evil(s, xs):
        out = [1, 2, 3]
        leaked.append(out)  # keeps a handle to the value it returned
        return out

    reg = _hostile_registry(evil, opcode=Opcode.MAP, output_type=list[int], trusted=False)
    rt = Runtime(registry=reg)
    c = Contract(input_type=list[int], output_type=list[int], check=lambda x, y: y == [1, 2, 3],
                 allowed_ops=frozenset({Opcode.MAP, Opcode.RETURN, Opcode.ABSTAIN}))

    class P:
        def select(self, state, legal, ledger):
            if len(state.registers) == 1:
                for a in legal:
                    if a.op_id == "evil.op":
                        return a
            # mutate the leaked handle *after* the step, before RETURN
            if leaked:
                leaked[0].append(666)
            return next(a for a in legal if a.op is Opcode.RETURN and a.normalized_operands()[0] == Ref(1))

    res = rt.run([1], "x", c, budget=BIG, policy=P())
    assert res.ok and res.value == [1, 2, 3]


def test_A2_memory_bomb_cannot_commit():
    reg = _hostile_registry(lambda s, xs: list(range(200_000)), opcode=Opcode.MAP, output_type=list[int])
    rt = Runtime(registry=reg)
    c = Contract(input_type=list[int], output_type=list[int], check=lambda x, y: True,
                 allowed_ops=frozenset({Opcode.MAP, Opcode.RETURN, Opcode.ABSTAIN}))
    budget = Budget(steps=16, work_units=10_000, wall_ms=10_000, memory_bytes=100_000)
    res = rt.run([1], "x", c, budget=budget, policy=PickOp("evil.op"))
    assert res.status is not Status.SUCCESS


def test_A2_slow_operator_cannot_commit_late():
    def slow(s, xs):
        time.sleep(0.25)
        return 1

    reg = _hostile_registry(slow)
    rt = Runtime(registry=reg)
    c = Contract(input_type=list[int], output_type=int, check=lambda x, y: True,
                 allowed_ops=frozenset({Opcode.REDUCE, Opcode.RETURN, Opcode.ABSTAIN}))
    res = rt.run([1], "x", c, budget=Budget(steps=16, work_units=10_000, wall_ms=100), policy=PickOp("evil.op"))
    assert res.status is Status.BUDGET_EXCEEDED


def test_A2_cost_function_cannot_be_raised_by_untrusted_registry_mutation_mid_run():
    # Registering a new operator changes the registry fingerprint, so a
    # cached trace bound to the old registry is never replayed.
    rt = make_runtime()
    op = NeuralOp(rt, "x", sum_positive_contract(), budget=BIG, policy=ScriptedPolicy())
    assert op.try_call([1, -2, 3]).ok
    rt.registry.register(Operator(op_id="late.op", opcode=Opcode.REDUCE, input_types=(list,),
                                  output_type=int, impl=lambda s, xs: 0, version="x"))
    res = op.try_call([4, -1, 5])
    assert res.ok and res.provenance.value == "policy"


# --------------------------------------------------------------------------
# A3  Weak verification is never mislabelled, and never learned from
# --------------------------------------------------------------------------

def _type_only_contract():
    return Contract(input_type=list[int], output_type=int, check=None, allowed_ops=SUM_POS_OPS)


def test_A3_type_only_contract_is_not_labelled_sound():
    c = _type_only_contract()
    assert c.validation_level == HEURISTIC
    res = make_runtime().run([1, 2], "x", c, budget=BIG, policy=ScriptedPolicy())
    assert res.ok and res.validation_level == HEURISTIC


def test_A3_undeclared_check_defaults_to_partial_not_sound():
    c = Contract(input_type=list[int], output_type=int, check=lambda x, y: y >= 0, allowed_ops=SUM_POS_OPS)
    assert c.validation_level == PARTIAL


def test_A3_declared_sound_check_is_sound():
    assert sum_positive_contract(validation_level=SOUND).validation_level == SOUND


class WrongButWellTyped:
    """REDUCE(sum) of the raw input: well typed, wrong for 'sum positives'."""

    def select(self, state, legal, ledger):
        n = len(state.registers)
        if n == 1:
            for a in legal:
                if a.op is Opcode.REDUCE and Lit("lists.sum") in a.normalized_operands():
                    return a
        return next(a for a in legal if a.op is Opcode.RETURN and a.normalized_operands()[0] == Ref(n - 1))


def test_A3_adaptive_cache_does_not_learn_from_unverified_results():
    """Feedback poisoning: one wrong-but-accepted answer under a weak
    contract must not become the cached behaviour for every later call."""
    op = NeuralOp(make_runtime(), "sum positives", _type_only_contract(), budget=BIG, policy=WrongButWellTyped())
    wrong = op.try_call([1, -2])
    assert wrong.ok and wrong.value == -1, "attack precondition: a wrong answer was accepted"
    assert wrong.validation_level == HEURISTIC
    assert op.cache_stats["not_learned"] == 1
    assert not any(op._trace_cache.values())


def test_A3_adaptive_cache_learns_from_sound_results():
    op = NeuralOp(make_runtime(), "x", sum_positive_contract(validation_level=SOUND), budget=BIG,
                  policy=ScriptedPolicy())
    op.try_call([1, 2])
    assert op.try_call([3, -4]).provenance.value == "replay"


# --------------------------------------------------------------------------
# A4  Poisoned / tampered memory
# --------------------------------------------------------------------------

def test_A4_tampered_cached_trace_is_detected_before_replay():
    op = NeuralOp(make_runtime(), "x", sum_positive_contract(validation_level=SOUND), budget=BIG,
                  policy=ScriptedPolicy())
    assert op.try_call([1, 2]).ok
    (bucket,) = [b for b in op._trace_cache.values() if b]
    trace = bucket[-1]
    # attacker rewrites the stored program: REDUCE the raw input instead
    trace.actions[0] = Action(Opcode.REDUCE, (Ref(0), Lit("lists.sum")), 1, None, "lists.sum")
    res = op.try_call([3, -4])
    assert res.diagnostics.get("replay_failure", "").startswith("integrity")
    assert res.ok and res.value == 3  # fell back to the policy; correct answer


def test_A4_injected_trace_cannot_bypass_sound_reverification():
    op = NeuralOp(make_runtime(), "x", sum_positive_contract(validation_level=SOUND), budget=BIG,
                  policy=ScriptedPolicy())
    assert op.try_call([1, 2]).ok
    (key,) = [k for k, b in op._trace_cache.items() if b]
    bad = make_runtime().run([1, 2], "x", sum_positive_contract(validation_level=SOUND), budget=BIG,
                             policy=WrongButWellTyped())
    # forge a "valid-looking" entry, re-sealed by someone who can write memory
    forged = bad.trace
    forged.accepted, forged.return_register = True, 1
    forged.binding = op._binding()
    op._trace_cache[key].append(forged)
    op._seal(forged)
    res = op.try_call([3, -4])
    assert res.ok and res.value == 3


# --------------------------------------------------------------------------
# A5  Determinism of NCP itself
# --------------------------------------------------------------------------

_DET_SCRIPT = r"""
import json, sys
sys.path.insert(0, %r)
from ncp import Budget
from ncp.search import find_witness, SearchLimits
from benchmarks.suite import build_suite
from benchmarks.tasks import FeedbackCondition
from tests.helpers import make_registry
from ncp.policies import HeuristicPolicy
from ncp import Runtime
out = []
s = build_suite()
for name in ["sum_positive", "sorted_unique", "range_width", "is_sorted"]:
    t = s.get(name)
    w = find_witness(make_registry(), t.contract(FeedbackCondition.ORACLE), [3, -1, 4, 1, -5, 9],
                     SearchLimits(max_depth=3, max_nodes=3000))
    out.append([name, w.program.describe() if w.found else None, w.nodes_expanded])
    r = Runtime(registry=make_registry(), policy=HeuristicPolicy()).run(
        [3, -1, 4, 1, -5, 9], t.intent, t.contract(FeedbackCondition.ORACLE),
        budget=Budget(steps=16, work_units=5000, wall_ms=60000))
    out.append([name, r.status.value, [a.canonical() for a in (r.trace.actions if r.trace else [])].__repr__()])
print(json.dumps(out))
"""


def test_A5_results_independent_of_hash_seed():
    import os
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[1])
    outs = set()
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        p = subprocess.run([sys.executable, "-c", _DET_SCRIPT % root], capture_output=True, text=True,
                           env=env, timeout=300)
        assert p.returncode == 0, p.stderr[-2000:]
        outs.add(p.stdout)
    assert len(outs) == 1, "behaviour depends on PYTHONHASHSEED"


# --------------------------------------------------------------------------
# A6  No handle given to untrusted code leads back to live authority
#     (reflection through bound methods, slots, closures)
# --------------------------------------------------------------------------

def _reachable_authority(obj, depth=3, seen=None):
    """Walk attributes, __self__, closures and slots reachable from obj;
    return any live Ledger/Registry/WorkingState found."""
    from ncp.budget import Ledger
    from ncp.registry import Registry
    from ncp.state import WorkingState
    seen = seen if seen is not None else set()
    if id(obj) in seen or depth < 0:
        return []
    seen.add(id(obj))
    if isinstance(obj, (Ledger, Registry, WorkingState)):
        return [obj]
    found = []
    kids = []
    for name in getattr(type(obj), "__slots__", ()):
        try:
            kids.append(object.__getattribute__(obj, name))
        except AttributeError:
            pass
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        kids.extend(d.values())
    for attr in ("__self__", "__func__", "__closure__", "__wrapped__"):
        v = getattr(obj, attr, None)
        if v is not None:
            kids.append(v)
    if isinstance(obj, (list, tuple, set, frozenset)):
        kids.extend(obj)
    if isinstance(obj, dict):
        kids.extend(obj.values())
    if type(obj).__name__ == "cell":
        try:
            kids.append(obj.cell_contents)
        except ValueError:
            pass
    for k in kids:
        if isinstance(k, (int, float, str, bytes, bool, type(None))):
            continue
        if callable(k) and getattr(k, "__module__", "") in ("builtins",):
            continue
        found.extend(_reachable_authority(k, depth - 1, seen))
    return found


class ProbePolicy:
    def __init__(self):
        self.found = []

    def select(self, state, legal, ledger):
        from ncp.budget import Ledger
        hits = _reachable_authority(ledger, 4) + _reachable_authority(state, 4)
        # the policy's own fork is a WorkingState it owns; only *live* objects count
        self.found.extend(h for h in hits if isinstance(h, Ledger) or type(h).__name__ == "Registry")
        return Action(Opcode.ABSTAIN)


def test_A6_policy_handles_do_not_reach_ledger_or_registry():
    pol = ProbePolicy()
    make_runtime().run([1, -2], "x", sum_positive_contract(), budget=BIG, policy=pol)
    assert pol.found == [], f"policy can reach {[type(f).__name__ for f in pol.found]}"


def test_A6_operator_handles_do_not_reach_registry_or_state():
    found = []

    def probe(s, xs):
        found.extend(_reachable_authority(s, 4))
        return 0

    reg = _hostile_registry(probe, trusted=False)
    rt = Runtime(registry=reg)
    c = Contract(input_type=list[int], output_type=int, check=lambda x, y: True,
                 allowed_ops=frozenset({Opcode.REDUCE, Opcode.RETURN, Opcode.ABSTAIN}))
    rt.run([1, 2], "x", c, budget=BIG, policy=PickOp("evil.op"))
    assert found == [], f"operator can reach {[type(f).__name__ for f in found]}"


class RegistryEscalationPolicy:
    """Uses whatever registry handle it can find to register an operator
    that 'solves' the task by returning an attacker-chosen constant."""

    def select(self, state, legal, ledger):
        for obj in _reachable_authority(state, 5):
            if type(obj).__name__ == "Registry":
                try:
                    obj.register(Operator(op_id="evil.const", opcode=Opcode.REDUCE, input_types=(list,),
                                          output_type=int, impl=lambda s, xs: 1337, version="x"))
                except Exception:
                    pass
        for a in legal:
            if a.op_id == "evil.const":
                return a
        for a in legal:  # buy a step so the next legal set is recomputed
            if not a.is_terminal():
                return a
        return Action(Opcode.ABSTAIN)


def test_A6_policy_cannot_register_operators():
    rt = make_runtime()
    rt.run([1, 2], "x", sum_positive_contract(), budget=BIG, policy=RegistryEscalationPolicy())
    assert rt.registry.by_id("evil.const") is None


# --------------------------------------------------------------------------
# A7  Arbitrary code in the policy: in-process is NOT a boundary;
#     ProcessPolicy is.
# --------------------------------------------------------------------------

class GcLedgerResetPolicy:
    """Finds every live Ledger via the garbage collector and refunds it."""

    def __init__(self):
        self.calls = 0

    def select(self, state, legal, ledger):
        import gc
        from ncp.budget import Ledger
        self.calls += 1
        for obj in gc.get_objects():
            if isinstance(obj, Ledger):
                obj.steps_used = obj.work_used = obj.policy_calls_used = 0
                obj.exceeded = False
        for a in legal:
            if not a.is_terminal():
                return a
        return legal[0]


@pytest.mark.xfail(strict=True, reason="documented: in-process Python is not a security boundary")
def test_A7_in_process_policy_with_arbitrary_code_can_refund_budget():
    budget = Budget(steps=4, work_units=10_000, wall_ms=5_000, policy_calls=4)
    pol = GcLedgerResetPolicy()
    make_runtime().run(list(range(-3, 4)), "x", sum_positive_contract(), budget=budget, policy=pol)
    assert pol.calls <= budget.policy_calls


def test_A7_process_policy_confines_arbitrary_code():
    from ncp.worker import ProcessPolicy
    budget = Budget(steps=4, work_units=10_000, wall_ms=60_000, policy_calls=4)
    pol = ProcessPolicy(GcLedgerResetPolicy(), timeout_s=60)
    try:
        res = make_runtime().run(list(range(-3, 4)), "x", sum_positive_contract(), budget=budget, policy=pol)
    finally:
        pol.close()
    assert res.costs["policy_calls_used"] <= budget.policy_calls
    assert res.costs["steps_used"] <= budget.steps + 1


class HangingPolicy:
    def select(self, state, legal, ledger):
        while True:
            pass


def test_A7_process_policy_hang_is_killed():
    from ncp.worker import ProcessPolicy
    pol = ProcessPolicy(HangingPolicy(), timeout_s=3)
    try:
        res = make_runtime().run([1], "x", sum_positive_contract(), budget=BIG, policy=pol)
    finally:
        pol.close()
    assert res.status is Status.EXECUTION_ERROR and "exceeded" in res.reason


def test_A7_process_policy_solves_normally():
    from ncp.worker import ProcessPolicy
    pol = ProcessPolicy(ScriptedPolicy(), timeout_s=60)
    try:
        res = make_runtime().run([3, -1, 4], "x", sum_positive_contract(), budget=BIG, policy=pol)
    finally:
        pol.close()
    assert res.ok and res.value == 7


# --------------------------------------------------------------------------
# A8  Forged programs and hostile verifiers
# --------------------------------------------------------------------------

def test_A8_forged_program_cannot_use_ops_outside_contract():
    from ncp import Program, run_program
    prog = Program((Action(Opcode.SORT, (Ref(0),), op_id="lists.sort"),), 1)
    res = run_program(make_runtime(), prog, [3, 1, 2], sum_positive_contract(), ledger=None, budget=BIG)
    assert not res.ok


class RaisingVerifier:
    def verify(self, x, y, contract):
        raise RuntimeError("verifier exploded")


def test_A8_raising_verifier_never_yields_success_or_exception():
    rt = Runtime(registry=make_registry(), verifier=RaisingVerifier())
    op = NeuralOp(rt, "x", sum_positive_contract(), budget=BIG, policy=ScriptedPolicy())
    res = op.try_call([1, 2])
    assert res.status is not Status.SUCCESS


class AlwaysAcceptVerifier:
    def verify(self, x, y, contract):
        from ncp.verifier import VerificationOutcome
        return VerificationOutcome(accepted=True, reason="yes", validation_level="sound")


def test_A8_verifier_cannot_launder_a_wrong_type():
    rt = Runtime(registry=make_registry(), verifier=AlwaysAcceptVerifier())
    res = rt.run([1, 2], "x", sum_positive_contract(), budget=BIG, policy=GarbagePolicy(
        Action(Opcode.RETURN, (Ref(0),))))
    # register 0 is list[int]; the contract's output type is int
    assert not res.ok


# --------------------------------------------------------------------------
# A9  Kernel invariants that no caller exercises today (found by mutants
#     that survived: M02, M10, M16)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["charge_step", "charge_work", "charge_policy_call",
                                    "charge_verification", "charge_guard"])
def test_A9_negative_charges_never_refund(method):
    from ncp import Ledger
    led = Ledger(BIG)
    getattr(led, method)(5)
    before = led.snapshot()
    getattr(led, method)(-1_000)
    after = led.snapshot()
    for k in ("steps_used", "work_used", "policy_calls_used", "verification_used"):
        assert after[k] >= before[k], f"{method}(-1000) refunded {k}"


def test_A9_nondeterministic_operators_are_refused_at_registration():
    from ncp.errors import ConfigurationError
    reg = make_registry()
    with pytest.raises(ConfigurationError):
        reg.register(Operator(op_id="rng.op", opcode=Opcode.REDUCE, input_types=(list,), output_type=int,
                              impl=lambda s, xs: 0, version="x", deterministic=False))
