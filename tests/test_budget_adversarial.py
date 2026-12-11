"""No execution path may return SUCCESS after a budget limit is exceeded."""

import random
import time

from ncp import Budget, Ledger, NeuralOp, Runtime, Status
from ncp.policies import HeuristicPolicy
from ncp.verifier import ContractVerifier

from benchmarks.baselines import RandomPolicy

from .helpers import BIG, ScriptedPolicy, make_registry, sum_positive_contract


class ExpensiveVerifyRuntime(Runtime):
    VERIFICATION_COST = 50


def test_verification_charge_past_limit_never_commits():
    rt = ExpensiveVerifyRuntime(registry=make_registry())
    res = rt.run([-2, 4, 0, 7], "sum positives", sum_positive_contract(),
                 budget=Budget(steps=16, work_units=40), policy=ScriptedPolicy())
    assert res.status is Status.BUDGET_EXCEEDED
    assert res.value is None
    assert res.costs["exceeded"] is True


def test_exact_budget_spend_may_commit():
    # Measure the exact cost, then rerun with exactly that work budget.
    rt = Runtime(registry=make_registry())
    first = rt.run([-2, 4, 0, 7], "x", sum_positive_contract(), budget=BIG, policy=ScriptedPolicy())
    assert first.ok
    exact = Budget(steps=first.costs["steps_used"], work_units=first.costs["work_used"], wall_ms=10_000)
    again = rt.run([-2, 4, 0, 7], "x", sum_positive_contract(), budget=exact, policy=ScriptedPolicy())
    assert again.ok and again.value == 11
    one_less = Budget(steps=exact.steps, work_units=exact.work_units - 1, wall_ms=10_000)
    short = rt.run([-2, 4, 0, 7], "x", sum_positive_contract(), budget=one_less, policy=ScriptedPolicy())
    assert not short.ok


def test_cached_replay_cannot_commit_over_budget():
    rt = ExpensiveVerifyRuntime(registry=make_registry())
    op = NeuralOp(rt, "sum positives", sum_positive_contract(), budget=BIG, policy=ScriptedPolicy())
    assert op.try_call([-2, 4, 0, 7]).ok
    op.budget = Budget(steps=16, work_units=45, wall_ms=10_000)
    res = op.try_call([-5, 10, 0, 3])
    assert op.cache_stats["hits"] == 1
    assert res.status is Status.BUDGET_EXCEEDED
    assert res.costs["exceeded"] is True


def test_supplied_ledger_is_reused_by_run():
    rt = Runtime(registry=make_registry())
    ledger = Ledger(BIG)
    ledger.charge_work(7)
    res = rt.run([-2, 4, 0, 7], "x", sum_positive_contract(), policy=ScriptedPolicy(), meter=ledger)
    assert res.ok
    assert ledger.steps_used == res.costs["steps_used"] > 0
    assert ledger.work_used == res.costs["work_used"] > 7


def test_slow_verifier_hits_wall_clock_commit_gate():
    class SlowVerifier(ContractVerifier):
        def verify(self, x, y, c):
            time.sleep(0.06)
            return super().verify(x, y, c)

    rt = Runtime(registry=make_registry(), verifier=SlowVerifier())
    res = rt.run([-2, 4, 0, 7], "x", sum_positive_contract(), budget=Budget(wall_ms=40),
                 policy=ScriptedPolicy())
    assert res.status is Status.BUDGET_EXCEEDED


def test_fuzz_success_implies_within_limits():
    """Randomized: across policies, inputs and budgets, SUCCESS only ever
    comes with every resource within its limit."""
    rng = random.Random(1234)
    reg = make_registry()
    contract = sum_positive_contract()
    for trial in range(300):
        b = Budget(steps=rng.randint(1, 12), work_units=rng.randint(1, 60),
                   policy_calls=rng.randint(1, 12), wall_ms=10_000)
        x = [rng.randint(-5, 5) for _ in range(rng.randint(0, 6))]
        pol = rng.choice([HeuristicPolicy(), ScriptedPolicy(), RandomPolicy(seed=trial)])
        rt = Runtime(registry=reg)
        if rng.random() < 0.5:
            op = NeuralOp(rt, "sum positives", contract, budget=b, policy=pol)
            op.try_call([rng.randint(-5, 5) for _ in range(len(x))])  # may populate the cache
            res = op.try_call(x)
        else:
            res = rt.run(x, "sum positives", contract, budget=b, policy=pol)
        if res.ok:
            c = res.costs
            assert c["steps_used"] <= b.steps, (trial, c)
            assert c["work_used"] <= b.work_units, (trial, c)
            assert c["policy_calls_used"] <= b.policy_calls, (trial, c)
            assert c["exceeded"] is False
            assert res.value == sum(v for v in x if v > 0)
