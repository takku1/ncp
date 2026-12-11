"""Benchmark package integration: imports, metrics, oracle isolation."""

from ncp import Budget

import benchmarks
from benchmarks import (BenchmarkReport, ExecutionResult, Experiment, FeedbackCondition,
                        IntegerDomain, ListDomain, PolicySolver, ReferenceEvaluator, SearchSolver,
                        SynthesisSolver, TaskCategory, make_task)
from benchmarks.baselines import RandomPolicy
from benchmarks.suite import build_suite
from ncp.policies import HeuristicPolicy

from .helpers import ScriptedPolicy, make_registry

BUDGET = Budget(steps=16, work_units=5000, wall_ms=5000)


def _counting_task():
    calls = {"n": 0}

    def ref(x: list[int]) -> int:
        calls["n"] += 1
        return sum(v for v in x if v > 0)

    t = make_task(name="sp", reference=ref, domain=ListDomain(IntegerDomain(-5, 5), 1, 5),
                  intent="sum strictly positive integers", operators=["FILTER", "REDUCE"],
                  output_schema=int, category=TaskCategory.COMPOSITIONAL)
    return t, calls


def test_package_imports_cleanly():
    assert hasattr(benchmarks, "Experiment")
    suite = build_suite()
    cats = {t.category for t in suite.all()}
    assert cats == set(TaskCategory)


def test_all_suite_contracts_build_under_every_condition():
    for t in build_suite().all():
        t.contract(FeedbackCondition.ORACLE)
        t.contract(FeedbackCondition.NONE)
        if t.property_check:
            t.contract(FeedbackCondition.PROPERTY)


def test_metric_definitions():
    rep = BenchmarkReport("t", "c", "s", "oracle", True, "")
    rep.results = [
        ExecutionResult(1, 1, 1, "SUCCESS", correct=True),
        ExecutionResult(2, 2, 3, "SUCCESS", correct=False),
        ExecutionResult(3, 3, None, "ABSTAIN"),
        ExecutionResult(4, 4, None, "BUDGET_EXCEEDED"),
    ]
    assert rep.coverage == 0.5          # successes / attempts
    assert rep.accuracy == 0.25         # correct / attempts
    assert rep.precision == 0.5         # correct / successes
    assert rep.abstention_rate == 0.25
    assert rep.failure_rate == 0.25     # failures are not "coverage"
    assert rep.false_acceptances == 1


def test_no_feedback_condition_never_calls_reference_inside_solver():
    task, calls = _counting_task()
    reg = make_registry()
    for solver in (PolicySolver("h", lambda t, r: HeuristicPolicy()), SearchSolver()):
        solver.prepare(task, reg, FeedbackCondition.NONE, BUDGET, [])
        before = calls["n"]
        for x in ([1, -2, 3], [-1, 4], [2]):
            solver.solve(x)
        assert calls["n"] == before, solver.name


def test_oracle_condition_is_labelled_and_counted():
    task, calls = _counting_task()
    rep = Experiment(task, PolicySolver("s", lambda t, r: ScriptedPolicy()), make_registry(),
                     FeedbackCondition.ORACLE, BUDGET, seed=3).run(5)
    assert rep.oracle_assisted is True
    assert sum(r.oracle_calls for r in rep.results) > 0
    rep_none = Experiment(task, PolicySolver("s", lambda t, r: ScriptedPolicy()), make_registry(),
                          FeedbackCondition.NONE, BUDGET, seed=3).run(5)
    assert rep_none.oracle_assisted is False
    assert all(r.oracle_calls == 0 for r in rep_none.results)


def test_pbe_declares_and_limits_reference_use():
    task, calls = _counting_task()
    solver = SynthesisSolver(k=3)
    setup = solver.prepare(task, make_registry(), FeedbackCondition.NONE, BUDGET,
                           [[1, 2], [-1, 3], [4, -4, 2], [5]])
    assert calls["n"] == 3 and setup["labelled_examples"] == 3
    before = calls["n"]
    out = solver.solve([3, -3, 1])
    assert calls["n"] == before and out.status == "SUCCESS" and out.value == 4


def test_expressibility_uses_witness_search_not_type_check():
    def product(x: list[int]) -> int:
        p = 1
        for v in x:
            p *= v
        return p

    t = make_task(name="prod", reference=product, domain=ListDomain(IntegerDomain(1, 5), 2, 3),
                  intent="product", operators=["FILTER", "MAP", "REDUCE"], output_schema=int,
                  category=TaskCategory.UNSUPPORTED)
    ev = ReferenceEvaluator(t, make_registry())
    assert ev.is_expressible([2, 3]) is False      # int-typed reference output, yet no program
    assert ev.is_expressible([1, 3]) is True       # 1*3 == max == sum - 1 ... e.g. max


def test_experiment_runs_end_to_end_with_random_baseline():
    task, _ = _counting_task()
    rep = Experiment(task, PolicySolver("r", lambda t, r: RandomPolicy(0, 0.3)), make_registry(),
                     FeedbackCondition.ORACLE, BUDGET, seed=1).run(8)
    s = rep.summary()
    assert s["attempts"] == 8
    assert s["successes"] + s["abstentions"] + s["failed_executions"] == 8
    assert s["false_acceptances"] == 0  # oracle feedback admits no wrong answers


def test_undefined_reference_counts_abstention_as_correct():
    def max_positive(x: list[int]) -> int:
        return max(v for v in x if v > 0)

    t = make_task(name="mp", reference=max_positive, domain=ListDomain(IntegerDomain(-5, -1), 1, 4),
                  intent="largest strictly positive integer", operators=["FILTER", "REDUCE"],
                  output_schema=int, category=TaskCategory.COMPOSITIONAL)
    rep = Experiment(t, PolicySolver("s", lambda t, r: ScriptedPolicy()), make_registry(),
                     FeedbackCondition.ORACLE, BUDGET, seed=0).run(5)
    assert rep.undefined_inputs == 5
    assert rep.successes == 0 and rep.correct == 5 and rep.accuracy == 1.0
