"""Reference evaluator, solvers and the Experiment runner.

Information isolation:

* The reference implementation runs only here (expected outputs and
  witness search).  Solvers never receive it, except :class:`SynthesisSolver`,
  which is *declared* to receive ``k`` labelled training examples -- that
  is the information a programming-by-example baseline has.
* Training inputs and test inputs come from disjoint RNG streams.
* Every verifier call a solver makes is counted.  Under ORACLE feedback
  those calls are oracle access and the report is marked oracle-assisted.

Expressibility is decided by evaluator-side witness search over the task's
own operator set (``ncp.search``), not by "the reference returned a value of
the right type": ``True`` = a program was found, ``False`` = the whole space
up to ``max_depth`` was searched without one, ``None`` = a search limit was
hit first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional
import random

from ncp import Budget, NeuralOp, Registry, Runtime, Status
from ncp.program import run_program
from ncp.search import SearchLimits, SearchPolicy, find_witness, synthesize_from_examples
from ncp.verifier import ContractVerifier, CountingVerifier

from .results import BenchmarkReport, ExecutionResult, FailureCategory
from .tasks import FeedbackCondition, TaskSpec

_STATUS_CATEGORY = {
    "INVALID_INPUT": FailureCategory.INVALID_INPUT,
    "ABSTAIN": FailureCategory.ABSTAINED,
    "BUDGET_EXCEEDED": FailureCategory.BUDGET_EXCEEDED,
    "EXECUTION_ERROR": FailureCategory.EXECUTION_ERROR,
    "SECURITY_VIOLATION": FailureCategory.SECURITY_VIOLATION,
}


@dataclass
class SolveOutcome:
    status: str
    value: Any = None
    costs: dict = None  # type: ignore[assignment]
    reason: str = ""
    verifier_calls: int = 0
    provenance: str = ""


class ReferenceEvaluator:
    """Evaluator-side ground truth and expressibility."""

    def __init__(self, task: TaskSpec, registry: Registry,
                 limits: SearchLimits = SearchLimits(max_depth=4, max_nodes=20000)):
        self.task = task
        self.registry = registry
        self.limits = limits
        self._oracle = task.contract(FeedbackCondition.ORACLE)
        self._cache: dict[str, tuple[Optional[bool], Any]] = {}

    def expected_output(self, x: Any) -> Any:
        return self.task.reference(x)

    def expressibility(self, x: Any) -> tuple[Optional[bool], Any]:
        key = repr(x)
        if key not in self._cache:
            res = find_witness(self.registry, self._oracle, x, self.limits)
            if res.found:
                self._cache[key] = (True, res.program)
            elif res.exhaustive_negative:
                self._cache[key] = (False, None)
            else:
                self._cache[key] = (None, None)
        return self._cache[key]

    def is_expressible(self, x: Any) -> Optional[bool]:
        return self.expressibility(x)[0]


# -- solvers ---------------------------------------------------------------


class Solver:
    name = "solver"
    information = ""

    def prepare(self, task: TaskSpec, registry: Registry, condition: FeedbackCondition,
                budget: Budget, train_inputs: list) -> dict:
        return {}

    def solve(self, x: Any) -> SolveOutcome:  # pragma: no cover - interface
        raise NotImplementedError


class PolicySolver(Solver):
    """Closed-loop NCP execution with a step-wise policy."""

    def __init__(self, name: str, policy_factory: Callable[[TaskSpec, Registry], Any],
                 adaptive: bool = False):
        self.name = name
        self.policy_factory = policy_factory
        self.adaptive = adaptive
        self.information = "intent, input, legal actions, step observations, verifier verdicts on RETURN"

    def prepare(self, task, registry, condition, budget, train_inputs):
        self.verifier = CountingVerifier(ContractVerifier())
        rt = Runtime(registry=registry, verifier=self.verifier)
        self.op = NeuralOp(
            runtime=rt, intent=task.intent, contract=task.contract(condition), budget=budget,
            policy=self.policy_factory(task, registry), verifier=self.verifier,
            adaptive=self.adaptive,
        )
        return {}

    def solve(self, x):
        before = self.verifier.calls
        r = self.op.try_call(x)
        return SolveOutcome(r.status.name, r.value, r.costs, r.reason,
                            self.verifier.calls - before, r.provenance.value)


class SearchSolver(Solver):
    """Breadth-first enumerative search with the same Budget as NCP."""

    def __init__(self, max_depth: int = 4, max_nodes: int = 20000, budget_scale: int = 1):
        self.name = "search" if budget_scale == 1 else f"search(x{budget_scale})"
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.budget_scale = budget_scale
        self.information = (
            "input, operator set, verifier verdicts on RETURN; "
            + ("same budget as NCP" if budget_scale == 1 else f"{budget_scale}x the NCP budget")
        )

    def prepare(self, task, registry, condition, budget, train_inputs):
        self.search = SearchPolicy(registry, self.max_depth, self.max_nodes)
        self.contract = task.contract(condition)
        k = self.budget_scale
        self.budget = Budget(steps=budget.steps * k, work_units=budget.work_units * k,
                             wall_ms=budget.wall_ms * k, policy_calls=budget.policy_calls * k,
                             memory_bytes=budget.memory_bytes)
        return {"budget": self.budget.to_dict()}

    def solve(self, x):
        verifier = CountingVerifier(ContractVerifier())
        res = self.search.solve(x, self.contract, self.budget, verifier)
        if res.limit_hit == "invalid_input":
            return SolveOutcome("INVALID_INPUT", reason="invalid input")
        if res.found:
            return SolveOutcome("SUCCESS", res.final_values[0], res.costs,
                                res.program.describe(), verifier.calls, "search")
        status = "BUDGET_EXCEEDED" if res.limit_hit == "budget" else "ABSTAIN"
        return SolveOutcome(status, None, res.costs, f"no program (limit={res.limit_hit})",
                            verifier.calls, "search")


class SynthesisSolver(Solver):
    """Programming by example: synthesize one program from ``k`` labelled
    training inputs, then run it on each test input.  Uses the reference
    *only* to label those ``k`` training inputs (declared information)."""

    def __init__(self, k: int = 4, max_depth: int = 4, max_nodes: int = 20000):
        self.name = f"pbe(k={k})"
        self.k = k
        self.limits = SearchLimits(max_depth=max_depth, max_nodes=max_nodes)
        self.information = f"{k} labelled training examples; verifier on test RETURN per condition"

    def prepare(self, task, registry, condition, budget, train_inputs):
        self.runtime = Runtime(registry=registry)
        self.contract = task.contract(condition)
        self.condition = condition
        self.budget = budget
        self.intent = task.intent
        examples = []
        for x in train_inputs:
            try:
                examples.append((x, task.reference(x)))
            except Exception:
                continue
            if len(examples) >= self.k:
                break
        key = (task.fingerprint(), registry.fingerprint(), repr(examples), self.limits)
        if key not in self._cache:
            self._cache[key] = self._synthesize(registry, examples)
        self.program, setup = self._cache[key]
        return dict(setup)

    _cache: dict = {}

    def _synthesize(self, registry, examples):
        """Fit all examples; if no program does, fit the largest
        leave-one-out subset (the dropped example is recorded)."""
        nodes = work = 0
        attempts = [(examples, None)] + [
            (examples[:i] + examples[i + 1:], i) for i in range(len(examples))
        ] if len(examples) > 1 else [(examples, None)]
        for subset, dropped in attempts:
            res = synthesize_from_examples(registry, self.contract, subset, self.limits)
            nodes += res.nodes_expanded
            work += res.costs.get("work_used", 0)
            if res.found:
                return res.program, {"synthesis_nodes": nodes, "synthesis_work": work,
                                     "program": res.program.describe(),
                                     "labelled_examples": len(examples),
                                     "dropped_example": dropped}
        return None, {"synthesis_nodes": nodes, "synthesis_work": work, "program": None,
                      "labelled_examples": len(examples), "dropped_example": None}

    def solve(self, x):
        if self.program is None:
            return SolveOutcome("ABSTAIN", reason="no program synthesized", provenance="pbe")
        verifier = CountingVerifier(ContractVerifier())
        r = run_program(self.runtime, self.program, x, self.contract, self.intent,
                        budget=self.budget, verifier=verifier,
                        verify=self.condition is not FeedbackCondition.NONE)
        return SolveOutcome(r.status.name, r.value, r.costs, r.reason, verifier.calls, "pbe")


# -- experiment ------------------------------------------------------------


class Experiment:
    """Evaluate one solver on one task under one feedback condition."""

    def __init__(self, task: TaskSpec, solver: Solver, registry: Registry,
                 condition: FeedbackCondition = FeedbackCondition.ORACLE,
                 budget: Optional[Budget] = None, seed: int = 0,
                 evaluator: Optional[ReferenceEvaluator] = None):
        self.task = task
        self.solver = solver
        self.registry = registry
        self.condition = condition
        self.budget = budget or Budget(steps=16, work_units=5000, wall_ms=2000)
        self.seed = seed
        self.evaluator = evaluator or ReferenceEvaluator(task, registry)

    def inputs(self, trials: int) -> tuple[list, list]:
        test = self.task.input_domain.generate(random.Random(self.seed), trials)
        train = self.task.input_domain.generate(random.Random(self.seed + 1_000_003), max(8, trials))
        return test, train

    def run(self, trials: int = 50) -> BenchmarkReport:
        test, train = self.inputs(trials)
        setup = self.solver.prepare(self.task, self.registry, self.condition, self.budget, train)
        report = BenchmarkReport(
            task_name=self.task.name, category=self.task.category.value, solver=self.solver.name,
            condition=self.condition.value,
            oracle_assisted=self.condition is FeedbackCondition.ORACLE,
            information=self.solver.information, seed=self.seed, setup_costs=setup,
        )
        for x in test:
            try:
                expected, defined = self.evaluator.expected_output(x), True
            except Exception:
                # The task is undefined on x (e.g. max of no positives): the
                # correct behaviour is to return nothing.
                expected, defined = None, False
            expressible = self.evaluator.is_expressible(x) if defined else False
            out = self.solver.solve(x)
            succeeded = out.status == "SUCCESS"
            if defined:
                correct = succeeded and type(out.value) is type(expected) and out.value == expected
            else:
                correct = not succeeded
            if succeeded:
                cat = FailureCategory.NONE if correct else FailureCategory.WRONG_ANSWER
            else:
                cat = _STATUS_CATEGORY.get(out.status, FailureCategory.EXECUTION_ERROR)
            report.results.append(ExecutionResult(
                input_value=x, reference_output=expected,
                output=out.value if succeeded else None, status=out.status,
                failure_category=cat, costs=out.costs or {}, correct=correct,
                expressible=expressible, reference_defined=defined,
                oracle_calls=out.verifier_calls if self.condition is FeedbackCondition.ORACLE else 0,
                reason=out.reason, provenance=out.provenance,
            ))
        return report
