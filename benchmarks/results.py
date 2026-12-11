"""Benchmark results, metrics and failure classification.

Metric definitions (all denominators are explicit):

* ``attempts``           -- inputs evaluated.
* ``coverage``           -- successful returns / attempts.
* ``accuracy``           -- correct outcomes / attempts, where a correct
  outcome is the reference's answer, or *no* answer on an input where the
  reference itself is undefined (it raises).
* ``precision``          -- correct / successful returns.
* ``abstention_rate``    -- explicit abstentions / attempts.
* ``failure_rate``       -- failed executions (budget, error, security,
  invalid input) / attempts.  Reported separately from abstentions.
* ``false_acceptances``  -- successful returns that the evaluator judged
  incorrect (only possible when the runtime check is weaker than the
  reference, e.g. PROPERTY or NONE feedback).

Every report carries its feedback condition, whether execution was
oracle-assisted, and what information the solver had.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from statistics import mean
from typing import Any, Optional


class FailureCategory(Enum):
    # Runtime-observable (from the NCP Result status)
    NONE = "NONE"
    INVALID_INPUT = "INVALID_INPUT"
    ABSTAINED = "ABSTAINED"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    EXECUTION_ERROR = "EXECUTION_ERROR"
    SECURITY_VIOLATION = "SECURITY_VIOLATION"
    # Evaluator-inferred
    WRONG_ANSWER = "WRONG_ANSWER"                    # accepted but incorrect
    UNSUPPORTED_COMPUTATION = "UNSUPPORTED_COMPUTATION"  # no witness exists (searched exhaustively)
    UNKNOWN_EXPRESSIBILITY = "UNKNOWN_EXPRESSIBILITY"    # witness search hit a limit


@dataclass
class ExecutionResult:
    input_value: Any
    reference_output: Any
    output: Any = None
    status: str = ""
    failure_category: FailureCategory = FailureCategory.NONE
    costs: dict = field(default_factory=dict)
    trace_id: str = ""
    correct: bool = False
    expressible: Optional[bool] = None   # None = unknown (search limit)
    reference_defined: bool = True       # False: task undefined on input; correct = no answer
    oracle_calls: int = 0
    reason: str = ""
    provenance: str = ""

    @property
    def succeeded(self) -> bool:
        return self.status == "SUCCESS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "input": _jsonable(self.input_value),
            "reference_output": _jsonable(self.reference_output),
            "output": _jsonable(self.output),
            "status": self.status,
            "failure_category": self.failure_category.value,
            "costs": self.costs,
            "correct": self.correct,
            "expressible": self.expressible,
            "reference_defined": self.reference_defined,
            "oracle_calls": self.oracle_calls,
            "reason": self.reason,
            "provenance": self.provenance,
        }


def _jsonable(v: Any) -> Any:
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return repr(v)


@dataclass
class BenchmarkReport:
    task_name: str
    category: str
    solver: str
    condition: str
    oracle_assisted: bool
    information: str
    results: list[ExecutionResult] = field(default_factory=list)
    seed: Optional[int] = None
    setup_costs: dict = field(default_factory=dict)   # e.g. synthesis / training compute

    # -- counts ---------------------------------------------------------

    @property
    def attempts(self) -> int:
        return len(self.results)

    @property
    def successes(self) -> int:
        return sum(1 for r in self.results if r.succeeded)

    @property
    def correct(self) -> int:
        """Correct outcomes: a right answer, or no answer where the task is
        undefined on the input."""
        return sum(1 for r in self.results if r.correct)

    @property
    def correct_returns(self) -> int:
        return sum(1 for r in self.results if r.succeeded and r.correct)

    @property
    def undefined_inputs(self) -> int:
        return sum(1 for r in self.results if not r.reference_defined)

    @property
    def false_acceptances(self) -> int:
        return sum(1 for r in self.results if r.succeeded and not r.correct)

    @property
    def abstentions(self) -> int:
        return sum(1 for r in self.results if r.status == "ABSTAIN")

    @property
    def failed_executions(self) -> int:
        return sum(1 for r in self.results if not r.succeeded and r.status != "ABSTAIN")

    @property
    def expressible_inputs(self) -> int:
        return sum(1 for r in self.results if r.expressible is True)

    @property
    def unsupported_inputs(self) -> int:
        return sum(1 for r in self.results if r.expressible is False)

    # -- rates ----------------------------------------------------------

    def _rate(self, n: int, d: int) -> float:
        return n / d if d else 0.0

    @property
    def coverage(self) -> float:
        return self._rate(self.successes, self.attempts)

    @property
    def accuracy(self) -> float:
        return self._rate(self.correct, self.attempts)

    @property
    def precision(self) -> float:
        return self._rate(self.correct_returns, self.successes)

    @property
    def abstention_rate(self) -> float:
        return self._rate(self.abstentions, self.attempts)

    @property
    def failure_rate(self) -> float:
        return self._rate(self.failed_executions, self.attempts)

    @property
    def accuracy_on_expressible(self) -> float:
        ex = [r for r in self.results if r.expressible is True]
        return self._rate(sum(1 for r in ex if r.succeeded and r.correct), len(ex))

    @property
    def correct_abstention_rate(self) -> float:
        """Abstentions/failures on inputs with no witness, over such inputs."""
        un = [r for r in self.results if r.expressible is False]
        return self._rate(sum(1 for r in un if not r.succeeded), len(un))

    def mean_cost(self, key: str) -> float:
        vals = [r.costs.get(key, 0) for r in self.results]
        return mean(vals) if vals else 0.0

    def failures_by_category(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.results:
            if r.failure_category is not FailureCategory.NONE:
                out[r.failure_category.value] = out.get(r.failure_category.value, 0) + 1
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "task": self.task_name,
            "category": self.category,
            "solver": self.solver,
            "condition": self.condition,
            "oracle_assisted": self.oracle_assisted,
            "information": self.information,
            "attempts": self.attempts,
            "successes": self.successes,
            "correct": self.correct,
            "false_acceptances": self.false_acceptances,
            "abstentions": self.abstentions,
            "failed_executions": self.failed_executions,
            "expressible_inputs": self.expressible_inputs,
            "unsupported_inputs": self.unsupported_inputs,
            "undefined_inputs": self.undefined_inputs,
            "coverage": round(self.coverage, 4),
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "accuracy_on_expressible": round(self.accuracy_on_expressible, 4),
            "correct_abstention_rate": round(self.correct_abstention_rate, 4),
            "abstention_rate": round(self.abstention_rate, 4),
            "failure_rate": round(self.failure_rate, 4),
            "mean_work": round(self.mean_cost("work_used"), 2),
            "mean_steps": round(self.mean_cost("steps_used"), 2),
            "mean_verification_work": round(self.mean_cost("verification_used"), 2),
            "mean_oracle_calls": round(mean([r.oracle_calls for r in self.results]) if self.results else 0, 2),
            "failures_by_category": self.failures_by_category(),
            "setup_costs": self.setup_costs,
            "seed": self.seed,
        }

    def to_dict(self, include_results: bool = True) -> dict[str, Any]:
        d = self.summary()
        if include_results:
            d["results"] = [r.to_dict() for r in self.results]
        return d
