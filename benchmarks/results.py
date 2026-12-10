"""Benchmark results, metrics, and failure classifications.

Every NCP execution receives a :class:`ExecutionResult` with a structured
:class:`FailureCategory`.  Runtime-observable reasons (from the ``Result``
status) are distinguished from evaluator-inferred diagnoses (e.g.
"unsupported computation" when no witness trace exists).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import uuid


class FailureCategory(Enum):
    """Structured classification of an unsuccessful execution.

    Runtime-observable categories come from the NCP ``Result.status``.
    Evaluator-inferred categories require additional analysis (e.g.
    comparing against a witness trace) and should be reported separately.
    """

    # Runtime-observable (from NCP Result status)
    INVALID_INPUT = "INVALID_INPUT"
    NO_LEGAL_ACTION = "NO_LEGAL_ACTION"
    POLICY_FAILURE = "POLICY_FAILURE"
    INVALID_RETURN = "INVALID_RETURN"
    VERIFICATION_FAILURE = "VERIFICATION_FAILURE"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    EXECUTION_ERROR = "EXECUTION_ERROR"
    ABSTAINED = "ABSTAINED"

    # Evaluator-inferred (requires external analysis)
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    UNSUPPORTED_COMPUTATION = "UNSUPPORTED_COMPUTATION"
    CACHE_INVALIDATION = "CACHE_INVALIDATION"
    TIMEOUT = "TIMEOUT"
    UNKNOWN_FAILURE = "UNKNOWN_FAILURE"


@dataclass
class ExecutionResult:
    """Result of evaluating one NCP call against one input.

    Attributes:
        input_value: the input provided to NCP.
        reference_output: the reference implementation's output.
        ncp_output: NCP's produced output (None on failure).
        status: NCP terminal status.
        failure_category: structured classification of failure.
        costs: resource snapshot from the ledger.
        trace_id: reproducible trace identifier.
        correct: whether NCP's output equals the reference output.
        accepted: whether the verifier accepted the output.
        oracle_assisted: whether the runtime verifier used the reference
            implementation (oracle-assisted execution).
    """

    input_value: Any
    reference_output: Any
    ncp_output: Any = None
    status: str = ""
    failure_category: FailureCategory = FailureCategory.UNKNOWN_FAILURE
    costs: dict = field(default_factory=dict)
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    correct: bool = False
    accepted: bool = False
    oracle_assisted: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "input": self.input_value,
            "reference_output": self.reference_output,
            "ncp_output": self.ncp_output,
            "status": self.status,
            "failure_category": self.failure_category.value,
            "costs": self.costs,
            "trace_id": self.trace_id,
            "correct": self.correct,
            "accepted": self.accepted,
            "oracle_assisted": self.oracle_assisted,
            "reason": self.reason,
        }


@dataclass
class BenchmarkReport:
    """Aggregate report across many evaluation trials.

    Attributes:
        task_name: name of the evaluated task.
        total_tasks: number of inputs attempted.
        correct: number of exactly correct outputs.
        incorrect: number of incorrect outputs.
        abstentions: number of abstentions.
        failures_by_category: count per failure category.
        computational_coverage: fraction of inputs with a returned result.
        precision: correctness among returned results.
        overall_success: fraction of inputs fully solved.
        total_work: cumulative computational work units.
        total_wall_ms: cumulative wall-clock time.
        results: per-input execution results.
        seed: random seed used for generation.
    """

    task_name: str
    total_tasks: int
    correct: int = 0
    incorrect: int = 0
    abstentions: int = 0
    failures_by_category: dict[str, int] = field(default_factory=dict)
    results: list[ExecutionResult] = field(default_factory=list)
    seed: Optional[int] = None

    @property
    def computational_coverage(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        returned = self.total_tasks - self.abstentions
        return returned / self.total_tasks

    @property
    def precision(self) -> float:
        returned = self.total_tasks - self.abstentions
        if returned == 0:
            return 0.0
        return self.correct / returned

    @property
    def overall_success(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.correct / self.total_tasks

    @property
    def total_work(self) -> int:
        return sum(r.costs.get("work_used", 0) for r in self.results)

    @property
    def total_wall_ms(self) -> float:
        return sum(r.costs.get("wall_ms", 0.0) for r in self.results)

    @property
    def total_policy_calls(self) -> int:
        return sum(r.costs.get("policy_calls_used", 0) for r in self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "total_tasks": self.total_tasks,
            "correct": self.correct,
            "incorrect": self.incorrect,
            "abstentions": self.abstentions,
            "computational_coverage": self.computational_coverage,
            "precision": self.precision,
            "overall_success": self.overall_success,
            "failures_by_category": self.failures_by_category,
            "total_work": self.total_work,
            "total_wall_ms": self.total_wall_ms,
            "total_policy_calls": self.total_policy_calls,
            "seed": self.seed,
            "results": [r.to_dict() for r in self.results],
        }
