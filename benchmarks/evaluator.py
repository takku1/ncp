"""Reference evaluator and Experiment class for NCP benchmarking.

The evaluator maintains strict information isolation (spec v0.3 section 4):

* The reference implementation is evaluator-side only.
* The runtime verifier receives a *constraint-checking* contract, not the
  reference implementation.
* Training supervision, input generation, and held-out evaluation are
  separate components.

Where a runtime verifier computes the reference answer, that condition is
classified as oracle-assisted and its cost is reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional
import random

from ..ncp import (
    Budget,
    Contract,
    Ledger,
    NeuralOp,
    Runtime,
    Status,
)
from ..ncp.actions import Opcode
from ..ncp.contracts import validate_type
from .domains import Domain
from .results import BenchmarkReport, ExecutionResult, FailureCategory
from .tasks import TaskSpec


def _status_to_category(status: Status) -> FailureCategory:
    mapping = {
        Status.INVALID_INPUT: FailureCategory.INVALID_INPUT,
        Status.ABSTAIN: FailureCategory.ABSTAINED,
        Status.BUDGET_EXCEEDED: FailureCategory.BUDGET_EXCEEDED,
        Status.EXECUTION_ERROR: FailureCategory.EXECUTION_ERROR,
    }
    return mapping.get(status, FailureCategory.UNKNOWN_FAILURE)


class ReferenceEvaluator:
    """Evaluator-side reference execution.

    The reference implementation is executed here, never inside the NCP
    runtime.  The evaluator can compute expected outputs and generate
    witness traces, but none of this information leaks to the evaluated
    policy.
    """

    def __init__(self, task_spec: TaskSpec):
        self.task_spec = task_spec

    def expected_output(self, input_value: Any) -> Any:
        """Run the reference implementation on ``input_value``."""
        return self.task_spec.reference(input_value)

    def witness_trace(self, input_value: Any) -> Any:
        """Optional: produce an evaluator-side witness trace demonstrating
        that the task is expressible with the available operators.

        This is evaluator-side only and must not be exposed to the policy
        during held-out evaluation.
        """
        return None

    def is_expressible(self, input_value: Any) -> bool:
        """Whether a valid computation is known to exist for this input.

        Default: True if the reference produces an output within the
        output schema.  Override for task-specific expressibility checks.
        """
        try:
            out = self.expected_output(input_value)
            return validate_type(out, self.task_spec.output_schema)
        except Exception:
            return False


class Experiment:
    """An NCP evaluation experiment.

    Compares a candidate :class:`~ncp.NeuralOp` against a reference
    implementation over a structured input domain.

    Parameters:
        reference: reference implementation (evaluator-side only).
        candidate: NCP operation under evaluation.
        domain: input domain for generation.
        seed: random seed for reproducible generation.
        budget: resource limits for each NCP call.
        oracle_assisted: whether the runtime verifier uses the reference
            implementation (oracle-assisted execution).
    """

    def __init__(
        self,
        reference: Callable[[Any], Any],
        candidate: NeuralOp,
        domain: Domain,
        seed: int = 42,
        budget: Optional[Budget] = None,
        oracle_assisted: bool = False,
    ):
        self.reference = reference
        self.candidate = candidate
        self.domain = domain
        self.seed = seed
        self.budget = budget or Budget()
        self.oracle_assisted = oracle_assisted
        self.evaluator = ReferenceEvaluator(
            type(
                "_TaskSpec",
                (),
                {
                    "reference": reference,
                    "output_schema": Any,
                },
            )
        )

    def run_single(self, input_value: Any) -> ExecutionResult:
        """Evaluate NCP on a single input against the reference."""
        reference_output = self.reference(input_value)

        result = self.candidate.try_call(input_value)

        # Classify failure category.
        if result.status is Status.SUCCESS:
            category = None
            correct = result.value == reference_output
            accepted = True
        else:
            category = _status_to_category(result.status)
            correct = False
            accepted = False

        return ExecutionResult(
            input_value=input_value,
            reference_output=reference_output,
            ncp_output=result.value if result.status is Status.SUCCESS else None,
            status=result.status.name,
            failure_category=category or FailureCategory.UNKNOWN_FAILURE,
            costs=result.costs,
            trace_id=result.trace_id,
            correct=correct,
            accepted=accepted,
            oracle_assisted=self.oracle_assisted,
            reason=result.reason,
        )

    def run(self, trials: int = 1000) -> BenchmarkReport:
        """Run the experiment over ``trials`` generated inputs.

        Inputs are drawn from the domain using a seeded RNG.  Results are
        aggregated into a :class:`BenchmarkReport`.
        """
        rng = random.Random(self.seed)
        inputs = self.domain.generate(rng, trials)

        results: list[ExecutionResult] = []
        failures_by_category: dict[str, int] = {}
        correct = 0
        incorrect = 0
        abstentions = 0

        for input_value in inputs:
            r = self.run_single(input_value)
            results.append(r)

            cat = r.failure_category.value
            failures_by_category[cat] = failures_by_category.get(cat, 0) + 1

            if r.status == "SUCCESS":
                if r.correct:
                    correct += 1
                else:
                    incorrect += 1
            elif r.status == "ABSTAIN":
                abstentions += 1

        return BenchmarkReport(
            task_name=getattr(self.candidate, "intent", "unnamed"),
            total_tasks=len(results),
            correct=correct,
            incorrect=incorrect,
            abstentions=abstentions,
            failures_by_category=failures_by_category,
            results=results,
            seed=self.seed,
        )


@dataclass
class ExperimentConfig:
    """Serializable configuration for an experiment."""

    task_name: str
    domain_config: dict
    seed: int
    budget: dict
    oracle_assisted: bool
    trials: int

    def to_dict(self) -> dict:
        return {
            "task_name": self.task_name,
            "domain": self.domain_config,
            "seed": self.seed,
            "budget": self.budget,
            "oracle_assisted": self.oracle_assisted,
            "trials": self.trials,
        }
