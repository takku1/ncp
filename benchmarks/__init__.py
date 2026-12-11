"""NCP evaluation harness (task specs, domains, solvers, metrics, suite).

Run the v0.3.1 benchmark::

    python -m benchmarks run --trials 25 --seed 0 --out docs/current/benchmarks
"""

from .domains import (
    BooleanDomain,
    ConstrainedDomain,
    Domain,
    FloatDomain,
    IntegerDomain,
    ListDomain,
    TupleDomain,
    UnionDomain,
)
from .evaluator import Experiment, PolicySolver, ReferenceEvaluator, SearchSolver, SynthesisSolver
from .results import BenchmarkReport, ExecutionResult, FailureCategory
from .tasks import FeedbackCondition, TaskCategory, TaskRegistry, TaskSpec, make_task, task

__all__ = [
    "Domain", "IntegerDomain", "FloatDomain", "BooleanDomain", "ListDomain", "TupleDomain",
    "UnionDomain", "ConstrainedDomain",
    "Experiment", "ReferenceEvaluator", "PolicySolver", "SearchSolver", "SynthesisSolver",
    "BenchmarkReport", "ExecutionResult", "FailureCategory",
    "FeedbackCondition", "TaskCategory", "TaskRegistry", "TaskSpec", "make_task", "task",
]
