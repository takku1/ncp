"""NCP -- Neural Computational Programming.

Intent-conditioned, bounded execution inside ordinary Python programs::

    output = neural_operation(input)

A policy selects executable operations one at a time, observes their
results, and decides what to do next, inside an explicit contract and
budget.  The contract (not the policy) decides whether a value is accepted.

Quick start::

    from ncp import Runtime, Registry, Contract, Budget, NeuralOp
    from ncp.actions import Opcode
    from ncp.ops import register_all
    from ncp.policies import HeuristicPolicy

    registry = Registry()
    register_all(registry)
    rt = Runtime(registry=registry, policy=HeuristicPolicy())

    positive_sum = NeuralOp(
        runtime=rt,
        intent="sum strictly positive integers",
        contract=Contract(
            input_type=list[int],
            output_type=int,
            check=lambda x, y: y == sum(v for v in x if v > 0),
            allowed_ops=frozenset({Opcode.FILTER, Opcode.REDUCE, Opcode.RETURN, Opcode.ABSTAIN}),
        ),
        budget=Budget(steps=16, wall_ms=100, work_units=10_000),
    )

    value = positive_sum([-2, 4, 0, 7])            # -> 11 (or raises)
    report = positive_sum.try_call([-2, 4, 0, 7])  # -> Result (never raises)
"""

from .api import NeuralOp
from .budget import Budget, Ledger
from .contracts import Contract, validate_type, is_supported_annotation, SOUND, PARTIAL, HEURISTIC
from .errors import (
    NcpError,
    AbstainError,
    BudgetExceededError,
    InvalidInputError,
    ExecutionError,
    VerificationError,
    SecurityError,
    ConfigurationError,
)
from .program import Program, run_program
from .registry import Registry, Operator
from .result import Provenance, Result, Status
from .runtime import Runtime
from .state import IsolationMode, WorkingState, ReadOnlyState
from .trace import Trace, Event
from .verifier import ContractVerifier, CountingVerifier, Verifier, VerificationOutcome

__all__ = [
    "Runtime",
    "NeuralOp",
    "Contract",
    "Budget",
    "Ledger",
    "Result",
    "Status",
    "Provenance",
    "Registry",
    "Operator",
    "Program",
    "run_program",
    "IsolationMode",
    "WorkingState",
    "ReadOnlyState",
    "Trace",
    "Event",
    "ContractVerifier",
    "CountingVerifier",
    "Verifier",
    "VerificationOutcome",
    "validate_type",
    "is_supported_annotation",
    "SOUND",
    "PARTIAL",
    "HEURISTIC",
    "NcpError",
    "AbstainError",
    "BudgetExceededError",
    "InvalidInputError",
    "ExecutionError",
    "VerificationError",
    "SecurityError",
    "ConfigurationError",
]

__version__ = "0.3.2"
