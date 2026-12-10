"""NCP — Neural Computational Programming.

A modular, testable Python library for **intent-conditioned, bounded
execution inside ordinary programs**.  See ``ncp-v0.1.html`` (v0.1) and
the v0.2 engineering spec for the design.

Core capability (spec section 4)::

    output = neural_operation(input)

The computational behavior is determined at runtime through learned
instruction selection, intermediate execution feedback, and explicit
computational contracts.  The caller specifies what must be accomplished;
NCP determines how.

Public API (spec section 2)::

    from ncp import Runtime, Contract, Budget, NeuralOp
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
        budget=Budget(steps=16, wall_ms=100, work_units=10000),
    )

    value = positive_sum([-2, 4, 0, 7])            # -> 11 (or raises)
    report = positive_sum.try_call([-2, 4, 0, 7])  # -> Result (never raises)
"""

from .api import NeuralOp
from .budget import Budget, Ledger
from .contracts import Contract, validate_type, SOUND, PARTIAL, HEURISTIC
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
from .registry import Registry, Operator
from .result import Result, Status
from .runtime import Runtime
from .state import WorkingState, ReadOnlyState
from .trace import Trace, Event
from .verifier import ContractVerifier, Verifier, VerificationOutcome

__all__ = [
    # Public API
    "Runtime",
    "NeuralOp",
    "Contract",
    "Budget",
    "Ledger",
    "Result",
    "Status",
    "Registry",
    "Operator",
    "WorkingState",
    "ReadOnlyState",
    "Trace",
    "Event",
    "ContractVerifier",
    "Verifier",
    "VerificationOutcome",
    # Validation / typing
    "validate_type",
    "SOUND",
    "PARTIAL",
    "HEURISTIC",
    # Errors
    "NcpError",
    "AbstainError",
    "BudgetExceededError",
    "InvalidInputError",
    "ExecutionError",
    "VerificationError",
    "SecurityError",
    "ConfigurationError",
]

__version__ = "0.2.0"
