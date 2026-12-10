"""Result verification: the authoritative acceptance check.

The verifier is an independent, replaceable component.  The runtime
selects actions; the verifier decides whether a produced result satisfies
the contract.  This separation ensures the policy cannot declare success
by itself (spec section 4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

from .contracts import Contract
from .budget import Meter


@dataclass(frozen=True)
class VerificationOutcome:
    """Outcome of verifying a candidate output against a contract."""

    accepted: bool
    reason: str
    validation_level: str = "sound"


@runtime_checkable
class Verifier(Protocol):
    """Protocol for verifying candidate outputs (dependency inversion).

    Implementations decide whether ``output`` satisfies ``contract`` for
    ``input_value`` and report a validation level.
    """

    def verify(
        self, input_value: Any, output: Any, contract: Contract
    ) -> VerificationOutcome: ...


class ContractVerifier:
    """Default verifier: applies the contract's goal predicate and schema.

    The contract check is an opaque predicate to NCP; the verifier never
    inspects a reference implementation or held-out oracle.
    """

    def __init__(self, validation_level: str = "sound"):
        self.validation_level = validation_level

    def verify(
        self, input_value: Any, output: Any, contract: Contract
    ) -> VerificationOutcome:
        ok, reason = contract.validate_output(input_value, output)
        if not ok:
            return VerificationOutcome(
                accepted=False, reason=reason, validation_level=self.validation_level
            )
        return VerificationOutcome(
            accepted=True, reason="contract accepted output",
            validation_level=self.validation_level,
        )
