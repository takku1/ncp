"""Result verification: the authoritative acceptance check.

The verifier is an independent, replaceable component.  The runtime
selects actions; the verifier decides whether a produced result satisfies
the contract.  The policy cannot declare success by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

from .contracts import Contract, validate_type


@dataclass(frozen=True)
class VerificationOutcome:
    """Outcome of verifying a candidate output against a contract."""

    accepted: bool
    reason: str
    validation_level: str = "heuristic"  # fail-closed: a level must be claimed explicitly


@runtime_checkable
class Verifier(Protocol):
    """Protocol for verifying candidate outputs (dependency inversion)."""

    def verify(self, input_value: Any, output: Any, contract: Contract) -> VerificationOutcome: ...


class ContractVerifier:
    """Default verifier: applies the contract's schema and goal predicate.

    Reports the contract's own ``validation_level`` unless overridden.
    """

    def __init__(self, validation_level: Optional[str] = None):
        self.validation_level = validation_level

    def verify(self, input_value: Any, output: Any, contract: Contract) -> VerificationOutcome:
        level = self.validation_level or contract.validation_level
        ok, reason = contract.validate_output(input_value, output)
        if not ok:
            return VerificationOutcome(accepted=False, reason=reason, validation_level=level)
        return VerificationOutcome(accepted=True, reason="contract accepted output", validation_level=level)


def guarded_verify(verifier: Verifier, input_value: Any, output: Any, contract: Contract) -> VerificationOutcome:
    """The kernel's view of verification.

    Independently of the (pluggable) verifier, the output must match the
    contract's output schema; a verifier that raises, or returns something
    other than a :class:`VerificationOutcome`, rejects.  No verifier can
    launder a wrongly typed value or crash a call.
    """
    if not validate_type(output, contract.output_type):
        return VerificationOutcome(False, f"output does not match schema {contract.output_type!r}",
                                   contract.validation_level)
    try:
        outcome = verifier.verify(input_value, output, contract)
    except Exception as exc:
        return VerificationOutcome(False, f"verifier raised: {exc!r}", contract.validation_level)
    if not isinstance(outcome, VerificationOutcome) or type(outcome.accepted) is not bool:
        return VerificationOutcome(False, "verifier returned a malformed outcome", contract.validation_level)
    return outcome


class CountingVerifier:
    """Wraps a verifier and counts calls.  Used by tests and benchmarks to
    report how much verifier feedback (a form of oracle access when the
    check computes the answer) an execution consumed."""

    def __init__(self, inner: Optional[Verifier] = None):
        self.inner = inner or ContractVerifier()
        self.calls = 0

    def verify(self, input_value: Any, output: Any, contract: Contract) -> VerificationOutcome:
        self.calls += 1
        return self.inner.verify(input_value, output, contract)
