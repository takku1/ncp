"""Typed exceptions raised by NCP execution.

All NCP failures carry a ``reason``, an optional ``trace_id`` for
reproducibility, and an optional ``costs`` snapshot so callers can
distinguish *why* execution stopped and *how much* was spent.
"""

from __future__ import annotations


class NcpError(Exception):
    """Base exception for all NCP errors."""

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        trace_id: str | None = None,
        costs: dict | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.reason = reason or message
        self.trace_id = trace_id
        self.costs = costs or {}

    def __str__(self) -> str:
        return self.message


class AbstainError(NcpError):
    """The policy explicitly abstained (no satisfactory action found)."""


class BudgetExceededError(NcpError):
    """Execution exhausted the budget before producing a valid result."""


class InvalidInputError(NcpError):
    """The input failed the contract's input schema validation."""


class ExecutionError(NcpError):
    """An operator raised an error, produced an invalid value, or selected an illegal action."""


class VerificationError(NcpError):
    """The verifier rejected a candidate result."""


class SecurityError(NcpError):
    """A security/sandbox boundary was violated (e.g. impure operator effect)."""


class ConfigurationError(NcpError):
    """The library is misconfigured (e.g. missing optional dependency used without opt-in)."""
