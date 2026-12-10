"""Immutable budget limits, a mutable per-call ledger, and metering protocols.

The :class:`Budget` holds immutable limits.  The :class:`Ledger` tracks
per-call consumption and answers ``can_continue()``.  All initialization,
enumeration, policy inference, validation and execution is metered through
the ledger so that no over-budget result can commit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
import sys
import time


@dataclass(frozen=True)
class Budget:
    """Immutable resource limits for a single :class:`~ncp.api.NeuralOp` call."""

    steps: int = 64
    wall_ms: float = 5000.0
    work_units: int = 100000
    memory_bytes: Optional[int] = None
    policy_calls: int = 1000


@dataclass
class Ledger:
    """Mutable per-call resource tracker."""

    limits: Budget
    _start_wall: float = field(default_factory=time.perf_counter)
    steps_used: int = 0
    work_used: int = 0
    policy_calls_used: int = 0
    memory_peak_bytes: int = 0
    reservations: dict = field(default_factory=dict)
    exceeded: bool = False

    # -- time ---------------------------------------------------------

    def elapsed_wall_ms(self) -> float:
        return (time.perf_counter() - self._start_wall) * 1000.0

    # -- continuation -------------------------------------------------

    def can_continue(self) -> bool:
        if self.exceeded:
            return False
        if self.steps_used >= self.limits.steps:
            return False
        if self.elapsed_wall_ms() >= self.limits.wall_ms:
            return False
        if self.work_used >= self.limits.work_units:
            return False
        if self.policy_calls_used >= self.limits.policy_calls:
            return False
        if (
            self.limits.memory_bytes is not None
            and self.memory_peak_bytes >= self.limits.memory_bytes
        ):
            return False
        return True

    # -- charging -----------------------------------------------------

    def charge_step(self, units: int = 1) -> None:
        self.steps_used += max(0, int(units))
        if not self.can_continue():
            self.exceeded = True

    def charge_work(self, units: int) -> None:
        self.work_used += max(0, int(units))
        if not self.can_continue():
            self.exceeded = True

    def charge_policy_call(self, calls: int = 1) -> None:
        self.policy_calls_used += max(0, int(calls))
        if not self.can_continue():
            self.exceeded = True

    def charge_verification(self, units: int = 1) -> None:
        """Charge for contract/output verification (can be as costly as
        solving; see spec 02)."""
        self.charge_work(units)

    def charge_guard(self, units: int = 1) -> None:
        """Charge for runtime guard / legal-action checks."""
        self.charge_work(units)

    def track_memory(self, value: Any) -> None:
        """Best-effort memory accounting for a register value.

        Uses ``sys.getsizeof``; this is a Python-level estimate, not an
        OS-level RSS measurement.  Call after each register write so the
        peak reflects live register contents.
        """
        try:
            size = sys.getsizeof(value)
        except Exception:  # pragma: no cover - defensive
            size = 0
        # Approximate container contents for common types.
        if isinstance(value, (list, tuple, set, frozenset)):
            try:
                size += sum(sys.getsizeof(v) for v in value)
            except TypeError:
                pass
        if isinstance(value, dict):
            try:
                size += sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in value.items())
            except TypeError:
                pass
        if size > self.memory_peak_bytes:
            self.memory_peak_bytes = size

    # -- reservations -------------------------------------------------

    def reserve(self, key: str, units: int) -> None:
        self.reservations[key] = self.reservations.get(key, 0) + units

    def release(self, key: str) -> None:
        self.reservations.pop(key, None)

    # -- snapshot -----------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "steps_used": self.steps_used,
            "work_used": self.work_used,
            "policy_calls_used": self.policy_calls_used,
            "wall_ms": round(self.elapsed_wall_ms(), 3),
            "memory_peak_bytes": self.memory_peak_bytes,
            "exceeded": self.exceeded,
        }


@runtime_checkable
class Meter(Protocol):
    """Protocol for budget metering (dependency inversion point).

    Components that consume resources depend on this protocol rather than
    on the concrete :class:`Ledger`, so metering can be stubbed or
    replaced in tests and alternative executors.
    """

    def charge_step(self, units: int = 1) -> None: ...
    def charge_work(self, units: int) -> None: ...
    def charge_policy_call(self, calls: int = 1) -> None: ...
    def charge_verification(self, units: int = 1) -> None: ...
    def charge_guard(self, units: int = 1) -> None: ...
    def track_memory(self, value: Any) -> None: ...
    def can_continue(self) -> bool: ...
    def snapshot(self) -> dict[str, Any]: ...
