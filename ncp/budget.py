"""Immutable budget limits, a mutable per-call ledger, and metering protocols.

The :class:`Budget` holds immutable limits.  The :class:`Ledger` tracks
per-call consumption.  Two questions are kept strictly separate:

* :meth:`Ledger.can_continue` -- is there *headroom* to start another unit
  of work?  (``used < limit`` for every resource.)
* :meth:`Ledger.over_limit` -- has any resource been *exceeded*?
  (``used > limit``.)  Spending exactly the budget is not exceeding it.

The commit rule used by every success path (runtime, verification, cached
replay, search) is: **a value may commit only if ``over_limit()`` is false
after every charge for producing and verifying it has been applied.**  See
:meth:`Ledger.commit_allowed`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable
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

    def __post_init__(self) -> None:
        for name in ("steps", "work_units", "policy_calls"):
            if getattr(self, name) < 0:
                raise ValueError(f"Budget.{name} must be >= 0")
        if self.wall_ms < 0:
            raise ValueError("Budget.wall_ms must be >= 0")
        if self.memory_bytes is not None and self.memory_bytes < 0:
            raise ValueError("Budget.memory_bytes must be >= 0")

    def to_dict(self) -> dict:
        return {
            "steps": self.steps,
            "wall_ms": self.wall_ms,
            "work_units": self.work_units,
            "memory_bytes": self.memory_bytes,
            "policy_calls": self.policy_calls,
        }


@dataclass
class Ledger:
    """Mutable per-call resource tracker.

    ``exceeded`` latches to ``True`` the first time any charge pushes a
    resource strictly past its limit.  It never resets.
    """

    limits: Budget
    _start_wall: float = field(default_factory=time.perf_counter)
    steps_used: int = 0
    work_used: int = 0
    verification_used: int = 0
    policy_calls_used: int = 0
    memory_peak_bytes: int = 0
    reservations: dict = field(default_factory=dict)
    exceeded: bool = False

    # -- time ---------------------------------------------------------

    def elapsed_wall_ms(self) -> float:
        return (time.perf_counter() - self._start_wall) * 1000.0

    # -- predicates ---------------------------------------------------

    def over_limit(self) -> bool:
        """True if any resource has been strictly exceeded."""
        if self.exceeded:
            return True
        lim = self.limits
        over = (
            self.steps_used > lim.steps
            or self.work_used > lim.work_units
            or self.policy_calls_used > lim.policy_calls
            or self.elapsed_wall_ms() > lim.wall_ms
            or (lim.memory_bytes is not None and self.memory_peak_bytes > lim.memory_bytes)
        )
        if over:
            self.exceeded = True
        return over

    def can_continue(self) -> bool:
        """True if there is headroom to begin another unit of work."""
        if self.over_limit():
            return False
        lim = self.limits
        if self.steps_used >= lim.steps:
            return False
        if self.work_used >= lim.work_units:
            return False
        if self.policy_calls_used >= lim.policy_calls:
            return False
        if self.elapsed_wall_ms() >= lim.wall_ms:
            return False
        if lim.memory_bytes is not None and self.memory_peak_bytes >= lim.memory_bytes:
            return False
        return True

    @property
    def exhausted(self) -> bool:
        """No headroom left (may or may not be over the limit)."""
        return not self.can_continue()

    def commit_allowed(self) -> bool:
        """The single commit gate: no value commits once a limit is exceeded."""
        return not self.over_limit()

    def can_afford_work(self, units: int) -> bool:
        return self.work_used + max(0, int(units)) <= self.limits.work_units

    def work_remaining(self) -> int:
        return max(0, self.limits.work_units - self.work_used)

    # -- charging -----------------------------------------------------

    def _after_charge(self) -> None:
        self.over_limit()

    def charge_step(self, units: int = 1) -> None:
        self.steps_used += max(0, int(units))
        self._after_charge()

    def charge_work(self, units: int) -> None:
        self.work_used += max(0, int(units))
        self._after_charge()

    def charge_policy_call(self, calls: int = 1) -> None:
        self.policy_calls_used += max(0, int(calls))
        self._after_charge()

    def charge_verification(self, units: int = 1) -> None:
        """Charge contract/output verification as work (it can cost as much
        as solving).  Also tracked separately for reporting."""
        units = max(0, int(units))
        self.verification_used += units
        self.charge_work(units)

    def charge_guard(self, units: int = 1) -> None:
        """Charge for runtime guard / legal-action checks."""
        self.charge_work(units)

    def track_memory(self, value: Any) -> None:
        """Best-effort memory accounting for one register value.

        Uses ``sys.getsizeof`` plus one level of container contents; this is
        a Python-level estimate, not an OS-level RSS measurement.
        """
        size = estimate_size(value)
        if size > self.memory_peak_bytes:
            self.memory_peak_bytes = size
        self._after_charge()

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
            "verification_used": self.verification_used,
            "policy_calls_used": self.policy_calls_used,
            "wall_ms": round(self.elapsed_wall_ms(), 3),
            "memory_peak_bytes": self.memory_peak_bytes,
            "exceeded": self.over_limit(),
        }


@dataclass(frozen=True)
class LedgerReading:
    """A frozen copy of a ledger's counters, handed to policies.

    A policy is untrusted.  It is told how much budget remains, but it is
    given no reference -- not even a bound method -- that leads back to
    the live :class:`Ledger`, so it can neither charge nor refund it.
    """

    limits: Budget
    steps_used: int
    work_used: int
    verification_used: int
    policy_calls_used: int
    memory_peak_bytes: int
    wall_ms: float

    @classmethod
    def of(cls, ledger: "Ledger") -> "LedgerReading":
        return cls(ledger.limits, ledger.steps_used, ledger.work_used, ledger.verification_used,
                   ledger.policy_calls_used, ledger.memory_peak_bytes, ledger.elapsed_wall_ms())

    def elapsed_wall_ms(self) -> float:
        return self.wall_ms

    def work_remaining(self) -> int:
        return max(0, self.limits.work_units - self.work_used)

    def can_afford_work(self, units: int) -> bool:
        return self.work_used + max(0, int(units)) <= self.limits.work_units

    def can_continue(self) -> bool:
        lim = self.limits
        return (self.steps_used < lim.steps and self.work_used < lim.work_units
                and self.policy_calls_used < lim.policy_calls and self.wall_ms < lim.wall_ms)

    @property
    def exhausted(self) -> bool:
        return not self.can_continue()

    def snapshot(self) -> dict:
        return {"steps_used": self.steps_used, "work_used": self.work_used,
                "verification_used": self.verification_used,
                "policy_calls_used": self.policy_calls_used, "wall_ms": round(self.wall_ms, 3),
                "memory_peak_bytes": self.memory_peak_bytes}


LedgerView = LedgerReading.of  # back-compat name


def estimate_size(value: Any) -> int:
    try:
        size = sys.getsizeof(value)
    except Exception:  # pragma: no cover - defensive
        return 0
    if isinstance(value, (list, tuple, set, frozenset)):
        try:
            size += sum(sys.getsizeof(v) for v in value)
        except TypeError:  # pragma: no cover - defensive
            pass
    elif isinstance(value, dict):
        try:
            size += sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in value.items())
        except TypeError:  # pragma: no cover - defensive
            pass
    return size


@runtime_checkable
class Meter(Protocol):
    """Protocol for budget metering (dependency inversion point)."""

    limits: Budget

    def charge_step(self, units: int = 1) -> None: ...
    def charge_work(self, units: int) -> None: ...
    def charge_policy_call(self, calls: int = 1) -> None: ...
    def charge_verification(self, units: int = 1) -> None: ...
    def charge_guard(self, units: int = 1) -> None: ...
    def track_memory(self, value: Any) -> None: ...
    def can_continue(self) -> bool: ...
    def over_limit(self) -> bool: ...
    def commit_allowed(self) -> bool: ...
    def snapshot(self) -> dict[str, Any]: ...
