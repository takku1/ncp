"""Result type returned by ``NeuralOp.try_call`` and ``Runtime.run``."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import uuid

from .trace import Trace


class Status(Enum):
    """Terminal status of an NCP call."""

    SUCCESS = "SUCCESS"
    ABSTAIN = "ABSTAIN"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    INVALID_INPUT = "INVALID_INPUT"
    EXECUTION_ERROR = "EXECUTION_ERROR"


@dataclass
class Result:
    """Outcome of a single NCP call.

    Attributes:
        status: terminal status (see :class:`Status`).
        value: accepted output value, only meaningful on ``SUCCESS``.
        validation_level: ``"sound"``, ``"partial"`` or ``"heuristic"``.
        reason: human-readable terminal reason.
        costs: resource snapshot from the ledger.
        trace_id: reproducible trace identifier.
        trace: the full execution trace (attached by the runtime).
    """

    status: Status
    value: object = None
    validation_level: str = "sound"
    reason: str = ""
    costs: dict = field(default_factory=dict)
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    trace: Trace | None = None

    @property
    def ok(self) -> bool:
        return self.status is Status.SUCCESS

    @property
    def accepted(self) -> bool:
        return self.ok
