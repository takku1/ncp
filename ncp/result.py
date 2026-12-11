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
    SECURITY_VIOLATION = "SECURITY_VIOLATION"


class Provenance(Enum):
    """Which path produced a result."""

    POLICY = "policy"          # fresh bounded policy loop
    REPLAY = "replay"          # cached trace replayed and re-verified
    NONE = "none"              # rejected before execution (e.g. invalid input)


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
        provenance: which path produced the result.
        diagnostics: structured extras (e.g. ``replay_attempted``,
            ``replay_failure``, ``rejected_returns``).
    """

    status: Status
    value: object = None
    validation_level: str = "sound"
    reason: str = ""
    costs: dict = field(default_factory=dict)
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    trace: Trace | None = None
    provenance: Provenance = Provenance.POLICY
    diagnostics: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status is Status.SUCCESS

    @property
    def accepted(self) -> bool:
        return self.ok
