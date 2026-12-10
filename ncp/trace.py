"""Reproducible event log for an NCP execution trace.

A trace records the action sequence and observations of a single call so
it can be replayed for testing, debugging and adaptive reuse across
calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import time


@dataclass
class Event:
    """A single timestamped event in a trace."""

    step: int
    opcode: str
    operands: tuple
    result: Any
    error: str | None = None
    wall_ms: float = 0.0


@dataclass
class Trace:
    """Replayable record of one execution.

    Attributes:
        trace_id: unique identifier for this trace.
        input_signature: normalized key describing the input shape.
        actions: the action sequence executed.
        events: per-step observations.
        final_value: the value returned (or None if terminal failure).
        accepted: whether the contract accepted the final value.
    """

    trace_id: str
    input_signature: str
    actions: list = field(default_factory=list)
    events: list = field(default_factory=list)
    final_value: Any = None
    accepted: bool = False
    created_at: float = field(default_factory=time.time)

    def add_event(
        self,
        step: int,
        opcode: str,
        operands: tuple,
        result: Any,
        error: str | None = None,
        wall_ms: float = 0.0,
    ) -> None:
        self.events.append(Event(step, opcode, operands, result, error, wall_ms))
