"""Reproducible event log for an NCP execution trace.

A trace records the action sequence and observations of a single call so
it can be replayed for testing, debugging, demonstration (training data)
and adaptive reuse across calls.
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
    op_id: str | None = None


@dataclass
class Trace:
    """Replayable record of one execution.

    Attributes:
        trace_id: unique identifier for this trace.
        input_signature: normalized key describing the input shape.
        actions: the non-terminal action sequence executed (each carries
            its exact ``op_id``).
        events: per-step observations, including rejected RETURNs.
        final_value: the value returned (or None if terminal failure).
        accepted: whether the contract accepted the final value.
        return_register: register index that the accepted RETURN named.
            Replay returns this register, not "whatever was computed last".
        binding: fingerprints (contract, registry, intent) the trace was
            produced under; replay is refused when they differ.
    """

    trace_id: str
    input_signature: str
    actions: list = field(default_factory=list)
    events: list = field(default_factory=list)
    final_value: Any = None
    accepted: bool = False
    return_register: int | None = None
    binding: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def add_event(
        self,
        step: int,
        opcode: str,
        operands: tuple,
        result: Any,
        error: str | None = None,
        wall_ms: float = 0.0,
        op_id: str | None = None,
    ) -> None:
        self.events.append(Event(step, opcode, operands, result, error, wall_ms, op_id))

    def program(self) -> tuple:
        """The input-independent program this trace encodes: the action
        keys plus the returned register."""
        return tuple(a.key() for a in self.actions) + (("RETURN", self.return_register),)
