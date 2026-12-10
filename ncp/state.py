"""Typed working state: registers, observations, intent and history.

State contains immutable input references, typed registers, an intent
embedding placeholder, recent observations, rejected actions and
remaining resources.  Only the runtime mutates registers; operators
receive state for read-only inspection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Observation:
    """A single recorded execution step."""

    step: int
    opcode: str
    operands: tuple
    result: Any
    error: Optional[str] = None
    wall_ms: float = 0.0


class ReadOnlyState:
    """Read-only view of execution state exposed to operators.

    Operators may inspect registers, observations and the rejected set,
    but must not mutate execution state.  The runtime alone writes
    registers.
    """

    __slots__ = ("_state",)

    def __init__(self, state: "WorkingState"):
        self._state = state

    @property
    def registry(self) -> Any:
        return getattr(self._state, "registry", None)

    @property
    def input_value(self) -> Any:
        return self._state.input_value

    @property
    def input_type(self) -> Any:
        return self._state.input_type

    @property
    def registers(self) -> tuple:
        return tuple(self._state.registers)

    @property
    def intent(self) -> str:
        return self._state.intent

    @property
    def observations(self) -> tuple:
        return tuple(self._state.observations)

    @property
    def rejected(self) -> tuple:
        return tuple(self._state.rejected)

    @property
    def failed_returns(self) -> frozenset:
        return frozenset(self._state.failed_returns)

    @property
    def step(self) -> int:
        return self._state.step

    def register_value(self, index: int) -> Any:
        return self._state.register_value(index)


@dataclass
class WorkingState:
    """Mutable runtime state carried through one call.

    The input is seeded into register 0, matching ``s₀ = Init(x, c)``.
    """

    input_value: Any
    input_type: Any
    registers: list = field(default_factory=list)
    intent: str = ""
    observations: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    failed_returns: set = field(default_factory=set)
    # Register indices that have already been used as REDUCE inputs during
    # this execution.  Prevents re-reducing the same input when its result
    # was rejected by the verifier.
    reduced_registers: set = field(default_factory=set)
    step: int = 0
    trace_id: str = ""
    ledger: Any = None  # set by the runtime so operators can meter work

    def __post_init__(self) -> None:
        if not self.registers:
            self.registers = [self.input_value]

    def register_value(self, index: int) -> Any:
        if index < 0 or index >= len(self.registers):
            raise IndexError(
                f"register index {index} out of range (0..{len(self.registers) - 1})"
            )
        return self.registers[index]

    def write_register(self, value: Any) -> int:
        self.registers.append(value)
        return len(self.registers) - 1

    def observe(
        self,
        opcode: str,
        operands: tuple,
        result: Any,
        error: Optional[str] = None,
        wall_ms: float = 0.0,
    ) -> None:
        self.observations.append(
            Observation(self.step, opcode, operands, result, error, wall_ms)
        )
        self.step += 1

    @property
    def read_only(self) -> ReadOnlyState:
        return ReadOnlyState(self)
