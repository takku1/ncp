"""Typed working state: registers, observations, intent and history.

Only the runtime mutates registers.  Operators receive a
:class:`ReadOnlyState`, which holds **no reference to the live
WorkingState**: it carries a snapshot of the data operators may inspect and
a narrow capability to look up lifted operators.

Two isolation modes (see :class:`IsolationMode`):

* ``TRUSTED`` -- for vetted, first-party pure operators.  Operands are
  passed by reference (fast); the runtime still checks a digest of every
  register after the call and rejects the step if anything changed.
* ``UNTRUSTED`` -- operands and the snapshot are deep copies, so an
  operator cannot reach caller inputs or live registers at all.

In both modes the caller's input is deep-copied once at initialization, so
nothing NCP does can mutate an object the calling program still holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import copy
from types import MappingProxyType
import hashlib


class IsolationMode(Enum):
    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"


@dataclass
class Observation:
    """A single recorded execution step."""

    step: int
    opcode: str
    operands: tuple
    result: Any
    error: Optional[str] = None
    wall_ms: float = 0.0


def value_digest(value: Any) -> str:
    """Structural digest of a value, used for purity checks and search
    state de-duplication.  ``repr`` is adequate for the value types the
    instruction set produces (numbers, bools, strings, lists, tuples,
    dicts, sets of those)."""
    try:
        text = repr(value)
    except Exception:  # pragma: no cover - defensive
        text = f"<unrepr {type(value).__name__}>"
    return hashlib.blake2b(f"{type(value).__name__}:{text}".encode(), digest_size=12).hexdigest()


class OperatorLookup:
    """Narrow capability handed to operators: look up lifted operators by
    id.  Exposes nothing else of the registry (no registration, no
    enumeration)."""

    __slots__ = ("_ops",)

    def __init__(self, registry: Any):
        # Snapshot the (frozen) Operator records into a read-only mapping.
        # Holding a bound method such as ``registry.by_id`` would leak the
        # registry itself through ``__self__``.
        if isinstance(registry, OperatorLookup):
            ops = object.__getattribute__(registry, "_ops")
        else:
            all_ops = getattr(registry, "all_operators", None)
            ops = MappingProxyType({o.op_id: o for o in all_ops()}) if all_ops else MappingProxyType({})
        object.__setattr__(self, "_ops", ops)

    def by_id(self, op_id: str) -> Any:
        return self._ops.get(op_id)

    def __setattr__(self, name, value):  # pragma: no cover - defensive
        raise AttributeError("OperatorLookup is read-only")


class ReadOnlyState:
    """Snapshot view of execution state exposed to operators and preconditions.

    Holds copies (untrusted mode) or references (trusted mode) of the
    registers, never the WorkingState itself.  Attribute assignment is
    blocked.
    """

    __slots__ = (
        "_registers",
        "_input_value",
        "_input_type",
        "_intent",
        "_step",
        "_failed_returns",
        "_registry",
    )

    def __init__(self, state: "WorkingState", mode: IsolationMode = IsolationMode.TRUSTED):
        regs = tuple(state.registers)
        inp = state.input_value
        if mode is IsolationMode.UNTRUSTED:
            regs = copy.deepcopy(regs)
            inp = copy.deepcopy(inp)
        set_ = object.__setattr__
        set_(self, "_registers", regs)
        set_(self, "_input_value", inp)
        set_(self, "_input_type", state.input_type)
        set_(self, "_intent", state.intent)
        set_(self, "_step", state.step)
        set_(self, "_failed_returns", frozenset(state.failed_returns))
        reg = getattr(state, "registry", None)
        set_(self, "_registry", OperatorLookup(reg) if reg is not None else None)

    def __setattr__(self, name, value):
        raise AttributeError("ReadOnlyState is read-only")

    @property
    def registry(self) -> Optional[OperatorLookup]:
        return self._registry

    @property
    def input_value(self) -> Any:
        return self._input_value

    @property
    def input_type(self) -> Any:
        return self._input_type

    @property
    def registers(self) -> tuple:
        return self._registers

    @property
    def intent(self) -> str:
        return self._intent

    @property
    def failed_returns(self) -> frozenset:
        return self._failed_returns

    @property
    def step(self) -> int:
        return self._step

    def register_value(self, index: int) -> Any:
        if index < 0 or index >= len(self._registers):
            raise IndexError(f"register index {index} out of range")
        return self._registers[index]


@dataclass
class WorkingState:
    """Mutable runtime state carried through one call.

    The input is seeded into register 0, matching ``s0 = Init(x, c)``.
    """

    input_value: Any
    input_type: Any
    registers: list = field(default_factory=list)
    intent: str = ""
    observations: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    failed_returns: set = field(default_factory=set)
    # Register indices already used as REDUCE inputs during this execution.
    reduced_registers: set = field(default_factory=set)
    step: int = 0
    trace_id: str = ""
    ledger: Any = None
    contract_output_type: Any = None
    registry: Any = None
    # Monotone set of (opcode, op_id, operands) executed, used by policies
    # and search to avoid recomputing an identical step.
    executed: set = field(default_factory=set)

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
        self.observations.append(Observation(self.step, opcode, operands, result, error, wall_ms))
        self.step += 1

    def register_digests(self) -> tuple:
        return tuple(value_digest(v) for v in self.registers)

    def fork(self) -> "WorkingState":
        """Independent copy for search branches.

        Every mutable field is copied, so nothing a branch does (register
        writes, failed returns, reduced registers, observations) is visible
        to its siblings.  Register *values* are shared, which is safe because
        the runtime never mutates a stored value and the purity check rejects
        any operator that does.  The ledger is deliberately **not** copied;
        callers decide how branch costs are accounted.
        """
        return WorkingState(
            input_value=self.input_value,
            input_type=self.input_type,
            registers=list(self.registers),
            intent=self.intent,
            observations=list(self.observations),
            rejected=list(self.rejected),
            failed_returns=set(self.failed_returns),
            reduced_registers=set(self.reduced_registers),
            step=self.step,
            trace_id=self.trace_id,
            ledger=None,
            contract_output_type=self.contract_output_type,
            registry=self.registry,
            executed=set(self.executed),
        )

    def read_only_view(self, mode: IsolationMode = IsolationMode.TRUSTED) -> ReadOnlyState:
        return ReadOnlyState(self, mode)

    @property
    def read_only(self) -> ReadOnlyState:
        return ReadOnlyState(self)
