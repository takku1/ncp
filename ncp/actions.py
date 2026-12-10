"""Opcodes, operands and action definitions.

An :class:`Action` is a single executable step chosen by the policy: an
opcode plus typed operand references.  Operands are either references to
registers (:class:`Ref`) or immediate literals (:class:`Lit`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Opcode(Enum):
    """Primitive opcodes in the initial instruction set."""

    FILTER = "FILTER"
    MAP = "MAP"
    REDUCE = "REDUCE"
    SORT = "SORT"
    UNIQUE = "UNIQUE"
    ADD = "ADD"
    SUB = "SUB"
    MUL = "MUL"
    COMPARE = "COMPARE"
    SELECT = "SELECT"
    RETURN = "RETURN"
    ABSTAIN = "ABSTAIN"


TERMINAL_OPCODES = frozenset({Opcode.RETURN, Opcode.ABSTAIN})


@dataclass(frozen=True)
class Ref:
    """Reference to a register by index."""

    index: int


@dataclass(frozen=True)
class Lit:
    """Immediate literal value."""

    value: Any


# An operand is a register ref, a literal, or a bare int shorthand for a ref.
Operand = Any


@dataclass(frozen=True)
class Action:
    """A single executable action chosen by the policy.

    Attributes:
        op: the opcode to execute.
        operands: typed operand references (``Ref``/``Lit``/int).
        result_register: register index the runtime assigns to non-terminal
            results (set by the runtime, not the policy).
        reason: free-form reason, used by ``ABSTAIN``.
    """

    op: Opcode
    operands: tuple[Operand, ...] = field(default_factory=tuple)
    result_register: int | None = None
    reason: str | None = None

    def is_terminal(self) -> bool:
        return self.op in TERMINAL_OPCODES

    def normalized_operands(self) -> tuple[Operand, ...]:
        """Return operands with bare ``str`` operator references wrapped as
        :class:`Lit`, so structural comparison is representation-independent."""
        return tuple(Lit(o) if isinstance(o, str) else o for o in self.operands)
