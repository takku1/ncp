"""Opcodes, operands and action definitions.

An :class:`Action` is a single executable step chosen by the policy: an
opcode, the exact operator implementation (``op_id``) and typed operand
references.  Operands are either references to registers (:class:`Ref`) or
immediate literals (:class:`Lit`).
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


def normalize_operand(o: Operand) -> Operand:
    """Canonical operand form: bare ``str`` -> ``Lit``, bare ``int`` -> ``Ref``."""
    if isinstance(o, str):
        return Lit(o)
    if isinstance(o, int) and not isinstance(o, bool):
        return Ref(o)
    return o


@dataclass(frozen=True)
class Action:
    """A single executable action chosen by the policy.

    Attributes:
        op: the opcode to execute.
        operands: typed operand references (``Ref``/``Lit``/int).
        result_register: register index the runtime assigns to non-terminal
            results (set by the runtime, not the policy).
        reason: free-form reason, used by ``ABSTAIN``.
        op_id: exact registered operator implementation (e.g.
            ``"lists.filter"``).  Legal actions always carry it, so the
            operator that was checked for legality is the operator that runs.
            A policy may omit it only when opcode + operands match exactly one
            legal action; the runtime guard then binds it.
    """

    op: Opcode
    operands: tuple[Operand, ...] = field(default_factory=tuple)
    result_register: int | None = None
    reason: str | None = None
    op_id: str | None = None

    def is_terminal(self) -> bool:
        return self.op in TERMINAL_OPCODES

    def normalized_operands(self) -> tuple[Operand, ...]:
        """Operands in canonical form so structural comparison is
        representation-independent."""
        return tuple(normalize_operand(o) for o in self.operands)

    def key(self) -> tuple:
        """Structural identity: opcode, exact operator, normalized operands.
        Excludes runtime-assigned fields (``result_register``, ``reason``)."""
        return (self.op, self.op_id, self.normalized_operands())

    def loose_key(self) -> tuple:
        """Identity without the operator id (used to bind a policy action
        that omitted ``op_id``)."""
        return (self.op, self.normalized_operands())

    def canonical(self) -> "Action":
        """Copy with normalized operands and no runtime-assigned fields."""
        return Action(self.op, self.normalized_operands(), None, self.reason, self.op_id)
