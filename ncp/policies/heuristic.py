"""Deterministic heuristic baseline policy.

A rule-based policy that selects legal actions by type-directed priority.
It provides a reproducible baseline against which a learned policy can be
compared (spec sections 04 and 12).  It is intentionally simple and is not
expected to solve every task.

The heuristic receives the same :class:`WorkingState` information as the
neural policy; it has no privileged channel to the reference solution.

The policy tracks which input registers have already been reduced so it
does not repeatedly select the same REDUCE action when its result was
rejected by the verifier.
"""

from __future__ import annotations

from typing import Any, Optional

from ..actions import Action, Opcode, Ref, Lit
from ..budget import Ledger
from ..contracts import validate_type
from ..state import WorkingState
from ._base import Policy


class HeuristicPolicy(Policy):
    """Type-directed greedy baseline.

    Priority order (first legal action wins):
      1. RETURN on a register whose type matches the output (not banned).
      2. REDUCE on a derived (non-input) list toward a scalar output.
      3. REDUCE on the input list — only if that register has not already
         been reduced in this execution (prevents infinite re-reduction).
      4. FILTER on the input list (narrows the data).
      5. MAP / SORT / UNIQUE on a list.
      6. Arithmetic / comparison on numbers.
      7. ABSTAIN.

    The policy is stateless; the runtime tracks reduced registers in
    ``WorkingState.reduced_registers``.
    """

    def select(
        self, state: WorkingState, legal: list[Action], ledger: Ledger
    ) -> Optional[Action]:
        output_type = (
            getattr(state, "contract_output_type", None) or state.input_type
        )
        reduced = getattr(state, "reduced_registers", set())

        def first(predicate):
            for a in legal:
                if predicate(a):
                    return a
            return None

        # 1. Return any register whose type matches the output.  Check this
        #    first so we don't keep computing after we have a candidate
        #    answer (the verifier makes the final accept/reject decision).
        a = first(
            lambda act: act.op is Opcode.RETURN
            and _type_matches_output(act, state, output_type)
        )
        if a is not None:
            return a

        # 2. Reduce a derived (non-input) list toward a scalar output.
        if _is_scalar(output_type):
            a = first(_is_reduce_on_derived_list)
            if a is not None:
                return a

        # 3. Reduce the input list directly — only if this register has not
        #    been reduced before (prevents infinite re-reduction).
        if _is_scalar(output_type):
            a = first(
                lambda act: _is_reduce_on_list(act)
                and _reduce_register_index(act) not in reduced
            )
            if a is not None:
                return a

        # 4. Narrow the input list before reducing it.
        a = first(_is_filter_on_input_list)
        if a is not None:
            return a

        # 5. Map / sort / unique a list.
        a = first(lambda act: act.op in (Opcode.MAP, Opcode.SORT, Opcode.UNIQUE))
        if a is not None:
            return a

        # 6. Arithmetic / compare on numbers.
        a = first(
            lambda act: act.op
            in (Opcode.ADD, Opcode.SUB, Opcode.MUL, Opcode.COMPARE, Opcode.SELECT)
        )
        if a is not None:
            return a

        # 7. Abstain.
        return first(lambda act: act.op is Opcode.ABSTAIN)


def _reduce_register_index(a: Action) -> int:
    operand = a.operands[0] if a.operands else None
    return operand.index if isinstance(operand, Ref) else int(operand)


def _is_reduce_on_derived_list(a: Action) -> bool:
    """REDUCE on a register that is not the original input (index 0)."""
    if a.op is not Opcode.REDUCE or len(a.operands) < 1:
        return False
    return _reduce_register_index(a) != 0


def _is_filter_on_input_list(a: Action) -> bool:
    """FILTER on the original input register (index 0)."""
    if a.op is not Opcode.FILTER or len(a.operands) < 1:
        return False
    return _reduce_register_index(a) == 0


def _is_scalar(t: Any) -> bool:
    if t is None:
        return False
    origin = getattr(t, "__origin__", None)
    if origin is list:
        return False
    return str(t) not in ("list", "typing.List")


def _is_reduce_on_list(a: Action) -> bool:
    return a.op is Opcode.REDUCE and len(a.operands) >= 1


def _is_filter_on_list(a: Action) -> bool:
    return a.op is Opcode.FILTER and len(a.operands) >= 1


def _type_matches_output(a: Action, state: WorkingState, output_type: Any) -> bool:
    operand = a.operands[0] if a.operands else None
    index = operand.index if isinstance(operand, Ref) else int(operand)
    try:
        value = state.register_value(index)
    except (IndexError, TypeError, AttributeError):
        return False
    if index in getattr(state, "failed_returns", set()):
        return False
    return validate_type(value, output_type)


def _is_scalar(t: Any) -> bool:
    if t is None:
        return False
    origin = getattr(t, "__origin__", None)
    if origin is list:
        return False
    return str(t) not in ("list", "typing.List")


def _is_reduce_on_list(a: Action) -> bool:
    return a.op is Opcode.REDUCE and len(a.operands) >= 1


def _is_filter_on_list(a: Action) -> bool:
    return a.op is Opcode.FILTER and len(a.operands) >= 1


def _type_matches_output(a: Action, state: WorkingState, output_type: Any) -> bool:
    operand = a.operands[0] if a.operands else None
    index = operand.index if isinstance(operand, Ref) else int(operand)
    try:
        value = state.register_value(index)
    except (IndexError, TypeError, AttributeError):
        return False
    if index in getattr(state, "failed_returns", set()):
        return False
    return validate_type(value, output_type)
