"""Arithmetic and comparison operators.

Operators receive a read-only state view; the runtime alone writes
registers.
"""

from __future__ import annotations

from typing import Any

from ..actions import Opcode
from ..registry import Registry, Operator


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _add_impl(_state, a: Any, b: Any) -> Any:
    return a + b


def _sub_impl(_state, a: Any, b: Any) -> Any:
    return a - b


def _mul_impl(_state, a: Any, b: Any) -> Any:
    return a * b


def _compare_impl(_state, a: Any, b: Any) -> bool:
    return a == b


def _select_impl(_state, cond: Any, if_true: Any, if_false: Any) -> Any:
    return if_true if cond else if_false


def _precondition_numbers(_state, resolved: list[Any]) -> bool:
    return all(_is_number(v) for v in resolved)


def register_all(registry: Registry) -> None:
    """Register arithmetic and comparison operators into ``registry``."""

    number_ops_pre = (_precondition_numbers,)

    registry.register(
        Operator(
            op_id="arith.add",
            version="0.2",
            opcode=Opcode.ADD,
            input_types=(int, int),
            output_type=int,
            cost_bound=1,
            impl=_add_impl,
            preconditions=number_ops_pre,
        )
    )
    registry.register(
        Operator(
            op_id="arith.sub",
            version="0.2",
            opcode=Opcode.SUB,
            input_types=(int, int),
            output_type=int,
            cost_bound=1,
            impl=_sub_impl,
            preconditions=number_ops_pre,
        )
    )
    registry.register(
        Operator(
            op_id="arith.mul",
            version="0.2",
            opcode=Opcode.MUL,
            input_types=(int, int),
            output_type=int,
            cost_bound=1,
            impl=_mul_impl,
            preconditions=number_ops_pre,
        )
    )
    registry.register(
        Operator(
            op_id="arith.compare",
            version="0.2",
            opcode=Opcode.COMPARE,
            input_types=(Any, Any),
            output_type=bool,
            cost_bound=1,
            impl=_compare_impl,
        )
    )
    registry.register(
        Operator(
            op_id="arith.select",
            version="0.2",
            opcode=Opcode.SELECT,
            input_types=(bool, Any, Any),
            output_type=Any,
            cost_bound=1,
            impl=_select_impl,
        )
    )
