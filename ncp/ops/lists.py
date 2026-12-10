"""List operators: FILTER, MAP, REDUCE, SORT, UNIQUE plus lifted predicates.

Predicates, transforms and reducers are registered operator IDs, not
arbitrary lambdas emitted by the policy.  Operators receive a read-only
state view; the runtime alone writes registers.
"""

from __future__ import annotations

from typing import Any, Callable

from ..actions import Opcode, Ref
from ..errors import ExecutionError
from ..registry import Registry, Operator


# -- lifted predicate / transform / reducer implementations -------------


def _is_positive(_state, x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0


def _is_nonnegative(_state, x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0


def _is_even(_state, x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x % 2 == 0


def _identity(_state, x: Any) -> Any:
    return x


def _negate(_state, x: Any) -> Any:
    return -x


def _sum_reduce(_state, a: Any, b: Any) -> Any:
    return a + b


def _min_reduce(_state, a: Any, b: Any) -> Any:
    return a if a < b else b


def _max_reduce(_state, a: Any, b: Any) -> Any:
    return a if a > b else b


# -- structural list operator implementations ---------------------------


def _filter_impl(state, values: list, pred_id: str) -> list:
    pred_op = state.registry.by_id(pred_id) if state.registry else None
    if pred_op is None or pred_op.impl is None:
        raise ExecutionError(f"unknown predicate operator: {pred_id!r}")
    result = []
    for v in values:
        flag = pred_op.impl(state, v)
        if not isinstance(flag, bool):
            raise ExecutionError(f"predicate {pred_id!r} did not return bool")
        if flag:
            result.append(v)
    return result


def _map_impl(state, values: list, transform_id: str) -> list:
    transform_op = (
        state.registry.by_id(transform_id) if state.registry else None
    )
    if transform_op is None or transform_op.impl is None:
        raise ExecutionError(f"unknown transform operator: {transform_id!r}")
    result = []
    for v in values:
        result.append(transform_op.impl(state, v))
    return result


def _reduce_non_empty(_state, resolved: list[Any]) -> bool:
    """Precondition: the list being reduced must be non-empty.

    REDUCE on an empty list has no defined result without a reducer-specific
    identity value.  The runtime should not offer it as a legal action;
    this keeps empty-list handling as an explicit policy/abstention decision
    rather than a silent operator failure.
    """
    return bool(resolved[0])


def _reduce_impl(state, values: list, reducer_id: str) -> Any:
    reducer_op = (
        state.registry.by_id(reducer_id) if state.registry else None
    )
    if reducer_op is None or reducer_op.impl is None:
        raise ExecutionError(f"unknown reducer operator: {reducer_id!r}")
    if not values:
        raise ExecutionError("REDUCE on empty list")
    acc = values[0]
    for v in values[1:]:
        acc = reducer_op.impl(state, acc, v)
    return acc


def _sort_impl(state, values: list) -> list:
    try:
        return sorted(values)
    except TypeError as exc:
        raise ExecutionError(f"SORT cannot order elements: {exc}") from exc


def _unique_impl(state, values: list) -> list:
    seen = []
    result = []
    for v in values:
        if v not in seen:
            seen.append(v)
            result.append(v)
    return result


def register_all(registry: Registry) -> None:
    """Register the initial list instruction set into ``registry``."""

    # Lifted predicates / transforms / reducers (registered by id).
    registry.register_lifted(
        "lists.positive", (Any,), bool, _is_positive, cost_bound=1
    )
    registry.register_lifted(
        "lists.nonnegative", (Any,), bool, _is_nonnegative, cost_bound=1
    )
    registry.register_lifted("lists.even", (Any,), bool, _is_even, cost_bound=1)
    registry.register_lifted("lists.identity", (Any,), Any, _identity, cost_bound=1)
    registry.register_lifted("lists.negate", (Any,), Any, _negate, cost_bound=1)
    registry.register_lifted(
        "lists.sum", (Any, Any), Any, _sum_reduce, cost_bound=1
    )
    registry.register_lifted(
        "lists.min", (Any, Any), Any, _min_reduce, cost_bound=1
    )
    registry.register_lifted(
        "lists.max", (Any, Any), Any, _max_reduce, cost_bound=1
    )

    # Structural operators.
    registry.register(
        Operator(
            op_id="lists.filter",
            version="0.2",
            opcode=Opcode.FILTER,
            input_types=(list, str),
            output_type=list,
            cost_bound=2,
            impl=_filter_impl,
        )
    )
    registry.register(
        Operator(
            op_id="lists.map",
            version="0.2",
            opcode=Opcode.MAP,
            input_types=(list, str),
            output_type=list,
            cost_bound=2,
            impl=_map_impl,
        )
    )
    registry.register(
        Operator(
            op_id="lists.reduce",
            version="0.2",
            opcode=Opcode.REDUCE,
            input_types=(list, str),
            output_type=Any,
            cost_bound=2,
            impl=_reduce_impl,
            preconditions=(_reduce_non_empty,),
        )
    )
    registry.register(
        Operator(
            op_id="lists.sort",
            version="0.2",
            opcode=Opcode.SORT,
            input_types=(list,),
            output_type=list,
            cost_bound=3,
            impl=_sort_impl,
        )
    )
    registry.register(
        Operator(
            op_id="lists.unique",
            version="0.2",
            opcode=Opcode.UNIQUE,
            input_types=(list,),
            output_type=list,
            cost_bound=2,
            impl=_unique_impl,
        )
    )
