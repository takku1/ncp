"""The one definition of "execute a non-terminal action".

Every path that runs an operator -- the bounded runtime loop, cached-trace
replay and enumerative search -- goes through :func:`execute_action` and
:func:`apply_step`.  That gives all of them identical semantics for:

* **operator identity** -- the action's ``op_id`` selects the exact
  implementation; an opcode alone is never enough when it is ambiguous;
* **cost** -- :meth:`Registry.action_cost` is charged *before* the operator
  runs, and the step is refused if it would exceed the work budget;
* **isolation** -- operators get a :class:`ReadOnlyState` snapshot; in
  UNTRUSTED mode operands are deep copies; in every mode a digest of all
  registers is compared before/after and any change is a security fault;
* **output typing** -- a value that violates the operator's declared output
  type is rejected rather than stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import copy
import time

from .actions import Action, Lit, Opcode, Ref
from .budget import Ledger
from .contracts import validate_type
from .errors import NcpError
from .registry import Operator, Registry, _resolve
from .state import IsolationMode, ReadOnlyState, WorkingState, value_digest


class ExecutionFault(Exception):
    """A step could not be executed.

    ``kind`` is one of ``"budget"``, ``"operator"``, ``"security"`` or
    ``"illegal"``; callers map it to a terminal :class:`~ncp.result.Status`.
    """

    def __init__(self, kind: str, reason: str):
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


@dataclass(frozen=True)
class StepOutcome:
    value: Any
    op_id: str
    cost: int
    wall_ms: float
    mode: IsolationMode


def resolve_operator(registry: Registry, action: Action) -> Operator:
    """The exact operator an action names.

    With ``op_id`` set, that operator must exist and implement ``action.op``.
    Without it, the opcode must have exactly one implementation.
    """
    if action.op_id is not None:
        op = registry.by_id(action.op_id)
        if op is None:
            raise ExecutionFault("illegal", f"unknown operator id {action.op_id!r}")
        if op.opcode is not action.op:
            raise ExecutionFault(
                "illegal",
                f"operator {action.op_id!r} implements {op.opcode}, not {action.op.value}",
            )
        return op
    candidates = registry.operators_for(action.op)
    if not candidates:
        raise ExecutionFault("illegal", f"no registered operator for {action.op.value}")
    if len(candidates) > 1:
        raise ExecutionFault(
            "illegal",
            f"opcode {action.op.value} is ambiguous ({len(candidates)} implementations); "
            "the action must name op_id",
        )
    return candidates[0]


def _effective_mode(registry: Registry, op: Operator, action: Action, mode: IsolationMode) -> IsolationMode:
    if mode is IsolationMode.UNTRUSTED or not op.trusted:
        return IsolationMode.UNTRUSTED
    for operand in action.normalized_operands():
        if isinstance(operand, Lit) and isinstance(operand.value, str):
            lifted = registry.by_id(operand.value)
            if lifted is not None and not lifted.trusted:
                return IsolationMode.UNTRUSTED
    return IsolationMode.TRUSTED


def execute_action(
    registry: Registry,
    state: WorkingState,
    action: Action,
    ledger: Ledger,
    mode: IsolationMode = IsolationMode.TRUSTED,
    audit_determinism: bool = False,
) -> StepOutcome:
    """Execute one non-terminal action against ``state`` without storing
    the result.  Charges the action's cost to ``ledger`` first."""
    if action.is_terminal():
        raise ExecutionFault("illegal", f"{action.op.value} is terminal; not executable")
    op = resolve_operator(registry, action)
    if op.impl is None:
        raise ExecutionFault("operator", f"no implementation for {op.op_id}")
    try:
        resolved = [_resolve(state, o) for o in action.operands]
    except (IndexError, TypeError) as exc:
        raise ExecutionFault("illegal", f"bad operand: {exc}") from exc

    cost = registry.action_cost(op, resolved)
    if not ledger.can_afford_work(cost):
        raise ExecutionFault(
            "budget", f"{op.op_id} costs {cost} work units; {ledger.work_remaining()} remain"
        )
    ledger.charge_work(cost)

    eff = _effective_mode(registry, op, action, mode)
    before = state.register_digests()
    args = copy.deepcopy(resolved) if eff is IsolationMode.UNTRUSTED else resolved
    view = ReadOnlyState(state, eff)
    t0 = time.perf_counter()
    try:
        value = op.impl(view, *args)
    except NcpError as exc:
        raise ExecutionFault("operator", f"{op.op_id} failed: {exc.reason}") from exc
    except Exception as exc:
        raise ExecutionFault("operator", f"{op.op_id} raised: {exc!r}") from exc
    wall_ms = (time.perf_counter() - t0) * 1000.0

    if state.register_digests() != before:
        raise ExecutionFault("security", f"{op.op_id} mutated working registers (purity violation)")
    if not validate_type(value, op.output_type):
        raise ExecutionFault(
            "operator", f"{op.op_id} produced {type(value).__name__}, declared {op.output_type!r}"
        )
    if audit_determinism:
        # Re-run on fresh copies and compare.  Charged as work: an audit is
        # real computation and must not be free.
        if not ledger.can_afford_work(cost):
            raise ExecutionFault("budget", f"determinism audit of {op.op_id} unaffordable")
        ledger.charge_work(cost)
        try:
            again = op.impl(ReadOnlyState(state, IsolationMode.UNTRUSTED), *copy.deepcopy(resolved))
        except Exception as exc:
            raise ExecutionFault("security", f"{op.op_id} nondeterministic: re-run raised {exc!r}") from exc
        if value_digest(again) != value_digest(value):
            raise ExecutionFault("security", f"{op.op_id} is nondeterministic (re-run differs)")
    if eff is IsolationMode.UNTRUSTED:
        value = copy.deepcopy(value)
    return StepOutcome(value=value, op_id=op.op_id, cost=cost, wall_ms=wall_ms, mode=eff)


def apply_step(state: WorkingState, action: Action, outcome: StepOutcome, ledger: Ledger | None = None) -> Action:
    """Store an executed step's result.  The runtime is the only writer.

    Returns the recorded action (bound ``op_id`` and ``result_register``).
    """
    index = state.write_register(outcome.value)
    bound = Action(action.op, action.normalized_operands(), index, action.reason, outcome.op_id)
    state.executed.add(bound.key())
    if action.op is Opcode.REDUCE and action.operands:
        first = bound.operands[0]
        if isinstance(first, Ref):
            state.reduced_registers.add(first.index)
    state.observe(action.op.value, bound.operands, outcome.value, wall_ms=outcome.wall_ms)
    if ledger is not None:
        ledger.track_memory(outcome.value)
    return bound
