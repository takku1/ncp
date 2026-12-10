"""Operator registration and legal-action enumeration.

Operators are registered, pure, typed computational capabilities.  The
registry is the single source of truth for what the policy may execute,
and it exposes a ``fingerprint`` so cached traces can be invalidated when
the available capability set changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from .actions import Opcode, Action, Ref, Lit, TERMINAL_OPCODES, Operand
from .contracts import Contract, validate_type
from .budget import Ledger
from .state import WorkingState, ReadOnlyState


@dataclass(frozen=True)
class Operator:
    """A registered, pure, typed operator.

    Attributes:
        op_id: stable identifier (e.g. ``"lists.filter"``).
        version: operator version string.
        opcode: structural opcode this operator implements (``None`` for
            lifted predicates/transforms/reducers referenced by id).
        input_types: type annotation per operand.
        output_type: produced value type.
        preconditions: callables ``(state, resolved_operands) -> bool``.
        cost_bound: static work-unit bound for one execution.
        impl: pure callable ``(state, *resolved_operands) -> result``.
        effect: effect classification (``"pure"`` for v0.1/v0.2).
    """

    op_id: str
    version: str
    opcode: Opcode | None
    input_types: tuple = field(default_factory=tuple)
    output_type: type = Any
    preconditions: tuple = field(default_factory=tuple)
    cost_bound: int = 1
    impl: Callable | None = None
    effect: str = "pure"


class Registry:
    """Registers operators and enumerates legal actions for a state.

    Operators are accessed by capability, not by ambient authority: the
    policy may only select actions the registry reports as legal for the
    current state, contract and remaining budget.
    """

    def __init__(
        self, max_registers: int = 8, max_operand_combos: int = 256
    ):
        self._by_id: dict[str, Operator] = {}
        self._by_opcode: dict[Opcode, list[Operator]] = {}
        self.max_registers = max_registers
        self.max_operand_combos = max_operand_combos
        self._version_counter = 0

    def _bump_version(self) -> None:
        self._version_counter += 1

    # -- registration -----------------------------------------------------

    def register(self, operator: Operator) -> None:
        self._by_id[operator.op_id] = operator
        if operator.opcode is not None:
            self._by_opcode.setdefault(operator.opcode, []).append(operator)
        # Any mutation invalidates the fingerprint.
        self._bump_version()

    def register_lifted(
        self,
        op_id: str,
        input_types: tuple,
        output_type: type,
        impl: Callable,
        version: str = "0.1",
        cost_bound: int = 1,
        preconditions: tuple = (),
    ) -> None:
        """Register a lifted operator (predicate/transform/reducer).

        Lifted operators are referenced by id as operands of FILTER/MAP/
        REDUCE; they are not directly executable as top-level actions.
        """
        self.register(
            Operator(
                op_id=op_id,
                version=version,
                opcode=None,
                input_types=input_types,
                output_type=output_type,
                preconditions=preconditions,
                cost_bound=cost_bound,
                impl=impl,
            )
        )

    def by_id(self, op_id: str) -> Optional[Operator]:
        return self._by_id.get(op_id)

    def operators_for(self, opcode: Opcode) -> list[Operator]:
        return list(self._by_opcode.get(opcode, []))

    def fingerprint(self) -> str:
        """Stable fingerprint of the registered capability set.

        Changes whenever operators are added/removed or versions change,
        so cached traces bound to an old capability set are invalidated.
        Deterministic within and across runs (uses sorted ids, not hash()).
        """
        parts = [f"registry_version={self._version_counter}"]
        for op_id in sorted(self._by_id):
            op = self._by_id[op_id]
            parts.append(f"{op_id}@{op.version}:{op.effect}")
        import hashlib

        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    # -- legal action enumeration ----------------------------------------

    def legal_actions(
        self, state: WorkingState, contract: Contract, ledger: Ledger
    ) -> list[Action]:
        actions: list[Action] = []
        n_regs = len(state.registers)
        if n_regs > self.max_registers:
            return actions
        register_indices = list(range(n_regs))
        work_remaining = max(0, ledger.limits.work_units - ledger.work_used)

        for opcode in sorted(contract.allowed_ops, key=lambda o: o.value):
            # Terminal actions have no registered operator; handle directly.
            if opcode is Opcode.ABSTAIN:
                actions.append(Action(Opcode.ABSTAIN, reason="policy abstain"))
                continue
            if opcode is Opcode.RETURN:
                for ri in register_indices:
                    if ri in state.failed_returns:
                        continue
                    actions.append(Action(Opcode.RETURN, (Ref(ri),)))
                continue

            for op in self.operators_for(opcode):
                arity = len(op.input_types)
                if arity == 0 or arity > 3:
                    continue

                candidate_lists = _operand_candidates(
                    state, op.input_types, register_indices, self, opcode
                )
                seen = 0
                for combo in _product(candidate_lists):
                    if seen >= self.max_operand_combos:
                        break
                    seen += 1
                    resolved = [_resolve(state, o) for o in combo]
                    if not _types_match(resolved, op.input_types):
                        continue
                    if not _preconditions_hold(state, op, resolved):
                        continue
                    if op.cost_bound > work_remaining:
                        continue
                    actions.append(Action(opcode, combo))

        return actions


# -- helpers -------------------------------------------------------------


def _lifted_op_ids_for_role(
    registry: Registry, role: str
) -> list[str]:
    """Return lifted operator IDs matching the expected role.

    Roles:
      - ``"predicate"``: unary operator returning ``bool`` (FILTER operand).
      - ``"transform"``: unary operator (MAP operand).
      - ``"reducer"``: binary operator (REDUCE operand).
    """
    ids: list[str] = []
    for op_id, op in registry._by_id.items():
        if op.opcode is not None:
            continue  # structural operators are not lifted operands
        if role == "predicate":
            if len(op.input_types) == 1 and op.output_type is bool:
                ids.append(op_id)
        elif role == "transform":
            if len(op.input_types) == 1:
                ids.append(op_id)
        elif role == "reducer":
            if len(op.input_types) == 2:
                ids.append(op_id)
    return ids


def _operand_candidates(
    state: WorkingState,
    input_types: tuple,
    register_indices: list[int],
    registry: Registry,
    opcode: Opcode | None = None,
) -> list[list[Operand]]:
    """Candidate operands per position.

    For ``str``-typed positions (operator references used by FILTER/MAP/
    REDUCE) candidates are registered lifted op ids, filtered by the role
    expected at that position.  Otherwise candidates are references to
    registers.
    """
    lists: list[list[Operand]] = []
    for i, t in enumerate(input_types):
        if t is str or t == str:
            if opcode is Opcode.FILTER and i == 1:
                ids = _lifted_op_ids_for_role(registry, "predicate")
            elif opcode is Opcode.MAP and i == 1:
                ids = _lifted_op_ids_for_role(registry, "transform")
            elif opcode is Opcode.REDUCE and i == 1:
                ids = _lifted_op_ids_for_role(registry, "reducer")
            else:
                ids = list(registry._by_id.keys())
            lists.append([Lit(op_id) for op_id in ids])
        else:
            lists.append([Ref(ri) for ri in register_indices])
    return lists


def _product(lists: list[list[Operand]]) -> Iterable[tuple[Operand, ...]]:
    if not lists:
        yield ()
        return
    first, rest = lists[0], lists[1:]
    for x in first:
        for tail in _product(rest):
            yield (x,) + tail


def _resolve(state: WorkingState, operand: Operand) -> Any:
    if isinstance(operand, Ref):
        return state.register_value(operand.index)
    if isinstance(operand, Lit):
        return operand.value
    if isinstance(operand, int):
        return state.register_value(operand)
    return operand


def _types_match(resolved: list[Any], input_types: tuple) -> bool:
    if len(resolved) != len(input_types):
        return False
    for value, ann in zip(resolved, input_types):
        if ann is str or ann == str:
            if not isinstance(value, str):
                return False
        elif not validate_type(value, ann):
            return False
    return True


def _preconditions_hold(state: WorkingState, op: Operator, resolved: list[Any]) -> bool:
    for pre in op.preconditions:
        try:
            if not pre(ReadOnlyState(state), resolved):
                return False
        except Exception:
            return False
    return True
