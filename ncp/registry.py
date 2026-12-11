"""Operator registration, cost model and legal-action enumeration.

Operators are registered, pure, typed computational capabilities.  The
registry is the single source of truth for

* **what may run** -- :meth:`Registry.legal_actions`; every legal action
  names the exact operator implementation (``op_id``) that was checked;
* **what it costs** -- :meth:`Registry.action_cost`; the same function is
  used for affordability during enumeration, for charging at execution and
  for search accounting, so no path can be cheaper than another;
* **which capability set a trace was produced under** -- a content-based
  :meth:`Registry.fingerprint`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional
import hashlib

from .actions import Opcode, Action, Ref, Lit, Operand
from .budget import Ledger
from .contracts import Contract, validate_type
from .errors import ConfigurationError
from .state import WorkingState, ReadOnlyState


@dataclass(frozen=True)
class Operator:
    """A registered, pure, typed operator.

    Attributes:
        op_id: stable identifier (e.g. ``"lists.filter"``).
        version: operator version string; bump on any semantic change.
        opcode: structural opcode this operator implements (``None`` for
            lifted predicates/transforms/reducers referenced by id).
        input_types: type annotation per operand.
        output_type: produced value type.
        preconditions: callables ``(read_only_state, resolved_operands) -> bool``.
        cost_bound: static work units for one execution (used when no
            ``cost_fn`` is given, and as the base cost otherwise).
        impl: pure callable ``(read_only_state, *resolved_operands) -> result``.
        effect: effect classification (only ``"pure"`` is executable).
        cost_fn: optional ``(resolved_operands, lookup) -> int`` giving the
            input-dependent cost (e.g. ``base + n * per_element``).
        trusted: whether the operator may run in TRUSTED isolation (operands
            passed by reference).  Untrusted operators always receive copies.
        role: for lifted operators, ``"predicate"``, ``"transform"`` or
            ``"reducer"``; inferred from the signature when omitted.
    """

    op_id: str
    version: str
    opcode: Opcode | None
    input_types: tuple = field(default_factory=tuple)
    output_type: Any = Any
    preconditions: tuple = field(default_factory=tuple)
    cost_bound: int = 1
    impl: Callable | None = None
    effect: str = "pure"
    cost_fn: Callable | None = None
    trusted: bool = True
    role: str | None = None
    deterministic: bool = True

    def signature_text(self) -> str:
        return (
            f"{self.op_id}@{self.version}:{self.opcode.value if self.opcode else '-'}"
            f":{self.input_types}->{self.output_type}:{self.effect}:{self.cost_bound}"
            f":{'T' if self.trusted else 'U'}:{self.role or ''}"
        )


class Registry:
    """Registers operators and enumerates legal actions for a state.

    Operators are accessed by capability, not ambient authority: the policy
    may only select actions the registry reports as legal for the current
    state, contract and remaining budget.

    Parameters:
        max_registers: register-file size.  At the cap only terminal actions
            (RETURN/ABSTAIN) are legal.
        max_operand_combos: per-operator cap on enumerated operand tuples.
        prune_repeats: do not offer a non-terminal action whose exact key was
            already executed in this state (pure operators are idempotent,
            so repeating one only wastes budget).
    """

    def __init__(
        self,
        max_registers: int = 8,
        max_operand_combos: int = 256,
        prune_repeats: bool = True,
    ):
        self._by_id: dict[str, Operator] = {}
        self._by_opcode: dict[Opcode, list[Operator]] = {}
        self.max_registers = max_registers
        self.max_operand_combos = max_operand_combos
        self.prune_repeats = prune_repeats

    # -- registration -----------------------------------------------------

    def register(self, operator: Operator, *, replace: bool = False) -> None:
        """Register ``operator``.

        Raises ``ConfigurationError`` if ``op_id`` is taken (unless
        ``replace=True``) or the effect is not ``"pure"``.  Several operators
        may implement the same opcode; each legal action names one exactly.
        """
        if not operator.deterministic:
            raise ConfigurationError(
                f"operator {operator.op_id!r}: only deterministic operators are executable"
            )
        if operator.effect != "pure":
            raise ConfigurationError(
                f"operator {operator.op_id!r}: only pure operators are executable"
            )
        existing = self._by_id.get(operator.op_id)
        if existing is not None:
            if not replace:
                raise ConfigurationError(f"operator id {operator.op_id!r} is already registered")
            self.unregister(operator.op_id)
        self._by_id[operator.op_id] = operator
        if operator.opcode is not None:
            self._by_opcode.setdefault(operator.opcode, []).append(operator)

    def unregister(self, op_id: str) -> None:
        op = self._by_id.pop(op_id, None)
        if op is not None and op.opcode is not None:
            self._by_opcode[op.opcode] = [o for o in self._by_opcode[op.opcode] if o.op_id != op_id]

    def register_lifted(
        self,
        op_id: str,
        input_types: tuple,
        output_type: Any,
        impl: Callable,
        version: str = "0.1",
        cost_bound: int = 1,
        preconditions: tuple = (),
        role: str | None = None,
        trusted: bool = True,
        replace: bool = False,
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
                role=role,
                trusted=trusted,
            ),
            replace=replace,
        )

    def by_id(self, op_id: str) -> Optional[Operator]:
        return self._by_id.get(op_id)

    def operators_for(self, opcode: Opcode) -> list[Operator]:
        return list(self._by_opcode.get(opcode, []))

    def all_operators(self) -> list[Operator]:
        return [self._by_id[k] for k in sorted(self._by_id)]

    def lifted_ids(self, role: str) -> list[str]:
        """Sorted lifted operator ids playing ``role``."""
        return sorted(
            op_id for op_id, op in self._by_id.items() if op.opcode is None and _role_of(op) == role
        )

    def fingerprint(self) -> str:
        """Content-based fingerprint of the registered capability set.

        Depends only on what is registered (ids, versions, signatures,
        costs, trust), never on registration history, so two registries with
        the same operators agree and any semantic change disagrees.
        """
        parts = [self._by_id[k].signature_text() for k in sorted(self._by_id)]
        parts.append(f"max_registers={self.max_registers}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    # -- cost model -------------------------------------------------------

    def action_cost(self, operator: Operator, resolved: list[Any]) -> int:
        """Work units charged for executing ``operator`` on ``resolved``.

        The single cost function used by enumeration, execution and search.
        """
        if operator.cost_fn is None:
            return max(0, int(operator.cost_bound))
        try:
            return max(0, int(operator.cost_fn(resolved, self)))
        except Exception:
            # A cost function that cannot price the input makes the action
            # unaffordable rather than free.
            return 1 << 62

    # -- legal action enumeration ----------------------------------------

    def legal_actions(
        self, state: WorkingState, contract: Contract, ledger: Ledger
    ) -> list[Action]:
        actions: list[Action] = []
        n_regs = len(state.registers)
        register_indices = list(range(n_regs))
        at_cap = n_regs >= self.max_registers
        work_remaining = ledger.work_remaining()

        for opcode in sorted(contract.allowed_ops, key=lambda o: o.value):
            if opcode is Opcode.ABSTAIN:
                actions.append(Action(Opcode.ABSTAIN, reason="policy abstain"))
                continue
            if opcode is Opcode.RETURN:
                for ri in register_indices:
                    if ri in state.failed_returns:
                        continue
                    actions.append(Action(Opcode.RETURN, (Ref(ri),)))
                continue
            if at_cap:
                continue

            for op in sorted(self.operators_for(opcode), key=lambda o: o.op_id):
                arity = len(op.input_types)
                if arity == 0 or arity > 3:
                    continue
                candidate_lists = _operand_candidates(op.input_types, register_indices, self, opcode)
                seen = 0
                for combo in _product(candidate_lists):
                    if seen >= self.max_operand_combos:
                        break
                    seen += 1
                    action = Action(opcode, combo, op_id=op.op_id)
                    if self.prune_repeats and action.key() in state.executed:
                        continue
                    resolved = [_resolve(state, o) for o in combo]
                    if not _types_match(resolved, op.input_types):
                        continue
                    if not _preconditions_hold(state, op, resolved):
                        continue
                    if self.action_cost(op, resolved) > work_remaining:
                        continue
                    actions.append(action)

        return actions


# -- helpers -------------------------------------------------------------


def _role_of(op: Operator) -> str | None:
    if op.role is not None:
        return op.role
    if len(op.input_types) == 1:
        return "predicate" if op.output_type is bool else "transform"
    if len(op.input_types) == 2:
        return "reducer"
    return None


_ROLE_FOR_OPCODE = {Opcode.FILTER: "predicate", Opcode.MAP: "transform", Opcode.REDUCE: "reducer"}


def _operand_candidates(
    input_types: tuple,
    register_indices: list[int],
    registry: Registry,
    opcode: Opcode | None = None,
) -> list[list[Operand]]:
    """Candidate operands per position.

    ``str``-typed positions are operator references: candidates are lifted
    op ids filtered by the role expected at that position.  Other positions
    are register references.
    """
    lists: list[list[Operand]] = []
    for i, t in enumerate(input_types):
        if t is str:
            role = _ROLE_FOR_OPCODE.get(opcode) if (i == 1 and opcode is not None) else None
            ids = registry.lifted_ids(role) if role else sorted(registry._by_id)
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
    if isinstance(operand, int) and not isinstance(operand, bool):
        return state.register_value(operand)
    return operand


def _types_match(resolved: list[Any], input_types: tuple) -> bool:
    if len(resolved) != len(input_types):
        return False
    return all(validate_type(v, ann) for v, ann in zip(resolved, input_types))


def _preconditions_hold(state: WorkingState, op: Operator, resolved: list[Any]) -> bool:
    if not op.preconditions:
        return True
    view = ReadOnlyState(state)
    for pre in op.preconditions:
        try:
            if not pre(view, resolved):
                return False
        except Exception:
            return False
    return True
