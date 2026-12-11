"""Bounded enumerative search over straight-line programs.

This replaces the v0.2 depth-first search, whose branches shared one
mutable ``WorkingState`` and one ledger without charging operator cost.
Here:

* **Branch independence** -- every child node is built from
  :meth:`WorkingState.fork` copies; no branch can observe another's
  register writes, failed returns or bookkeeping.  The result does not
  depend on the history of failed branches (tested).
* **Same semantics as the runtime** -- children are produced by
  :func:`ncp.executor.execute_action`, so legality, ``op_id`` identity, the
  cost model and isolation are identical to the policy loop.
* **Honest accounting** -- one search :class:`Ledger` is charged for *all*
  explored work: one step + one guard + the operator cost per child per
  example, and the verification cost for every RETURN check.  Given the same
  ``Budget`` as an NCP call, the search is a resource-matched baseline.
* **Explicit limits** -- depth, node count and the ledger.  The result says
  which limit (if any) stopped the search and whether the space up to the
  explored depth was covered completely (``complete_to_depth``), which is
  what makes "no witness exists up to depth D" a checkable claim.
* **Shortest first** -- breadth-first by program length with
  observational-equivalence pruning: two nodes whose register files hold the
  same set of value-vectors (across all examples) have identical futures, so
  only the first is kept.

The same engine serves three uses: evaluator-side witnesses (is a task
expressible?), a resource-matched search baseline, and programming-by-example
synthesis over several inputs (the "ordinary program synthesis" baseline).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from .actions import Action, Opcode, Ref
from .budget import Budget, Ledger
from .contracts import Contract, validate_type
from .executor import ExecutionFault, apply_step, execute_action
from .program import Program
from .registry import Registry
from .state import IsolationMode, WorkingState, value_digest
from .verifier import ContractVerifier, Verifier, guarded_verify

GUARD_COST = 1
VERIFICATION_COST = 2


@dataclass(frozen=True)
class SearchLimits:
    max_depth: int = 4
    max_nodes: int = 20000


@dataclass
class SearchResult:
    found: bool
    program: Optional[Program] = None
    final_values: list = field(default_factory=list)
    depth: int = 0
    nodes_expanded: int = 0
    verifications: int = 0
    limit_hit: Optional[str] = None       # "nodes" | "budget" | None
    complete_to_depth: int = -1           # every program of length <= this was checked
    costs: dict = field(default_factory=dict)

    @property
    def exhaustive_negative(self) -> bool:
        """True when the whole space up to ``max_depth`` was searched and
        nothing was accepted (evidence of non-expressibility up to that
        depth, not a proof beyond it)."""
        return not self.found and self.limit_hit is None


@dataclass
class _Node:
    states: list           # one WorkingState per example
    actions: list          # bound actions so far


def _node_key(states: Sequence[WorkingState]) -> frozenset:
    n = len(states[0].registers)
    return frozenset(
        tuple(value_digest(st.registers[i]) for st in states) for i in range(n)
    )


def _expansion_contract(contract: Contract) -> Contract:
    ops = frozenset(o for o in contract.allowed_ops if o not in (Opcode.RETURN, Opcode.ABSTAIN))
    return Contract(
        input_type=contract.input_type, output_type=contract.output_type,
        check=contract.check, allowed_ops=ops, version=contract.version,
        semantic_id=contract.semantic_id or "search-expansion",
    )


def enumerate_programs(
    registry: Registry,
    contract: Contract,
    inputs: Sequence[Any],
    accept: Callable[[int, Any], bool],
    limits: SearchLimits = SearchLimits(),
    ledger: Optional[Ledger] = None,
    isolation: IsolationMode = IsolationMode.TRUSTED,
) -> SearchResult:
    """Breadth-first search for a program accepted on every input.

    ``accept(i, value)`` judges the candidate return value for input ``i``;
    each call is charged ``VERIFICATION_COST``.
    """
    if not inputs:
        raise ValueError("enumerate_programs needs at least one input")
    led = ledger if ledger is not None else Ledger(Budget(steps=10**9, work_units=10**12,
                                                          policy_calls=10**9, wall_ms=60_000))
    if Opcode.RETURN not in contract.allowed_ops:
        return SearchResult(found=False, complete_to_depth=limits.max_depth, costs=led.snapshot())
    expand_contract = _expansion_contract(contract)

    roots = []
    for x in inputs:
        st = WorkingState(input_value=x, input_type=contract.input_type, registers=[x],
                          contract_output_type=contract.output_type, registry=registry)
        roots.append(st)
    frontier = [_Node(roots, [])]
    seen = {_node_key(roots)}
    nodes = 1
    verifications = 0
    limit_hit: Optional[str] = None
    complete_to = -1

    def check_register(node: _Node, ri: int) -> bool:
        nonlocal verifications
        values = []
        for i, st in enumerate(node.states):
            v = st.registers[ri]
            if not validate_type(v, contract.output_type):
                return False
            led.charge_verification(VERIFICATION_COST)
            verifications += 1
            if not accept(i, v):
                return False
            values.append(v)
        return True

    def found(node: _Node, ri: int, complete: int) -> SearchResult:
        prog = Program(tuple(a.canonical() for a in node.actions), ri)
        return SearchResult(
            found=True, program=prog,
            final_values=[st.registers[ri] for st in node.states],
            depth=len(node.actions), nodes_expanded=nodes,
            verifications=verifications, complete_to_depth=complete,
            costs=led.snapshot(),
        )

    # Goal-test the root's registers, then goal-test every child the moment
    # it is generated (standard BFS early goal test): a program of length d
    # is found before any node of depth d+1 is built.
    for ri in range(len(roots[0].registers)):
        if led.over_limit():
            return SearchResult(found=False, nodes_expanded=nodes, verifications=verifications,
                                limit_hit="budget", complete_to_depth=-1, costs=led.snapshot())
        if check_register(frontier[0], ri):
            return found(frontier[0], ri, -1)
    complete_to = 0

    for depth in range(limits.max_depth):
        next_frontier: list[_Node] = []
        for node in frontier:
            per_example = [
                {a.key(): a for a in registry.legal_actions(st, expand_contract, led)}
                for st in node.states
            ]
            common = [a for k, a in per_example[0].items() if all(k in m for m in per_example[1:])]
            for action in common:
                if nodes >= limits.max_nodes:
                    limit_hit = "nodes"
                    break
                if not led.can_continue():
                    limit_hit = "budget"
                    break
                children = []
                ok = True
                for st in node.states:
                    child = st.fork()
                    led.charge_step()
                    led.charge_guard(GUARD_COST)
                    try:
                        outcome = execute_action(registry, child, action, led, isolation)
                    except ExecutionFault as exc:
                        if exc.kind == "budget":
                            limit_hit = "budget"
                        ok = False
                        break
                    apply_step(child, action, outcome, led)
                    children.append(child)
                if limit_hit:
                    break
                if not ok:
                    continue
                key = _node_key(children)
                if key in seen:
                    continue
                seen.add(key)
                nodes += 1
                bound = Action(action.op, action.normalized_operands(), None, None, action.op_id)
                child_node = _Node(children, node.actions + [bound])
                if led.over_limit():
                    limit_hit = "budget"
                    break
                if check_register(child_node, len(children[0].registers) - 1):
                    return found(child_node, len(children[0].registers) - 1, depth)
                next_frontier.append(child_node)
            if limit_hit:
                break
        if limit_hit:
            break
        complete_to = depth + 1
        frontier = next_frontier
        if not frontier:
            complete_to = limits.max_depth
            break

    return SearchResult(
        found=False, nodes_expanded=nodes, verifications=verifications,
        limit_hit=limit_hit, complete_to_depth=complete_to, costs=led.snapshot(),
    )


def find_witness(
    registry: Registry,
    contract: Contract,
    x: Any,
    limits: SearchLimits = SearchLimits(),
    verifier: Optional[Verifier] = None,
    ledger: Optional[Ledger] = None,
) -> SearchResult:
    """Evaluator-side: is there a program the contract accepts on ``x``?"""
    ver = verifier or ContractVerifier()
    return enumerate_programs(
        registry, contract, [x], lambda i, v: guarded_verify(ver, x, v, contract).accepted, limits, ledger
    )


def synthesize_from_examples(
    registry: Registry,
    contract: Contract,
    examples: Sequence[tuple[Any, Any]],
    limits: SearchLimits = SearchLimits(),
    ledger: Optional[Ledger] = None,
) -> SearchResult:
    """Programming by example: the shortest program mapping every example
    input to its expected output (exact equality, type-checked)."""
    xs = [x for x, _ in examples]
    ys = [y for _, y in examples]

    def accept(i: int, v: Any) -> bool:
        return type(v) is type(ys[i]) and v == ys[i]

    return enumerate_programs(registry, contract, xs, accept, limits, ledger)


class SearchPolicy:
    """Resource-matched search baseline usable wherever a policy result is
    compared: it is not a step-wise ``select`` policy, it is a solver that
    spends the *same* :class:`Budget` an NCP call gets on breadth-first
    search with the contract's verifier as its only feedback."""

    def __init__(self, registry: Registry, max_depth: int = 4, max_nodes: int = 20000):
        self.registry = registry
        self.limits = SearchLimits(max_depth=max_depth, max_nodes=max_nodes)

    def solve(self, x: Any, contract: Contract, budget: Budget, verifier: Optional[Verifier] = None) -> SearchResult:
        ok, _ = contract.validate_input(x)
        if not ok:
            return SearchResult(found=False, limit_hit="invalid_input")
        return find_witness(self.registry, contract, x, self.limits, verifier, Ledger(budget))
