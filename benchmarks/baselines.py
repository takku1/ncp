"""Common evaluation baselines for NCP.

All baselines share the same operator capabilities, task information,
and resource limits.  They are used to establish whether adaptive neural
execution provides a measurable advantage over simpler strategies.

Baselines:
* :class:`RandomPolicy` — random legal-action selection.
* :class:`EnumerativeSearch` — bounded search over instruction sequences
  (evaluator-side; used for witness traces and baselines).
* :class:`DirectNeural` — placeholder for direct output prediction
  (future work).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import random

from ..ncp import Budget, Contract, Ledger, Status
from ..ncp.actions import Action, Opcode, Ref
from ..ncp.registry import Registry
from ..ncp.runtime import Runtime
from ..ncp.state import WorkingState
from .results import FailureCategory


# -- random policy -------------------------------------------------------


class RandomPolicy:
    """Selects a uniformly random legal action at each step.

    Serves as a lower bound: if NCP cannot outperform random selection,
    the instruction set or task is not learnable.
    """

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)

    def select(
        self, state: WorkingState, legal: list[Action], ledger: Ledger
    ) -> Optional[Action]:
        if not legal:
            return None
        return self._rng.choice(legal)


# -- enumerative search --------------------------------------------------


@dataclass
class SearchResult:
    """Outcome of bounded enumerative search."""

    found: bool
    actions: list[Action] = field(default_factory=list)
    final_value: Any = None
    steps: int = 0
    nodes_explored: int = 0


def _resolve_operand(state: WorkingState, operand: Any) -> Any:
    if isinstance(operand, Ref):
        return state.register_value(operand.index)
    return operand


def enumerative_search(
    registry: Registry,
    contract: Contract,
    input_value: Any,
    max_steps: int = 8,
    max_nodes: int = 10000,
    budget: Optional[Budget] = None,
) -> SearchResult:
    """Bounded enumerative search over instruction sequences.

    Explores all legal action sequences up to ``max_steps``, stopping at
    the first sequence whose output passes the contract verifier.  Used
    for:

    * Witness traces (demonstrating expressibility).
    * A baseline for comparison against learned policies.

    This is evaluator-side: it uses the contract verifier directly and
    does not involve a policy.
    """

    budget = budget or Budget()
    rt = Runtime(registry=registry)
    verifier = rt.verifier

    nodes_explored = 0

    def dfs(
        state: WorkingState,
        ledger: Ledger,
        actions: list[Action],
        depth: int,
    ) -> Optional[SearchResult]:
        nonlocal nodes_explored
        nodes_explored += 1
        if nodes_explored > max_nodes:
            return None
        if depth >= max_steps:
            return None

        legal = registry.legal_actions(state, contract, ledger)
        if not legal:
            return None

        for action in legal:
            if action.is_terminal():
                if action.op is Opcode.ABSTAIN:
                    continue
                if action.op is Opcode.RETURN:
                    operand = action.operands[0] if action.operands else None
                    index = operand.index if isinstance(operand, Ref) else int(operand)
                    try:
                        y = state.register_value(index)
                    except IndexError:
                        continue
                    ledger.charge_verification(1)
                    outcome = verifier.verify(input_value, y, contract)
                    if outcome.accepted:
                        return SearchResult(
                            found=True,
                            actions=actions + [action],
                            final_value=y,
                            steps=depth + 1,
                            nodes_explored=nodes_explored,
                        )
                    # Rejected return: continue searching.
                    continue
                continue

            # Non-terminal: execute and recurse.
            if not ledger.can_continue():
                continue
            ledger.charge_step()
            try:
                operator = rt._select_operator(action, state)
                resolved = [_resolve_operand(state, o) for o in action.operands]
                result = operator.impl(state.read_only, *resolved)
            except Exception:
                continue

            new_index = state.write_register(result)
            ledger.track_memory(result)
            state.observe(action.op.value, action.operands, result)

            sub = dfs(state, ledger, actions + [action], depth + 1)
            if sub is not None:
                return sub

            # Undo the register write for backtracking.
            state.registers.pop()
            state.observations.pop()
            state.step -= 1

        return None

    init_ledger = Ledger(budget)
    init_state = WorkingState(
        input_value=input_value,
        input_type=contract.input_type,
        registers=[input_value],
    )
    init_state.contract_output_type = contract.output_type
    init_state.registry = registry

    result = dfs(init_state, init_ledger, [], 0)
    if result is None:
        return SearchResult(found=False, steps=0, nodes_explored=nodes_explored)
    return result


# -- placeholder baselines ----------------------------------------------


class DirectNeural:
    """Placeholder for direct output prediction (future work).

    Predicts the final output without executable intermediate steps.
    Not implemented in v0.3; included for interface completeness.
    """

    def predict(self, input_value: Any, intent: str) -> Any:
        raise NotImplementedError(
            "Direct neural prediction is not implemented in v0.3"
        )


class OpenLoopNeural:
    """Placeholder for open-loop neural execution (future work).

    Predicts an entire instruction sequence before execution.
    Not implemented in v0.3; included for interface completeness.
    """

    def predict_sequence(self, input_value: Any, intent: str) -> list[Action]:
        raise NotImplementedError(
            "Open-loop neural execution is not implemented in v0.3"
        )
