"""Comparison baselines.

All baselines share the registry, the task's operator set and the same
:class:`~ncp.Budget`; what differs is the *information* each receives,
which every report states explicitly.

* :class:`RandomPolicy` -- uniform choice among legal actions (lower bound).
* :class:`~benchmarks.evaluator.SearchSolver` -- breadth-first enumerative
  search spending the same budget, with independent branch states.
* :class:`~benchmarks.evaluator.SynthesisSolver` -- programming by example
  from ``k`` labelled training inputs ("ordinary program synthesis").
* :class:`OpenLoopNeural` / :class:`DirectNeural` -- interfaces for the next
  milestone's ablations (see ``docs/current/NEURAL_TRAINING_PROPOSAL.md``).
"""

from __future__ import annotations

from typing import Any, Optional
import random

from ncp.actions import Action, Opcode
from ncp.budget import Ledger
from ncp.state import WorkingState

from .evaluator import PolicySolver, SearchSolver, SynthesisSolver  # noqa: F401 (re-export)


class RandomPolicy:
    """Uniformly random legal action at each step (seeded).

    ``return_bias`` optionally raises the probability of RETURN so a random
    walk terminates before the budget does; the default 0 is pure uniform.
    """

    def __init__(self, seed: int = 0, return_bias: float = 0.0):
        self._rng = random.Random(seed)
        self.return_bias = return_bias

    def select(self, state: WorkingState, legal: list[Action], ledger: Ledger) -> Optional[Action]:
        if not legal:
            return None
        non_abstain = [a for a in legal if a.op is not Opcode.ABSTAIN] or legal
        returns = [a for a in non_abstain if a.op is Opcode.RETURN]
        if returns and self._rng.random() < self.return_bias:
            return self._rng.choice(returns)
        return self._rng.choice(non_abstain)


class OpenLoopNeural:
    """Interface: predict a whole instruction sequence before execution.

    This is the open-loop arm of the next milestone's central ablation
    (closed-loop step-wise selection vs. open-loop sequence prediction with
    the same network).  Not implemented in v0.3.1.
    """

    def predict_sequence(self, input_value: Any, intent: str) -> list[Action]:
        raise NotImplementedError("open-loop neural execution is the M2 ablation arm")


class DirectNeural:
    """Interface: predict the output directly, with no executable steps."""

    def predict(self, input_value: Any, intent: str) -> Any:
        raise NotImplementedError("direct output prediction is an M2 ablation arm")
