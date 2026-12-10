"""Optional PyTorch neural controller policy.

This is an *optional* training dependency.  When PyTorch is unavailable the
module degrades gracefully: :class:`NeuralPolicy` falls back to the
heuristic baseline so the library remains importable and testable.

The model predicts executable action IDs and operands, not Python tokens
(spec section 04).  Greedy selection is the reproducible default; seeded
sampling is an experimental mode.
"""

from __future__ import annotations

from typing import Any, Optional

try:  # pragma: no cover - optional dependency
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

from ._base import Policy  # noqa: E402
from ..actions import Action, Opcode, Ref  # noqa: E402
from ..budget import Ledger  # noqa: E402
from ..state import WorkingState  # noqa: E402


class _Controller(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Small MLP over encoded state + candidate action."""

    def __init__(self, input_dim: int = 32, hidden: int = 64):
        if nn is None:
            return
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):  # type: ignore[no-untyped-def]
        if nn is None:
            raise RuntimeError("torch is not available")
        return self.net(x)


class NeuralPolicy(Policy):
    """Neural action scorer with heuristic fallback."""

    def __init__(self, input_dim: int = 32, seed: int | None = None):
        self.input_dim = input_dim
        self._rng_seed = seed
        # The controller consumes the concatenation of the state vector and
        # one action vector, hence twice the per-vector dimension.
        self.controller = (
            _Controller(input_dim * 2) if _TORCH_AVAILABLE else None
        )
        self._fallback = None  # lazily created

    def _fallback_policy(self):
        if self._fallback is None:
            from .heuristic import HeuristicPolicy

            self._fallback = HeuristicPolicy()
        return self._fallback

    def select(
        self, state: WorkingState, legal: list[Action], ledger: Ledger
    ) -> Optional[Action]:
        if not legal:
            return None
        if not _TORCH_AVAILABLE or self.controller is None:
            return self._fallback_policy().select(state, legal, ledger)

        import torch as _torch

        state_vec = _encode_state(state, self.input_dim)
        best_action: Optional[Action] = None
        best_score = None
        for action in legal:
            action_vec = _encode_action(action, state, self.input_dim)
            x = _torch.cat([state_vec, action_vec])
            with _torch.no_grad():
                score = float(self.controller(x).item())
            if best_score is None or score > best_score:
                best_score = score
                best_action = action
        return best_action

    def train_step(self, *args, **kwargs):  # pragma: no cover - training stub
        """Behaviour-cloning training step (placeholder for M1).

        The spec's training plan generates reference traces with a bounded
        enumerative solver and clones successful traces.  This stub records
        that training compute should be kept separate from evaluation.
        """
        raise NotImplementedError(
            "NeuralPolicy.train_step is not implemented in v0.1; "
            "use HeuristicPolicy for deterministic execution."
        )


def _encode_state(state: WorkingState, dim: int):
    import torch as _torch

    vec = _torch.zeros(dim)
    n_regs = min(len(state.registers), 8)
    for i in range(n_regs):
        vec[i] = _float_feature(state.registers[i])
    if n_regs < dim:
        vec[n_regs] = float(len(state.registers))
    if n_regs + 1 < dim:
        vec[n_regs + 1] = float(state.step)
    return vec


def _encode_action(action: Action, state: WorkingState, dim: int):
    import torch as _torch

    vec = _torch.zeros(dim)
    op_list = list(Opcode)
    op_index = op_list.index(action.op) if action.op in op_list else 0
    vec[0] = float(op_index)
    for i, operand in enumerate(action.operands[:4]):
        if isinstance(operand, Ref):
            vec[1 + i] = float(operand.index)
        elif isinstance(operand, int):
            vec[1 + i] = float(operand)
    return vec


def _float_feature(value) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return float(len(value)) / 100.0
    if isinstance(value, list):
        return float(len(value)) / 100.0
    return 0.0
