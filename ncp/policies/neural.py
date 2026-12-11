"""Optional PyTorch neural controller policy (closed-loop action scorer).

The model scores each *legal* action given intent-conditioned state
features (see :mod:`ncp.policies.features`) and selects the argmax.  It
predicts executable actions (opcode + exact ``op_id`` + operands), never
Python tokens.  Greedy selection is the reproducible default.

Training is behaviour cloning on demonstrations (see :mod:`ncp.training`):
each example is ``(state features, legal action features, index of the
demonstrated action)`` and the loss is cross-entropy over the legal set.

PyTorch is optional.  Without it, constructing a ``NeuralPolicy`` raises
``ConfigurationError`` unless ``allow_fallback=True`` is passed, in which
case the heuristic baseline is used and ``self.fallback_active`` is set --
a neural evaluation can never silently become a heuristic one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

try:  # pragma: no cover - optional dependency
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

from ..actions import Action
from ..budget import Ledger
from ..errors import ConfigurationError
from ..state import WorkingState
from ._base import Policy
from .features import encode_action, encode_state, feature_dims


@dataclass
class Demonstration:
    """One supervised decision: features of the state, of every legal
    action, and the index of the demonstrated action."""

    state_features: list
    action_features: list  # list[list[float]]
    target: int
    task: str = ""


if _TORCH_AVAILABLE:

    class _Scorer(nn.Module):  # type: ignore[misc]
        def __init__(self, state_dim: int, action_dim: int, hidden: int = 128):
            super().__init__()
            self.state_net = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU())
            self.action_net = nn.Sequential(nn.Linear(action_dim, hidden), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.ReLU(), nn.Linear(hidden, 1))

        def forward(self, s, a):  # s: [S], a: [N, A] -> [N]
            hs = self.state_net(s).unsqueeze(0).expand(a.shape[0], -1)
            ha = self.action_net(a)
            return self.head(torch.cat([hs, ha, hs * ha], dim=-1)).squeeze(-1)


class NeuralPolicy(Policy):
    """Neural action scorer.

    Parameters:
        seed: torch seed for weight initialization (reproducibility).
        hidden: hidden width.
        allow_fallback: permit the heuristic fallback when torch is missing.
        lr: learning rate for :meth:`train_step`.
    """

    def __init__(
        self,
        seed: int | None = 0,
        hidden: int = 128,
        allow_fallback: bool = False,
        lr: float = 1e-3,
        input_dim: int | None = None,  # accepted for backwards compatibility; unused
    ):
        self.seed = seed
        self.fallback_active = False
        self._fallback = None
        self.state_dim, self.action_dim = feature_dims()
        if not _TORCH_AVAILABLE:
            if not allow_fallback:
                raise ConfigurationError(
                    "NeuralPolicy requires PyTorch (pip install 'ncp[torch]'); "
                    "pass allow_fallback=True to use the heuristic explicitly"
                )
            self.fallback_active = True
            self.model = None
            self.optimizer = None
            return
        if seed is not None:
            torch.manual_seed(seed)
        self.model = _Scorer(self.state_dim, self.action_dim, hidden)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.trained_steps = 0

    # -- inference ----------------------------------------------------

    def _fallback_policy(self):
        if self._fallback is None:
            from .heuristic import HeuristicPolicy

            self._fallback = HeuristicPolicy()
        return self._fallback

    def scores(self, state: WorkingState, legal: Sequence[Action], ledger: Optional[Ledger] = None) -> list[float]:
        s = torch.tensor(encode_state(state, ledger), dtype=torch.float32)
        a = torch.tensor([encode_action(act, state) for act in legal], dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            return self.model(s, a).tolist()

    def select(self, state: WorkingState, legal: list[Action], ledger: Ledger) -> Optional[Action]:
        if not legal:
            return None
        if self.fallback_active:
            return self._fallback_policy().select(state, legal, ledger)
        sc = self.scores(state, legal, ledger)
        best = max(range(len(legal)), key=lambda i: (sc[i], -i))  # ties -> earliest
        return legal[best]

    # -- training -----------------------------------------------------

    def train_step(self, batch: Sequence[Demonstration]) -> float:
        """One optimizer step of behaviour cloning on ``batch``; returns the
        mean cross-entropy loss."""
        if self.fallback_active or self.model is None:
            raise ConfigurationError("cannot train without PyTorch")
        if not batch:
            raise ValueError("train_step needs at least one Demonstration")
        self.model.train()
        self.optimizer.zero_grad()
        total = 0.0
        loss_sum = None
        for d in batch:
            s = torch.tensor(d.state_features, dtype=torch.float32)
            a = torch.tensor(d.action_features, dtype=torch.float32)
            logits = self.model(s, a)
            loss = nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([d.target]))
            loss_sum = loss if loss_sum is None else loss_sum + loss
            total += float(loss.item())
        (loss_sum / len(batch)).backward()
        self.optimizer.step()
        self.trained_steps += 1
        return total / len(batch)

    def accuracy(self, demos: Sequence[Demonstration]) -> float:
        """Fraction of demonstrations where the argmax is the target."""
        if not demos:
            return 0.0
        self.model.eval()
        hit = 0
        with torch.no_grad():
            for d in demos:
                s = torch.tensor(d.state_features, dtype=torch.float32)
                a = torch.tensor(d.action_features, dtype=torch.float32)
                if int(self.model(s, a).argmax().item()) == d.target:
                    hit += 1
        return hit / len(demos)

    def save(self, path: str) -> None:
        torch.save({"state_dict": self.model.state_dict(), "seed": self.seed}, path)

    def load(self, path: str) -> None:
        data = torch.load(path, weights_only=True)
        self.model.load_state_dict(data["state_dict"])
