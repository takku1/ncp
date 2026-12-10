"""Policy interface :contentReference[oaicite:0]{index=0}."""

from __future__ import annotations

from typing import Any, Optional

from ..actions import Action
from ..budget import Ledger
from ..state import WorkingState


class Policy:
    """Scores legal typed actions given encoded intent, state and budget.

    ``select`` returns the action to execute next, or ``None`` / an
    ``ABSTAIN`` action to terminate without a value.
    """

    def select(
        self, state: WorkingState, legal: list[Action], ledger: Ledger
    ) -> Optional[Action]:
        raise NotImplementedError
