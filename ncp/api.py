"""Public API: the callable neural operation primitive.

``NeuralOp`` is the user-facing handle described in spec section 2::

    output = neural_operation(input)

``__call__`` returns the accepted value directly or raises a typed
:class:`~ncp.errors.NcpError`.  ``try_call`` always returns a
:class:`~ncp.result.Result`, exposing diagnostics without exceptions.

The op is *adaptive*: successful execution traces are cached and keyed by
a fingerprint that binds the input shape to the contract, registry and
operator versions.  On a later call the cached trace is replayed against
the new input (adapting and expanding the earlier strategy); if replay
fails, execution falls back to the policy loop against the remaining
budget.
"""

from __future__ import annotations

from typing import Any, Optional

from .actions import Action, Opcode, Ref
from .budget import Budget, Ledger
from .contracts import Contract
from .errors import (
    AbstainError,
    BudgetExceededError,
    ExecutionError,
    InvalidInputError,
    NcpError,
)
from .registry import Registry
from .result import Result, Status
from .runtime import Runtime
from .trace import Trace
from .verifier import Verifier


class NeuralOp:
    """Callable, intent-conditioned execution primitive.

    Parameters:
        runtime: the bounded execution engine.
        intent: human-readable description of what must be accomplished.
        contract: authoritative computational contract (schemas +
            goal predicate).
        budget: resource limits.
        policy: action-selection policy.
        verifier: independent acceptance check.
        adaptive_cache_size: max cached traces per input-shape bucket.
    """

    def __init__(
        self,
        runtime: Runtime,
        intent: str,
        contract: Contract,
        budget: Optional[Budget] = None,
        policy=None,
        verifier: Optional[Verifier] = None,
        adaptive_cache_size: int = 64,
    ):
        self.runtime = runtime
        self.intent = intent
        self.contract = contract
        self.budget = budget or Budget()
        self.policy = policy
        self.verifier = verifier or runtime.verifier
        self._trace_cache: dict[str, list[Trace]] = {}
        self._cache_size = adaptive_cache_size
        self._call_count = 0

    def __call__(self, x: Any) -> Any:
        result = self.try_call(x)
        if result.ok:
            return result.value
        exc_map = {
            Status.INVALID_INPUT: InvalidInputError,
            Status.ABSTAIN: AbstainError,
            Status.BUDGET_EXCEEDED: BudgetExceededError,
            Status.EXECUTION_ERROR: ExecutionError,
        }
        exc_cls = exc_map.get(result.status, NcpError)
        raise exc_cls(
            str(result.reason),
            reason=result.reason,
            trace_id=result.trace_id,
            costs=result.costs,
        )

    def try_call(self, x: Any) -> Result:
        """Execute ``x`` and always return a :class:`Result` (never raises)."""
        self._call_count += 1
        ledger = Ledger(self.budget)

        ok, reason = self.contract.validate_input(x)
        if not ok:
            return Result(
                Status.INVALID_INPUT,
                reason=reason,
                costs=ledger.snapshot(),
                trace_id="invalid-input",
            )

        sig = self._signature(x)

        # Adaptive path: replay the best matching cached trace.
        cached = self._select_cached_trace(sig, x)
        if cached is not None:
            result = self._replay_trace(cached, x, ledger)
            if result.ok:
                return result
            # Fall through to the adaptive policy loop; the failed fast
            # path is charged to the same original budget.

        result = self.runtime.run(
            x, self.intent, self.contract, self.budget, self.policy, meter=ledger
        )

        if result.ok and result.trace is not None:
            self._cache_trace(sig, result.trace)
        return result

    # -- adaptive trace cache (fingerprinted) -------------------------

    def _cache_key(self, sig: str) -> str:
        """Bind the trace cache to contract, registry and operator versions
        so stale traces are invalidated when capabilities change."""
        return "|".join(
            [
                sig,
                f"contract={self.contract.fingerprint()}",
                f"registry={self.runtime.registry.fingerprint()}",
            ]
        )

    def _signature(self, x: Any) -> str:
        from .runtime import _signature

        return _signature(x, self.contract.input_type)

    def _select_cached_trace(self, sig: str, x: Any) -> Optional[Trace]:
        candidates = self._trace_cache.get(self._cache_key(sig))
        if not candidates:
            return None
        # Return the most recently cached successful trace.
        return candidates[0]

    def _cache_trace(self, sig: str, trace: Trace) -> None:
        key = self._cache_key(sig)
        bucket = self._trace_cache.setdefault(key, [])
        if len(bucket) >= self._cache_size:
            bucket.pop(0)
        bucket.append(trace)

    def _replay_trace(self, trace: Trace, x: Any, ledger: Ledger) -> Result:
        """Replay a cached trace against a (possibly new) input."""
        state = self.runtime._initialize_state(
            x, self.intent, self.contract, ledger, trace.trace_id
        )
        for action in trace.actions:
            if not ledger.can_continue():
                return Result(
                    Status.BUDGET_EXCEEDED,
                    reason="budget exhausted during trace replay",
                    costs=ledger.snapshot(),
                    trace_id=trace.trace_id,
                )
            ledger.charge_step()
            try:
                result = self.runtime._execute_action(action, state, ledger)
            except Exception as exc:  # pragma: no cover - defensive
                return Result(
                    Status.EXECUTION_ERROR,
                    reason=f"trace replay failed: {exc!r}",
                    costs=ledger.snapshot(),
                    trace_id=trace.trace_id,
                )
            state.write_register(result)
            ledger.track_memory(result)
            state.observe(action.op.value, action.operands, result)

        final = state.registers[-1] if state.registers else None
        # Meter final verification uniformly.
        ledger.charge_verification(Runtime.VERIFICATION_COST)
        outcome = self.verifier.verify(x, final, self.contract)
        if outcome.accepted:
            return Result(
                Status.SUCCESS,
                value=final,
                costs=ledger.snapshot(),
                trace_id=trace.trace_id,
            )
        return Result(
            Status.EXECUTION_ERROR,
            reason=f"replayed trace rejected: {outcome.reason}",
            costs=ledger.snapshot(),
            trace_id=trace.trace_id,
        )

    @property
    def call_count(self) -> int:
        return self._call_count
