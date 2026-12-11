"""Public API: the callable neural operation primitive.

``NeuralOp`` is the user-facing handle::

    output = neural_operation(input)

``__call__`` returns the accepted value or raises a typed
:class:`~ncp.errors.NcpError`.  ``try_call`` always returns a
:class:`~ncp.result.Result`.

Adaptive trace reuse
--------------------
Successful traces are cached under a key binding the input-shape bucket to
the contract fingerprint, registry fingerprint and intent.  On a later call
the cached trace is **replayed under guard**:

1. the trace's binding must equal the current one (else it is evicted);
2. every replayed step must be a legal action in the replay state -- same
   ``op_id``, operands, preconditions and affordability -- and is executed
   through the same executor as the policy loop (same cost, same isolation);
3. the register the original RETURN named is verified against the contract;
4. the commit gate applies: no SUCCESS once any limit is exceeded.

A failed replay is charged to the same ledger, evicts the trace, and falls
back to the policy loop with whatever budget remains.
"""

from __future__ import annotations

from typing import Any, Optional

from .budget import Budget, Ledger
from .contracts import Contract
from .errors import (
    AbstainError,
    BudgetExceededError,
    ExecutionError,
    InvalidInputError,
    NcpError,
    SecurityError,
)
from .program import Program, run_program
from .result import Provenance, Result, Status
from .runtime import Runtime, signature
from .trace import Trace
from .verifier import Verifier

_EXC = {
    Status.INVALID_INPUT: InvalidInputError,
    Status.ABSTAIN: AbstainError,
    Status.BUDGET_EXCEEDED: BudgetExceededError,
    Status.EXECUTION_ERROR: ExecutionError,
    Status.SECURITY_VIOLATION: SecurityError,
}


class NeuralOp:
    """Callable, intent-conditioned execution primitive.

    Parameters:
        runtime: the bounded execution engine.
        intent: what must be accomplished (also conditions the policy).
        contract: authoritative computational contract.
        budget: resource limits for one call (replay + fallback share it).
        policy: action-selection policy (defaults to ``runtime.policy``).
        verifier: acceptance check (defaults to ``runtime.verifier``); used
            by both the policy loop and replay.
        adaptive_cache_size: max cached traces per bucket.
        adaptive: disable to always run the policy loop (useful when
            measuring the policy alone).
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
        adaptive: bool = True,
    ):
        self.runtime = runtime
        self.intent = intent
        self.contract = contract
        self.budget = budget or Budget()
        self.policy = policy
        self.verifier = verifier or runtime.verifier
        self.adaptive = adaptive
        self._trace_cache: dict[str, list[Trace]] = {}
        self._cache_size = adaptive_cache_size
        self._call_count = 0
        self.cache_stats = {"hits": 0, "replay_success": 0, "replay_failure": 0, "evicted_stale": 0}

    def __call__(self, x: Any) -> Any:
        result = self.try_call(x)
        if result.ok:
            return result.value
        exc_cls = _EXC.get(result.status, NcpError)
        raise exc_cls(str(result.reason), reason=result.reason, trace_id=result.trace_id, costs=result.costs)

    def try_call(self, x: Any) -> Result:
        """Execute ``x`` and always return a :class:`Result` (never raises)."""
        self._call_count += 1
        ledger = Ledger(self.budget)

        ok, reason = self.contract.validate_input(x)
        if not ok:
            return Result(
                Status.INVALID_INPUT, reason=reason, costs=ledger.snapshot(),
                trace_id="invalid-input", provenance=Provenance.NONE,
            )

        sig = signature(x, self.contract.input_type)
        replay_diag: dict = {}
        if self.adaptive:
            cached = self._select_cached_trace(sig)
            if cached is not None:
                self.cache_stats["hits"] += 1
                replay_diag["replay_attempted"] = True
                result = self._replay_trace(cached, x, ledger)
                if result.ok:
                    self.cache_stats["replay_success"] += 1
                    return result
                self.cache_stats["replay_failure"] += 1
                replay_diag["replay_failure"] = result.reason
                self._evict(sig, cached)
                if result.status in (Status.BUDGET_EXCEEDED, Status.SECURITY_VIOLATION):
                    result.diagnostics.update(replay_diag)
                    return result

        result = self.runtime.run(
            x, self.intent, self.contract, policy=self.policy, meter=ledger, verifier=self.verifier
        )
        result.diagnostics.update(replay_diag)
        if result.ok and result.trace is not None and self.adaptive:
            self._cache_trace(sig, result.trace)
        return result

    # -- adaptive trace cache -----------------------------------------

    def _binding(self) -> dict:
        return self.runtime.binding(self.contract, self.intent)

    def _cache_key(self, sig: str) -> str:
        b = self._binding()
        return f"{sig}|contract={b['contract']}|registry={b['registry']}|intent={b['intent']}"

    def _select_cached_trace(self, sig: str) -> Optional[Trace]:
        bucket = self._trace_cache.get(self._cache_key(sig))
        if not bucket:
            return None
        return bucket[-1]  # most recently cached

    def _cache_trace(self, sig: str, trace: Trace) -> None:
        bucket = self._trace_cache.setdefault(self._cache_key(sig), [])
        if any(t.program() == trace.program() for t in bucket):
            return
        if len(bucket) >= self._cache_size:
            bucket.pop(0)
        bucket.append(trace)

    def _evict(self, sig: str, trace: Trace) -> None:
        bucket = self._trace_cache.get(self._cache_key(sig), [])
        if trace in bucket:
            bucket.remove(trace)

    def clear_cache(self) -> None:
        self._trace_cache.clear()

    def _replay_trace(self, trace: Trace, x: Any, ledger: Ledger) -> Result:
        """Replay ``trace`` on ``x`` under guard (see module docstring)."""
        if trace.binding != self._binding():
            self.cache_stats["evicted_stale"] += 1
            return Result(Status.EXECUTION_ERROR, reason="stale trace: binding changed",
                          costs=ledger.snapshot(), trace_id=trace.trace_id,
                          provenance=Provenance.REPLAY)
        try:
            program = Program.from_trace(trace)
        except ValueError as exc:
            return Result(Status.EXECUTION_ERROR, reason=str(exc), costs=ledger.snapshot(),
                          trace_id=trace.trace_id, provenance=Provenance.REPLAY)
        result = run_program(
            self.runtime, program, x, self.contract, intent=self.intent, ledger=ledger,
            verifier=self.verifier, trace_id=trace.trace_id,
        )
        if result.ok:
            result.reason = "replayed trace accepted"
            result.diagnostics["replay_attempted"] = True
        return result

    @property
    def call_count(self) -> int:
        return self._call_count
