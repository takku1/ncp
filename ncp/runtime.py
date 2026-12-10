"""Bounded execution loop and the :class:`Runtime` engine.

Implements the state-transition semantics from the spec::

    s₀ = Init(x, c);  aₜ ~ π(· | sₜ, C, bₜ)
    sₜ₊₁ = Execute(sₜ, aₜ);  bₜ₊₁ = bₜ − Cost(aₜ)

Only the runtime mutates registers.  RETURN references an existing
value; ABSTAIN terminates explicitly.  The policy may not declare
success by itself — that decision belongs to the verifier.

The runtime depends on protocols (``Meter``, ``Verifier``) rather than
concrete policy/architecture implementations, so it does not import or
require PyTorch, a specific neural architecture, or an LLM provider.
"""

from __future__ import annotations

from typing import Any, Optional
import time
import uuid

from .actions import Action, Lit, Opcode, Ref, TERMINAL_OPCODES, Operand
from .budget import Budget, Ledger, Meter
from .contracts import Contract
from .errors import ExecutionError, NcpError, SecurityError
from .registry import Registry
from .result import Result, Status
from .state import WorkingState, ReadOnlyState
from .trace import Trace
from .verifier import ContractVerifier, Verifier


class Runtime:
    """Bounded, intent-conditioned execution engine.

    Parameters:
        registry: operator registry (capability source).
        verifier: decides whether a candidate output satisfies the
            contract.  Defaults to :class:`ContractVerifier`.
        policy: action-selection policy.  May be passed per-call instead.
    """

    # Static work-unit charges for bookkeeping operations.
    GUARD_COST = 1
    VERIFICATION_COST = 2

    def __init__(
        self,
        registry: Registry | None = None,
        verifier: Verifier | None = None,
        policy=None,
    ):
        self.registry = registry or Registry()
        self.verifier = verifier or ContractVerifier()
        self.policy = policy

    # -- public entry points ------------------------------------------

    def run(
        self,
        x: Any,
        intent: str,
        contract: Contract,
        budget: Budget | None = None,
        policy=None,
        meter: Meter | None = None,
    ) -> Result:
        """Execute ``x`` under ``intent`` within ``contract`` and ``budget``.

        Returns a :class:`Result`.  On ``SUCCESS`` the value is the
        verifier-accepted output.  No result commits if the budget is
        exhausted at any point (including during verification).
        """
        if budget is None:
            budget = Budget()
        ledger = Ledger(budget)
        trace_id = uuid.uuid4().hex
        trace = Trace(
            trace_id=trace_id,
            input_signature=_signature(x, contract.input_type),
        )

        ok, reason = contract.validate_input(x)
        if not ok:
            return Result(
                Status.INVALID_INPUT,
                reason=reason,
                costs=ledger.snapshot(),
                trace_id=trace_id,
                trace=trace,
            )

        state = self._initialize_state(x, intent, contract, ledger, trace_id)
        pol = policy or self.policy

        while ledger.can_continue():
            ledger.charge_step()
            if ledger.exceeded:
                break

            legal = self.registry.legal_actions(state, contract, ledger)
            if not legal:
                return self._terminal(
                    Status.ABSTAIN, "no legal actions", state, ledger, trace
                )

            ledger.charge_policy_call()
            try:
                action = pol.select(state, legal, ledger)
            except Exception as exc:  # pragma: no cover - defensive
                return self._terminal(
                    Status.EXECUTION_ERROR,
                    f"policy raised: {exc!r}",
                    state,
                    ledger,
                    trace,
                )

            if action is None or action.op is Opcode.ABSTAIN:
                return self._terminal(
                    Status.ABSTAIN,
                    action.reason or "policy abstained",
                    state,
                    ledger,
                    trace,
                )

            # Guard: action must be legal.  Meter the guard check.
            ledger.charge_guard(self.GUARD_COST)
            try:
                self._guard(action, legal)
            except ExecutionError as exc:
                # The policy selected an illegal action; treat as a policy
                # execution failure rather than an unhandled exception.
                return self._terminal(
                    Status.EXECUTION_ERROR,
                    f"policy selected illegal action: {exc.reason}",
                    state,
                    ledger,
                    trace,
                )

            if action.op is Opcode.RETURN:
                returned = self._handle_return(
                    action, state, contract, x, ledger, trace
                )
                if returned is None:
                    # Rejected RETURN: continue searching for other actions.
                    continue
                return returned

            # Non-terminal action: execute and store the result.
            try:
                t0 = time.perf_counter()
                result = self._execute_action(action, state, ledger)
                wall_ms = (time.perf_counter() - t0) * 1000.0
            except ExecutionError as exc:
                # Operator errors (e.g. REDUCE on empty list) are converted
                # to a terminal EXECUTION_ERROR result, not allowed to
                # propagate as unhandled exceptions.  Budget already
                # charged for the step and the operator's work cost.
                return self._terminal(
                    Status.EXECUTION_ERROR,
                    f"operator {action.op.value} failed: {exc.reason}",
                    state,
                    ledger,
                    trace,
                )
            except NcpError as exc:
                return self._terminal(
                    Status.EXECUTION_ERROR,
                    f"operator {action.op.value} failed: {exc!r}",
                    state,
                    ledger,
                    trace,
                )
            except Exception as exc:
                return self._terminal(
                    Status.EXECUTION_ERROR,
                    f"operator {action.op.value} raised: {exc!r}",
                    state,
                    ledger,
                    trace,
                )

            # Enforce "only the runtime mutates registers": the operator
            # result is appended by the runtime alone.  Detect any
            # register-count change caused by the operator (effect
            # violation) as a security error.
            register_count_before = len(state.registers)
            new_index = state.write_register(result)
            # Track which input registers have been reduced, so the policy
            # does not repeatedly reduce the same input after rejection.
            if action.op is Opcode.REDUCE and len(action.operands) >= 1:
                input_idx = action.operands[0]
                if isinstance(input_idx, Ref):
                    state.reduced_registers.add(input_idx.index)
                elif isinstance(input_idx, int):
                    state.reduced_registers.add(input_idx)
            if len(state.registers) != register_count_before + 1:
                return self._terminal(
                    Status.EXECUTION_ERROR,
                    f"operator {action.op.value} violated effect purity "
                    f"(mutated register count)",
                    state,
                    ledger,
                    trace,
                )
            ledger.track_memory(result)

            action_result = Action(action.op, action.operands, result_register=new_index)
            state.observe(action.op.value, action.operands, result, wall_ms=wall_ms)
            trace.actions.append(action_result)
            trace.add_event(
                state.step - 1, action.op.value, action.operands, result, wall_ms=wall_ms
            )

        # Loop exited without RETURN success: budget exhausted.
        return self._terminal(
            Status.BUDGET_EXCEEDED, "budget exhausted", state, ledger, trace
        )

    # -- internals -----------------------------------------------------

    def _initialize_state(
        self, x: Any, intent: str, contract: Contract, ledger: Ledger, trace_id: str
    ) -> WorkingState:
        state = WorkingState(
            input_value=x,
            input_type=contract.input_type,
            registers=[x],
            intent=intent,
            trace_id=trace_id,
            ledger=ledger,
        )
        # Expose the expected output type to the policy (read-only view).
        state.contract_output_type = contract.output_type  # type: ignore[attr-defined]
        state.registry = self.registry  # type: ignore[attr-defined]
        return state

    def _guard(self, action: Action, legal: list[Action]) -> None:
        """Runtime guard: action must be legal.

        Comparison is structural (opcode + normalized operands) so that a
        policy may pass either a bare ``str`` or a :class:`Lit` for an
        operator-reference operand.
        """

        def normalize(a: Action) -> Action:
            return Action(a.op, a.normalized_operands(), a.result_register, a.reason)

        if normalize(action) not in [normalize(a) for a in legal]:
            raise ExecutionError(f"illegal action {action.op.value} selected by policy")

    def _handle_return(
        self,
        action: Action,
        state: WorkingState,
        contract: Contract,
        x: Any,
        ledger: Ledger,
        trace: Trace,
    ) -> Result:
        operand = action.operands[0] if action.operands else None
        index = operand.index if isinstance(operand, Ref) else int(operand)
        try:
            y = state.register_value(index)
        except IndexError as exc:
            state.failed_returns.add(index if isinstance(index, int) else -1)
            return self._terminal(
                Status.EXECUTION_ERROR,
                f"RETURN operand invalid: {exc!r}",
                state,
                ledger,
                trace,
            )

        # Verify the candidate output against the contract; metered.
        ledger.charge_verification(self.VERIFICATION_COST)
        outcome = self.verifier.verify(x, y, contract)
        if not outcome.accepted:
            # Invalid candidate: record rejection and continue searching.
            # The register index is added to failed_returns so the policy
            # will not try RETURN on it again.
            state.failed_returns.add(index)
            state.rejected.append(action)
            state.observe("RETURN", action.operands, y, error=outcome.reason)
            trace.add_event(state.step - 1, "RETURN", action.operands, y, error=outcome.reason)
            # If verification exhausted the budget, terminate.
            if not ledger.can_continue():
                return self._terminal(
                    Status.BUDGET_EXCEEDED,
                    "budget exhausted during verification",
                    state,
                    ledger,
                    trace,
                )
            # Signal the caller to continue the execution loop.
            return None

        state.observe("RETURN", action.operands, y)
        trace.add_event(state.step - 1, "RETURN", action.operands, y)
        trace.final_value = y
        trace.accepted = True
        return self._terminal(
            Status.SUCCESS,
            outcome.reason,
            state,
            ledger,
            trace,
            value=y,
        )

    def _execute_action(self, action: Action, state: WorkingState, ledger: Ledger) -> Any:
        operator = self._select_operator(action, state)
        # Operators receive a read-only view of state.
        resolved = [_resolve_operand(state, o) for o in action.operands]
        if operator.impl is None:
            raise ExecutionError(f"no implementation for {action.op.value}")
        # Meter the operator's declared cost bound.
        ledger.charge_work(operator.cost_bound)
        return operator.impl(ReadOnlyState(state), *resolved)

    def _select_operator(self, action: Action, state: WorkingState):
        candidates = self.registry.operators_for(action.op)
        if not candidates:
            raise ExecutionError(f"no registered operator for {action.op.value}")
        # FILTER/MAP/REDUCE resolve their predicate/transform/reducer by id
        # inside their own implementation; here we return the structural op.
        return candidates[0]

    def _terminal(
        self,
        status: Status,
        reason: str,
        state: WorkingState,
        ledger: Ledger,
        trace: Trace,
        value: Any = None,
    ) -> Result:
        return Result(
            status=status,
            value=value,
            reason=reason,
            costs=ledger.snapshot(),
            trace_id=trace.trace_id,
            trace=trace,
        )


def _signature(x: Any, input_type: Any) -> str:
    """Normalized input-shape key used for the adaptive trace cache.

    Two inputs with the same shape share cached strategies.  Deliberately
    excludes input *values* so traces generalize across same-shaped inputs.
    """
    from .contracts import get_args, get_origin

    parts = [str(input_type)]
    origin = get_origin(input_type)
    if origin is list and isinstance(x, list):
        parts.append(f"len={len(x)}")
        args = get_args(input_type)
        if args:
            elem_types = {type(v).__name__ for v in x}
            parts.append(f"elem={','.join(sorted(elem_types))}")
    elif isinstance(x, (int, float, bool, str)):
        parts.append(f"type={type(x).__name__}")
    return "|".join(parts)


def _resolve_operand(state: WorkingState, operand: Operand) -> Any:
    if isinstance(operand, Ref):
        return state.register_value(operand.index)
    if isinstance(operand, Lit):
        return operand.value
    if isinstance(operand, int):
        return state.register_value(operand)
    return operand
