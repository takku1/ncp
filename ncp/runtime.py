"""Bounded execution loop and the :class:`Runtime` engine.

Implements the state-transition semantics from the spec::

    s0 = Init(x, c);  a_t ~ pi(. | s_t, C, b_t)
    s_{t+1} = Execute(s_t, a_t);  b_{t+1} = b_t - Cost(a_t)

Invariants enforced here:

* Only the runtime mutates registers (via :func:`ncp.executor.apply_step`).
* The policy sees an independent fork of the state and a read-only operator
  lookup -- never the live state, the contract's check, or the verifier.
* The action that runs is exactly a legal action, including its ``op_id``.
* **No value commits once any budget limit is exceeded** -- checked after
  the verification charge on every RETURN (``Ledger.commit_allowed``).

The runtime depends on protocols (``Meter``, ``Verifier``) rather than on a
policy implementation, so it never imports PyTorch or an LLM provider.
"""

from __future__ import annotations

from typing import Any, Optional
import copy
import uuid

from .actions import Action, Lit, Opcode, Ref
from .budget import Budget, Ledger, LedgerReading
from .contracts import Contract
from .executor import ExecutionFault, apply_step, execute_action
from .registry import Registry
from .result import Provenance, Result, Status
from .state import IsolationMode, OperatorLookup, WorkingState
from .trace import Trace
from .verifier import ContractVerifier, Verifier, guarded_verify

_FAULT_STATUS = {
    "budget": Status.BUDGET_EXCEEDED,
    "operator": Status.EXECUTION_ERROR,
    "illegal": Status.EXECUTION_ERROR,
    "security": Status.SECURITY_VIOLATION,
}


class Runtime:
    """Bounded, intent-conditioned execution engine.

    Parameters:
        registry: operator registry (capability source).
        verifier: decides whether a candidate output satisfies the
            contract.  Defaults to :class:`ContractVerifier`.
        policy: action-selection policy.  May be passed per call instead.
        isolation: default operator isolation mode.
    """

    GUARD_COST = 1
    VERIFICATION_COST = 2

    def __init__(
        self,
        registry: Registry | None = None,
        verifier: Verifier | None = None,
        policy=None,
        isolation: IsolationMode = IsolationMode.TRUSTED,
        audit_determinism: bool = False,
    ):
        self.audit_determinism = audit_determinism
        self.registry = registry or Registry()
        self.verifier = verifier or ContractVerifier()
        self.policy = policy
        self.isolation = isolation

    # -- public entry point -------------------------------------------

    def run(
        self,
        x: Any,
        intent: str,
        contract: Contract,
        budget: Budget | None = None,
        policy=None,
        meter: Ledger | None = None,
        verifier: Verifier | None = None,
        isolation: IsolationMode | None = None,
    ) -> Result:
        """Execute ``x`` under ``intent`` within ``contract`` and ``budget``.

        If ``meter`` is given it is charged directly (so a caller can make
        several attempts share one budget, e.g. replay then fallback); its
        own limits apply and ``budget`` is ignored.
        """
        ledger = meter if meter is not None else Ledger(budget or Budget())
        ver = verifier or self.verifier
        mode = isolation or self.isolation
        trace_id = uuid.uuid4().hex
        trace = Trace(
            trace_id=trace_id,
            input_signature=signature(x, contract.input_type),
            binding=self.binding(contract, intent),
        )

        ok, reason = contract.validate_input(x)
        if not ok:
            return self._terminal(Status.INVALID_INPUT, reason, ledger, trace, provenance=Provenance.NONE)

        pol = policy or self.policy

        state = self.initialize_state(x, intent, contract, ledger, trace_id)

        while True:
            if not ledger.can_continue():
                return self._terminal(Status.BUDGET_EXCEEDED, "budget exhausted", ledger, trace, state)
            ledger.charge_step()

            legal = self.registry.legal_actions(state, contract, ledger)
            if not legal:
                return self._terminal(Status.ABSTAIN, "no legal actions", ledger, trace, state)
            if pol is None:
                return self._terminal(Status.EXECUTION_ERROR, "no policy configured", ledger, trace, state)

            ledger.charge_policy_call()
            if ledger.over_limit():
                return self._terminal(Status.BUDGET_EXCEEDED, "budget exhausted", ledger, trace, state)
            try:
                decision = pol.select(self.policy_view(state), list(legal), LedgerReading.of(ledger))
            except Exception as exc:
                return self._terminal(
                    Status.EXECUTION_ERROR, f"policy raised: {exc!r}", ledger, trace, state
                )
            try:
                action = canonical_decision(decision)
            except ExecutionFault as exc:
                return self._terminal(
                    Status.EXECUTION_ERROR, f"policy returned an invalid decision: {exc.reason}",
                    ledger, trace, state,
                )

            if action is None or action.op is Opcode.ABSTAIN:
                why = (action.reason if action is not None else None) or "policy abstained"
                return self._terminal(Status.ABSTAIN, why, ledger, trace, state)

            ledger.charge_guard(self.GUARD_COST)
            try:
                action = self.bind(action, legal)
            except ExecutionFault as exc:
                return self._terminal(
                    Status.EXECUTION_ERROR,
                    f"policy selected illegal action: {exc.reason}",
                    ledger,
                    trace,
                    state,
                )
            if ledger.over_limit():
                return self._terminal(Status.BUDGET_EXCEEDED, "budget exhausted", ledger, trace, state)

            if action.op is Opcode.RETURN:
                result = self._handle_return(action, state, contract, x, ledger, trace, ver)
                if result is None:
                    continue
                return result

            try:
                outcome = execute_action(self.registry, state, action, ledger, mode,
                                         self.audit_determinism)
            except ExecutionFault as exc:
                return self._terminal(
                    _FAULT_STATUS[exc.kind],
                    f"operator {action.op.value} failed: {exc.reason}",
                    ledger,
                    trace,
                    state,
                )
            recorded = apply_step(state, action, outcome, ledger)
            trace.actions.append(recorded)
            trace.add_event(
                state.step - 1, action.op.value, recorded.operands, outcome.value,
                wall_ms=outcome.wall_ms, op_id=outcome.op_id,
            )

    # -- reusable pieces (also used by replay and search) --------------

    def binding(self, contract: Contract, intent: str) -> dict:
        return {
            "contract": contract.fingerprint(),
            "registry": self.registry.fingerprint(),
            "intent": intent,
        }

    def initialize_state(
        self, x: Any, intent: str, contract: Contract, ledger: Ledger | None, trace_id: str
    ) -> WorkingState:
        """``s0 = Init(x, c)``.  The input is deep-copied so nothing NCP does
        can mutate an object the caller still holds."""
        x_own = copy.deepcopy(x)
        return WorkingState(
            input_value=x_own,
            input_type=contract.input_type,
            registers=[x_own],
            intent=intent,
            trace_id=trace_id,
            ledger=ledger,
            contract_output_type=contract.output_type,
            registry=self.registry,
        )

    @staticmethod
    def policy_view(state: WorkingState) -> WorkingState:
        """What a policy may see: an independent deep copy with a read-only
        operator lookup.  Register *values* are copied too, so a policy that
        mutates a list it was shown cannot corrupt the live registers."""
        view = state.fork()
        view.registers = copy.deepcopy(view.registers)
        view.input_value = view.registers[0] if view.registers else copy.deepcopy(state.input_value)
        view.registry = OperatorLookup(state.registry) if state.registry is not None else None
        return view

    @staticmethod
    def bind(action: Action, legal: list[Action]) -> Action:
        """Runtime guard.  Returns the legal action the policy selected.

        Matching is structural.  An action naming ``op_id`` must equal a
        legal action exactly; one omitting it must match exactly one legal
        action by opcode + operands (otherwise it is ambiguous).
        """
        if action.op_id is not None:
            key = action.key()
            for a in legal:
                if a.key() == key:
                    return a
            raise ExecutionFault("illegal", f"illegal action {action.op.value} ({action.op_id})")
        loose = action.loose_key()
        matches = [a for a in legal if a.loose_key() == loose]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ExecutionFault("illegal", f"illegal action {action.op.value} selected by policy")
        raise ExecutionFault(
            "illegal",
            f"ambiguous action {action.op.value}: {len(matches)} operators match; name op_id",
        )

    # -- internals -----------------------------------------------------

    def _handle_return(
        self,
        action: Action,
        state: WorkingState,
        contract: Contract,
        x: Any,
        ledger: Ledger,
        trace: Trace,
        verifier: Verifier,
    ) -> Optional[Result]:
        operand = action.normalized_operands()[0] if action.operands else None
        if not isinstance(operand, Ref):
            return self._terminal(Status.EXECUTION_ERROR, "RETURN needs a register", ledger, trace, state)
        index = operand.index
        try:
            y = state.register_value(index)
        except IndexError as exc:
            return self._terminal(
                Status.EXECUTION_ERROR, f"RETURN operand invalid: {exc}", ledger, trace, state
            )

        ledger.charge_verification(self.VERIFICATION_COST)
        if not ledger.commit_allowed():
            return self._terminal(
                Status.BUDGET_EXCEEDED, "budget exhausted during verification", ledger, trace, state
            )
        outcome = guarded_verify(verifier, x, y, contract)
        if not outcome.accepted:
            state.failed_returns.add(index)
            state.rejected.append(action)
            state.observe("RETURN", action.operands, y, error=outcome.reason)
            trace.add_event(state.step - 1, "RETURN", action.operands, y, error=outcome.reason)
            return None

        # Commit gate: re-checked after verification (wall time can elapse
        # inside a costly check).
        if not ledger.commit_allowed():
            return self._terminal(
                Status.BUDGET_EXCEEDED, "budget exceeded before commit", ledger, trace, state
            )
        state.observe("RETURN", action.operands, y)
        trace.add_event(state.step - 1, "RETURN", action.operands, y)
        trace.final_value = y
        trace.accepted = True
        trace.return_register = index
        return self._terminal(
            Status.SUCCESS, outcome.reason, ledger, trace, state,
            value=y, validation_level=outcome.validation_level,
        )

    def _terminal(
        self,
        status: Status,
        reason: str,
        ledger: Ledger,
        trace: Trace,
        state: WorkingState | None = None,
        value: Any = None,
        validation_level: str = "sound",
        provenance: Provenance = Provenance.POLICY,
    ) -> Result:
        diagnostics = {}
        if state is not None:
            diagnostics["rejected_returns"] = len(state.rejected)
            diagnostics["registers"] = len(state.registers)
        return Result(
            status=status,
            value=value if status is Status.SUCCESS else None,
            validation_level=validation_level,
            reason=reason,
            costs=ledger.snapshot(),
            trace_id=trace.trace_id,
            trace=trace,
            provenance=provenance,
            diagnostics=diagnostics,
        )


_OPERAND_SCALARS = (str, int)


def canonical_decision(decision: Any) -> Optional[Action]:
    """Rebuild a policy's decision from plain data.

    The controller is untrusted, so its return value is never used as-is: an
    Action subclass, a duck-typed impostor or an object with hostile
    ``__eq__``/``key`` methods is reduced to a fresh :class:`Action` built
    only from an :class:`Opcode`, ``Ref``/``Lit``/``str``/``int`` operands
    and an optional ``str`` op_id -- or rejected.
    """
    if decision is None:
        return None
    if not isinstance(decision, Action):
        raise ExecutionFault("illegal", f"decision is {type(decision).__name__}, not an Action")
    try:
        op = object.__getattribute__(decision, "op")
        operands = object.__getattribute__(decision, "operands")
        op_id = object.__getattribute__(decision, "op_id")
        reason = object.__getattribute__(decision, "reason")
    except AttributeError as exc:
        raise ExecutionFault("illegal", f"malformed decision: {exc}") from exc
    if type(op) is not Opcode:
        raise ExecutionFault("illegal", "decision opcode is not an Opcode")
    if op_id is not None and type(op_id) is not str:
        raise ExecutionFault("illegal", "decision op_id must be a str")
    if type(operands) is not tuple or len(operands) > 8:
        raise ExecutionFault("illegal", "decision operands must be a short tuple")
    clean = []
    for o in operands:
        if type(o) is Ref and type(o.index) is int:
            clean.append(Ref(o.index))
        elif type(o) is Lit and type(o.value) in _OPERAND_SCALARS:
            clean.append(Lit(o.value))
        elif type(o) in _OPERAND_SCALARS:
            clean.append(o)
        else:
            raise ExecutionFault("illegal", f"operand of type {type(o).__name__} not allowed")
    reason = reason if type(reason) is str else None
    return Action(op, tuple(clean), None, reason, op_id)


def signature(x: Any, input_type: Any) -> str:
    """Normalized input-shape key used to bucket the adaptive trace cache.

    Deliberately excludes input *values* so traces can generalize across
    same-shaped inputs.  Replay never trusts the bucket: every replayed step
    is re-checked for legality and the result is re-verified.
    """
    from typing import get_args, get_origin

    parts = [str(input_type)]
    origin = get_origin(input_type)
    if origin is list and isinstance(x, list):
        parts.append("empty" if not x else "nonempty")
        if get_args(input_type):
            parts.append("elem=" + ",".join(sorted({type(v).__name__ for v in x})))
    elif isinstance(x, (int, float, bool, str)):
        parts.append(f"type={type(x).__name__}")
    return "|".join(parts)


# Back-compat alias (pre-0.3.1 private name).
_signature = signature
