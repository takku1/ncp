"""Straight-line programs: a fixed action sequence plus a returned register.

A successful trace *is* a program.  :func:`run_program` executes one on a
(possibly new) input under the same guards as the policy loop -- legality
of every step, exact operator identity, the shared cost model, isolation,
re-verification of the returned value and the commit gate.  It is used for
cached-trace replay, for checking synthesized programs on held-out inputs
and for pricing search witnesses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .actions import Action, Opcode, Ref
from .budget import Budget, Ledger
from .contracts import Contract
from .executor import ExecutionFault, apply_step, execute_action
from .result import Provenance, Result, Status
from .trace import Trace
from .verifier import ContractVerifier, Verifier, guarded_verify

_FAULT_STATUS = {"budget": Status.BUDGET_EXCEEDED, "security": Status.SECURITY_VIOLATION}


@dataclass(frozen=True)
class Program:
    actions: tuple
    return_register: int
    metadata: dict = field(default_factory=dict, compare=False, hash=False)

    @classmethod
    def from_trace(cls, trace: Trace) -> "Program":
        if trace.return_register is None:
            raise ValueError("trace has no accepted RETURN")
        return cls(tuple(a.canonical() for a in trace.actions), trace.return_register)

    def __len__(self) -> int:
        return len(self.actions) + 1

    def describe(self) -> str:
        parts = []
        for i, a in enumerate(self.actions, start=1):
            ops = ", ".join(_fmt(o) for o in a.normalized_operands())
            parts.append(f"r{i} = {a.op_id or a.op.value}({ops})")
        parts.append(f"return r{self.return_register}")
        return "; ".join(parts)


def _fmt(o: Any) -> str:
    if isinstance(o, Ref):
        return f"r{o.index}"
    return repr(getattr(o, "value", o))


def run_program(
    runtime,
    program: Program,
    x: Any,
    contract: Contract,
    intent: str = "",
    ledger: Optional[Ledger] = None,
    budget: Optional[Budget] = None,
    verifier: Optional[Verifier] = None,
    trace_id: str = "program",
    verify: bool = True,
) -> Result:
    """Execute ``program`` on ``x`` under guard and return a :class:`Result`.

    With ``verify=False`` the returned register is committed after a type
    check only (used when the caller -- e.g. an evaluator -- judges
    correctness itself, so no oracle feedback is consumed).
    """
    led = ledger if ledger is not None else Ledger(budget or Budget())
    ver = verifier or ContractVerifier()

    def fail(status: Status, reason: str) -> Result:
        return Result(status, reason=reason, costs=led.snapshot(), trace_id=trace_id,
                      provenance=Provenance.REPLAY)

    ok, reason = contract.validate_input(x)
    if not ok:
        return Result(Status.INVALID_INPUT, reason=reason, costs=led.snapshot(),
                      trace_id=trace_id, provenance=Provenance.NONE)

    state = runtime.initialize_state(x, intent, contract, led, trace_id)
    trace = Trace(trace_id=trace_id, input_signature="program",
                  binding=runtime.binding(contract, intent))
    for action in program.actions:
        if not led.can_continue():
            return fail(Status.BUDGET_EXCEEDED, "budget exhausted during program execution")
        led.charge_step()
        led.charge_guard(runtime.GUARD_COST)
        legal = runtime.registry.legal_actions(state, contract, led)
        try:
            bound = runtime.bind(action.canonical(), legal)
            outcome = execute_action(runtime.registry, state, bound, led, runtime.isolation,
                                     getattr(runtime, "audit_determinism", False))
        except ExecutionFault as exc:
            return fail(_FAULT_STATUS.get(exc.kind, Status.EXECUTION_ERROR),
                        f"program step not applicable: {exc.reason}")
        recorded = apply_step(state, bound, outcome, led)
        trace.actions.append(recorded)
        trace.add_event(state.step - 1, bound.op.value, recorded.operands, outcome.value,
                        wall_ms=outcome.wall_ms, op_id=outcome.op_id)

    if led.over_limit():
        return fail(Status.BUDGET_EXCEEDED, "budget exceeded during program execution")
    if Opcode.RETURN not in contract.allowed_ops:
        return fail(Status.EXECUTION_ERROR, "RETURN not allowed by contract")
    if program.return_register in state.failed_returns:
        return fail(Status.EXECUTION_ERROR, "return register banned")
    try:
        final = state.register_value(program.return_register)
    except IndexError:
        return fail(Status.EXECUTION_ERROR, "return register out of range")

    if verify:
        led.charge_verification(runtime.VERIFICATION_COST)
        if not led.commit_allowed():
            return fail(Status.BUDGET_EXCEEDED, "budget exhausted during verification")
        outcome = guarded_verify(ver, x, final, contract)
        if not outcome.accepted:
            return fail(Status.EXECUTION_ERROR, f"program output rejected: {outcome.reason}")
        level = outcome.validation_level
    else:
        from .contracts import validate_type

        if not validate_type(final, contract.output_type):
            return fail(Status.EXECUTION_ERROR, "program output has the wrong type")
        level = "unverified"
    if not led.commit_allowed():
        return fail(Status.BUDGET_EXCEEDED, "budget exceeded before commit")

    trace.final_value = final
    trace.accepted = True
    trace.return_register = program.return_register
    trace.add_event(state.step, "RETURN", (Ref(program.return_register),), final)
    return Result(Status.SUCCESS, value=final, validation_level=level,
                  reason="program accepted", costs=led.snapshot(), trace_id=trace_id,
                  trace=trace, provenance=Provenance.REPLAY)
