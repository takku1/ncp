"""Demonstration collection and behaviour-cloning training.

Supervision comes from bounded enumerative search, never from the policy
under evaluation:

1. For each training task, synthesize one program consistent with several
   training examples (falling back to a per-input witness when no single
   program fits).  This uses the task's contract check, which is legitimate
   *training-time* supervision and is kept out of evaluation.
2. Roll the program out on each training input through the real runtime
   pieces (legal-action enumeration, executor, ledger) and record, at every
   decision point, the features of the state, the features of every legal
   action, and which one the program took -- including the final RETURN.

Training compute is reported separately from evaluation compute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence
import random
import time

from .actions import Action, Opcode, Ref
from .budget import Budget, Ledger
from .contracts import Contract
from .executor import ExecutionFault, apply_step, execute_action
from .policies.features import encode_action, encode_state
from .program import Program
from .runtime import Runtime
from .search import SearchLimits, find_witness, synthesize_from_examples


@dataclass
class TrainingTask:
    name: str
    intent: str
    contract: Contract                      # may be oracle-checked: training only
    inputs: Sequence[Any]
    reference: Optional[Callable[[Any], Any]] = None


@dataclass
class TrainingReport:
    demonstrations: int = 0
    tasks_with_program: int = 0
    tasks_without_program: list = field(default_factory=list)
    programs: dict = field(default_factory=dict)
    epochs: int = 0
    final_loss: float = 0.0
    train_accuracy: float = 0.0
    search_nodes: int = 0
    abstain_demonstrations: int = 0
    wall_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "demonstrations": self.demonstrations,
            "tasks_with_program": self.tasks_with_program,
            "tasks_without_program": self.tasks_without_program,
            "programs": self.programs,
            "epochs": self.epochs,
            "final_loss": round(self.final_loss, 4),
            "train_accuracy": round(self.train_accuracy, 4),
            "search_nodes": self.search_nodes,
            "abstain_demonstrations": self.abstain_demonstrations,
            "wall_s": round(self.wall_s, 2),
        }


def rollout_demonstrations(
    runtime: Runtime,
    program: Program,
    x: Any,
    contract: Contract,
    intent: str,
    budget: Budget,
    task: str = "",
) -> list:
    """Decision-point demonstrations for running ``program`` on ``x``.

    Returns ``[]`` if the program is not applicable to ``x``.
    """
    from .policies.neural import Demonstration

    ledger = Ledger(budget)
    state = runtime.initialize_state(x, intent, contract, ledger, "demo")
    demos = []
    steps = list(program.actions) + [Action(Opcode.RETURN, (Ref(program.return_register),))]
    for action in steps:
        ledger.charge_step()
        legal = runtime.registry.legal_actions(state, contract, ledger)
        ledger.charge_policy_call()
        view = runtime.policy_view(state)
        try:
            bound = runtime.bind(action.canonical(), legal)
        except ExecutionFault:
            return []
        target = next(i for i, a in enumerate(legal) if a.key() == bound.key())
        demos.append(
            Demonstration(
                state_features=encode_state(view, ledger),
                action_features=[encode_action(a, view) for a in legal],
                target=target,
                task=task,
            )
        )
        if bound.op is Opcode.RETURN:
            ok, _ = contract.validate_output(x, state.register_value(program.return_register))
            return demos if ok else []
        ledger.charge_guard(runtime.GUARD_COST)
        try:
            outcome = execute_action(runtime.registry, state, bound, ledger, runtime.isolation,
                                     getattr(runtime, "audit_determinism", False))
        except ExecutionFault:
            return []
        apply_step(state, bound, outcome, ledger)
    return demos


def find_task_program(
    runtime: Runtime,
    task: TrainingTask,
    limits: SearchLimits,
    n_examples: int = 4,
) -> tuple[Optional[Program], int]:
    """A program for ``task``: synthesized from several examples when a
    reference is available, else a witness on the first solvable input."""
    nodes = 0
    if task.reference is not None:
        examples = []
        for x in task.inputs:
            try:
                examples.append((x, task.reference(x)))
            except Exception:
                continue
            if len(examples) >= n_examples:
                break
        if examples:
            res = synthesize_from_examples(runtime.registry, task.contract, examples, limits)
            nodes += res.nodes_expanded
            if res.found:
                return res.program, nodes
    for x in task.inputs[:n_examples]:
        res = find_witness(runtime.registry, task.contract, x, limits)
        nodes += res.nodes_expanded
        if res.found:
            return res.program, nodes
    return None, nodes


def collect_demonstrations(
    runtime: Runtime,
    tasks: Sequence[TrainingTask],
    budget: Budget,
    limits: SearchLimits = SearchLimits(max_depth=4, max_nodes=20000),
    report: Optional[TrainingReport] = None,
) -> list:
    report = report if report is not None else TrainingReport()
    demos: list = []
    for task in tasks:
        program, nodes = find_task_program(runtime, task, limits)
        report.search_nodes += nodes
        if program is None:
            report.tasks_without_program.append(task.name)
            continue
        report.tasks_with_program += 1
        report.programs[task.name] = program.describe()
        for x in task.inputs:
            got = rollout_demonstrations(runtime, program, x, task.contract, task.intent, budget, task.name)
            if not got:
                # The task program does not fit this input: use a per-input
                # witness, or -- when search proves none exists -- teach ABSTAIN.
                w = find_witness(runtime.registry, task.contract, x, limits)
                report.search_nodes += w.nodes_expanded
                if w.found:
                    got = rollout_demonstrations(runtime, w.program, x, task.contract, task.intent,
                                                 budget, task.name)
                elif w.exhaustive_negative:
                    got = abstain_demonstration(runtime, x, task.contract, task.intent, budget, task.name)
                    report.abstain_demonstrations += len(got)
            demos.extend(got)
    report.demonstrations = len(demos)
    return demos


def abstain_demonstration(runtime: Runtime, x: Any, contract: Contract, intent: str,
                          budget: Budget, task: str = "") -> list:
    """One decision: at the initial state, the right action is ABSTAIN."""
    from .policies.neural import Demonstration

    if Opcode.ABSTAIN not in contract.allowed_ops:
        return []
    ledger = Ledger(budget)
    state = runtime.initialize_state(x, intent, contract, ledger, "demo")
    ledger.charge_step()
    legal = runtime.registry.legal_actions(state, contract, ledger)
    idx = next((i for i, a in enumerate(legal) if a.op is Opcode.ABSTAIN), None)
    if idx is None:
        return []
    view = runtime.policy_view(state)
    return [Demonstration(encode_state(view, ledger), [encode_action(a, view) for a in legal], idx, task)]


def train_behaviour_cloning(
    policy,
    demos: Sequence,
    epochs: int = 30,
    batch_size: int = 32,
    seed: int = 0,
    report: Optional[TrainingReport] = None,
) -> TrainingReport:
    """Train ``policy`` (a :class:`~ncp.policies.NeuralPolicy`) on ``demos``."""
    report = report if report is not None else TrainingReport()
    if not demos:
        raise ValueError("no demonstrations to train on")
    rng = random.Random(seed)
    order = list(demos)
    t0 = time.perf_counter()
    loss = 0.0
    for _ in range(epochs):
        rng.shuffle(order)
        losses = []
        for i in range(0, len(order), batch_size):
            losses.append(policy.train_step(order[i:i + batch_size]))
        loss = sum(losses) / len(losses)
    report.epochs += epochs
    report.final_loss = loss
    report.train_accuracy = policy.accuracy(demos)
    report.wall_s += time.perf_counter() - t0
    return report
