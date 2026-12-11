"""Intent-conditioned features and behaviour-cloning training."""

import random

import pytest

from ncp import Budget, Runtime
from ncp.actions import Action, Opcode, Ref
from ncp.policies.features import encode_action, encode_intent, encode_state
from ncp.state import WorkingState

from .helpers import make_registry, sum_positive_contract

torch = pytest.importorskip("torch")


def test_intent_changes_state_features():
    s1 = WorkingState(input_value=[1, -2], input_type=list[int], intent="sum strictly positive integers")
    s2 = WorkingState(input_value=[1, -2], input_type=list[int], intent="count strictly positive integers")
    assert encode_state(s1) != encode_state(s2)
    assert encode_intent("abc") == encode_intent("abc")  # stable hashing


def test_operator_identity_changes_action_features():
    s = WorkingState(input_value=[1, -2], input_type=list[int])
    a = Action(Opcode.FILTER, (Ref(0), "lists.positive"), op_id="lists.filter")
    b = Action(Opcode.FILTER, (Ref(0), "lists.even"), op_id="lists.filter")
    c = Action(Opcode.FILTER, (Ref(0), "lists.positive"), op_id="alt.filter")
    assert encode_action(a, s) != encode_action(b, s) != encode_action(c, s)


def test_behaviour_cloning_learns_demonstrations():
    from ncp.policies import NeuralPolicy
    from ncp.training import TrainingTask, collect_demonstrations, train_behaviour_cloning

    rt = Runtime(registry=make_registry())
    rng = random.Random(0)
    inputs = [[rng.randint(-5, 5) for _ in range(rng.randint(1, 5))] for _ in range(12)]

    def ref(x):
        return sum(v for v in x if v > 0)

    task = TrainingTask("sum_positive", "sum strictly positive integers", sum_positive_contract(), inputs, ref)
    budget = Budget(steps=16, work_units=5000)
    demos = collect_demonstrations(rt, [task], budget)
    assert len(demos) >= 12
    policy = NeuralPolicy(seed=0)
    before = policy.accuracy(demos)
    report = train_behaviour_cloning(policy, demos, epochs=25, batch_size=16)
    assert report.train_accuracy >= max(before, 0.9)
    # the trained policy now solves an unseen input through the real runtime
    res = rt.run([4, -1, 6, 0], "sum strictly positive integers", sum_positive_contract(),
                 budget=budget, policy=policy)
    assert res.ok and res.value == 10
