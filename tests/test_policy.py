"""Tests for the policies (spec section 04 / M1)."""

import pytest

from ncp.actions import Action, Opcode, Ref, Lit
from ncp.budget import Budget, Ledger
from ncp.contracts import Contract
from ncp.policies import HeuristicPolicy, NeuralPolicy
from ncp.state import WorkingState


def _state(registers, output_type=int):
    s = WorkingState(
        input_value=registers[0] if registers else None,
        input_type=list[int],
        registers=list(registers),
    )
    s.contract_output_type = output_type
    return s


def _legal(*actions):
    return list(actions)


def test_heuristic_is_deterministic():
    pol = HeuristicPolicy()
    state = _state([[1, 2, 3]], output_type=int)
    legal = _legal(
        Action(Opcode.RETURN, (Ref(0),)),
        Action(Opcode.REDUCE, (Ref(0), Lit("lists.sum"))),
        Action(Opcode.FILTER, (Ref(0), Lit("lists.positive"))),
        Action(Opcode.ABSTAIN),
    )
    a1 = pol.select(state, legal, Ledger(Budget()))
    a2 = pol.select(state, legal, Ledger(Budget()))
    assert a1 == a2


def test_heuristic_prefers_reduce_for_scalar_output():
    pol = HeuristicPolicy()
    state = _state([[1, 2, 3]], output_type=int)
    legal = _legal(
        Action(Opcode.FILTER, (Ref(0), Lit("lists.positive"))),
        Action(Opcode.REDUCE, (Ref(0), Lit("lists.sum"))),
        Action(Opcode.ABSTAIN),
    )
    chosen = pol.select(state, legal, Ledger(Budget()))
    assert chosen.op is Opcode.REDUCE


def test_heuristic_returns_scalar_matching_output():
    pol = HeuristicPolicy()
    state = _state([[1, 2], 5], output_type=int)
    legal = _legal(
        Action(Opcode.RETURN, (Ref(1),)),
        Action(Opcode.ABSTAIN),
    )
    chosen = pol.select(state, legal, Ledger(Budget()))
    assert chosen.op is Opcode.RETURN


def test_heuristic_avoids_failed_return():
    pol = HeuristicPolicy()
    state = _state([[1, 2], 5], output_type=int)
    state.failed_returns.add(1)
    legal = _legal(
        Action(Opcode.RETURN, (Ref(1),)),
        Action(Opcode.ABSTAIN),
    )
    chosen = pol.select(state, legal, Ledger(Budget()))
    assert chosen.op is Opcode.ABSTAIN


def test_neural_policy_falls_back_without_torch():
    # NeuralPolicy should not crash even if torch path is unavailable; it
    # falls back to the heuristic baseline.
    pol = NeuralPolicy()
    state = _state([[1, 2, 3]], output_type=int)
    legal = _legal(
        Action(Opcode.REDUCE, (Ref(0), Lit("lists.sum"))),
        Action(Opcode.ABSTAIN),
    )
    chosen = pol.select(state, legal, Ledger(Budget()))
    assert chosen is not None
    assert chosen.op in (Opcode.REDUCE, Opcode.ABSTAIN)


def test_neural_policy_empty_legal_returns_none():
    pol = NeuralPolicy()
    assert pol.select(_state([1]), [], Ledger(Budget())) is None


def test_neural_train_step_not_implemented():
    pol = NeuralPolicy()
    with pytest.raises(NotImplementedError):
        pol.train_step()
