"""Tests for the working state and observations (spec section 03)."""

import pytest

from ncp.state import WorkingState, Observation


def test_write_and_read_registers():
    s = WorkingState(input_value=[1, 2], input_type=list[int])
    assert s.register_value(0) == [1, 2]  # input seeds register 0
    idx = s.write_register(42)
    assert idx == 1
    assert s.register_value(1) == 42


def test_input_in_register_zero():
    s = WorkingState(input_value=[1, 2, 3], input_type=list[int])
    assert s.register_value(0) == [1, 2, 3]


def test_register_out_of_range():
    s = WorkingState(input_value=1, input_type=int)
    with pytest.raises(IndexError):
        s.register_value(5)


def test_observe_records_steps():
    s = WorkingState(input_value=1, input_type=int)
    s.observe("FILTER", (0,), [1, 2])
    s.observe("RETURN", (1,), 2)
    assert len(s.observations) == 2
    assert s.observations[0].step == 0
    assert s.observations[1].step == 1
    assert s.step == 2


def test_failed_returns_tracking():
    s = WorkingState(input_value=1, input_type=int)
    assert s.failed_returns == set()
    s.failed_returns.add(0)
    assert 0 in s.failed_returns
