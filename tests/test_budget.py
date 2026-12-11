"""Tests for budget limits and the per-call ledger (spec section 02/03)."""

import pytest

from ncp.budget import Budget, Ledger


def test_budget_is_immutable():
    b = Budget(steps=10, wall_ms=100.0)
    assert b.steps == 10
    assert b.wall_ms == 100.0
    with pytest.raises(Exception):
        b.steps = 20


def test_ledger_can_continue_depletes_steps():
    b = Budget(steps=3, wall_ms=1000.0, work_units=1000)
    led = Ledger(b)
    assert led.can_continue() is True
    led.charge_step()
    assert led.can_continue() is True
    led.charge_step()
    assert led.can_continue() is True
    led.charge_step()  # 3 == limit -> exhausted, but not exceeded
    assert led.can_continue() is False
    assert led.exhausted is True
    assert led.exceeded is False
    assert led.commit_allowed() is True
    led.charge_step()  # 4 > limit -> exceeded, latches
    assert led.exceeded is True
    assert led.commit_allowed() is False


def test_ledger_charge_work():
    b = Budget(steps=100, wall_ms=1000.0, work_units=5)
    led = Ledger(b)
    led.charge_work(3)
    assert led.work_used == 3
    assert led.can_continue() is True
    led.charge_work(3)  # 6 > 5
    assert led.exceeded is True


def test_ledger_charge_policy_call():
    b = Budget(steps=100, wall_ms=1000.0, work_units=100000, policy_calls=2)
    led = Ledger(b)
    led.charge_policy_call()
    led.charge_policy_call()
    assert led.can_continue() is False
    assert led.exceeded is False
    led.charge_policy_call()
    assert led.exceeded is True


def test_ledger_reserve_release():
    b = Budget(steps=100, wall_ms=1000.0, work_units=100000)
    led = Ledger(b)
    led.reserve("big-op", 50)
    led.reserve("big-op", 30)
    assert led.reservations["big-op"] == 80
    led.release("big-op")
    assert "big-op" not in led.reservations


def test_ledger_snapshot():
    b = Budget(steps=10, wall_ms=100.0, work_units=1000)
    led = Ledger(b)
    led.charge_step()
    snap = led.snapshot()
    assert snap["steps_used"] == 1
    assert "wall_ms" in snap
    assert snap["exceeded"] is False


def test_default_budget():
    b = Budget()
    assert b.steps == 64
    assert b.wall_ms == 5000.0
