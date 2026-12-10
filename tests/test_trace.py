"""Tests for the trace event log (spec section 03 / M0 trace replay)."""

from ncp.actions import Ref
from ncp.trace import Trace, Event


def test_trace_records_events():
    t = Trace(trace_id="t1", input_signature="list[int]|len=3")
    t.add_event(0, "FILTER", (0, "p"), [1, 2])
    t.add_event(1, "REDUCE", (1, "s"), 3)
    assert len(t.events) == 2
    assert t.events[0].step == 0
    assert t.events[1].result == 3
    assert t.trace_id == "t1"


def test_trace_defaults():
    t = Trace(trace_id="t2", input_signature="int")
    assert t.actions == []
    assert t.events == []
    assert t.final_value is None
    assert t.accepted is False
    assert t.created_at > 0


def test_event_fields():
    e = Event(step=2, opcode="RETURN", operands=(Ref(3),), result=11)
    assert e.step == 2
    assert e.opcode == "RETURN"
    assert e.error is None
    assert e.wall_ms == 0.0
