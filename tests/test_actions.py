"""Tests for opcodes, operands and actions (spec section 03)."""

from ncp.actions import Action, Opcode, Ref, Lit, TERMINAL_OPCODES


def test_opcode_members():
    assert Opcode.FILTER.value == "FILTER"
    assert Opcode.ABSTAIN.value == "ABSTAIN"
    assert Opcode.RETURN.value == "RETURN"


def test_terminal_opcodes():
    assert Opcode.RETURN in TERMINAL_OPCODES
    assert Opcode.ABSTAIN in TERMINAL_OPCODES
    assert Opcode.FILTER not in TERMINAL_OPCODES


def test_action_terminal_flag():
    assert Action(Opcode.RETURN, (Ref(0),)).is_terminal() is True
    assert Action(Opcode.ABSTAIN).is_terminal() is True
    assert Action(Opcode.FILTER, (Ref(0), "p")).is_terminal() is False


def test_ref_and_lit():
    assert Ref(3).index == 3
    assert Lit("x").value == "x"


def test_action_equality():
    assert Action(Opcode.FILTER, (Ref(0), Lit("p"))) == Action(
        Opcode.FILTER, (Ref(0), Lit("p"))
    )
    assert Action(Opcode.FILTER, (Ref(0), Lit("p"))) != Action(
        Opcode.FILTER, (Ref(0), Lit("q"))
    )
