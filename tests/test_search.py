"""Enumerative search: branch independence, accounting, limits."""

from ncp import Budget, Contract, Ledger, Operator
from ncp.actions import Opcode
from ncp.search import SearchLimits, enumerate_programs, find_witness, synthesize_from_examples
from ncp.state import WorkingState

from .helpers import make_registry, sum_positive_contract

OPS = frozenset({Opcode.FILTER, Opcode.MAP, Opcode.REDUCE, Opcode.RETURN})


def _contract(check):
    return Contract(list[int], int, check, OPS)


def test_fork_is_independent():
    s = WorkingState(input_value=[1], input_type=list[int])
    f = s.fork()
    f.write_register(5)
    f.failed_returns.add(0)
    f.reduced_registers.add(0)
    f.executed.add("k")
    f.observe("X", (), 1)
    assert s.registers == [[1]] and not s.failed_returns and not s.reduced_registers
    assert not s.executed and s.step == 0 and not s.observations


def test_shortest_program_found_first():
    res = find_witness(make_registry(), sum_positive_contract(allowed_ops=OPS), [-2, 4, 0, 7])
    assert res.found and len(res.program.actions) == 2


def test_result_independent_of_failing_sibling_branches():
    """Operators that fail (or would have left residue in a shared state)
    must not change what the search finds."""
    def boom(state, values, pred_id):
        raise RuntimeError("fails on purpose")

    clean = make_registry()
    noisy = make_registry()
    for i in range(3):  # sort before 'lists.*' so they are explored first
        noisy.register(Operator(op_id=f"aaa.fail{i}", version="1", opcode=Opcode.FILTER,
                                input_types=(list, str), output_type=list, impl=boom))
    c = sum_positive_contract(allowed_ops=OPS)
    a = find_witness(clean, c, [-2, 4, 0, 7])
    b = find_witness(noisy, c, [-2, 4, 0, 7])
    assert a.found and b.found
    assert a.program == b.program
    assert a.final_values == b.final_values


def test_search_is_deterministic():
    c = sum_positive_contract(allowed_ops=OPS)
    r1 = find_witness(make_registry(), c, [3, -1, 2])
    r2 = find_witness(make_registry(), c, [3, -1, 2])
    assert r1.program == r2.program and r1.nodes_expanded == r2.nodes_expanded


def test_search_charges_operator_cost_and_verification():
    led = Ledger(Budget(steps=10**6, work_units=10**7, wall_ms=60_000))
    res = find_witness(make_registry(), sum_positive_contract(allowed_ops=OPS), [-2, 4, 0, 7], ledger=led)
    assert res.found
    assert led.verification_used == 2 * res.verifications > 0
    # each child costs at least step+guard+operator work
    assert led.work_used > res.nodes_expanded


def test_budget_limit_stops_search():
    res = find_witness(make_registry(), _contract(lambda x, y: False), [1, 2, 3],
                       SearchLimits(max_depth=4), ledger=Ledger(Budget(steps=20, work_units=500)))
    assert not res.found and res.limit_hit == "budget"
    assert not res.exhaustive_negative


def test_node_limit_stops_search():
    res = find_witness(make_registry(), _contract(lambda x, y: False), [1, 2, 3],
                       SearchLimits(max_depth=4, max_nodes=50))
    assert res.limit_hit == "nodes"


def test_exhaustive_negative_is_reported():
    def product(xs):
        p = 1
        for v in xs:
            p *= v
        return p

    res = synthesize_from_examples(make_registry(), _contract(lambda x, y: True),
                                   [([2, 3], 6), ([1, 4], 4), ([5, 5], 25)], SearchLimits(max_depth=2))
    assert not res.found and res.exhaustive_negative and res.complete_to_depth == 2


def test_synthesis_generalizes_across_examples():
    res = synthesize_from_examples(make_registry(), _contract(lambda x, y: True),
                                   [([-2, 4, 0, 7], 2), ([3, -1, 5], 2), ([1, 1, 1], 3)])
    assert res.found
    assert "lists.one" in res.program.describe()


def test_multi_example_actions_must_be_legal_everywhere():
    # REDUCE is not legal on the empty example, so no program fits both.
    res = enumerate_programs(make_registry(), _contract(lambda x, y: True), [[1, 2], []],
                             lambda i, v: True, SearchLimits(max_depth=2))
    assert not res.found
