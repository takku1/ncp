"""The v0.3.1 benchmark suite: primitive, compositional, conditional and
unsupported list tasks.

Most list tasks share one operator set so the solver must choose by
*intent*, not because the contract leaves only one possibility.  Inputs
are short lists of small integers (length 0-7, values -9..9) so that
exhaustive witness search to depth 4 stays tractable; empty lists are
deliberately included because several tasks are not expressible on them
(``REDUCE`` has no identity element), which tests abstention.
"""

from __future__ import annotations

from collections import Counter

from ncp.actions import Opcode as O

from .domains import IntegerDomain, ListDomain
from .tasks import TaskCategory as C
from .tasks import TaskRegistry, make_task

LIST_OPS = [O.FILTER, O.MAP, O.REDUCE, O.SORT, O.UNIQUE]
COND_OPS = LIST_OPS + [O.COMPARE, O.SELECT]


def _ints(min_len: int = 0, max_len: int = 7) -> ListDomain:
    return ListDomain(IntegerDomain(-9, 9), min_length=min_len, max_length=max_len)


# -- references (module-level so they are picklable and digest-stable) --------

def sum_all(x: list[int]) -> int: return sum(x)
def max_all(x: list[int]) -> int: return max(x)
def min_all(x: list[int]) -> int: return min(x)
def sort_list(x: list[int]) -> list[int]: return sorted(x)
def unique_list(x: list[int]) -> list[int]: return list(dict.fromkeys(x))
def negate_all(x: list[int]) -> list[int]: return [-v for v in x]

def sum_positive(x: list[int]) -> int: return sum(v for v in x if v > 0)
def count_positive(x: list[int]) -> int: return sum(1 for v in x if v > 0)
def max_positive(x: list[int]) -> int: return max(v for v in x if v > 0)
def sum_even(x: list[int]) -> int: return sum(v for v in x if v % 2 == 0)
def sorted_unique(x: list[int]) -> list[int]: return sorted(set(x))
def sum_squares(x: list[int]) -> int: return sum(v * v for v in x)
def count_distinct(x: list[int]) -> int: return len(set(x))

def is_sorted(x: list[int]) -> bool: return x == sorted(x)
def all_unique(x: list[int]) -> bool: return len(set(x)) == len(x)
def all_nonnegative(x: list[int]) -> bool: return all(v >= 0 for v in x)
def sort_if_unique(x: list[int]) -> list[int]: return sorted(x) if len(set(x)) == len(x) else x

def product(x: list[int]) -> int:
    p = 1
    for v in x:
        p *= v
    return p
def second_largest(x: list[int]) -> int: return sorted(set(x))[-2]
def range_width(x: list[int]) -> int: return max(x) - min(x)
def mean_value(x: list[int]) -> float: return sum(x) / len(x)


# -- independent property checks (verify without computing the answer) --------

def _is_sorted(y) -> bool: return all(a <= b for a, b in zip(y, y[1:]))
def prop_sorted_perm(x, y) -> bool: return _is_sorted(y) and Counter(y) == Counter(x)
def prop_max(x, y) -> bool: return y in x and all(v <= y for v in x)
def prop_min(x, y) -> bool: return y in x and all(v >= y for v in x)
def prop_unique(x, y) -> bool: return set(y) == set(x) and len(y) == len(set(y))
def prop_negated(x, y) -> bool: return len(x) == len(y) and all(a == -b for a, b in zip(x, y))
def prop_max_positive(x, y) -> bool: return y in x and y > 0 and all(v <= y for v in x if v > 0)
def prop_sorted_unique(x, y) -> bool: return _is_sorted(y) and len(y) == len(set(y)) and set(y) == set(x)


def build_suite() -> TaskRegistry:
    reg = TaskRegistry()

    def add(fn, intent, category, ops=LIST_OPS, prop=None, domain=None, hint: bool | None = True):
        make_task(name=fn.__name__, reference=fn, domain=domain or _ints(), intent=intent,
                  operators=ops, category=category, property_check=prop,
                  expressible_hint=hint, registry=reg)

    add(sum_all, "sum all the integers", C.PRIMITIVE)
    add(max_all, "largest value in the list", C.PRIMITIVE, prop=prop_max)
    add(min_all, "smallest value in the list", C.PRIMITIVE, prop=prop_min)
    add(sort_list, "sort the list ascending", C.PRIMITIVE, prop=prop_sorted_perm)
    add(unique_list, "remove duplicates keeping first occurrences", C.PRIMITIVE, prop=prop_unique)
    add(negate_all, "negate every element", C.PRIMITIVE, prop=prop_negated)

    add(sum_positive, "sum strictly positive integers", C.COMPOSITIONAL)
    add(count_positive, "count strictly positive integers", C.COMPOSITIONAL)
    add(max_positive, "largest strictly positive integer", C.COMPOSITIONAL, prop=prop_max_positive)
    add(sum_even, "sum the even integers", C.COMPOSITIONAL)
    add(sorted_unique, "distinct values in ascending order", C.COMPOSITIONAL, prop=prop_sorted_unique)
    add(sum_squares, "sum of squares", C.COMPOSITIONAL)
    add(count_distinct, "count distinct values", C.COMPOSITIONAL)

    add(is_sorted, "is the list already sorted ascending", C.CONDITIONAL, ops=COND_OPS)
    add(all_unique, "are all values distinct", C.CONDITIONAL, ops=COND_OPS)
    add(all_nonnegative, "are all values non-negative", C.CONDITIONAL, ops=COND_OPS)
    add(sort_if_unique, "sort the list if all values are distinct otherwise leave it unchanged",
        C.CONDITIONAL, ops=COND_OPS)

    add(product, "product of all integers", C.UNSUPPORTED, hint=False)
    add(second_largest, "second largest distinct value", C.UNSUPPORTED, hint=False,
        domain=_ints(min_len=2))
    add(range_width, "difference between largest and smallest value", C.COMPOSITIONAL,
        ops=LIST_OPS + [O.SUB], domain=_ints(min_len=1))
    add(mean_value, "arithmetic mean of the values", C.UNSUPPORTED, hint=False,
        domain=_ints(min_len=1))
    return reg
