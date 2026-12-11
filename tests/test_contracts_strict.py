"""Fail-closed type validation and persistent contract fingerprints."""

import subprocess
import sys
from pathlib import Path
from typing import Callable, Literal, Optional, Union

import pytest

from ncp import ConfigurationError, Contract, validate_type, is_supported_annotation

from .helpers import sum_positive_check, sum_positive_contract

ROOT = Path(__file__).resolve().parents[1]


def test_unsupported_annotations_fail_closed():
    assert validate_type(lambda: 1, Callable[[], int]) is False
    assert not is_supported_annotation(Callable[[int], int])
    with pytest.raises(ConfigurationError):
        Contract(input_type=Callable[[int], int], output_type=int, check=lambda x, y: True)


@pytest.mark.parametrize("value,ann,ok", [
    ((1, "a"), tuple[int, str], True),
    ((1, 2), tuple[int, str], False),
    ((1, 2, 3), tuple[int, ...], True),
    ((1, "x"), tuple[int, ...], False),
    ({1, 2}, set[int], True),
    ({1, "a"}, set[int], False),
    (frozenset({1}), frozenset[int], True),
    (None, Optional[int], True),
    (3, Optional[int], True),
    ("s", Optional[int], False),
    (3, int | str, True),
    (2.5, Union[int, str], False),
    ("a", Literal["a", "b"], True),
    ("c", Literal["a", "b"], False),
    (1, Literal[True], False),
    (True, int, False),
])
def test_generic_validation(value, ann, ok):
    assert validate_type(value, ann) is ok


def test_fingerprint_independent_of_object_identity():
    a = sum_positive_contract()
    b = sum_positive_contract()
    assert a.check is b.check
    c = Contract(list[int], int, lambda x, y: y == sum(v for v in x if v > 0), a.allowed_ops)
    d = Contract(list[int], int, lambda x, y: y == sum(v for v in x if v > 0), a.allowed_ops)
    assert c.check is not d.check
    assert c.fingerprint() == d.fingerprint()


def test_fingerprint_changes_with_semantics():
    base = sum_positive_contract()
    other = Contract(list[int], int, lambda x, y: y == sum(x), base.allowed_ops)
    assert base.fingerprint() != other.fingerprint()
    assert base.fingerprint() != sum_positive_contract(version="0.2").fingerprint()
    assert sum_positive_contract(semantic_id="s/1").fingerprint() != sum_positive_contract(semantic_id="s/2").fingerprint()


def test_fingerprint_stable_across_processes():
    code = ("from tests.helpers import sum_positive_contract; "
            "print(sum_positive_contract().fingerprint())")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == sum_positive_contract().fingerprint()
