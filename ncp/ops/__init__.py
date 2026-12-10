"""Operator registration for the initial instruction set."""

from ..ops.arithmetic import register_all as _register_arithmetic
from ..ops.lists import register_all as _register_lists


def register_all(registry) -> None:
    """Register every v0.2 operator (lists + arithmetic) into ``registry``."""
    _register_lists(registry)
    _register_arithmetic(registry)
