"""Contract schema, goal predicate, and input/output validation.

A :class:`Contract` is the authoritative specification for a
:class:`~ncp.api.NeuralOp`.  It is *not* satisfied by the policy; the
policy only searches for actions, and the contract decides whether a
produced value is acceptable.

The contract is intentionally an *opaque predicate* to NCP: the runtime
never inspects or exposes the reference implementation, and the contract
check must not leak the reference solution into the evaluated policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, get_args, get_origin
import hashlib

SOUND = "sound"
PARTIAL = "partial"
HEURISTIC = "heuristic"


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def validate_type(value: Any, annotation: Any) -> bool:
    """Validate ``value`` against ``annotation``.

    Supports plain types (``int``, ``str`` ...) and generic aliases such
    as ``list[int]``.  Booleans are not accepted as ``int``.
    """
    if annotation is Any or annotation is object:
        return True
    origin = get_origin(annotation)
    if origin is None:
        if annotation is int:
            return isinstance(value, int) and not _is_bool(value)
        if annotation is float:
            return isinstance(value, (int, float)) and not _is_bool(value)
        if annotation is bool:
            return isinstance(value, bool)
        if annotation is str:
            return isinstance(value, str)
        try:
            return isinstance(value, annotation)  # type: ignore[arg-type]
        except TypeError:
            return True
    if origin is list:
        if not isinstance(value, list):
            return False
        args = get_args(annotation)
        if not args:
            return True  # bare ``list``
        elem_type = args[0]
        return all(validate_type(v, elem_type) for v in value)
    if origin is dict:
        if not isinstance(value, dict):
            return False
        args = get_args(annotation)
        if len(args) != 2:
            return True
        k_type, v_type = args
        return all(
            validate_type(k, k_type) and validate_type(v, v_type)
            for k, v in value.items()
        )
    return True


@dataclass(frozen=True)
class Contract:
    """A binding specification for a :class:`~ncp.api.NeuralOp`.

    Attributes:
        input_type: accepted input type annotation (e.g. ``list[int]``).
        output_type: produced value type annotation (e.g. ``int``).
        check: goal predicate ``(input, output) -> bool``.  A sound
            check gives zero false acceptance.
        allowed_ops: frozenset of opcodes the policy may use.
        tolerances: optional numeric tolerances for approximate checks.
        applicability_domain: optional predicate describing valid inputs.
        version: contract version string, used to invalidate cached
            traces when the specification changes.
    """

    input_type: Any
    output_type: Any
    check: Callable[[Any, Any], bool]
    allowed_ops: frozenset = field(default_factory=frozenset)
    tolerances: dict = field(default_factory=dict)
    applicability_domain: Optional[Callable[[Any], bool]] = None
    version: str = "0.1"

    def fingerprint(self) -> str:
        """A stable fingerprint of the contract's observable specification.

        Used to invalidate cached traces when the contract changes.  The
        check function itself is not hashed (functions are not reliably
        hashable); its identity ``id`` is included so that replacing the
        check invalidates the cache within a process.
        """
        parts = [
            "contract",
            self.version,
            str(self.input_type),
            str(self.output_type),
            str(sorted(o.value for o in self.allowed_ops)),
            str(self.tolerances),
            f"check_id={id(self.check)}",
        ]
        if self.applicability_domain is not None:
            parts.append(f"domain_id={id(self.applicability_domain)}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    def validate_input(self, value: Any) -> tuple[bool, str]:
        if not validate_type(value, self.input_type):
            return False, f"input does not match schema {self.input_type!r}"
        if self.applicability_domain is not None:
            try:
                if not self.applicability_domain(value):
                    return False, "input outside applicability domain"
            except Exception as exc:  # pragma: no cover - defensive
                return False, f"applicability domain raised: {exc!r}"
        return True, ""

    def validate_output(self, input_value: Any, output: Any) -> tuple[bool, str]:
        if not validate_type(output, self.output_type):
            return False, f"output does not match schema {self.output_type!r}"
        try:
            if not self.check(input_value, output):
                return False, "output failed goal predicate check"
        except Exception as exc:
            return False, f"goal predicate raised: {exc!r}"
        return True, ""
