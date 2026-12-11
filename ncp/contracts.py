"""Contract schema, goal predicate, and input/output validation.

A :class:`Contract` is the authoritative specification for a
:class:`~ncp.api.NeuralOp`.  It is *not* satisfied by the policy; the
policy only searches for actions, and the contract decides whether a
produced value is acceptable.

The contract is an *opaque predicate* to NCP: the runtime never inspects or
exposes a reference implementation, and the contract check must not leak the
reference solution into the evaluated policy.

Type validation **fails closed**: an annotation the validator does not
understand is rejected when the contract is built (``ConfigurationError``)
and :func:`validate_type` returns ``False`` for it, never ``True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Union, get_args, get_origin
import hashlib
import re
import types

from .errors import ConfigurationError

SOUND = "sound"
PARTIAL = "partial"
HEURISTIC = "heuristic"


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_union(origin: Any) -> bool:
    return origin is Union or origin is types.UnionType


def is_supported_annotation(annotation: Any) -> bool:
    """Whether :func:`validate_type` can check ``annotation`` exactly."""
    if annotation is Any or annotation is object or annotation is None:
        return True
    origin = get_origin(annotation)
    if origin is None:
        return isinstance(annotation, type)
    args = get_args(annotation)
    if origin in (list, set, frozenset):
        return len(args) <= 1 and all(is_supported_annotation(a) for a in args)
    if origin is dict:
        return len(args) in (0, 2) and all(is_supported_annotation(a) for a in args)
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return is_supported_annotation(args[0])
        return all(is_supported_annotation(a) for a in args)
    if _is_union(origin):
        return all(is_supported_annotation(a) for a in args)
    if origin is Literal:
        return True
    return False


def validate_type(value: Any, annotation: Any) -> bool:
    """Validate ``value`` against ``annotation``.

    Supports plain classes, ``list[T]``, ``set[T]``, ``frozenset[T]``,
    ``dict[K, V]``, ``tuple[T, ...]`` / ``tuple[A, B]``, ``Union`` /
    ``Optional`` / ``A | B`` and ``Literal``.  Booleans are not accepted as
    ``int``.  Unsupported annotations return ``False`` (fail closed).
    """
    if annotation is Any or annotation is object:
        return True
    if annotation is None or annotation is type(None):
        return value is None
    origin = get_origin(annotation)
    if origin is None:
        if annotation is int:
            return isinstance(value, int) and not _is_bool(value)
        if annotation is float:
            # PEP 484 numeric tower: int is acceptable where float is expected.
            return isinstance(value, (int, float)) and not _is_bool(value)
        if annotation is bool:
            return isinstance(value, bool)
        if isinstance(annotation, type):
            return isinstance(value, annotation)
        return False
    args = get_args(annotation)
    if origin in (list, set, frozenset):
        if not isinstance(value, origin):
            return False
        if not args:
            return True
        return all(validate_type(v, args[0]) for v in value)
    if origin is dict:
        if not isinstance(value, dict):
            return False
        if not args:
            return True
        k_type, v_type = args
        return all(validate_type(k, k_type) and validate_type(v, v_type) for k, v in value.items())
    if origin is tuple:
        if not isinstance(value, tuple):
            return False
        if not args:
            return True
        if len(args) == 2 and args[1] is Ellipsis:
            return all(validate_type(v, args[0]) for v in value)
        if args == ((),):  # tuple[()]
            return len(value) == 0
        return len(value) == len(args) and all(validate_type(v, a) for v, a in zip(value, args))
    if _is_union(origin):
        return any(validate_type(value, a) for a in args)
    if origin is Literal:
        return any(value == a and type(value) is type(a) for a in args)
    return False


# -- stable callable identity ----------------------------------------------

_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _stable_repr(obj: Any, depth: int = 0) -> str:
    if depth > 4:
        return "<deep>"
    if callable(obj) and hasattr(obj, "__code__"):
        return "fn:" + callable_digest(obj, depth + 1)
    return _ADDRESS.sub("", repr(obj))


def _code_digest(code: types.CodeType, h: "hashlib._Hash", depth: int) -> None:
    h.update(code.co_code)
    h.update(repr(code.co_names).encode())
    h.update(repr(code.co_varnames).encode())
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            if depth < 6:
                _code_digest(const, h, depth + 1)
        else:
            h.update(_ADDRESS.sub("", repr(const)).encode())


def callable_digest(fn: Callable, depth: int = 0) -> str:
    """Process-independent digest of a callable's behaviour-relevant parts.

    For plain functions/lambdas this hashes bytecode, constants, names,
    defaults and (best-effort) closure contents, so the same source yields
    the same digest across processes on the same Python version.  For other
    callables it falls back to the qualified name.  This is a convenience;
    pass ``Contract(semantic_id=...)`` for a persistent, explicit identity.
    """
    h = hashlib.sha256()
    code = getattr(fn, "__code__", None)
    if code is None:
        call = getattr(type(fn), "__call__", None)
        h.update(f"{type(fn).__module__}.{type(fn).__qualname__}".encode())
        if call is not None and hasattr(call, "__code__"):
            _code_digest(call.__code__, h, depth)
        return h.hexdigest()[:16]
    h.update(f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', '')}".encode())
    _code_digest(code, h, depth)
    if getattr(fn, "__defaults__", None):
        h.update(_stable_repr(fn.__defaults__, depth).encode())
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            h.update(_stable_repr(cell.cell_contents, depth).encode())
        except ValueError:  # empty cell
            h.update(b"<empty>")
    return h.hexdigest()[:16]


def accept_well_typed(x: Any, y: Any) -> bool:
    """The check of a type-only contract (output schema is checked separately)."""
    return True


LEVEL_RANK = {HEURISTIC: 0, PARTIAL: 1, SOUND: 2}


@dataclass(frozen=True)
class Contract:
    """A binding specification for a :class:`~ncp.api.NeuralOp`.

    Attributes:
        input_type: accepted input type annotation (e.g. ``list[int]``).
        output_type: produced value type annotation (e.g. ``int``).
        check: goal predicate ``(input, output) -> bool``.  A sound check
            gives zero false acceptance.
        allowed_ops: frozenset of opcodes the policy may use.
        tolerances: optional numeric tolerances for approximate checks.
        applicability_domain: optional predicate describing valid inputs.
        version: contract version string; bump it whenever semantics change.
        semantic_id: optional explicit, persistent identity of the check's
            meaning (e.g. ``"sum-positive/v2"``).  When given it replaces the
            derived bytecode digest in :meth:`fingerprint`.
        validation_level: what an acceptance by ``check`` proves
            (``SOUND``/``PARTIAL``/``HEURISTIC``).
    """

    input_type: Any
    output_type: Any
    check: Optional[Callable[[Any, Any], bool]] = None
    allowed_ops: frozenset = field(default_factory=frozenset)
    tolerances: dict = field(default_factory=dict)
    applicability_domain: Optional[Callable[[Any], bool]] = None
    version: str = "0.1"
    semantic_id: Optional[str] = None
    validation_level: Optional[str] = None

    def __post_init__(self) -> None:
        for name in ("input_type", "output_type"):
            ann = getattr(self, name)
            if not is_supported_annotation(ann):
                raise ConfigurationError(
                    f"Contract.{name}={ann!r} is not a supported annotation; "
                    "validation would not be exact (fail-closed policy)"
                )
        # What an acceptance proves is never assumed: a missing check is a
        # type-only (heuristic) contract, an undeclared check is partial,
        # and SOUND must be declared by the contract's author.
        if self.check is None:
            if self.validation_level == SOUND:
                raise ConfigurationError("a contract without a check cannot be SOUND")
            object.__setattr__(self, "check", accept_well_typed)
            if self.validation_level is None:
                object.__setattr__(self, "validation_level", HEURISTIC)
        elif self.validation_level is None:
            object.__setattr__(self, "validation_level", PARTIAL)
        if not callable(self.check):
            raise ConfigurationError("Contract.check must be callable")
        if self.validation_level not in (SOUND, PARTIAL, HEURISTIC):
            raise ConfigurationError(f"unknown validation_level {self.validation_level!r}")
        object.__setattr__(self, "allowed_ops", frozenset(self.allowed_ops))

    def fingerprint(self) -> str:
        """Stable, process-independent fingerprint of the specification.

        Used to bind and invalidate cached traces.  Includes the version,
        schemas, allowed ops, tolerances and the identity of the check and
        applicability domain (``semantic_id`` if given, else a bytecode
        digest -- never ``id()``).
        """
        check_identity = self.semantic_id or f"digest={callable_digest(self.check)}"
        parts = [
            "contract",
            self.version,
            str(self.input_type),
            str(self.output_type),
            str(sorted(o.value for o in self.allowed_ops)),
            repr(sorted(self.tolerances.items())),
            check_identity,
            self.validation_level,
        ]
        if self.applicability_domain is not None:
            parts.append(f"domain={callable_digest(self.applicability_domain)}")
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
