"""Task specifications for NCP benchmarks.

A :class:`TaskSpec` couples a reference implementation (ground truth,
evaluator-side only) with an explicit input domain, output schema, intent,
admissible opcodes and -- optionally -- an *independent* property check
that verifies an output without computing the answer.

The contract a runtime sees depends on the experimental
:class:`FeedbackCondition`:

* ``ORACLE``   -- the check compares against the reference output.  Every
  verifier call is oracle access; results are labelled oracle-assisted.
* ``PROPERTY`` -- the task's independent ``property_check`` (e.g. "output is
  a sorted permutation of the input").  Not oracle access, but only as
  strong as the property.
* ``NONE``     -- type-only acceptance.  The runtime gets no correctness
  feedback; the first well-typed RETURN commits.  Correctness is judged
  afterwards by the evaluator.  This is the condition that measures
  independent discovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, get_type_hints
import hashlib
import inspect

from ncp.actions import Opcode
from ncp.contracts import HEURISTIC, PARTIAL, SOUND, Contract

from .domains import BooleanDomain, Domain, IntegerDomain, ListDomain, TupleDomain


class FeedbackCondition(Enum):
    ORACLE = "oracle"
    PROPERTY = "property"
    NONE = "none"


class TaskCategory(Enum):
    PRIMITIVE = "primitive"            # one operator + RETURN
    COMPOSITIONAL = "compositional"    # a chain of operators
    CONDITIONAL = "conditional"        # data-dependent choice (COMPARE/SELECT)
    UNSUPPORTED = "unsupported"        # not expressible with the instruction set


def _accept_well_typed(x: Any, y: Any) -> bool:
    return True


@dataclass(frozen=True)
class TaskSpec:
    name: str
    reference: Callable[[Any], Any]
    input_domain: Domain
    output_schema: Any
    intent: str
    operators: frozenset
    version: str = "0.1"
    category: TaskCategory = TaskCategory.PRIMITIVE
    property_check: Optional[Callable[[Any, Any], bool]] = None
    description: str = ""
    expressible_hint: Optional[bool] = None   # documentation only; never used for scoring

    def contract(self, condition: FeedbackCondition = FeedbackCondition.ORACLE) -> Contract:
        """The runtime contract for ``condition``."""
        input_type = self.input_annotation()
        ops = frozenset(self.operators) | {Opcode.RETURN, Opcode.ABSTAIN}
        if condition is FeedbackCondition.ORACLE:
            ref = self.reference
            return Contract(
                input_type=input_type, output_type=self.output_schema,
                check=lambda x, y, _ref=ref: y == _ref(x), allowed_ops=ops,
                version=self.version, semantic_id=f"task:{self.name}:oracle:{self.version}",
                validation_level=SOUND,
            )
        if condition is FeedbackCondition.PROPERTY:
            if self.property_check is None:
                raise ValueError(f"task {self.name!r} has no property check")
            return Contract(
                input_type=input_type, output_type=self.output_schema,
                check=self.property_check, allowed_ops=ops, version=self.version,
                semantic_id=f"task:{self.name}:property:{self.version}",
                validation_level=PARTIAL,
            )
        return Contract(
            input_type=input_type, output_type=self.output_schema,
            check=_accept_well_typed, allowed_ops=ops, version=self.version,
            semantic_id=f"task:{self.name}:none:{self.version}", validation_level=HEURISTIC,
        )

    def input_annotation(self) -> Any:
        return annotation_for(self.input_domain)

    def fingerprint(self) -> str:
        parts = [
            "task", self.name, self.version, self.intent, str(self.output_schema),
            str(sorted(o.value for o in self.operators)), self.category.value,
            str(self.input_domain.config()),
        ]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def annotation_for(domain: Domain) -> Any:
    """Type annotation implied by a domain (used for the contract schema)."""
    if isinstance(domain, ListDomain):
        inner = annotation_for(domain.element)
        return list[inner] if inner is not Any else list
    if isinstance(domain, IntegerDomain):
        return int
    if isinstance(domain, BooleanDomain):
        return bool
    if isinstance(domain, TupleDomain):
        return tuple[tuple(annotation_for(d) for d in domain.elements)]
    base = getattr(domain, "base", None)
    if base is not None:
        return annotation_for(base)
    return Any


class TaskRegistry:
    def __init__(self):
        self._tasks: dict[str, TaskSpec] = {}

    def register(self, spec: TaskSpec) -> None:
        if spec.name in self._tasks:
            raise ValueError(f"task {spec.name!r} already registered")
        self._tasks[spec.name] = spec

    def get(self, name: str) -> Optional[TaskSpec]:
        return self._tasks.get(name)

    def all(self) -> list[TaskSpec]:
        return list(self._tasks.values())

    def by_category(self, category: TaskCategory) -> list[TaskSpec]:
        return [t for t in self._tasks.values() if t.category is category]


def make_task(
    *,
    name: str,
    reference: Callable[[Any], Any],
    domain: Domain,
    intent: str,
    operators,
    output_schema: Any = None,
    category: TaskCategory = TaskCategory.PRIMITIVE,
    property_check: Optional[Callable[[Any, Any], bool]] = None,
    version: str = "0.1",
    description: str = "",
    expressible_hint: Optional[bool] = None,
    registry: Optional[TaskRegistry] = None,
) -> TaskSpec:
    if output_schema is None:
        try:
            output_schema = get_type_hints(reference).get("return", Any)
        except Exception:
            sig = inspect.signature(reference)
            output_schema = sig.return_annotation if sig.return_annotation is not sig.empty else Any
    spec = TaskSpec(
        name=name, reference=reference, input_domain=domain, output_schema=output_schema,
        intent=intent, operators=frozenset(_opcode(o) for o in operators), version=version,
        category=category, property_check=property_check, description=description,
        expressible_hint=expressible_hint,
    )
    if registry is not None:
        registry.register(spec)
    return spec


def task(*, domain: Domain, intent: str, operators, registry: Optional[TaskRegistry] = None, **kw):
    """Decorator form of :func:`make_task`; the function is the reference."""

    def decorator(fn: Callable[[Any], Any]) -> TaskSpec:
        return make_task(name=kw.pop("name", fn.__name__), reference=fn, domain=domain,
                         intent=intent, operators=operators, registry=registry, **kw)

    return decorator


def _opcode(o) -> Opcode:
    return o if isinstance(o, Opcode) else Opcode[str(o).upper()]
