"""Task specification system for NCP benchmark tasks.

A :class:`TaskSpec` defines a computational task by combining a reference
implementation (ground truth), an explicit input domain, an output schema,
an intent string, and the set of admissible operators.

The reference implementation defines expected behavior for evaluation.
The runtime contract is derived from the task spec but kept separate:
the evaluator may execute the reference; NCP may only access the
information explicitly permitted by the experimental condition.

Usage::

    @benchmark.task(
        domain=ListDomain(
            element=IntegerDomain(-100, 100),
            min_length=0,
            max_length=128,
        ),
        intent="Sum strictly positive integers",
        operators=["FILTER", "REDUCE", "RETURN"],
    )
    def positive_sum(values: list[int]) -> int:
        return sum(x for x in values if x > 0)

The decorated function is the reference implementation.  ``task_spec``
returns a :class:`TaskSpec` that can be used to build contracts, generate
inputs, and run evaluations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional
import hashlib
import inspect

from ..ncp.actions import Opcode
from ..ncp.contracts import Contract
from ..ncp.domains import Domain  # noqa: F401  (re-exported for convenience)


@dataclass(frozen=True)
class TaskSpec:
    """Specification of a computational task.

    Attributes:
        name: human-readable task name.
        reference: ground-truth implementation (evaluator-side only).
        input_domain: explicit input domain for generation.
        output_schema: expected output type annotation.
        intent: natural-language description of the task.
        operators: frozenset of admissible opcodes.
        version: task specification version.
        complexity_level: progressive complexity level (L0-L8).
        task_family: family name (A-G) for grouping related tasks.
        description: optional detailed description.
    """

    name: str
    reference: Callable[[Any], Any]
    input_domain: Domain
    output_schema: Any
    intent: str
    operators: frozenset
    version: str = "0.1"
    complexity_level: str = "L0"
    task_family: str = "A"
    description: str = ""

    def contract(self) -> Contract:
        """Build an :class:`~ncp.contracts.Contract` from this task spec.

        The contract's goal predicate checks that the candidate output
        equals the reference output.  This is evaluator-side information:
        the runtime verifier receives a *separate* contract that does not
        call the reference (see :mod:`benchmarks.evaluator`).
        """
        return Contract(
            input_type=self._annotation_for(self.input_domain),
            output_type=self.output_schema,
            check=lambda x, y: y == self.reference(x),
            allowed_ops=self.operators,
            version=self.version,
        )

    def fingerprint(self) -> str:
        """Stable fingerprint of the task specification."""
        parts = [
            "task",
            self.name,
            self.version,
            self.intent,
            str(self.output_schema),
            str(sorted(o.value for o in self.operators)),
            self.complexity_level,
            self.task_family,
            self.input_domain.config() and str(self.input_domain.config()),
        ]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    @staticmethod
    def _annotation_for(domain: Domain) -> Any:
        """Best-effort type annotation from a domain (for contract schema)."""
        from .domains import ListDomain, IntegerDomain

        if isinstance(domain, ListDomain):
            if isinstance(domain.element, IntegerDomain):
                return list[int]
            return list
        if isinstance(domain, IntegerDomain):
            return int
        return Any


# -- task registry ------------------------------------------------------


class TaskRegistry:
    """Registry of named task specifications.

    Tasks can be looked up by name or filtered by family / complexity
    level for building benchmark suites.
    """

    def __init__(self):
        self._tasks: dict[str, TaskSpec] = {}

    def register(self, spec: TaskSpec) -> None:
        self._tasks[spec.name] = spec

    def get(self, name: str) -> Optional[TaskSpec]:
        return self._tasks.get(name)

    def all(self) -> list[TaskSpec]:
        return list(self._tasks.values())

    def by_family(self, family: str) -> list[TaskSpec]:
        return [t for t in self._tasks.values() if t.task_family == family]

    def by_level(self, level: str) -> list[TaskSpec]:
        return [t for t in self._tasks.values() if t.complexity_level == level]


# Global task registry (default namespace).
task_registry = TaskRegistry()


# -- decorator ----------------------------------------------------------


def task(
    *,
    domain: Domain,
    intent: str,
    operators: list | frozenset,
    name: Optional[str] = None,
    output_schema: Any = None,
    version: str = "0.1",
    complexity_level: str = "L0",
    task_family: str = "A",
    description: str = "",
    register: bool = True,
):
    """Decorator: mark a function as an NCP benchmark task reference.

    The decorated function becomes the reference implementation
    (ground truth).  A :class:`TaskSpec` is returned and optionally
    registered in the global task registry.

    Example::

        @task(
            domain=ListDomain(element=IntegerDomain(-100, 100)),
            intent="Sum strictly positive integers",
            operators=["FILTER", "REDUCE", "RETURN"],
        )
        def positive_sum(values: list[int]) -> int:
            return sum(x for x in values if x > 0)

    Parameters:
        domain: explicit input domain (required — annotations are insufficient).
        intent: natural-language description of what must be computed.
        operators: admissible opcodes for the NCP runtime.
        name: task name (defaults to the function name).
        output_schema: expected output type (defaults to the function's
            return annotation).
        version: task specification version.
        complexity_level: progressive complexity level (L0-L8).
        task_family: family name (A-G).
        description: optional detailed description.
        register: whether to register in the global task registry.
    """

    def decorator(fn: Callable[[Any], Any]) -> TaskSpec:
        spec_name = name or fn.__name__
        out_schema = output_schema
        if out_schema is None:
            sig = inspect.signature(fn)
            out_schema = sig.return_annotation if sig.return_annotation is not sig.empty else Any
        spec = TaskSpec(
            name=spec_name,
            reference=fn,
            input_domain=domain,
            output_schema=out_schema,
            intent=intent,
            operators=frozenset(operators),
            version=version,
            complexity_level=complexity_level,
            task_family=task_family,
            description=description,
        )
        if register:
            task_registry.register(spec)
        return spec

    return decorator


def make_task(
    *,
    name: str,
    reference: Callable[[Any], Any],
    domain: Domain,
    intent: str,
    operators: list | frozenset,
    output_schema: Any = None,
    version: str = "0.1",
    complexity_level: str = "L0",
    task_family: str = "A",
    description: str = "",
    register: bool = True,
) -> TaskSpec:
    """Programmatic task construction (alternative to the decorator)."""
    spec = TaskSpec(
        name=name,
        reference=reference,
        input_domain=domain,
        output_schema=output_schema or Any,
        intent=intent,
        operators=frozenset(operators),
        version=version,
        complexity_level=complexity_level,
        task_family=task_family,
        description=description,
    )
    if register:
        task_registry.register(spec)
    return spec
