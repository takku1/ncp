"""Composable input domain generators for NCP benchmark tasks.

A :class:`Domain` knows how to:

* Generate inputs (``generate``) using a seeded RNG.
* Check whether a value belongs to the domain (``contains``).
* Produce simpler versions of a value (``shrink``) for delta-debugging.
* Report the domain's arity/shape for cache keying.

Domains are compositional: :class:`ListDomain` wraps an element domain,
:class:`UnionDomain` combines domains, etc.  Every domain is serializable
to a configuration dict for reproducible experiment setup.

Python type annotations alone do not establish valid input domains; an
explicit :class:`Domain` is required whenever the input domain cannot be
inferred safely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional
import random


class Domain:
    """Base class for input domains.

    Substances must implement ``generate``, ``contains``, and ``shrink``.
    """

    def generate(self, rng: random.Random, n: int = 1) -> list[Any]:
        """Generate ``n`` values from this domain."""
        raise NotImplementedError

    def contains(self, value: Any) -> bool:
        """Return True if ``value`` is a valid element of this domain."""
        raise NotImplementedError

    def shrink(self, value: Any) -> list[Any]:
        """Produce simpler versions of ``value`` (for delta-debugging)."""
        return []

    def config(self) -> dict[str, Any]:
        """JSON-serializable configuration for reproducible setup."""
        return {"domain": self.__class__.__name__}


# -- primitive domains --------------------------------------------------


@dataclass
class IntegerDomain(Domain):
    """Domain of integers within an inclusive range."""

    min_value: int = -100
    max_value: int = 100

    def generate(self, rng: random.Random, n: int = 1) -> list[int]:
        return [rng.randint(self.min_value, self.max_value) for _ in range(n)]

    def contains(self, value: Any) -> bool:
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and self.min_value <= value <= self.max_value
        )

    def shrink(self, value: int) -> list[int]:
        if value == 0:
            return []
        step = max(1, abs(value) // 2)
        return [value - step, value + step, 0, value // 2 if value // 2 != value else value]

    def config(self) -> dict[str, Any]:
        return {
            "domain": "IntegerDomain",
            "min_value": self.min_value,
            "max_value": self.max_value,
        }


@dataclass
class FloatDomain(Domain):
    """Domain of floats within an inclusive range."""

    min_value: float = -100.0
    max_value: float = 100.0

    def generate(self, rng: random.Random, n: int = 1) -> list[float]:
        return [rng.uniform(self.min_value, self.max_value) for _ in range(n)]

    def contains(self, value: Any) -> bool:
        return (
            isinstance(value, float)
            and not isinstance(value, bool)
            and self.min_value <= value <= self.max_value
        )

    def config(self) -> dict[str, Any]:
        return {
            "domain": "FloatDomain",
            "min_value": self.min_value,
            "max_value": self.max_value,
        }


@dataclass
class BooleanDomain(Domain):
    """Domain of boolean values."""

    def generate(self, rng: random.Random, n: int = 1) -> list[bool]:
        return [rng.choice([True, False]) for _ in range(n)]

    def contains(self, value: Any) -> bool:
        return isinstance(value, bool)

    def shrink(self, value: bool) -> list[bool]:
        return [not value]

    def config(self) -> dict[str, Any]:
        return {"domain": "BooleanDomain"}


# -- structured domains -------------------------------------------------


@dataclass
class ListDomain(Domain):
    """Domain of lists whose elements come from another domain."""

    element: Domain
    min_length: int = 0
    max_length: int = 128

    def generate(self, rng: random.Random, n: int = 1) -> list[list[Any]]:
        result: list[list[Any]] = []
        for _ in range(n):
            length = rng.randint(self.min_length, self.max_length)
            result.append(self.element.generate(rng, length))
        return result

    def contains(self, value: Any) -> bool:
        if not isinstance(value, list):
            return False
        if not (self.min_length <= len(value) <= self.max_length):
            return False
        return all(self.element.contains(v) for v in value)

    def shrink(self, value: list[Any]) -> list[list[Any]]:
        if not value:
            return []
        mid = len(value) // 2
        shrinks: list[list[Any]] = [
            value[:mid],
            value[mid:],
            value[1:],
            value[:-1],
        ]
        # Shrink individual elements too.
        for i, v in enumerate(value):
            for sv in self.element.shrink(v):
                shrinks.append(value[:i] + [sv] + value[i + 1 :])
        return shrinks[:8]

    def config(self) -> dict[str, Any]:
        return {
            "domain": "ListDomain",
            "element": self.element.config(),
            "min_length": self.min_length,
            "max_length": self.max_length,
        }


@dataclass
class TupleDomain(Domain):
    """Domain of fixed-length tuples with per-position domains."""

    elements: tuple[Domain, ...]

    def generate(self, rng: random.Random, n: int = 1) -> list[tuple[Any, ...]]:
        return [
            tuple(d.generate(rng, 1)[0] for d in self.elements) for _ in range(n)
        ]

    def contains(self, value: Any) -> bool:
        if not isinstance(value, tuple) or len(value) != len(self.elements):
            return False
        return all(d.contains(v) for d, v in zip(self.elements, value))

    def config(self) -> dict[str, Any]:
        return {
            "domain": "TupleDomain",
            "elements": [d.config() for d in self.elements],
        }


@dataclass
class UnionDomain(Domain):
    """Domain that draws from one of several sub-domains."""

    domains: tuple[Domain, ...]
    weights: Optional[tuple[float, ...]] = None

    def generate(self, rng: random.Random, n: int = 1) -> list[Any]:
        result: list[Any] = []
        for _ in range(n):
            domain = (
                rng.choices(self.domains, weights=self.weights, k=1)[0]
                if self.weights
                else rng.choice(self.domains)
            )
            result.extend(domain.generate(rng, 1))
        return result

    def contains(self, value: Any) -> bool:
        return any(d.contains(value) for d in self.domains)

    def config(self) -> dict[str, Any]:
        return {
            "domain": "UnionDomain",
            "domains": [d.config() for d in self.domains],
            "weights": list(self.weights) if self.weights else None,
        }


@dataclass
class ConstrainedDomain(Domain):
    """Domain filtered by a predicate on top of a base domain."""

    base: Domain
    predicate: Callable[[Any], bool]

    def generate(self, rng: random.Random, n: int = 1) -> list[Any]:
        result: list[Any] = []
        attempts = 0
        max_attempts = n * 100
        while len(result) < n and attempts < max_attempts:
            attempts += 1
            for v in self.base.generate(rng, 1):
                if self.predicate(v):
                    result.append(v)
                    break
        return result

    def contains(self, value: Any) -> bool:
        return self.base.contains(value) and self.predicate(value)

    def config(self) -> dict[str, Any]:
        return {
            "domain": "ConstrainedDomain",
            "base": self.base.config(),
            "predicate": "<callable>",
        }
