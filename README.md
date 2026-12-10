# NCP — Neural Computational Programming

A testable Python library for **intent-conditioned, bounded execution inside
ordinary programs**.

> Research specification · v0.1 · Proposed design. See `ncp-v0.1.html` for the
> full research spec. All APIs, thresholds and traces are proposed; this is a
> reference implementation of the deterministic VM (M0) plus a heuristic
> baseline and an optional PyTorch policy stub.

## Core idea

A neural call receives runtime inputs and an intent, determines what
computation to perform, executes it within a contract and budget, and returns a
value to the calling program. Unlike an AI coding agent, NCP does not generate
a complete program up front. The policy selects executable operations
incrementally, observes their results, and decides what to do next.

Conceptual syntax | Python equivalent
----------------- | -----------------
`f(x)` | ordinary Python call
`f?(x)` | `NeuralOp(x)` — adaptive execution
`f~(x)` | `f.distribution(x)` — extension (not yet implemented)

## Install

```bash
pip install -e .                # core, standard library only
pip install -e ".[dev]"         # add pytest
pip install torch               # optional, for the neural policy
```

## Quick start

```python
from ncp import Runtime, Contract, Budget, NeuralOp
from ncp.ops import register_all
from ncp.policies import HeuristicPolicy

registry = Registry()
register_all(registry)

rt = Runtime(registry=registry, policy=HeuristicPolicy())

positive_sum = NeuralOp(
    runtime=rt,
    intent="sum strictly positive integers",
    contract=Contract(
        input_type=list[int],
        output_type=int,
        check=lambda x, y: y == sum(v for v in x if v > 0),
    ),
    budget=Budget(steps=16, wall_ms=100, work_units=10000),
)

value = positive_sum([-2, 4, 0, 7])   # -> 11 (or raises a typed error)
report = positive_sum.try_call([-2, 4, 0, 7])  # -> Result, never raises
```

`__call__` returns the accepted value directly or raises a typed
`ncp.errors.NcpError` (`InvalidInputError`, `AbstainError`,
`BudgetExceededError`, `ExecutionError`). `try_call` always returns a
`ncp.result.Result` with status, value, reason, costs and a trace id — useful
for expected resolution failures without exceptions.

## Package layout

```
ncp/
  __init__.py       # Runtime, NeuralOp, Contract, Budget, Result
  contracts.py      # schemas, predicates, validation
  budget.py         # limits, reservations, ledger
  state.py          # typed registers and observations
  actions.py        # opcode and operand definitions
  registry.py       # operator registration and legal actions
  runtime.py        # bounded execution loop (+ NeuralOp)
  worker.py         # watchdog and process isolation
  trace.py          # reproducible event log
  policies/
    heuristic.py    # deterministic baseline
    neural.py       # optional PyTorch controller
  ops/
    lists.py        # FILTER, MAP, REDUCE, SORT, UNIQUE
    arithmetic.py   # ADD, SUB, MUL, COMPARE, SELECT
  uncertainty.py    # later: bounded beam execution
  library.py        # later: composite operators
tests/              # pytest suite
benchmarks/         # later: evaluation harness
```

## Design highlights

- **Contract is authoritative**: input/output schemas, a goal predicate,
  allowed operations and an applicability domain. The policy may only select
  actions; the contract decides whether a produced value is acceptable.
- **Bounded budget**: an immutable `Budget` plus a mutable per-call `Ledger`
  meters steps, wall time, work units, memory and policy calls. No over-budget
  result ever commits.
- **Typed registers**: only the runtime mutates registers; operands are typed
  references, not arbitrary lambdas or Python tokens emitted by the policy.
- **Deterministic default**: greedy policy selection is the reproducible
  default; seeded sampling is experimental.
- **Adaptive trace cache**: successful execution traces are keyed by input
  shape and replayed on later calls, so a first call "builds out" a strategy
  and later calls adapt and expand it (a lightweight form of the spec's
  crystallization, M4).
- **No sandbox escapes**: initial operators are pure — no network, filesystem,
  subprocess, imports or `eval` exposed to the policy. A `ProcessWorker` can
  run a call in an isolated process for a hard wall-clock watchdog.

## Roadmap (per spec sections 04–06)

- M1: neural dispatch — train a controller on bounded enumerative traces.
- M2: adaptive feedback — controller observes intermediate results.
- M3: uncertainty — bounded beam execution with provenance.
- M4: crystallization — safe composite-operator reuse.

## Tests

```bash
python -m pytest tests
```

Run from the repo root. The core uses only the standard library; `torch` is
optional and only required for the neural policy.

## Status

This is a research reference implementation (v0.1). It is not benchmarked, and
no trained policy or measured action probabilities exist yet. If the adaptive
policy does not outperform matched alternatives, the library remains an
interface experiment rather than a claim of a new execution paradigm.
