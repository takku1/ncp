# NCP — Neural Computational Programming

A Python library for **intent-conditioned, bounded execution inside ordinary programs**:

```python
value = positive_sum([-2, 4, 0, 7])   # a neural operation, called like a function
```

A policy picks executable operations one at a time, observes each intermediate result, and decides what to do next. Execution happens inside an explicit **contract** (types plus an acceptance check) and **budget** (steps, work, wall time, memory, policy calls). The contract decides whether a value is accepted, never the policy. Unlike a coding agent, NCP never writes a program up front.

> **Status: v0.3.1, research prototype.** The execution engine, evaluator and baselines are implemented and tested (187 tests, including 45 attack tests). A behaviour-cloned neural policy exists and is benchmarked, but **no advantage over ordinary program synthesis has been shown**. Current state: [`docs/STATUS.md`](docs/STATUS.md). Measured results: [`docs/current/benchmarks/RESULTS.md`](docs/current/benchmarks/RESULTS.md).

## Install

```bash
pip install -e .            # core: standard library only
pip install -e ".[dev]"     # + pytest
pip install -e ".[torch]"   # + PyTorch, for NeuralPolicy and training
```

Requires Python ≥ 3.11.

## Quick start

```python
from ncp import Budget, Contract, NeuralOp, Registry, Runtime
from ncp.actions import Opcode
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
        allowed_ops=frozenset({Opcode.FILTER, Opcode.REDUCE, Opcode.RETURN, Opcode.ABSTAIN}),
    ),
    budget=Budget(steps=16, wall_ms=100, work_units=10_000),
)

positive_sum([-2, 4, 0, 7])          # -> 11, or raises a typed NcpError
r = positive_sum.try_call([5, -1])   # -> Result; never raises
r.status, r.value, r.costs, r.provenance, r.trace.actions
```

`__call__` raises `InvalidInputError`, `AbstainError`, `BudgetExceededError`, `ExecutionError` or `SecurityError`. `try_call` returns a `Result` with the status, value, reason, costs, trace and provenance (`policy` or `replay`).

## Guarantees (each pinned by tests)

- **No over-budget commit.** One commit gate (`Ledger.commit_allowed`) on every success path: policy loop, verification, cached replay, programs, search. Spending exactly the budget is allowed. Exceeding it never commits.
- **The operator you chose is the operator that runs.** Every legal action names an exact `op_id`.
- **Operators and policies can't touch live state.** They get snapshots and deep copies. Register digests are checked around every operator call (`TRUSTED`), or operands are deep-copied (`UNTRUSTED`). The caller's input is never mutated.
- **Fail-closed contracts.** An unsupported type annotation is a configuration error, not a silent pass. Fingerprints are process-stable.
- **Guarded adaptive reuse.** Cached traces are bound to the contract, registry and intent. Replay re-checks every step's legality, re-verifies the result, and falls back on the same budget.

## Benchmarks

```bash
python -m benchmarks run --trials 25 --seed 0 --out docs/current/benchmarks
```

21 tasks in four categories: primitive, compositional, conditional, unsupported. Each runs under three feedback conditions:

- `oracle`: RETURN is checked against the reference (oracle-assisted, labelled as such).
- `property`: an independent checker.
- `none`: type-only. No correctness feedback, so it measures independent discovery.

Six solvers share one registry and budget: heuristic, random, matched-budget search, 4×-budget search, programming-by-example, and a behaviour-cloned neural policy with four held-out tasks. Expressibility is decided by evaluator-side witness search, not by type checks.

## Layout

```
ncp/            core library (stdlib only; torch optional in policies/neural.py)
  executor.py   the single definition of executing a step
  runtime.py    bounded policy loop      program.py  guarded straight-line programs
  search.py     enumerative search       training.py demonstrations + behaviour cloning
  ...           see docs/current/ARCHITECTURE.md
benchmarks/     tasks, domains, solvers, metrics, suite, CLI (python -m benchmarks)
tests/          pytest suite (python -m pytest)
docs/           STATUS.md, current/ (architecture, roadmap, proposal, results), archive/
```

## Tests

```bash
python -m pytest            # from the repo root
```

## Documentation

- [`docs/STATUS.md`](docs/STATUS.md): project state
- [`docs/current/ARCHITECTURE.md`](docs/current/ARCHITECTURE.md): design, invariants, information boundaries
- [`docs/current/REVIEW_RESPONSE_v0.3.1.md`](docs/current/REVIEW_RESPONSE_v0.3.1.md): each review finding → fix → test
- [`docs/current/NEURAL_TRAINING_PROPOSAL.md`](docs/current/NEURAL_TRAINING_PROPOSAL.md): the next milestone, with kill criteria
- [`docs/current/ROADMAP.md`](docs/current/ROADMAP.md): milestones and research ideas
- [`docs/current/KNOWN_LIMITATIONS.md`](docs/current/KNOWN_LIMITATIONS.md)
- [`docs/current/spec/ncp-v0.1.html`](docs/current/spec/ncp-v0.1.html): the original research spec
