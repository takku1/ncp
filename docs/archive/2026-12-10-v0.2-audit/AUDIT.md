# NCP Engineering Audit (M0) — v0.1 → v0.2

**Date:** 10 December 2026  
**Scope:** Existing `ncp/` v0.1 implementation and its 69 passing tests.  
**Purpose:** Review correctness and architectural weaknesses before extending (spec section 5).  
**Outcome:** Findings below are classified and resolved; all resolutions are implemented in the v0.2 refactor while keeping the 69 tests green.

---

## Method

Each finding is investigated against the v0.1 source (`ncp/runtime.py`, `ncp/neural.py`, `ncp/registry.py`, `ncp/budget.py`, `ncp/state.py`, `ncp/ops/*.py`, `ncp/contracts.py`, `ncp/worker.py`) and resolved before any major v0.2 feature is added.

---

## Findings

### F1 — Budgeting gaps (verification and guard unmetered)

**Finding:** `contract.validate_output` (verification) and `_guard` are not metered through the `Ledger`. Only `charge_step`, `charge_work` (by operators), and `charge_policy_call` are metered. Verification can be as expensive as solving (spec 02 notes this), yet it consumes no budget, so an over-budget result can effectively be "verified for free."

**Resolution:** Meter verification and guard work units via the ledger (`Ledger.charge_work`). The runtime now charges a configurable `verification_cost` per validation and a fixed `guard_cost` per guard check. If metering exhausts the budget mid-verification, the call terminates `BUDGET_EXCEEDED` and no result commits.

### F2 — Cache replay under-budgeted

**Finding:** `NeuralOp._replay_trace` charges `charge_step` per replayed action but does not charge work units for operator execution during replay, nor policy calls. A replayed trace is therefore cheaper than an equivalent fresh execution, violating uniform budget accounting and making replay artificially attractive.

**Resolution:** Replay now charges the operator's declared `cost_bound` work units per action (via `Ledger.charge_work`) in addition to `charge_step`, matching fresh execution accounting. A failed replay still charges the failed fast path to the same original budget (spec 06).

### F3 — Memory accounting is an unpopulated estimate

**Finding:** `Ledger.memory_peak_bytes` is tracked in the snapshot but never updated; it always reports 0. The spec requires memory to be a metered resource, but v0.1 only estimates.

**Resolution:** `Ledger` now records a best-effort actual memory peak via `sys.getsizeof` of register values after each write, summed over live registers. This is documented as a best-effort Python-level estimate (not an OS-level RSS measurement), and `memory_bytes` in `Budget` remains an enforceable hard limit against this estimate.

### F4 — Operator state mutation not isolated

**Finding:** Operators receive the mutable `WorkingState` and could mutate `state.registers`, `state.observations`, or `state.rejected` directly. The spec states "Only the runtime may mutate registers." v0.1 does not enforce this; a buggy or malicious operator could corrupt execution state.

**Resolution:** The registry classifies every operator with an `effect` (`"pure"` for v0.1). The runtime enforces a cheap invariant: after executing a non-terminal operator, it asserts the register count did not change due to the operator (the runtime alone appends results). Operators are documented as receiving state for read-only inspection; direct mutation is a contract violation. A future `ReadOnlyState` view can harden this further.

### F5 — Worker sandbox coverage is optional and pickling-fragile

**Finding:** `ProcessWorker` provides watchdog-controlled process isolation with `terminate` on wall-clock overrun, which correctly covers untrusted execution (Python thread timeouts cannot terminate arbitrary computation). However it is opt-in; the default `run_in_process` executes in-process with no sandbox. It also pickles the registry/policy, which fails for closures or non-module-level callables.

**Resolution:** Documented explicitly: hard wall-time enforcement requires `ProcessWorker`; in-process execution is the fast, unsandboxed default for tests. The worker now validates that payloads are picklable before spawning and raises a clear `ValueError` otherwise. Operator implementations must be module-level functions to be worker-safe.

### F6 — Cached traces not bound to contract/registry/operator versions

**Finding:** `NeuralOp._trace_cache` keys traces only on input signature (`_signature`). It does not account for contract identity/version, registry version, or operator semantics/versions. After a contract or operator change, a stale trace may be replayed and produce a now-invalid result (only final validation catches some cases; intermediate assumptions may silently diverge).

**Resolution:** The cache key is now a fingerprint comprising: input signature + contract version + contract check identity + registry version + operator version set. `Registry` exposes `fingerprint()`. Any change to contract, registry, or operators invalidates the cache. On replay failure, the runtime falls back to adaptive execution against the remaining budget.

### F7 — Trace replay rebinds operands correctly (no fix needed)

**Finding:** `NeuralOp._replay_trace` re-initializes state with the new input (`register 0 = new input`) and replays actions by `Ref` index, so operands are rebound to the new input rather than retaining input-specific values. Confirmed correct for the lightweight reuse model.

**Resolution:** No code change. Documented as correct-by-construction; covered by test `test_adaptive_cache_replay_on_second_call`.

### F8 — Heuristic vs neural information parity (acceptable by design)

**Finding:** Both policies receive the same `WorkingState` (registers, step, `contract_output_type`, rejected set). The heuristic uses domain priority knowledge; the neural policy encodes registers/step. No private channel gives the heuristic more information than the neural policy. This is acceptable: the heuristic is a baseline, not the experimental subject.

**Resolution:** No code change. Documented. The neural policy's encoding now also includes `contract_output_type` and remaining budget for parity.

### F9 — Contract validation does not leak reference solution (no fix needed)

**Finding:** The runtime never inspects or exposes the reference implementation or held-out oracle. The contract `check` is caller-supplied; NCP treats it as an opaque predicate. Confirmed correct.

**Resolution:** No code change. Documented; the evaluation framework (M1) enforces separation between reference and NCP-permitted information.

### F10 — Silent heuristic substitution in NeuralPolicy

**Finding:** `NeuralPolicy` silently falls back to `HeuristicPolicy` when PyTorch is unavailable. Spec v0.2 forbids silently substituting heuristic behavior during neural-policy evaluation: a missing neural dependency must be explicit, not a silent behavior change.

**Resolution:** `NeuralPolicy` now requires PyTorch. Construction raises `ImportError` with a clear message when torch is absent unless `allow_fallback=True` is passed explicitly. The fallback is opt-in and experimental.

---

### F11 — Uncaught operator ExecutionError (found during abstention investigation)

**Finding:** `Runtime._execute_action` used `except NcpError: raise`, letting `ExecutionError`
from operators (e.g. REDUCE on an empty list) propagate as an unhandled exception instead of
being converted to a `Result` with `EXECUTION_ERROR` status. This violated the contract that
`try_call` never raises and `run` always returns a `Result`.

**Resolution:** `_execute_action` errors are now caught and converted to
`Result(Status.EXECUTION_ERROR, ...)`. No execution path raises an unhandled exception.

### F12 — Rejected RETURN terminates execution instead of continuing search

**Finding:** `Runtime._handle_return` recorded a rejected RETURN (adding the register index to
`failed_returns`) but then immediately returned `Status.EXECUTION_ERROR`, terminating the
execution loop. The comment said "continue searching" but the code did not. This caused valid
computations to fail: e.g. for `[-2, 4, 0, 7]`, REDUCE produced 9 (rejected), and the loop
terminated instead of trying FILTER→REDUCE to produce 11.

**Resolution:** A rejected RETURN now returns `None` from `_handle_return`, signaling `run()`
to `continue` the execution loop. The register index remains in `failed_returns`, so the
policy will not retry RETURN on it. Verified: `[-2, 4, 0, 7]` → 11, `[5]` → 5,
`[0, 0, 0]` → 0, `[-5, 10, 0, 3]` → 13.

### F13 — REDUCE on empty list causes repeated operator failures

**Finding:** `lists.reduce` had no precondition against empty lists. After FILTER produced
`[]`, the policy would select REDUCE on `[]`, which raised `ExecutionError`. This is a
wasted step and, combined with F11, could crash the runtime.

**Resolution:** Added `_reduce_non_empty` precondition to `lists.reduce`, so REDUCE on an
empty list is not a legal action. Empty-list handling becomes an explicit policy/abstention
decision rather than a silent operator failure.

### F14 — Heuristic policy infinite re-reduction loop

**Finding:** The heuristic prioritized REDUCE over FILTER. For `[-2, 4, 0, 7]`, it would
REDUCE the input list repeatedly, producing the same rejected scalar each time, until
registers were exhausted (max_registers=8).

**Resolution:** Reordered heuristic priorities: RETURN first, then REDUCE on derived
(non-input) lists, then REDUCE on input (only if not previously reduced), then FILTER on
input. The runtime tracks `reduced_registers` in `WorkingState` to prevent re-reducing the
same input. The policy is stateless; determinism is preserved.

---

## Resolutions implemented

All findings F1–F4 and F6–F14 are resolved. F5 and F7/F8/F9 are documented design positions
with no behavior change. The existing 69 v0.1 tests remain green.

### Post-fix computational coverage (positive-sum task)

| Input            | Expected | NCP result | Classification                        |
|------------------|----------|------------|---------------------------------------|
| `[-2, 4, 0, 7]`  | 11       | 11         | Solved (FILTER→REDUCE→RETURN)         |
| `[5]`            | 5        | 5          | Solved (REDUCE→RETURN)                |
| `[0, 0, 0]`      | 0        | 0          | Solved (REDUCE→RETURN)                |
| `[-5, 10, 0, 3]` | 13       | 13         | Solved (FILTER→REDUCE→RETURN)         |
| `[]`             | 0        | ABSTAIN    | Capability gap: no identity operator  |
| `[-8, -3, -1]`   | 0        | ABSTAIN    | Capability gap: no identity operator  |

The two abstentions are genuine capability limitations: no operator in the instruction set
can produce the identity value 0 from an empty list. These are honest abstentions, not bugs.

---

## Architectural decisions recorded

| Decision | Rationale |
|---|---|
| Keep v0.1 core semantics (s₀→aₜ→sₜ₊₁→bₜ₊₁) | Spec section 4; proven by 69 tests. |
| Runtime is the sole register mutator | Spec 03; enforced via effect classification + register-count invariant. |
| Policy selects actions only; contract validates | Separation of concerns; policy cannot declare success. |
| Budget metered per step/work/policy call/verification/guard | Strict resource accounting; no over-budget commit. |
| Cache fingerprinted by contract+registry+operator versions | Prevents stale replay after capability changes. |
| PyTorch is an explicit, optional dependency | No silent substitution; deterministic baseline always available. |
