# NCP architecture (v0.3.1)

## One loop, one executor

```
            ┌──────────── Policy (sees a deep-copied fork + read-only op lookup)
            │  select(state, legal, ledger) -> Action
            ▼
 Runtime.run ── Registry.legal_actions ──► Runtime.bind (guard: exact op_id) ──┐
     │                                                                         │
     │   non-terminal ──► executor.execute_action ──► executor.apply_step      │
     │                     (cost → isolation → purity check → type check)     │
     │   RETURN ───────► verification charge → commit gate → Verifier → commit gate
     ▼
  Result(status, value, costs, trace, provenance, diagnostics)
```

Every path that runs an operator — the policy loop (`runtime.py`), cached-trace replay and synthesized programs (`program.py`), enumerative search (`search.py`) and demonstration rollout (`training.py`) — goes through `executor.execute_action` / `apply_step`. There is one cost function (`Registry.action_cost`) and one commit rule (`Ledger.commit_allowed`). That is what makes the baselines comparable to the policy: they cannot be cheaper or more permissive by construction.

## Modules

| Module | Responsibility |
|---|---|
| `actions.py` | `Opcode`, `Ref`/`Lit` operands, `Action` (with exact `op_id`), structural keys |
| `contracts.py` | Fail-closed type validation, `Contract`, process-stable fingerprints |
| `budget.py` | `Budget` (immutable limits), `Ledger` (headroom vs exceeded, commit gate) |
| `state.py` | `WorkingState` (only the runtime writes), `ReadOnlyState` snapshot, `IsolationMode`, `fork()` |
| `registry.py` | Operator registration (unique ids), cost model, legal-action enumeration, content fingerprint |
| `executor.py` | The single definition of executing a step |
| `runtime.py` | Bounded policy loop, guard, RETURN handling |
| `program.py` | Straight-line programs; guarded execution (`run_program`) |
| `api.py` | `NeuralOp`: callable primitive + bound, guarded adaptive trace cache |
| `search.py` | Breadth-first enumerative search (witnesses, matched-budget baseline, PBE) |
| `training.py` | Demonstrations from search + behaviour cloning |
| `policies/` | `HeuristicPolicy`, `NeuralPolicy` (torch, optional), `features.py` (torch-free) |
| `worker.py` | Process isolation with a hard wall-clock watchdog |
| `benchmarks/` | Tasks, domains, feedback conditions, solvers, metrics, suite, CLI |

## Design qualities, and where each is enforced

| Quality | What it means here | Enforced by / tested in |
|---|---|---|
| **Pure** operators | Output depends only on operands; no I/O, no mutation | Only `effect="pure"` registers; register digests checked around every call (`test_trusted_mode_detects_operand_mutation…`) |
| **Deterministic** | Same input, budget and policy ⇒ same trace | Greedy policies; sorted enumeration; stable hashing (no `hash()`); `test_search_is_deterministic` |
| **Idempotent** steps | Re-running a pure step adds nothing | `Registry(prune_repeats=True)` never re-offers an executed action key |
| **Encapsulated** | Operators/policies cannot reach live state | `ReadOnlyState` holds no `WorkingState` reference; policy view is a deep copy (`test_operators_cannot_reach_live_state`, `test_policy_mutating_its_view…`) |
| **Invariant-preserving** | No over-budget commit; only legal actions run; only the runtime writes registers | `Ledger.commit_allowed`, `Runtime.bind`, `apply_step`; `test_budget_adversarial.py` |
| **Atomic** commit | A result is either fully accepted or not at all | Value is attached to `Result` only after both commit-gate checks |
| **Hermetic** core | No ambient dependencies | Core imports neither `benchmarks` nor `torch` (only `policies/neural.py` does); caller input deep-copied (`test_core_is_hermetic`) |
| **Acyclic** | No import cycles | `test_core_import_graph_is_acyclic` |
| **Decoupled** | Runtime depends on protocols, not implementations | `Verifier`, `Meter` protocols; runtime never imports `policies` (`test_runtime_does_not_import_policies`) |
| **Fail-closed** | Unknown means "no" | Unsupported annotations rejected; unpriceable action cost is "unaffordable", never free |
| **Orthogonal** | Isolation, cost, identity are independent axes | Per-operator `trusted`, `cost_fn`, `op_id` combine freely |
| **Backwards-compatible** | v0.2 call sites keep working | `Action` without `op_id` still binds when unambiguous; all 69 original tests pass (2 updated for the exhausted-vs-exceeded semantics, 1 for the real `train_step`) |
| **Reentrant / thread-safe** | Not claimed | `NeuralOp`'s cache and `CountingVerifier` are unsynchronized; use one `NeuralOp` per thread (see Known limitations) |

## Information boundaries

* The **policy** sees: intent, a deep copy of the registers, step, failed-RETURN indices, the expected output *type*, the legal actions, the ledger. It never sees the contract's check, the verifier, or any reference.
* The **verifier** sees the contract. Under ORACLE feedback the check computes the reference answer, so every RETURN is oracle access; benchmarks count and label it.
* The **evaluator** alone runs references and witness search.
