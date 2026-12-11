# Changelog

## 0.3.2 — Security hardening as a falsifiable design (2026-12-11)

All of it is driven by `tests/test_attacks.py` and checked by `scripts/mutation_check.py`; see `SECURITY.md`.

### Breaking
- `Contract.validation_level` defaults are fail-closed: no check means HEURISTIC, an undeclared check means PARTIAL, and SOUND must be declared. `check` is optional (type-only contracts). `VerificationOutcome` defaults to HEURISTIC.
- `NeuralOp(learn_from=SOUND)`: the adaptive cache learns only from results at or above that level.
- Policies receive a frozen `LedgerReading`, not the live `Ledger`.
- Operators must be deterministic (`Operator.deterministic`, default True; `False` is refused).

### Added
- `canonical_decision`: policy outputs are rebuilt from plain data before the guard sees them.
- `guarded_verify`: the kernel checks the output schema independently of the verifier, and verifier crashes or malformed outcomes reject.
- HMAC-sealed trace cache. A seal mismatch drops the whole cache.
- `Runtime(audit_determinism=True)`: re-runs each operator on copies and compares.
- `ProcessPolicy`: the controller runs in a separate process with a decision timeout.
- `tests/test_attacks.py` (45 attack tests, A1–A9), `scripts/mutation_check.py` (16 kernel mutants, all killed).

### Fixed (found by the attacks)
- A policy could refund its budget through the ledger it was handed.
- Non-Action policy decisions crashed `run()` (and so `try_call`).
- `OperatorLookup` leaked the live registry via a bound method, so operators and policies could register operators.
- A raising verifier escaped `try_call`, and a lenient verifier could accept a wrongly typed value.
- Weak contracts were labelled SOUND, and the cache learned from them (feedback poisoning).

## 0.3.1 — Correctness and experimental integrity (2026-12-11)

Response to the external review of `f8441e8`; finding-by-finding mapping in `REVIEW_RESPONSE_v0.3.1.md`.

### Breaking
- `Ledger.exceeded` now means *strictly over* a limit; spending exactly the budget sets `exhausted`, not `exceeded`.
- `Registry.register` refuses a duplicate `op_id` (pass `replace=True`); only `effect="pure"` operators register.
- `Contract` rejects unsupported type annotations (`ConfigurationError`); `validate_type` returns `False` for them.
- `NeuralPolicy` raises without PyTorch unless `allow_fallback=True`; `train_step(batch)` is real (behaviour cloning).
- Operator costs are input-dependent for list operators (`base + n × per-element`).
- New `Status.SECURITY_VIOLATION`.

### Added
- `ncp/executor.py` (single step semantics), `ncp/program.py` (guarded programs), `ncp/search.py` (BFS search, PBE), `ncp/training.py` (demonstrations, BC), `ncp/policies/features.py` (intent-conditioned features).
- `Action.op_id`; `IsolationMode` (TRUSTED/UNTRUSTED) and per-operator `trusted`; `Contract.semantic_id`, `Contract.validation_level`; `Result.provenance`, `Result.diagnostics`; `Trace.return_register`, `Trace.binding`; `CountingVerifier`.
- `benchmarks` package: feedback conditions, `SearchSolver`, `SynthesisSolver`, witness-based expressibility, corrected metrics, 21-task suite, `python -m benchmarks run`.
- 73 new tests, 142 total (adversarial budget, identity, isolation, strict contracts, cache invalidation, search independence, benchmark integration, oracle isolation, training, worker, architecture).

### Fixed
- Benchmark imports; budget success-path gaps; ignored supplied ledger; shared-state DFS; opcode-only operator selection; shallow read-only state; policy view sharing register objects; replay returning the last register; replay without legality checks; `ProcessWorker` sending the policy as the intent; coverage counting failures; type-only expressibility; `id()`-based fingerprints; duplicated heuristic helpers.

## 0.2.0
Deterministic VM, heuristic policy, neural stub, initial benchmark scaffolding (audit archived in `docs/archive/2026-12-10-v0.2-audit/`).
