# Changelog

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
