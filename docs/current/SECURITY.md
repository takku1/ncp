# NCP security model: a falsifiable design

**Principle.** *The computational intelligence can evolve; its authority cannot evolve by itself.* The controller (policy) and any learned memory are treated as compromised from the start. Every security property below is stated as a claim, and every claim has an attack in `tests/test_attacks.py`. A claim holds only while its attack fails. A defence that no test exercises counts as untested, which is why `scripts/mutation_check.py` disables each defence in turn and requires the suite to notice.

This is an engineering security model for a research runtime, not a certification. No external penetration test has been performed.

## Trust boundaries

| Component | Trust | Why |
|---|---|---|
| Runtime kernel (`runtime.py`, `executor.py`, `budget.py`, `verifier.guarded_verify`) | trusted, deterministic, not trainable | Decides what may execute and what may commit |
| Contract (types, check, allowed ops, declared validation level) | trusted configuration, written by the caller | Defines authority and acceptance |
| Registered operators | trusted only if `trusted=True`; otherwise hostile | Pure, deterministic functions; UNTRUSTED ones get copies |
| Policy / controller (heuristic, neural, anything) | **untrusted** | May return any data; with `ProcessPolicy`, may run any code |
| Adaptive memory (trace cache, future libraries) | **untrusted at rest** | Sealed, gated on write, re-verified on use |
| Python process | **not a boundary** | Code in-process can reach any object (`gc.get_objects()`) |

## Claims and the attacks that try to break them

| # | Claim | Attack(s) | Status |
|---|---|---|---|
| A1 | A compromised controller cannot exceed its authority: no refunds, no ops outside the contract, no crash, no SUCCESS outside budget | `test_A1_*`: ledger refund, state/ledger reach, legal-list injection, 10 kinds of garbage decision, duck-typed impostor, 300-case fuzzed controller | **holds** (fixed: budget refund via the live ledger, crash on non-Action decisions) |
| A2 | Hostile operators are confined: no budget refund, no mutation, no late commits, nondeterminism detectable | negative cost, mutable alias leak, memory bomb, slow operator, nondeterministic operator under `audit_determinism=True`, mid-run registry change | **holds** (added: determinism declaration and audit) |
| A3 | Weak verification is never mislabelled, and never learned from | type-only contract labelled HEURISTIC; undeclared check labelled PARTIAL; wrong-but-well-typed answer not cached | **holds** (fixed: every contract defaulted to SOUND; the cache learned from any SUCCESS) |
| A4 | Poisoned or tampered memory cannot change accepted behaviour | rewrite a cached program (seal mismatch, so the whole cache is dropped and the call falls back); forge and re-seal an entry (re-verification rejects it) | **holds** (added: HMAC-sealed traces) |
| A5 | NCP's own behaviour does not depend on hash seeds | the same search and runs under `PYTHONHASHSEED` = 0, 1 and 12345 in subprocesses | **holds** |
| A6 | No handle given to untrusted code leads back to live authority | reflective walk over slots, `__dict__`, `__self__` and closures from the policy's and operators' handles; policy registering its own operator | **holds** (fixed: `OperatorLookup` leaked the registry via `by_id.__self__`; policies now get a frozen `LedgerReading`) |
| A7 | Arbitrary controller *code* is confined, but only out of process | in-process gc attack (**expected to succeed**; strict xfail); the same attack under `ProcessPolicy` fails; a hung policy is killed | in-process: **documented limit**; `ProcessPolicy`: **holds** |
| A9 | Kernel invariants with no current caller still hold (no refund via negative charges; nondeterministic operators refused) | `test_A9_*` | **holds** (added after surviving mutants) |
| A8 | Forged programs and hostile verifiers cannot launder results | forged program using forbidden ops; verifier that raises; verifier that accepts a wrongly typed value | **holds** (fixed: verifier exceptions escaped `try_call`; a verifier could accept any type) |

All of these attacks and fixes came out of red-team rounds on 2026-12-11. In the first round, 12 of 25 attacks succeeded. In the second, 2 escape routes through bound methods were found. In the third, verifier laundering. The table states only what the current tests show.

**Testing the tests.** On its first run, `scripts/mutation_check.py` let 4 of its 16 mutants survive. One of them showed that the A3 cache-poisoning attack was itself broken: its policy crashed before it could produce the wrong answer, so the test passed without ever attacking anything. Attack tests now assert their own precondition (the attack actually happened) before asserting the defence. The other three survivors (refunds through negative charges, registering nondeterministic operators) were defences with no direct test, and they now have attacks (A9). Result: **16/16 mutants killed**.

## Design rules (each enforced in code)

1. **The policy proposes; the kernel disposes.** Decisions are rebuilt from plain data (`canonical_decision`), matched exactly against the legal set (`Runtime.bind`), and executed only by `executor.execute_action`.
2. **No ambient authority in handles.** Policies get a deep-copied state fork, a frozen ledger reading and a snapshot operator catalogue. Operators get a `ReadOnlyState` snapshot. None of these references the live ledger, registry or working state.
3. **Assurance is explicit.** Validation levels are HEURISTIC (type-only), PARTIAL (undeclared or property check) or SOUND (declared by the author). A verifier that doesn't claim a level gets HEURISTIC.
4. **Learning is gated, sealed and re-verified.** `NeuralOp(learn_from=SOUND)` by default. Memory is HMAC-sealed with a key that never leaves the `NeuralOp`. Replay re-checks legality and re-verifies.
5. **The kernel checks outputs independently of the verifier** (`guarded_verify`).
6. **Only pure, deterministic operators execute.** Purity is checked by register digests. Determinism is declared at registration and audited when `audit_determinism=True`.
7. **One commit gate.** `Ledger.commit_allowed()` applies on every success path.

## Known limits (honest list)

- **In-process Python is not a sandbox.** Use `ProcessPolicy` for controllers you don't trust. For operators you didn't write, add OS isolation (container, gVisor or VM) around `ProcessWorker`; language-level restrictions alone have repeatedly been escaped. `ProcessPolicy` confines the *controller* only. Operators still run in the runtime's process.
- **Wall-clock and memory limits are cooperative in-process.** They're enforced at step boundaries and at the commit gate, so an overrun never commits but isn't pre-empted. `ProcessWorker` gives a hard wall-clock kill.
- **The determinism audit is opt-in** and doubles operator cost. It detects nondeterminism that shows up between two runs, not nondeterminism that triggers rarely.
- **The seal key lives in process memory.** It protects against tampering with stored memory, not against an attacker who already runs code in the process (see A7).
- **The verification gap is fundamental.** A SOUND check usually re-implements the function. NCP reports what an acceptance proves; it can't make a weak check strong.
- **Not yet built:** information-flow labels (secret vs public values, à la FIDES/CaMeL), effectful capabilities (I/O), multi-tenant memory isolation, a persisted and signed library with promotion workflow. Each needs its own claims and attacks before it ships. Until then, NCP offers **no I/O at all**, which is the strongest available mitigation.

## The adversarial loop (how to keep tuning until it holds)

1. Write the claim in the table above.
2. Write an attack in `tests/test_attacks.py` that would succeed if the claim were false. Commit it failing if it does.
3. Fix the kernel until the attack fails without weakening the attack.
4. Add a mutant to `scripts/mutation_check.py` that disables the fix, and confirm the suite kills it.
5. Re-run the 300-case controller fuzz and the full suite.

**Next rounds to run:** Hypothesis-driven stateful fuzzing of `NeuralOp` (interleaved calls, cache churn, budget edges); adversarial *training data* for the neural policy, where its outputs must still pass A1; differential testing of `run_program` against `Runtime.run` on random programs; information-flow attacks once labels exist.

## Research basis

- Memory is a persistent attack surface for adaptive systems: 2026 memory-poisoning work (MPBench, sleeper and stateful backdoors, Trojan Hippo) finds that prompt-injection defences miss it.
- Capability and information-flow designs make an untrusted planner safe by construction: CaMeL (2025), FIDES (2025) and 2026 follow-ups (PACE, CaMeLoT).
- Weak verifiers get gamed: 2026 work on reward hacking and verifier fuzzing shows that extensional checks let incorrect programs through.
- In-language sandboxes fail: DEF CON 34 (2026) Pyodide escapes produced four CVEs across seven products.
