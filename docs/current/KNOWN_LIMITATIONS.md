# Known limitations (v0.3.1)

- **No demonstrated neural advantage.** The behaviour-cloned policy is trained on search-synthesized programs and evaluated on held-out inputs and four held-out tasks. It hasn't been compared with an open-loop arm, isn't multi-seed, and its training accuracy of ~1.0 indicates overfitting. Benchmark numbers describe this checkpoint only.
- **Wall-clock limits are cooperative in-process.** They're checked between steps and at the commit gate, but a single slow operator or verifier can overrun before it's noticed. `ProcessWorker` gives a hard limit and requires picklable, module-level callables.
- **Memory accounting is an estimate.** It's a `sys.getsizeof` of each new register value plus one level of container contents, not process RSS.
- **TRUSTED isolation detects mutation; it doesn't prevent it.** A trusted operator that mutates its operand is caught (by a register digest compared before and after the call), and the step fails with `SECURITY_VIOLATION`. Mutation of *non-register* objects reachable from operands (e.g. a closure's captured state) isn't detected. Use UNTRUSTED for any operator you didn't write.
- **Value digests use `repr`.** Values whose `repr` omits state (or includes addresses) can defeat the purity check and the search's equivalence pruning. The built-in instruction set produces only numbers, bools, strings and lists of those.
- **Callable digests are best-effort.** `Contract.fingerprint()` hashes bytecode, constants, names, defaults and closure contents. It's stable across processes on the same Python version and may change across Python versions. Pass `semantic_id=` for a persistent identity.
- **Expressibility is bounded.** `False` means "no program of length ≤ `max_depth` (default 4) exists", not "inexpressible".
- **The search baseline is breadth-first with equivalence pruning.** It isn't a state-of-the-art synthesizer, so treat "beats search" as necessary, not sufficient.
- **The PBE baseline overfits small example sets.** For example, it synthesizes `filter(even); compare` for `is_sorted` from 4 examples. That is reported, not corrected; CEGIS is on the roadmap.
- **Not thread-safe.** `NeuralOp`'s trace cache and `CountingVerifier` are unsynchronized.
- **Stubs.** `ncp/uncertainty.py` (M3) and `ncp/library.py` (M4) still raise `NotImplementedError`. `OpenLoopNeural` and `DirectNeural` in `benchmarks/baselines.py` are interfaces for M2.
