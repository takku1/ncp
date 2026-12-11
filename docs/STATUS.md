# NCP — Status

**Last Updated:** 2026-12-11

## Current Phase
v0.3.2 security hardening (falsifiable design, `docs/current/SECURITY.md`) is done: 45 attack tests; 16/16 kernel mutants killed; 187 tests. Next: M2 (library learning and the definition-time intent compiler).

## Active Focus
- An adversarial test suite: a compromised controller, poisoned cache, tampered traces, nondeterministic operators, resource abuse. Every claim in SECURITY.md has an attack test.
- Next research step (see ROADMAP § Strategy): library learning, then an intent compiler that runs once at definition time, then held-out *function* transfer.

## Architecture Summary
NCP is a bounded runtime. Its policy picks typed, exact operators one at a time, and every step goes through a single executor, which applies cost, identity, isolation, purity and output-type checks. Results are accepted only by a contract verifier behind one budget commit gate. Baselines run through the same executor, which keeps comparisons fair: enumerative search, PBE synthesis, and a behaviour-cloned neural policy. The policy is untrusted: authority comes from the contract and the registry, never from the controller.

## Key Decisions
- One executor and one commit gate for every path (runtime, replay, search, training).
- Every result carries its assurance level (reference / property / type-only). Adaptive reuse never learns from type-only results.
- Pivot framing: keep the exact-operator substrate and add library learning ("compositional memory"). Graph routing is only an ablation.
- No neural advantage is claimed. At v0.3.1 the neural policy scores 16% on held-out tasks without feedback, and PBE scores 87–91%.

## Measured (v0.3.1, 25 trials, seed 0)
`docs/current/benchmarks/RESULTS.md`. Without feedback, compositional accuracy is: PBE 87%, neural-bc 57%, heuristic 19%, search 19%.

## Deprecated/Legacy
- `docs/archive/2026-12-10-v0.2-audit/AUDIT.md`: it claimed fixes (F2, F3, F10) that the code didn't contain.
- The old DFS baseline was replaced by `ncp/search.py`. The `id()`-based fingerprints are gone.
- `uncertainty.py` and `library.py` are stubs (M3/M4).
