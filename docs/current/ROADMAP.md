# Roadmap and research ideas

Milestones first, then an idea bank for people working on NCP. These ideas are unprioritized and unvalidated. Each one is phrased so it can be tested.

## Milestones

| Milestone | State | Exit criterion |
|---|---|---|
| M0 deterministic VM | done (v0.2) | runtime semantics + 69 tests |
| **v0.3.1 correctness & experimental integrity** | **done** | review findings fixed and pinned by tests; first full benchmark recorded |
| M2 learned closed-loop controller | next | `NEURAL_TRAINING_PROPOSAL.md` predictions evaluated |
| M3 uncertainty-preserving beams | stub | calibrated candidate sets; ECE reported |
| M4 crystallization | stub | reusable composite operators with provenance and invalidation |

## Idea bank

### Execution semantics
- **Typed register file with refinement types.** Contracts already carry predicates. Lift common ones (`nonempty`, `sorted`, `nonnegative`) into register *types* so preconditions become type checks, and legality pruning gets cheaper and provable.
- **Effect system beyond `pure`.** Add `reads(resource)` and `idempotent-write(resource)` effects. Operators would declare them, and contracts would allow them. This is the path to NCP doing useful work (I/O) while staying auditable.
- **Deterministic replay as a debugging primitive.** Traces are already replayable programs. Add `ncp replay <trace.json>` with a step debugger and a diff between two traces of the same intent.
- **Content-addressed values.** Register digests are already computed for purity checks. Use them as keys for a memo table across calls (pure ⇒ referentially transparent ⇒ safe to cache).

### Search and synthesis
- **E-graph saturation over the instruction set.** Observational-equivalence pruning is per-input. An e-graph with rewrite rules (`SORT∘SORT = SORT`, `UNIQUE∘SORT = SORT∘UNIQUE`, ...) prunes *syntactically* across inputs and gives canonical programs for crystallization.
- **Type-directed, bottom-up enumeration** (as in modern synthesizers) as a stronger baseline than BFS. If the learned controller can't beat it, that is the honest answer.
- **Counterexample-guided refinement (CEGIS).** The PBE baseline currently overfits (`is_sorted` ⇒ "filter even, compare"). Loop it: synthesize from *k* examples, test on fresh inputs, add the first counterexample, resynthesize.
- **Search as the policy's fallback.** When the policy's top-k actions all lead to rejected RETURNs, spend the remaining budget on bounded search from the current state. That gives an anytime solver with a learned prior.

### Learning
- **Verifier-cost-aware policies.** A RETURN costs verification. Train the policy to predict P(accept) per register and return only above a threshold, trading oracle calls for steps. Report a Pareto curve of oracle calls vs accuracy.
- **Intent as a learned embedding, not hashed n-grams.** Hashing is deterministic and dependency-free, which is right for now. A small frozen sentence encoder would test paraphrase robustness: "sum the positives" vs "add up values above zero".
- **Contrastive intent training.** Pairs of tasks with identical inputs and different intents (sum vs count vs max of positives) are exactly the cases the old encoder could not separate. Use them as hard negatives.
- **Curriculum by witness length.** Train on depth-1 programs, then depth-2, and so on. Measure whether held-out depth-4 accuracy improves over uniform sampling.

### Evaluation
- **Property-based testing of operators** with Hypothesis. Assert purity, output typing and cost monotonicity in input size for every registered operator. Turn the executor's runtime checks into proofs over generated inputs.
- **Mutation testing of the evaluator.** Inject known bugs: a budget gate that is off by one, a verifier that always accepts. Confirm the test suite catches each one. This is the "test the tests" step for the experimental-integrity claim.
- **Adversarial task generation.** Search for (task, input) pairs where the heuristic and the neural policy disagree, and add them to the suite.

### Engineering
- **Thread safety for `NeuralOp`.** Use a lock around the trace cache, or a copy-on-write bucket map. Then make the reentrancy claim explicitly.
- **Structured logging.** Emit one JSON line per step (trace id, action, cost, digest) so long benchmark runs are inspectable without re-running.
- **Packaging.** Split `ncp-core` (stdlib only) from `ncp[torch]` and `ncp-bench`. The import-graph test already enforces the boundary.

## Strategy (2026-12-11): runtime vs synthesis framing

A proposal was made to recast NCP as a "neural computational runtime" with graph routing and evolving memory. Our assessment, checked against current literature:

- **Already present:** exact operators with learned routing. Traces whose steps read earlier registers by reference already form dynamic computation graphs (DAGs). Graph routing changes scheduling, not what can be expressed, so it is an ablation, not a rewrite.
- **Missing, and supported by research:** compositional memory, meaning library learning (DreamCoder → LILO, Stitch, AbstractBeam; 2026 work on *prospective* compression, which optimizes libraries for future tasks).
- **Realistic intent handling:** some language model must read the intent. The current pattern (DSPy, "Compiled AI", 2026) is to use a model once at definition time and run deterministically on every call. NCP fits this pattern.
- **The bar to beat:** v0.3.1 neural held-out-task accuracy is 16% (no feedback). PBE gets 87–91%.

Order: (1) library learning from **verified** traces only, with promotion gated as in SECURITY.md; (2) the definition-time intent compiler; (3) held-out *function* transfer benchmark; (4) graph routing as an ablation.
