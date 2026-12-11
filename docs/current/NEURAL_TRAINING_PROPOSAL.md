# Proposal: M2 — does intermediate feedback help a learned executor?

## The question

Train **one network** and run it two ways under identical budgets:

* **Closed loop (NCP):** pick one action, execute it, observe the new register, pick the next.
* **Open loop:** predict the entire action sequence from the initial state, then execute it blindly.

If closed loop wins on **correctness, generalization or recovery at comparable compute**, NCP has its first real result. If it doesn't, NCP is an interface around program synthesis, and we should say so.

## Why this is the right next experiment

v0.3.1 makes it measurable. The evaluator is trustworthy now: one executor, one cost model, one commit gate, explicit feedback conditions, and witness-based expressibility. The policy can also tell tasks apart, because the features include intent, operator identity and register summaries. Uncertainty beams and crystallization are optimizations on top of a controller that doesn't exist yet.

## Design

**Shared model.** Use the `ncp/policies/neural.py` scorer (state net × action net → score over the legal set). The open-loop variant gets an autoregressive decoder over *the same action vocabulary*. At step *t* it conditions on the intent, the initial state and actions 1..t−1, but **not** on observed register values (register summaries are masked to their step-0 values). Everything else is identical: parameter count ±5%, the same training demonstrations, the same optimizer and epochs.

**Data.** Demonstrations are search-synthesized programs rolled out through the real runtime (`ncp/training.py`). Splits:

| Split | Purpose |
|---|---|
| train inputs (stream `seed+2_000_029`) of *train tasks* | fit |
| test inputs (stream `seed`) of *train tasks* | input generalization |
| test inputs of *held-out tasks* (never seen in training; already 4 in the suite) | intent generalization |
| length-shifted inputs (lists of length 8–16, trained on 0–7) | size generalization |

**DAgger, not just behaviour cloning.** BC compounds errors off the demonstration manifold. On round *k*, run the policy, and at every visited state ask the search oracle for a shortest completion. Add those labels and retrain. This is training-time supervision only, so the evaluator never sees it. Report BC and DAgger separately.

**Conditions** (all already implemented in `benchmarks/`): `oracle`, `property`, `none`. The headline metric is **accuracy under `none` feedback on held-out tasks**, because there neither the verifier nor the training set can do the work.

**Recovery test.** Inject a fault: at step *t*, replace the policy's action with a random legal one. Measure P(success | perturbed). Closed loop can notice and repair the state; open loop cannot. This is the cleanest test of what "intermediate feedback" buys.

**Compute accounting.** Report the ledger's work units *and* wall-clock time *and* FLOPs per decision. Report training compute (search nodes, epochs) separately. Compare against `search(x4)` and `pbe(k=4)` at matched work.

## Pre-registered predictions and kill criteria

1. Closed loop ≥ open loop + 10 points accuracy on held-out tasks under `none` feedback. Otherwise, feedback isn't buying generalization.
2. Closed loop recovery rate ≥ 2× open loop. Otherwise, feedback isn't buying robustness.
3. Closed loop at ≤ 1× the work of `search` matches or beats `search(x4)` accuracy. Otherwise, a learned controller isn't worth more than brute force here.

If all three fail, write that up as the result and stop adding neural features to NCP.

## Statistics

* Five seeds per condition, 200 test inputs per task.
* Report means with bootstrap 95% CIs over inputs.
* Paired comparisons use the same inputs across arms: McNemar's test per task, Holm-corrected across tasks.
* No metric is dropped after the fact. Every arm's full `results.json` is committed.

## Work plan

| Step | Deliverable |
|---|---|
| 1 | `OpenLoopNeural` decoder sharing the encoder; masking test proving it can't see post-step registers |
| 2 | DAgger loop in `ncp/training.py`, with the search oracle as expert |
| 3 | Length-shift and fault-injection domains in `benchmarks/` |
| 4 | Multi-seed runner + CI/McNemar report in `python -m benchmarks` |
| 5 | Write-up against the predictions above |

## Out of scope for M2

LLM-provided intents, natural-language paraphrase robustness, uncertainty beams (M3) and crystallization (M4).
