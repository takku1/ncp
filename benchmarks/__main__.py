"""Command-line benchmark runner.

    python -m benchmarks run [--trials 25] [--seed 0] [--out DIR] [--tasks a,b] [--no-neural]

Writes ``results.json`` (summaries + per-input records) and ``RESULTS.md``
(tables) to ``--out``.  Every number in RESULTS.md is computed from the
records in results.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import ncp
from ncp import Budget, Registry
from ncp.ops import register_all
from ncp.policies import HeuristicPolicy
from ncp.search import SearchLimits

from .baselines import RandomPolicy
from .evaluator import Experiment, PolicySolver, ReferenceEvaluator, SearchSolver, SynthesisSolver
from .suite import build_suite
from .tasks import FeedbackCondition, TaskCategory

HELD_OUT_TASKS = ("sum_even", "count_distinct", "all_nonnegative", "range_width")
BUDGET = Budget(steps=16, work_units=5000, wall_ms=2000, policy_calls=64)


def _train_neural(registry, tasks, seed, held_out, log):
    from ncp.policies import NeuralPolicy
    from ncp.runtime import Runtime
    from ncp.training import TrainingReport, TrainingTask, collect_demonstrations, train_behaviour_cloning

    rt = Runtime(registry=registry)
    rng_seed = seed + 2_000_029  # disjoint from test (seed) and PBE train (seed+1_000_003) streams
    ttasks = []
    for t in tasks:
        if t.name in held_out or t.category is TaskCategory.UNSUPPORTED:
            continue
        inputs = t.input_domain.generate(random.Random(rng_seed), 24)
        ttasks.append(TrainingTask(t.name, t.intent, t.contract(FeedbackCondition.ORACLE), inputs, t.reference))
    report = TrainingReport()
    demos = collect_demonstrations(rt, ttasks, BUDGET, SearchLimits(max_depth=4, max_nodes=20000), report)
    policy = NeuralPolicy(seed=seed)
    train_behaviour_cloning(policy, demos, epochs=40, batch_size=32, seed=seed, report=report)
    log(f"  neural: {report.demonstrations} demos from {report.tasks_with_program} tasks, "
        f"train acc {report.train_accuracy:.3f}, loss {report.final_loss:.3f}, {report.wall_s:.1f}s")
    return policy, report


def run(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(m, flush=True)  # noqa: E731

    registry = Registry()
    register_all(registry)
    suite = build_suite()
    tasks = suite.all()
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t.name in wanted]

    t_start = time.perf_counter()
    solvers = [
        ("heuristic", lambda: PolicySolver("heuristic", lambda t, r: HeuristicPolicy())),
        ("random", lambda: PolicySolver("random", lambda t, r: RandomPolicy(args.seed, return_bias=0.25))),
        ("search", lambda: SearchSolver(max_depth=4, max_nodes=20000)),
        ("search-x4", lambda: SearchSolver(max_depth=4, max_nodes=20000, budget_scale=4)),
        ("pbe", lambda: SynthesisSolver(k=4, max_depth=4, max_nodes=20000)),
    ]
    training = None
    if not args.no_neural:
        try:
            policy, training = _train_neural(registry, suite.all(), args.seed, HELD_OUT_TASKS, log)
            solvers.append(("neural-bc", lambda: PolicySolver("neural-bc", lambda t, r: policy)))
        except Exception as exc:  # torch missing etc. -- recorded, not hidden
            log(f"  neural: skipped ({exc!r})")
            training = {"skipped": repr(exc)}

    reports = []
    for task in tasks:
        evaluator = ReferenceEvaluator(task, registry, SearchLimits(max_depth=4, max_nodes=20000))
        conditions = [FeedbackCondition.ORACLE, FeedbackCondition.NONE]
        if task.property_check is not None:
            conditions.insert(1, FeedbackCondition.PROPERTY)
        for cond in conditions:
            for name, make in solvers:
                rep = Experiment(task, make(), registry, cond, BUDGET, args.seed, evaluator).run(args.trials)
                reports.append(rep)
        log(f"  {task.name:16s} done ({time.perf_counter() - t_start:.1f}s)")

    meta = {
        "ncp_version": ncp.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": args.seed,
        "trials_per_cell": args.trials,
        "budget": BUDGET.to_dict(),
        "held_out_tasks": list(HELD_OUT_TASKS),
        "training": training.to_dict() if hasattr(training, "to_dict") else training,
        "wall_s": round(time.perf_counter() - t_start, 1),
    }
    payload = {"meta": meta, "reports": [r.to_dict(include_results=True) for r in reports]}
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=repr), encoding="utf-8")
    (out / "RESULTS.md").write_text(render_markdown(meta, [r.summary() for r in reports]), encoding="utf-8")
    log(f"wrote {out / 'results.json'} and {out / 'RESULTS.md'} in {meta['wall_s']}s")
    return 0


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def render_markdown(meta: dict, rows: list[dict]) -> str:
    solvers = list(dict.fromkeys(r["solver"] for r in rows))
    L = [
        "# NCP v0.3.1 benchmark results",
        "",
        f"Generated by `python -m benchmarks run --trials {meta['trials_per_cell']} --seed {meta['seed']}` "
        f"(NCP {meta['ncp_version']}, Python {meta['python']}, {meta['wall_s']}s). "
        "Every number is computed from `results.json` in this folder.",
        "",
        f"Budget per call: `{meta['budget']}`. Held-out tasks for the neural policy "
        f"(never trained on): {', '.join(meta['held_out_tasks'])}.",
        "",
        "**Definitions.** coverage = successful returns / attempts; accuracy = correct / attempts; "
        "false acc. = accepted but wrong; expr. = inputs with a witness program (evaluator search, depth <= 4). "
        "`oracle` feedback means every RETURN is checked against the reference (oracle-assisted); "
        "`property` uses an independent checker; `none` is type-only (no correctness feedback).",
        "",
    ]
    if isinstance(meta.get("training"), dict) and "demonstrations" in meta["training"]:
        tr = meta["training"]
        L += [f"Neural policy training: {tr['demonstrations']} demonstrations from "
              f"{tr['tasks_with_program']} tasks, train accuracy {tr['train_accuracy']}, "
              f"final loss {tr['final_loss']}, {tr['wall_s']}s, {tr['search_nodes']} search nodes.", ""]

    for cond in ("oracle", "property", "none"):
        sub = [r for r in rows if r["condition"] == cond]
        if not sub:
            continue
        L += [f"## Accuracy by category, `{cond}` feedback", "",
              "| category | " + " | ".join(solvers) + " |", "|---|" + "---|" * len(solvers)]
        for cat in [c.value for c in TaskCategory]:
            cells = []
            for s in solvers:
                rs = [r for r in sub if r["category"] == cat and r["solver"] == s]
                att = sum(r["attempts"] for r in rs)
                cor = sum(r["correct"] for r in rs)
                cells.append(_pct(cor / att) if att else "-")
            if any(c != "-" for c in cells):
                L.append(f"| {cat} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## Behaviour on inputs with no witness program", "",
          "Share of such inputs where the solver did *not* return a value (abstained or failed). "
          "Higher is better: there is no correct program to find.", "",
          "| condition | " + " | ".join(solvers) + " |", "|---|" + "---|" * len(solvers)]
    for cond in ("oracle", "none"):
        cells = []
        for s in solvers:
            rs = [r for r in rows if r["condition"] == cond and r["solver"] == s]
            n = sum(r["unsupported_inputs"] for r in rs)
            ok = sum(r["correct_abstention_rate"] * r["unsupported_inputs"] for r in rs)
            cells.append(_pct(ok / n) if n else "-")
        L.append(f"| {cond} | " + " | ".join(cells) + " |")
    L.append("")
    held = set(meta.get("held_out_tasks", []))
    if any(r["solver"] == "neural-bc" for r in rows):
        L += ["## Neural policy: trained tasks vs held-out tasks", "",
              "| condition | trained-task accuracy | held-out-task accuracy |", "|---|---|---|"]
        for cond in ("oracle", "none"):
            def acc(pred):
                rs = [r for r in rows if r["solver"] == "neural-bc" and r["condition"] == cond and pred(r)]
                att = sum(r["attempts"] for r in rs)
                return _pct(sum(r["correct"] for r in rs) / att) if att else "-"
            L.append(f"| {cond} | {acc(lambda r: r['task'] not in held and r['category'] != 'unsupported')} "
                     f"| {acc(lambda r: r['task'] in held)} |")
        L.append("")

    L += ["## Per task", "",
          "| task | category | condition | solver | expr. | coverage | accuracy | false acc. | abstain | failed | mean work |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(
            f"| {r['task']} | {r['category']} | {r['condition']} | {r['solver']} | "
            f"{r['expressible_inputs']}/{r['attempts']} | {_pct(r['coverage'])} | {_pct(r['accuracy'])} | "
            f"{r['false_acceptances']} | {r['abstentions']} | {r['failed_executions']} | {r['mean_work']} |"
        )
    L += ["", "## Synthesized programs (pbe, oracle condition)", ""]
    for r in rows:
        if r["solver"].startswith("pbe") and r["condition"] == "oracle":
            L.append(f"- `{r['task']}`: {r['setup_costs'].get('program') or 'none found'}")
    L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m benchmarks")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the v0.3.1 suite")
    r.add_argument("--trials", type=int, default=25)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default="docs/current/benchmarks")
    r.add_argument("--tasks", default="")
    r.add_argument("--no-neural", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "run":
        return run(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
