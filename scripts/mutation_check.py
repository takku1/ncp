"""Mutation check for NCP's security kernel: "test the tests".

Each mutant disables one defence.  The test suite must fail for every
mutant; a surviving mutant is a defence that no test actually exercises.

    python scripts/mutation_check.py            # all mutants
    python scripts/mutation_check.py M03 M07    # selected mutants

Source files are restored after each mutant (also on Ctrl-C).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# id, file, exact text, replacement, what it breaks
MUTANTS = [
    ("M01", "ncp/budget.py", "        return not self.over_limit()\n\n    def can_afford_work",
     "        return True\n\n    def can_afford_work", "commit gate always open"),
    ("M02", "ncp/budget.py", "        self.steps_used += max(0, int(units))",
     "        self.steps_used += int(units) if units > 0 else 0\n        self.steps_used -= 0 if units > 0 else 1",
     "step charging can refund"),
    ("M03", "ncp/executor.py", "    if state.register_digests() != before:",
     "    if False and state.register_digests() != before:", "purity check off"),
    ("M04", "ncp/executor.py", "    if not validate_type(value, op.output_type):",
     "    if False and not validate_type(value, op.output_type):", "operator output typing off"),
    ("M05", "ncp/executor.py", "        if value_digest(again) != value_digest(value):",
     "        if False:", "determinism audit off"),
    ("M06", "ncp/api.py", "            if LEVEL_RANK.get(result.validation_level, -1) >= LEVEL_RANK[self.learn_from]:",
     "            if True:", "cache learns from unverified results"),
    ("M07", "ncp/api.py", "        if not self._seal_ok(trace):", "        if False:", "memory seal not checked"),
    ("M08", "ncp/runtime.py", "                action = canonical_decision(decision)",
     "                action = decision", "raw policy objects trusted"),
    ("M09", "ncp/verifier.py", "    if not validate_type(output, contract.output_type):",
     "    if False:", "kernel output schema check off"),
    ("M10", "ncp/registry.py", "        if not operator.deterministic:", "        if False:",
     "nondeterministic operators registrable"),
    ("M11", "ncp/runtime.py", "        view.registers = copy.deepcopy(view.registers)", "        pass",
     "policy sees live register objects"),
    ("M12", "ncp/contracts.py", '            object.__setattr__(self, "validation_level", PARTIAL)',
     '            object.__setattr__(self, "validation_level", SOUND)', "undeclared checks labelled sound"),
    ("M13", "ncp/runtime.py", "            raise ExecutionFault(\"illegal\", f\"illegal action {action.op.value} ({action.op_id})\")",
     "            return action", "guard accepts unlisted op_id actions"),
    ("M14", "ncp/runtime.py", "LedgerReading.of(ledger))", "ledger)", "policy gets the live ledger"),
    ("M15", "ncp/state.py", "            ops = MappingProxyType({o.op_id: o for o in all_ops()}) if all_ops else MappingProxyType({})",
     "            ops = registry", "operator lookup leaks the registry"),
    ("M16", "ncp/budget.py", "        self.work_used += max(0, int(units))", "        self.work_used += int(units)",
     "negative work charges refund"),
]


def run_suite() -> tuple[bool, str]:
    p = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider",
                        "--deselect", "tests/test_attacks.py::test_A5_results_independent_of_hash_seed"],
                       cwd=ROOT, capture_output=True, text=True, timeout=1800)
    tail = [l for l in p.stdout.splitlines() if l.startswith(("FAILED", "ERROR"))]
    return p.returncode == 0, (tail[0] if tail else p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "")


def main(argv: list[str]) -> int:
    chosen = [m for m in MUTANTS if not argv or m[0] in argv]
    survivors = []
    for mid, rel, old, new, what in chosen:
        path = ROOT / rel
        src = path.read_text(encoding="utf-8")
        if src.count(old) != 1:
            print(f"{mid} SKIP  pattern not unique/absent in {rel} ({what})")
            survivors.append(mid)
            continue
        t0 = time.time()
        try:
            path.write_text(src.replace(old, new, 1), encoding="utf-8")
            passed, detail = run_suite()
        finally:
            path.write_text(src, encoding="utf-8")
        verdict = "SURVIVED" if passed else "killed"
        if passed:
            survivors.append(mid)
        print(f"{mid} {verdict:8s} {what:45s} {time.time() - t0:5.0f}s  {detail[:90]}", flush=True)
    print(f"\n{len(chosen) - len(survivors)}/{len(chosen)} mutants killed"
          + (f"; survivors: {', '.join(survivors)}" if survivors else ""))
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
