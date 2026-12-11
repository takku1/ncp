"""Watchdog-controlled worker process for hard wall-time enforcement.

Python cannot pre-empt arbitrary in-process computation, so the in-process
runtime enforces ``wall_ms`` cooperatively (checked between steps and at the
commit gate).  When a *hard* wall-clock boundary is required, run the call in
a separate process with :class:`ProcessWorker`; the watchdog terminates it on
overrun.

Everything sent to the worker must be picklable: operator implementations,
cost functions, contract checks and the policy must be module-level
callables.  This is validated before a process is spawned.
"""

from __future__ import annotations

import multiprocessing as mp
import pickle
from typing import Any

from .budget import Budget
from .contracts import Contract
from .errors import ConfigurationError
from .result import Result, Status


def _worker_target(payload: bytes, queue) -> None:
    """Entry point executed inside the worker process."""
    try:
        from .runtime import Runtime

        data = pickle.loads(payload)
        rt = Runtime(registry=data["registry"], policy=data["policy"])
        result = rt.run(data["x"], intent=data["intent"], contract=data["contract"], budget=data["budget"])
        result.trace = None  # traces may hold unpicklable values; keep the summary
        queue.put(("ok", result))
    except BaseException as exc:  # noqa: BLE001 - surface any worker failure
        queue.put(("err", repr(exc)))


class ProcessWorker:
    """Run a :class:`~ncp.Runtime` call in an isolated process with a watchdog."""

    def __init__(self, runtime, timeout_ms: float):
        self.runtime = runtime
        self.timeout_ms = timeout_ms

    def run(self, x: Any, intent: str, contract: Contract, budget: Budget) -> Result:
        try:
            payload = pickle.dumps(
                {
                    "registry": self.runtime.registry,
                    "policy": self.runtime.policy,
                    "x": x,
                    "intent": intent,
                    "contract": contract,
                    "budget": budget,
                }
            )
        except Exception as exc:
            raise ConfigurationError(
                f"ProcessWorker payload is not picklable ({exc!r}); use module-level "
                "functions for operators, cost functions, checks and policies"
            ) from exc

        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        process = ctx.Process(target=_worker_target, args=(payload, queue))
        process.start()
        process.join(timeout=self.timeout_ms / 1000.0)

        if process.is_alive():
            process.terminate()
            process.join()
            return Result(
                Status.BUDGET_EXCEEDED,
                reason=f"wall-time watchdog exceeded {self.timeout_ms} ms",
                costs={"wall_ms": self.timeout_ms, "exceeded": True},
            )
        try:
            kind, data = queue.get(timeout=1.0)
        except Exception:
            return Result(Status.EXECUTION_ERROR, reason="worker exited without a result")
        if kind == "ok":
            return data
        return Result(Status.EXECUTION_ERROR, reason=f"worker failure: {data}")


def run_in_process(runtime, x, intent, contract, budget) -> Result:
    """Run the bounded loop in the current process (default, testable path)."""
    return runtime.run(x, intent=intent, contract=contract, budget=budget)
