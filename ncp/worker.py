"""Watchdog-controlled worker process for hard wall-time enforcement.

Python thread timeouts alone cannot terminate arbitrary computation, so
a :class:`NCP` call that requires a hard ``wall_ms`` limit is run in a
separate process and terminated by the watchdog if it overruns.

For the common in-process case (tests, deterministic VM) use
:func:`run_in_process`; use :class:`ProcessWorker` when a hard wall-clock
boundary is required.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import time
from typing import Any, Callable

from .budget import Budget
from .contracts import Contract
from .result import Result, Status
from .errors import BudgetExceededError


def _worker_target(
    rt_payload, x, intent_payload, contract_payload, limits_payload, queue
):
    """Entry point executed inside the worker process."""
    try:
        from .runtime import Runtime

        rt = Runtime.__new__(Runtime)
        rt.__init__(
            registry=pickle.loads(rt_payload["registry"]),
            policy=pickle.loads(rt_payload["policy"]),
        )
        contract = pickle.loads(contract_payload)
        result = rt.run(
            x,
            intent=pickle.loads(intent_payload),
            contract=contract,
            budget=pickle.loads(limits_payload),
        )
        queue.put(("ok", result))
    except BaseException as exc:  # noqa: BLE001 - surface any worker failure
        queue.put(("err", repr(exc)))
    finally:
        try:
            queue.close()
        except Exception:  # pragma: no cover - defensive
            pass


class ProcessWorker:
    """Run a :class:`~ncp.Runtime` call in an isolated process with a watchdog."""

    def __init__(self, runtime, timeout_ms: float):
        self.runtime = runtime
        self.timeout_ms = timeout_ms

    def run(self, x, intent, contract, budget) -> Result:
        ctx = mp.get_context("spawn")
        queue: mp.Queue = ctx.Queue()
        # Pickle-able payloads; the Runtime itself may hold unpicklable policy state.
        registry_payload = {"registry": self._dumps(self.runtime.registry)}
        policy_payload = self._dumps(self.runtime.policy)
        process = ctx.Process(
            target=_worker_target,
            args=(
                registry_payload,
                x,
                policy_payload,
                self._dumps(contract),
                self._dumps(budget),
                queue,
            ),
        )
        process.start()
        process.join(timeout=self.timeout_ms / 1000.0)

        if process.is_alive():
            process.terminate()
            process.join()
            return Result(
                Status.BUDGET_EXCEEDED,
                reason=f"wall-time watchdog exceeded {self.timeout_ms} ms",
                costs=budget.snapshot() if hasattr(budget, "snapshot") else {},
            )

        if queue.empty():
            return Result(
                Status.EXECUTION_ERROR,
                reason="worker process exited without producing a result",
                costs={},
            )

        kind, payload = queue.get()
        if kind == "ok":
            return payload
        return Result(
            Status.EXECUTION_ERROR,
            reason=f"worker failure: {payload}",
            costs={},
        )

    @staticmethod
    def _dumps(obj) -> bytes:
        return pickle.dumps(obj)


def run_in_process(runtime, x, intent, contract, budget) -> Result:
    """Run the bounded loop in the current process (default, testable path)."""
    return runtime.run(x, intent=intent, contract=contract, budget=budget)
