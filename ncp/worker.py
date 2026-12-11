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


# --------------------------------------------------------------------------
# Out-of-process policy: the controller as an untrusted, separate process
# --------------------------------------------------------------------------

def _policy_loop(conn, policy_bytes: bytes) -> None:
    """Child process: receive (state, legal, reading), return a decision.

    The child holds no reference to the parent's ledger, registry or
    working state; whatever the policy does to its own copies has no effect
    on the runtime.  Its only output is a decision, which the parent
    canonicalizes and guards like any other.
    """
    try:
        policy = pickle.loads(policy_bytes)
    except BaseException as exc:  # noqa: BLE001
        conn.send(("err", f"policy unpickle failed: {exc!r}"))
        return
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        try:
            state, legal, reading = pickle.loads(msg)
            decision = policy.select(state, legal, reading)
            conn.send(("ok", pickle.dumps(decision)))
        except BaseException as exc:  # noqa: BLE001
            try:
                conn.send(("err", repr(exc)))
            except Exception:
                return


class ProcessPolicy:
    """Run a policy in its own process.

    In-process Python is not a security boundary: code running in the
    runtime's process can always reach live objects (for example through
    ``gc.get_objects()``).  ``ProcessPolicy`` makes the controller's
    isolation real.  The child receives a *copy* of the state view, the
    legal actions and a frozen ledger reading, and returns only a decision.
    A decision slower than ``timeout_s`` kills the child.

    The wrapped policy must be picklable (module-level class).  Policies
    run here receive ``state.registry = None``.
    """

    def __init__(self, policy: Any, timeout_s: float = 10.0):
        try:
            self._policy_bytes = pickle.dumps(policy)
        except Exception as exc:
            raise ConfigurationError(f"ProcessPolicy needs a picklable policy ({exc!r})") from exc
        self.timeout_s = timeout_s
        self._proc = None
        self._conn = None

    def _start(self) -> None:
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        self._proc = ctx.Process(target=_policy_loop, args=(child, self._policy_bytes), daemon=True)
        self._proc.start()
        child.close()
        self._conn = parent

    def select(self, state, legal, ledger):
        if self._proc is None or not self._proc.is_alive():
            self._start()
        view = state.fork() if hasattr(state, "fork") else state
        view.registry = None
        view.ledger = None
        self._conn.send(pickle.dumps((view, list(legal), ledger)))
        if not self._conn.poll(self.timeout_s):
            self.close()
            raise TimeoutError(f"policy process exceeded {self.timeout_s}s")
        kind, data = self._conn.recv()
        if kind != "ok":
            raise RuntimeError(f"policy process failed: {data}")
        return pickle.loads(data)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.send(None)
            except Exception:
                pass
        if self._proc is not None and self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2)
        self._proc = self._conn = None

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass
