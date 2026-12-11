"""Process worker: correct payload wiring and picklability checks."""

import pytest

from ncp import ConfigurationError, Runtime, Status
from ncp.worker import ProcessWorker

from .helpers import BIG, ScriptedPolicy, make_registry, sum_positive_contract


@pytest.mark.slow
def test_process_worker_runs_call():
    rt = Runtime(registry=make_registry(), policy=ScriptedPolicy())
    res = ProcessWorker(rt, timeout_ms=60_000).run([-2, 4, 0, 7], "sum positives", sum_positive_contract(), BIG)
    assert res.status is Status.SUCCESS and res.value == 11


def test_unpicklable_payload_is_refused_before_spawn():
    rt = Runtime(registry=make_registry(), policy=ScriptedPolicy())
    from ncp import Contract
    c = Contract(list[int], int, lambda x, y: True, sum_positive_contract().allowed_ops)
    with pytest.raises(ConfigurationError):
        ProcessWorker(rt, timeout_ms=1000).run([1], "x", c, BIG)
