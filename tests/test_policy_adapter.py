# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Smoke tests for the simtool policy adapter.

Run: pytest benchmarks/simtool/test_policy_adapter.py -v
"""

import time

from simtool.policy_adapter import (
    PolicyDispatcher,
    SimClock,
    create_policy_queue,
    make_request,
)

from vllm.config.scheduler import AutellixPolicyConfig
from vllm.v1.core.sched import autellix_policy as autellix_module


def test_make_request_fields():
    req = make_request("progA-1", prompt_tokens=10, output_tokens=32, arrival_time=1.5)
    assert req.request_id == "progA-1"
    assert req.num_prompt_tokens == 10
    assert req.max_tokens == 32
    assert req.arrival_time == 1.5
    assert req.num_output_tokens == 0


def test_fcfs_is_arrival_order():
    dispatcher = PolicyDispatcher("fcfs")
    # An event loop enqueues requests as they arrive: in arrival-time order.
    reqs = [
        make_request("r0", 8, 16, arrival_time=0.0),
        make_request("r1", 40, 16, arrival_time=1.0),
        make_request("r2", 4, 16, arrival_time=2.0),
        make_request("r3", 20, 16, arrival_time=3.0),
    ]
    for r in reqs:
        dispatcher.add(r)
    popped = [dispatcher.pop().request_id for _ in range(len(reqs))]
    assert popped == ["r0", "r1", "r2", "r3"]
    dispatcher.close()


def test_priority_orders_by_priority_then_arrival():
    dispatcher = PolicyDispatcher("priority")
    # Lower priority value first; ties broken by earlier arrival_time.
    dispatcher.add(make_request("late_hi", 8, 16, arrival_time=5.0, priority=0))
    dispatcher.add(make_request("early_hi", 8, 16, arrival_time=1.0, priority=0))
    dispatcher.add(make_request("early_lo", 8, 16, arrival_time=0.0, priority=5))
    popped = [dispatcher.pop().request_id for _ in range(3)]
    assert popped == ["early_hi", "late_hi", "early_lo"]
    dispatcher.close()


def test_autellix_defaults_to_plas():
    queue = create_policy_queue("autellix")
    assert queue.admission_mode == "plas"


def test_autellix_rejects_legacy_config():
    legacy = AutellixPolicyConfig(admission_mode="legacy")
    try:
        create_policy_queue("autellix", autellix_config=legacy)
    except ValueError:
        pass
    else:
        raise AssertionError("legacy admission_mode should be rejected")


def test_autellix_record_service_changes_ordering():
    """record_service must reorder a same-arrival multi-program scenario.

    This is the anti-regression test: under PLAS, accumulating attained
    service on program A's request demotes program A below program B. Under
    the legacy prompt-length FIFO, record_service is a no-op and the queue
    keeps returning the first-enqueued request, so this test FAILS if someone
    swaps admission_mode back to "legacy".
    """
    dispatcher = PolicyDispatcher("autellix")  # clock installed, now == 0.0
    # Two programs, one waiting request each, identical arrival time.
    a1 = make_request("progA-1", prompt_tokens=8, output_tokens=64, arrival_time=0.0)
    b1 = make_request("progB-1", prompt_tokens=8, output_tokens=64, arrival_time=0.0)
    dispatcher.add(a1)
    dispatcher.add(b1)

    # Ties broken by earliest arrival seq: progA-1 was enqueued first.
    assert dispatcher.peek().request_id == "progA-1"

    # Program A attains service -> least-attained-service flips to program B.
    dispatcher.record_service(a1, 200)
    assert dispatcher.peek().request_id == "progB-1"

    # pop returns the peeked request, then progA-1 remains.
    assert dispatcher.pop().request_id == "progB-1"
    assert dispatcher.pop().request_id == "progA-1"
    assert len(dispatcher) == 0
    dispatcher.close()


def test_autellix_multi_request_program_accepted():
    """A program with multiple waiting requests is accepted and served FIFO
    within the program."""
    dispatcher = PolicyDispatcher("autellix")
    dispatcher.add(make_request("progA-1", 8, 32, arrival_time=0.0))
    dispatcher.add(make_request("progA-2", 8, 32, arrival_time=0.0))
    assert len(dispatcher) == 2
    assert dispatcher.pop().request_id == "progA-1"
    assert dispatcher.pop().request_id == "progA-2"
    dispatcher.close()


def test_simclock_scopes_patch_to_autellix_module():
    real_monotonic = time.monotonic
    assert autellix_module.time.monotonic is real_monotonic

    clock = SimClock(now=123.0)
    with clock:
        # Inside the patch window: autellix_policy sees simulated time.
        assert autellix_module.time.monotonic() == 123.0
        clock.now = 456.0
        assert autellix_module.time.monotonic() == 456.0
        # Global time.monotonic is the real function, untouched.
        assert time.monotonic is real_monotonic
        assert time.monotonic() != 456.0
        # Non-monotonic attributes still delegate to the real time module.
        assert autellix_module.time.time is time.time

    # After uninstall: restored to the real module object.
    assert autellix_module.time is time
    assert autellix_module.time.monotonic is real_monotonic
