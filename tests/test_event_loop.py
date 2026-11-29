# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the simtool discrete-event loop.

Run: pytest benchmarks/simtool/test_event_loop.py -v
"""

from simtool.event_loop import (
    Program,
    RequestRecord,
    Simulator,
    Turn,
    default_timing_fn,
)

from vllm.config.scheduler import AutellixPolicyConfig


def _by_id(records: list[RequestRecord]) -> dict[str, RequestRecord]:
    return {r.request_id: r for r in records}


def test_fcfs_single_turn_md1_sequence():
    """FCFS, cap=1, constant service D=2.0, arrivals at 0,1,2,3.

    Hand-computed M/D/1-style sequence:
      p0 admit 0 -> finish 2   (latency 2)
      p1 admit 2 -> finish 4   (latency 3)
      p2 admit 4 -> finish 6   (latency 4)
      p3 admit 6 -> finish 8   (latency 5)
    """
    programs = [
        Program(f"p{i}", [Turn(prompt_tokens=8, output_tokens=16)], arrival_time=float(i))
        for i in range(4)
    ]
    sim = Simulator("fcfs", programs, max_num_seqs=1, timing_fn=lambda r: 2.0)
    records = sim.run()

    # Completion order is p0, p1, p2, p3.
    assert [r.request_id for r in records] == ["p0-0", "p1-0", "p2-0", "p3-0"]

    recs = _by_id(records)
    assert recs["p0-0"].admit_time == 0.0
    assert recs["p0-0"].finish_time == 2.0
    assert recs["p1-0"].admit_time == 2.0
    assert recs["p1-0"].finish_time == 4.0
    assert recs["p2-0"].admit_time == 4.0
    assert recs["p2-0"].finish_time == 6.0
    assert recs["p3-0"].admit_time == 6.0
    assert recs["p3-0"].finish_time == 8.0

    assert [recs[f"p{i}-0"].latency for i in range(4)] == [2.0, 3.0, 4.0, 5.0]
    # Derived fields are consistent.
    for r in records:
        assert r.queueing_delay == r.admit_time - r.arrival_time
        assert r.service_time == r.finish_time - r.admit_time
        assert r.latency == r.finish_time - r.arrival_time


def test_concurrency_cap_never_exceeded():
    """With more programs than the cap, peak concurrency equals the cap and
    never exceeds it."""
    cap = 2
    programs = [
        Program(f"p{i}", [Turn(prompt_tokens=8, output_tokens=16)], arrival_time=0.0)
        for i in range(5)
    ]
    sim = Simulator("fcfs", programs, max_num_seqs=cap, timing_fn=lambda r: 3.0)
    records = sim.run()

    assert len(records) == 5
    assert sim.peak_concurrency == cap
    assert sim.peak_concurrency <= cap


def test_turn_release_timing_and_program_grouping():
    """The 2nd turn's constructed arrival == 1st turn's finish + tool_gap_after,
    and its request_id groups under the same program prefix."""
    gap = 4.0
    prog = Program(
        "chat",
        [
            Turn(prompt_tokens=8, output_tokens=16, tool_gap_after=gap),
            Turn(prompt_tokens=8, output_tokens=16),
        ],
        arrival_time=0.0,
    )
    sim = Simulator("fcfs", [prog], max_num_seqs=1, timing_fn=lambda r: 5.0)
    records = sim.run()
    recs = _by_id(records)

    turn0 = recs["chat-0"]
    turn1 = recs["chat-1"]
    # turn0: admit 0, finish 5. turn1 arrives at 5 + gap.
    assert turn0.finish_time == 5.0
    assert turn1.arrival_time == turn0.finish_time + gap

    # Both turns group under the same program prefix (delimiter "-"), matching
    # AutellixRequestQueue's pid extraction.
    assert turn0.request_id.split("-", 1)[0] == "chat"
    assert turn1.request_id.split("-", 1)[0] == "chat"
    assert turn0.program_id == turn1.program_id == "chat"


def test_explicit_absolute_arrival_is_simultaneous_burst():
    """Three turns of one program given the SAME explicit absolute_arrival_time
    all arrive at that instant (a true burst), when the concurrency cap admits
    them together -- they are NOT spread out by each other's completion times.

    This is the regression test for job 19884544's finding: real traces record
    identical within-program arrival times, so the calls must arrive at once,
    not be serialised one-at-a-time by dynamic turn-release.
    """
    t = 3.0
    prog = Program(
        "burst",
        [
            Turn(prompt_tokens=8, output_tokens=16, absolute_arrival_time=t),
            Turn(prompt_tokens=8, output_tokens=16, absolute_arrival_time=t),
            Turn(prompt_tokens=8, output_tokens=16, absolute_arrival_time=t),
        ],
        arrival_time=t,
    )
    # cap large enough to admit all three concurrently.
    sim = Simulator("fcfs", [prog], max_num_seqs=8, timing_fn=lambda r: 5.0)
    records = sim.run()
    recs = _by_id(records)

    assert len(records) == 3
    # All three arrive at exactly the same simulated time: the real burst.
    assert recs["burst-0"].arrival_time == t
    assert recs["burst-1"].arrival_time == t
    assert recs["burst-2"].arrival_time == t
    # Admitted together (cap allows it), so all start at t, not serialised.
    assert recs["burst-0"].admit_time == t
    assert recs["burst-1"].admit_time == t
    assert recs["burst-2"].admit_time == t


def test_absolute_vs_dynamic_arrival_timelines_differ():
    """The two arrival modes produce DIFFERENT arrival timelines on an otherwise
    equivalent 3-turn program -- the regression that would have caught the
    original turn-release-only limitation.

    Dynamic mode (no explicit times): with cap=1 and service D=5, turn k+1 is
    released at turn k's finish, so arrivals are 0, 5, 10 (serialised).
    Absolute mode (all explicit at t=0): all three arrive at 0 (burst).
    """
    dur = 5.0

    dynamic = Program(
        "dyn",
        [
            Turn(prompt_tokens=8, output_tokens=16),
            Turn(prompt_tokens=8, output_tokens=16),
            Turn(prompt_tokens=8, output_tokens=16),
        ],
        arrival_time=0.0,
    )
    sim_dyn = Simulator("fcfs", [dynamic], max_num_seqs=1, timing_fn=lambda r: dur)
    dyn_recs = _by_id(sim_dyn.run())
    dyn_arrivals = [dyn_recs[f"dyn-{i}"].arrival_time for i in range(3)]

    absolute = Program(
        "abs",
        [
            Turn(prompt_tokens=8, output_tokens=16, absolute_arrival_time=0.0),
            Turn(prompt_tokens=8, output_tokens=16, absolute_arrival_time=0.0),
            Turn(prompt_tokens=8, output_tokens=16, absolute_arrival_time=0.0),
        ],
        arrival_time=0.0,
    )
    sim_abs = Simulator("fcfs", [absolute], max_num_seqs=1, timing_fn=lambda r: dur)
    abs_recs = _by_id(sim_abs.run())
    abs_arrivals = [abs_recs[f"abs-{i}"].arrival_time for i in range(3)]

    # Dynamic serialises arrivals by completion; absolute keeps the burst.
    assert dyn_arrivals == [0.0, dur, 2 * dur]
    assert abs_arrivals == [0.0, 0.0, 0.0]
    assert dyn_arrivals != abs_arrivals


def test_plas_least_attained_service_ordering_through_loop():
    """PLAS admits the least-attained-service program, diverging from FCFS.

    NOTE / deviation from the spec's "two programs": with strictly sequential
    turn-release each program has at most one live request at a time, so with
    two programs and cap=1 the queue never holds two different-program requests
    at a free slot -- PLAS's multi-candidate selection is never exercised and
    cannot diverge from FCFS. A genuine, FCFS-divergent PLAS decision needs
    >= 3 live requests, hence three programs here (see report).

    Setup (cap=1, pure PLAS guard disabled, duration == output tokens):
      A: turn0 out=50 (accrues 50 service), turn1 out=10. arrival 0.
      B: turn0 out=200 (long blocker),      turn1 out=10. arrival 0.
      D: turn0 out=10,                       turn1 out=10. arrival 60.

    Timeline:
      t=0   A-0 admitted (queue was {A-0}); B-0 waits.
      t=50  A-0 done, record_service(A, 50); A-1 released (arr 50); B-0 admitted.
      t=60  D-0 arrives; now waiting = {A-1 (service 50, arr 50),
                                        D-0 (service 0,  arr 60)}.
      t=250 B-0 done; free slot. PLAS picks least service -> D-0 (service 0),
            NOT A-1 (service 50). FCFS would pick A-1 (earlier arrival). So the
            observed admit order D-0 before A-1 is a PLAS-specific outcome.

    This fails if record_service is fed the wrong count (0 -> A's service stays
    0 -> A-1 and D-0 tie on service, tie broken by earlier seq -> A-1 first,
    i.e. the FCFS outcome) or is skipped entirely.
    """
    pure_plas = AutellixPolicyConfig(
        admission_mode="plas",
        starvation_ratio_beta=0.0,
        starvation_max_wait_seconds=0.0,
    )
    programs = [
        Program("A", [Turn(8, 50), Turn(8, 10)], arrival_time=0.0),
        Program("B", [Turn(8, 200), Turn(8, 10)], arrival_time=0.0),
        Program("D", [Turn(8, 10), Turn(8, 10)], arrival_time=60.0),
    ]
    sim = Simulator(
        "autellix",
        programs,
        max_num_seqs=1,
        timing_fn=lambda r: float(r.max_tokens),
        autellix_config=pure_plas,
    )
    records = sim.run()
    recs = _by_id(records)

    # The decisive assertion: at the t=250 slot, D-0 (service 0) is admitted
    # before A-1 (service 50), reversing arrival order.
    assert recs["D-0"].admit_time < recs["A-1"].admit_time

    # Attained service was accounted at whole-request granularity: each
    # program's final service_tokens equals the sum of its output tokens. This
    # is the direct anti-regression check on record_service's count/timing.
    prog_states = sim.dispatcher.queue.program_states
    assert prog_states["A"].service_tokens == 50 + 10
    assert prog_states["B"].service_tokens == 200 + 10
    assert prog_states["D"].service_tokens == 10 + 10


def test_custom_timing_fn_changes_total_time():
    """A non-default timing_fn genuinely changes total simulated time, proving
    the hook is pluggable and not hardcoded."""
    programs = [
        Program("x", [Turn(prompt_tokens=100, output_tokens=50)], arrival_time=0.0),
        Program("y", [Turn(prompt_tokens=20, output_tokens=200)], arrival_time=0.0),
    ]

    def default_run():
        sim = Simulator("fcfs", programs, max_num_seqs=1, timing_fn=default_timing_fn)
        return sim.run()

    def custom_run():
        # Deliberately different shape: fixed 100s per request.
        sim = Simulator("fcfs", programs, max_num_seqs=1, timing_fn=lambda r: 100.0)
        return sim.run()

    total_default = max(r.finish_time for r in default_run())
    total_custom = max(r.finish_time for r in custom_run())

    assert total_default != total_custom
    # Custom is two back-to-back 100s requests at cap=1 -> 200s exactly.
    assert total_custom == 200.0
