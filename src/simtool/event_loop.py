# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Discrete-event simulator that drives the Step 1 ``PolicyDispatcher``.

This module contains no scheduling *decision* logic of its own. It only
generates and orders events (request arrival, request completion, multi-turn
turn-release) and asks the real vLLM policy code -- through
``policy_adapter.PolicyDispatcher`` -- which request to admit next. The only
simulated quantity is how long an admitted request takes to run, supplied by a
pluggable ``timing_fn``.

Design decisions realised here are the ones committed in
``Thesis/Claude MD Files/tool_log.md`` (entries 2026-09-28 "Step 2 kickoff"):

- **Atomic per-request service time (v1).** Each admitted request runs to
  completion in one duration returned by ``timing_fn``. There is no per-token /
  per-step simulation, because Step 3 (the calibrated timing model) does not
  exist yet and the real chunked-prefill/decode budgeting is tightly coupled to
  the KV cache manager (out of scope). Consequence: the ``admit_time`` field of
  a ``RequestRecord`` is a *queueing-delay-until-admission* proxy for TTFT, NOT
  a real per-token TTFT. The field is deliberately named ``admit_time`` (not
  ``ttft``) so that limitation stays visible.
- **PLAS ``record_service`` is whole-request granularity.** The real scheduler
  calls ``record_service`` once per running request per step with that step's
  token count. v1 calls it once at completion with the full output-token count.
  This changes *when* PLAS observes a program's attained service, not the
  ordering logic (both read ``ProgramState.service_tokens``).
- **Turn-release reuses the request_id delimiter mechanism.** Turn ``k+1`` of
  program ``P`` is constructed as ``make_request(f"{P}-{k+1}", ...)`` so the
  real ``AutellixRequestQueue`` groups the turns into one program via its
  existing pid-from-request_id extraction -- no separate orchestrator state.
- **Two per-turn arrival modes.** A ``Turn`` arrives in one of two ways:
  * *Dynamic turn-release* (``Turn.absolute_arrival_time is None``, the default):
    turn ``k+1`` is released at ``(turn k's finish time) + turn k's
    tool_gap_after``, modelling a zero-or-fixed-think-time sequential agent.
    Turns of a program are then serialised one-at-a-time.
  * *Explicit absolute arrival* (``Turn.absolute_arrival_time is not None``):
    the turn is scheduled directly as an independent initial ``ARRIVAL`` event
    at exactly that simulated time, bypassing turn-release. This is what the
    real traces need: all calls of a program share one identical recorded
    arrival time, so they must all arrive as one simultaneous burst (subject to
    the ``max_num_seqs`` concurrency cap), not be serialised by completion.
- **Preemption is stubbed.** Once admitted, a request runs to completion,
  bounded only by a ``max_num_seqs`` concurrency cap.

Nothing about the event-loop mechanics assumes the shape of the default
``timing_fn``; Step 3 will replace it with a calibrated model.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field

from simtool.policy_adapter import PolicyDispatcher, make_request
from vllm.config.scheduler import AutellixPolicyConfig
from vllm.v1.request import Request

# Event-type tags. Kept as plain strings; the heap never compares them because
# the (time, tie_breaker) prefix is always unique (tie_breaker is a per-push
# monotonic counter).
ARRIVAL = "arrival"
COMPLETION = "completion"

# A timing hook: given an admitted Request, return the simulated seconds it runs
# to completion. Step 3 replaces the default with a calibrated model.
TimingFn = Callable[[Request], float]


def default_timing_fn(request: Request) -> float:
    """Trivial placeholder duration model, for standalone testability ONLY.

    Returns a made-up duration proportional to prompt + requested output length
    with arbitrary constants. This is NOT calibrated against any hardware and
    has no physical meaning -- Step 3 replaces it with a profiled model. The
    event loop must not depend on this specific shape.
    """
    return 1.0 + 0.001 * request.num_prompt_tokens + 0.002 * request.max_tokens


@dataclass
class Turn:
    """One LLM call within a program (one prompt -> one generated output).

    A turn arrives in one of two mutually exclusive modes:

    - **Dynamic turn-release** (``absolute_arrival_time is None``, the default,
      unchanged legacy behaviour): the turn is released at ``(previous turn's
      finish time) + previous turn's tool_gap_after``. Turns of a program are
      serialised one-at-a-time. The program's first turn still arrives
      open-loop at ``Program.arrival_time``.
    - **Explicit absolute arrival** (``absolute_arrival_time is not None``): the
      turn arrives at exactly this simulated time, scheduled directly as an
      independent initial ``ARRIVAL`` event; it does NOT go through dynamic
      turn-release. This reproduces real-trace semantics where every call of a
      program shares one identical recorded arrival time (a simultaneous burst).
    """

    prompt_tokens: int
    output_tokens: int
    # Idle seconds after this turn completes before the next turn of the same
    # program arrives (models an agent's tool-call / think gap). Ignored for a
    # program's last turn, and ignored entirely when the next turn sets
    # ``absolute_arrival_time`` (that turn is scheduled explicitly instead).
    tool_gap_after: float = 0.0
    priority: int = 0
    # When set, this turn arrives at exactly this simulated time, scheduled
    # directly as an initial arrival (bypassing dynamic turn-release). When
    # ``None`` (default), the turn is released dynamically at the previous
    # turn's finish time plus that turn's ``tool_gap_after``.
    absolute_arrival_time: float | None = None


@dataclass
class Program:
    """A multi-turn agent program. Turns run strictly sequentially: turn k+1
    only becomes visible after turn k completes (plus ``tool_gap_after``)."""

    program_id: str
    turns: list[Turn]
    # Fallback arrival time for the FIRST turn, used ONLY when turn 0 does not
    # set its own ``absolute_arrival_time``. Any turn (including turn 0) that
    # sets ``absolute_arrival_time`` is scheduled explicitly at that time and
    # ignores this field. In pure dynamic-turn-release mode (no explicit times)
    # this is the program's open-loop first-turn arrival and later turns are
    # released dynamically per the turn-release rule.
    arrival_time: float


@dataclass
class RequestRecord:
    """Per-request completion record.

    ``admit_time`` is the simulated time the request was popped from the policy
    queue and started running. In v1 this is the TTFT approximation (queueing
    delay until admission), not a real per-token TTFT -- see the module
    docstring. It is named ``admit_time`` (not ``ttft``) to keep that visible.
    """

    request_id: str
    program_id: str
    arrival_time: float
    admit_time: float
    finish_time: float
    queueing_delay: float = field(init=False)
    service_time: float = field(init=False)
    latency: float = field(init=False)

    def __post_init__(self) -> None:
        self.queueing_delay = self.admit_time - self.arrival_time
        self.service_time = self.finish_time - self.admit_time
        self.latency = self.finish_time - self.arrival_time


class Simulator:
    """Discrete-event driver around a real ``PolicyDispatcher``."""

    def __init__(
        self,
        policy: str,
        programs: list[Program],
        max_num_seqs: int,
        timing_fn: TimingFn | None = None,
        autellix_config: AutellixPolicyConfig | None = None,
    ) -> None:
        if max_num_seqs < 1:
            raise ValueError("max_num_seqs must be >= 1")
        self.policy = policy
        self.programs = list(programs)
        self.max_num_seqs = max_num_seqs
        self.timing_fn = timing_fn if timing_fn is not None else default_timing_fn
        self.autellix_config = autellix_config

        # Event heap: (time, tie_breaker, event_type, request).
        self._events: list[tuple[float, int, str, Request]] = []
        self._tie = itertools.count()
        # request_ids currently running (bounded by max_num_seqs).
        self.running: set[str] = set()
        # Highest concurrent running count ever observed (never exceeds cap).
        self.peak_concurrency = 0
        # request_id -> (program_index, turn_index).
        self._meta: dict[str, tuple[int, int]] = {}
        # request_id -> simulated admission time.
        self._admit_time: dict[str, float] = {}

    def _push(self, time: float, event_type: str, request: Request) -> None:
        heapq.heappush(
            self._events, (time, next(self._tie), event_type, request)
        )

    def _schedule_initial_arrivals(self) -> None:
        for prog_idx, prog in enumerate(self.programs):
            # Every turn with an explicit absolute arrival time is scheduled
            # directly here (bypassing dynamic turn-release). Turn 0 falls back
            # to ``prog.arrival_time`` only when it has no explicit time; this
            # keeps turn 0 registered exactly once regardless of which path
            # applies (no double-scheduling).
            for turn_idx, turn in enumerate(prog.turns):
                explicit = turn.absolute_arrival_time is not None
                if not explicit and turn_idx != 0:
                    # Later turn in dynamic mode -> released on completion.
                    continue
                arrival = (
                    turn.absolute_arrival_time if explicit else prog.arrival_time
                )
                rid = f"{prog.program_id}-{turn_idx}"
                req = make_request(
                    rid,
                    prompt_tokens=turn.prompt_tokens,
                    output_tokens=turn.output_tokens,
                    arrival_time=arrival,
                    priority=turn.priority,
                )
                self._meta[rid] = (prog_idx, turn_idx)
                self._push(arrival, ARRIVAL, req)

    def _try_admit(self, now: float) -> None:
        while len(self.running) < self.max_num_seqs and self.dispatcher:
            req = self.dispatcher.pop()
            rid = req.request_id
            self.running.add(rid)
            self.peak_concurrency = max(self.peak_concurrency, len(self.running))
            self._admit_time[rid] = now
            duration = self.timing_fn(req)
            self._push(now + duration, COMPLETION, req)

    def _handle_completion(
        self, req: Request, now: float, records: list[RequestRecord]
    ) -> None:
        rid = req.request_id
        prog_idx, turn_idx = self._meta[rid]

        # Simulate that the whole output was generated, so num_output_tokens
        # reflects the completed output length (the request arrived with
        # num_output_tokens == 0 and was queued as a fresh PLAS request).
        target = req.max_tokens
        if target > req.num_output_tokens:
            req.append_output_token_ids([0] * (target - req.num_output_tokens))

        # PLAS accounting (tool_log 2026-09-28 decision: whole-request
        # granularity, called once at completion). Must run BEFORE removing the
        # request from `running` and BEFORE scheduling the next turn's arrival,
        # so a program's attained service is updated before any sibling
        # admission decision is made later in this same event.
        self.dispatcher.record_service(req, req.num_output_tokens)

        self.running.discard(rid)

        admit_time = self._admit_time[rid]
        prog = self.programs[prog_idx]
        records.append(
            RequestRecord(
                request_id=rid,
                program_id=prog.program_id,
                arrival_time=req.arrival_time,
                admit_time=admit_time,
                finish_time=now,
            )
        )

        # Turn-release: schedule the next turn's arrival at now + tool_gap_after
        # of the just-completed turn (unless this was the program's last turn).
        # Skip release entirely when the next turn has an explicit absolute
        # arrival time -- it was already scheduled in _schedule_initial_arrivals.
        if (
            turn_idx < len(prog.turns) - 1
            and prog.turns[turn_idx + 1].absolute_arrival_time is None
        ):
            gap = prog.turns[turn_idx].tool_gap_after
            nxt = prog.turns[turn_idx + 1]
            nrid = f"{prog.program_id}-{turn_idx + 1}"
            nreq = make_request(
                nrid,
                prompt_tokens=nxt.prompt_tokens,
                output_tokens=nxt.output_tokens,
                arrival_time=now + gap,
                priority=nxt.priority,
            )
            self._meta[nrid] = (prog_idx, turn_idx + 1)
            self._push(now + gap, ARRIVAL, nreq)

    def run(self) -> list[RequestRecord]:
        """Drain the event queue and return one record per completed request."""
        records: list[RequestRecord] = []
        self.dispatcher = PolicyDispatcher(
            self.policy, autellix_config=self.autellix_config
        )
        try:
            self._schedule_initial_arrivals()
            while self._events:
                time, _tie, event_type, req = heapq.heappop(self._events)
                # Advance simulated time before processing so SimClock (and the
                # real Autellix wait-timers / starvation guard) see correct time.
                self.dispatcher.advance_to(time)
                if event_type == ARRIVAL:
                    self.dispatcher.add(req)
                else:  # COMPLETION
                    self._handle_completion(req, time, records)
                # Admission is attempted after every event, once queue/running
                # state has been updated.
                self._try_admit(time)
            # Loop drains only when the event queue is empty; with run-to-
            # completion semantics that also empties `running` and the queue.
            assert not self.running
            assert not self.dispatcher
        finally:
            self.dispatcher.close()
        return records
