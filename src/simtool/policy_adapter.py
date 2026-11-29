# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapter that lets a discrete-event simulator dispatch requests through
vLLM's real, unmodified scheduling-policy code with simulated time.

Nothing here reimplements policy logic: it constructs the real
``vllm.v1.request.Request`` and the real ``RequestQueue`` classes and calls
them directly. The only simulation-specific piece is ``SimClock``, which
substitutes a mutable simulated time for ``time.monotonic`` *inside the
autellix_policy module only* (never globally).
"""

from __future__ import annotations

import time as _real_time

from vllm.config.scheduler import AutellixPolicyConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched import autellix_policy as _autellix_module
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.request import Request


def make_request(
    request_id: str,
    prompt_tokens: int,
    output_tokens: int,
    arrival_time: float,
    priority: int = 0,
    program_id_delimiter: str = "-",
) -> Request:
    """Build a real ``Request`` from a trace record.

    ``prompt_token_ids`` is a dummy list of zeros of length ``prompt_tokens``
    (the scheduling policies only ever read ``num_prompt_tokens`` /
    ``num_output_tokens`` / ``arrival_time`` / ``priority`` / ``request_id``,
    never the token values). ``output_tokens`` becomes ``max_tokens``.

    The program id is derived by ``AutellixRequestQueue`` from ``request_id``
    using its configured delimiter; ``program_id_delimiter`` is accepted here
    for caller-side symmetry (a caller passing ``"progA-1"`` documents that the
    program prefix is ``"progA"``) but is not stored on ``Request`` since the
    real class has no program-id field.
    """
    if program_id_delimiter == "":
        raise ValueError("program_id_delimiter must be a non-empty string")
    sampling_params = SamplingParams(max_tokens=output_tokens)
    return Request(
        request_id=request_id,
        prompt_token_ids=[0] * prompt_tokens,
        sampling_params=sampling_params,
        pooling_params=None,
        eos_token_id=None,
        arrival_time=arrival_time,
        priority=priority,
    )


def create_policy_queue(
    policy: str,
    autellix_config: AutellixPolicyConfig | None = None,
) -> RequestQueue:
    """Return a real ``RequestQueue`` for ``"fcfs"``, ``"priority"`` or
    ``"autellix"``.

    For ``"autellix"`` the queue is always wired up with
    ``admission_mode="plas"`` (real least-attained-service admission). The
    ``"legacy"`` mode is a two-class prompt-length FIFO that never consults
    program-level attained service (FCFS-mimicry, not Autellix), so passing an
    ``autellix_config`` whose ``admission_mode`` is not ``"plas"`` is rejected.
    """
    name = policy.lower()
    if name == "fcfs":
        return create_request_queue(SchedulingPolicy.FCFS)
    if name == "priority":
        return create_request_queue(SchedulingPolicy.PRIORITY)
    if name == "autellix":
        if autellix_config is None:
            autellix_config = AutellixPolicyConfig(admission_mode="plas")
        elif getattr(autellix_config, "admission_mode", None) != "plas":
            raise ValueError(
                "create_policy_queue requires admission_mode='plas' for "
                "'autellix'; 'legacy' is prompt-length FIFO (FCFS-mimicry), "
                "not real Autellix."
            )
        return create_request_queue(
            SchedulingPolicy.AUTELLIX,
            autellix_config=autellix_config,
        )
    raise ValueError(f"Unknown policy: {policy!r}")


class _TimeShim:
    """Stand-in for the ``time`` module used only inside autellix_policy.

    ``monotonic()`` returns the simulated clock; every other attribute is
    delegated to the real ``time`` module. Installing this as
    ``autellix_policy.time`` rebinds *that module's* reference only and never
    mutates the real ``time`` module object, so global ``time.monotonic`` is
    untouched.
    """

    def __init__(self, clock: "SimClock") -> None:
        self._clock = clock

    def monotonic(self) -> float:
        return self._clock.now

    def __getattr__(self, name: str):
        return getattr(_real_time, name)


class SimClock:
    """A mutable simulated clock that scopes its patch to autellix_policy.

    Usage::

        with SimClock() as clock:
            clock.now = 5.0
            ...  # AutellixRequestQueue now sees monotonic() == 5.0

    Or install/uninstall explicitly.
    """

    def __init__(self, now: float = 0.0) -> None:
        self.now = float(now)
        self._installed = False
        self._saved_time = None

    def install(self) -> "SimClock":
        if self._installed:
            return self
        self._saved_time = _autellix_module.time
        _autellix_module.time = _TimeShim(self)
        self._installed = True
        return self

    def uninstall(self) -> None:
        if not self._installed:
            return
        _autellix_module.time = self._saved_time
        self._saved_time = None
        self._installed = False

    def __enter__(self) -> "SimClock":
        return self.install()

    def __exit__(self, *exc) -> bool:
        self.uninstall()
        return False


class PolicyDispatcher:
    """Thin wrapper a simulator's event loop drives.

    Owns a ``SimClock`` (installed on construction so the Autellix policy reads
    simulated time) and the real ``RequestQueue``. This is the only object a
    future simulator module should need to touch.
    """

    def __init__(
        self,
        policy: str,
        autellix_config: AutellixPolicyConfig | None = None,
        start_time: float = 0.0,
    ) -> None:
        self.policy = policy
        self.clock = SimClock(now=start_time)
        self.clock.install()
        self.queue = create_policy_queue(policy, autellix_config)

    def add(self, request: Request) -> None:
        self.queue.add_request(request)

    def advance_to(self, sim_time: float) -> None:
        self.clock.now = float(sim_time)

    def peek(self) -> Request:
        return self.queue.peek_request()

    def pop(self) -> Request:
        return self.queue.pop_request()

    def record_service(self, request: Request, num_tokens: int) -> None:
        # Mirrors scheduler.py: guarded so non-PLAS queues (fcfs/priority, or
        # queues that simply lack the method) are unaffected.
        if hasattr(self.queue, "record_service"):
            self.queue.record_service(request, num_tokens)

    def close(self) -> None:
        self.clock.uninstall()

    def __len__(self) -> int:
        return len(self.queue)

    def __bool__(self) -> bool:
        return bool(self.queue)

    def __enter__(self) -> "PolicyDispatcher":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False
