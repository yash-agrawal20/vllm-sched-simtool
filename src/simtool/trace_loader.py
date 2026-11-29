# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load this project's real trace JSONL files into ``Program``/``Turn`` objects
for the Step 2 ``Simulator``.

This module is a *loader* only: it reuses the exact ``Program``/``Turn``
dataclasses from ``event_loop.py`` and the exact program-grouping convention
that ``AutellixRequestQueue._extract_pid`` and ``policy_adapter.make_request``
use (split ``request_id`` on the delimiter, take the prefix before the first
occurrence). It introduces no new schema.

Trace format (surveyed 2026-09-28 across eval/, sharegpt/, BFCL/, azure/,
hotpotqa/): every record is one JSON object per line with the fields
``request_id``, ``prompt``, ``prompt_len``, ``output_len``, ``arrival_time``.
All trace families share these field names. Program grouping is encoded only in
``request_id``:

- **LATS** (``lats_prog_{p}-call_{c}``): real multi-call structure --
  150 programs, ~160 calls/program in ``trace_lats_high.jsonl``.
- **ShareGPT** (``sharegpt_prog_{p}-call_{c}``): also multi-call --
  199 programs, ~4 calls/program (min 1, max 20) -- NOT singleton.
- **BFCL** (``bfcl_prog_{p}-call_0``) and **Azure**
  (``azure_..._{n}``, no delimiter): singleton -- one call per program.

There is **no explicit tool-gap / inter-call delay field** in any trace, and
every call already carries its own ``arrival_time``. In every multi-call trace
surveyed, all calls of a program share one identical ``arrival_time`` (LATS:
150/150 programs; ShareGPT: 199/199), so the per-turn arrival timing is not
actually encoded -- only the grouping is.

Turn-arrival design decision (see ``tool_log.md`` 2026-09-28 job 19884544 and
the module-level note in the loader function): multi-call programs are grouped
into multi-turn ``Program``s. ``event_loop.Turn`` now supports an explicit
``absolute_arrival_time`` mode (added for this fix; the earlier claim that there
was "no way to inject an absolute per-turn arrival time without editing
event_loop.py" is no longer true -- that edit was made deliberately). The loader
therefore sets ``Turn.absolute_arrival_time`` directly to each record's own
recorded ``arrival_time``, so every call arrives at exactly its real simulated
time. Because every real trace surveyed has identical within-program arrival
times (LATS: 150/150 programs; ShareGPT: 199/199), this reproduces the true
simultaneous-burst semantics: all calls of a program arrive at once (subject to
the simulator's ``max_num_seqs`` concurrency cap) rather than being serialised
one-at-a-time by dynamic turn-release. ``tool_gap_after`` is left at its default
(``0.0``) and is unused in this mode. No admission-window / closed-loop gate is
added (the settled Step 7 ground truth).
"""

from __future__ import annotations

import json

from simtool.event_loop import Program, Turn


def _extract_pid(request_id: str, delimiter: str) -> str:
    """Program id from a request_id, matching
    ``AutellixRequestQueue._extract_pid``: prefix before the first delimiter,
    or the whole id when the delimiter is absent (singleton program)."""
    if delimiter and delimiter in request_id:
        return request_id.split(delimiter, 1)[0]
    return request_id


def load_trace(path: str, program_id_delimiter: str = "-") -> list[Program]:
    """Read a trace JSONL file and return one ``Program`` per program group.

    Records are grouped by the delimiter-split prefix of ``request_id`` (the
    same rule the real ``AutellixRequestQueue`` and ``make_request`` use). Each
    record becomes one ``Turn`` (``prompt_len`` -> ``prompt_tokens``,
    ``output_len`` -> ``output_tokens``). Turns keep their file order, which is
    ``request_id`` (``call_0``, ``call_1``, ...) order for every trace surveyed.

    Every turn's ``absolute_arrival_time`` is set to that record's own recorded
    ``arrival_time``, so each call arrives at exactly its real simulated time
    (the true simultaneous-burst semantics, since within-program arrivals are
    identical in every real trace). ``tool_gap_after`` is left at its default
    (``0.0``, unused in absolute-arrival mode). A program's ``arrival_time`` is
    still set to its first turn's recorded ``arrival_time`` (a redundant
    fallback here, since turn 0 also carries an explicit absolute time).

    Traces with no multi-call structure (BFCL, Azure -- the common case) yield
    one single-turn ``Program`` per record.
    """
    if program_id_delimiter == "":
        raise ValueError("program_id_delimiter must be a non-empty string")

    # Preserve first-seen order of programs and of records within a program.
    groups: dict[str, list[dict]] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = _extract_pid(rec["request_id"], program_id_delimiter)
            groups.setdefault(pid, []).append(rec)

    programs: list[Program] = []
    for pid, recs in groups.items():
        arrivals = [float(r["arrival_time"]) for r in recs]
        turns: list[Turn] = []
        for i, rec in enumerate(recs):
            turns.append(
                Turn(
                    prompt_tokens=int(rec["prompt_len"]),
                    output_tokens=int(rec["output_len"]),
                    absolute_arrival_time=arrivals[i],
                )
            )
        programs.append(
            Program(program_id=pid, turns=turns, arrival_time=arrivals[0])
        )
    return programs
