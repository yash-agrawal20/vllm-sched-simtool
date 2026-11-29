# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Step 4 real-trace loader (``trace_loader.load_trace``).

Ground-truth numbers are verified directly against the trace files, not trusted
from a paraphrase (see the LATS/BFCL asserts below).
"""

from __future__ import annotations

import os

import pytest

from simtool.event_loop import Simulator
from simtool.trace_loader import load_trace

# These tests assert exact program/call counts that only hold for this project's
# real LATS and BFCL traces, which are NON-REDISTRIBUTABLE and not shipped with
# this package. Point a trace directory at them via the SIMTOOL_EVAL_TRACES env
# var (expects trace_lats_high.jsonl and trace_bfcl_multi_turn_base_high.jsonl
# inside it) to run these; otherwise they skip.
TRACES = os.environ.get("SIMTOOL_EVAL_TRACES", "")
LATS = os.path.join(TRACES, "trace_lats_high.jsonl") if TRACES else ""
BFCL = (
    os.path.join(TRACES, "trace_bfcl_multi_turn_base_high.jsonl")
    if TRACES
    else ""
)

pytestmark = pytest.mark.skipif(
    not LATS or not os.path.exists(LATS) or not os.path.exists(BFCL),
    reason="requires the real LATS/BFCL eval traces (set SIMTOOL_EVAL_TRACES); "
    "non-redistributable benchmark data, not shipped with this package",
)


def _line_count(path: str) -> int:
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def test_lats_program_grouping():
    """LATS has real multi-call structure: 150 programs, ~160 calls/program."""
    programs = load_trace(LATS)
    assert len(programs) == 150
    total_calls = sum(len(p.turns) for p in programs)
    assert total_calls == 23996  # every trace line accounted for
    avg = total_calls / len(programs)
    assert 159.0 < avg < 161.0  # ~159.97
    # Turns are in request_id (call_0, call_1, ...) order == file order.
    assert all(len(p.turns) >= 1 for p in programs)
    # Program ids are the pid prefix, not the full request_id.
    assert programs[0].program_id == "lats_prog_0"


def test_bfcl_is_singleton():
    """BFCL: every program is exactly one turn. Fails loudly if the established
    singleton finding does not hold for this specific file."""
    programs = load_trace(BFCL)
    assert len(programs) == 200
    assert all(len(p.turns) == 1 for p in programs)
    # Singleton programs have no later turn, so no derived gap.
    assert all(p.turns[0].tool_gap_after == 0.0 for p in programs)


def test_round_trip_request_count():
    """Total turns across all programs == trace line count, for 2 files."""
    for path in (LATS, BFCL):
        programs = load_trace(path)
        total = sum(len(p.turns) for p in programs)
        assert total == _line_count(path), path


def test_turns_carry_absolute_arrival_time():
    """Every turn now carries absolute_arrival_time equal to that record's own
    recorded arrival_time (not a computed gap), and all turns within one program
    share the same value -- matching the established "150/150 programs share one
    arrival time" finding. tool_gap_after is left at its unused default (0.0)."""
    import json

    # Ground truth: group the raw records exactly as the loader does and read
    # each record's recorded arrival_time, then compare turn-for-turn.
    groups: dict[str, list[float]] = {}
    with open(LATS) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = rec["request_id"].split("-", 1)[0]
            groups.setdefault(pid, []).append(float(rec["arrival_time"]))

    programs = load_trace(LATS)
    for prog in programs:
        recorded = groups[prog.program_id]
        assert len(prog.turns) == len(recorded)
        for turn, arr in zip(prog.turns, recorded):
            assert turn.absolute_arrival_time == arr
            assert turn.tool_gap_after == 0.0
        # All turns within the program share one arrival time (the finding).
        vals = {t.absolute_arrival_time for t in prog.turns}
        assert len(vals) == 1


def test_feeds_simulator():
    """A loaded Program/Turn set drives the real Simulator without error.

    Small subset (first 5 LATS programs) to exercise the multi-turn
    turn-release path end-to-end while staying fast -- not the full 24k trace.
    """
    programs = load_trace(LATS)[:5]
    expected = sum(len(p.turns) for p in programs)
    sim = Simulator(policy="fcfs", programs=programs, max_num_seqs=8)
    records = sim.run()
    assert len(records) == expected
    assert all(r.finish_time >= r.arrival_time for r in records)
