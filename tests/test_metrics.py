# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Step 6 metrics module (``metrics.py``).

Percentile / average numbers are verified against hand computation (not just
"runs"), SLO counting is checked at the boundary, per-program completion is
verified against a hand-built multi-turn program, and the CSV column names are
compared *programmatically* against a real driver ``summary.csv`` header to
prove the shared names match and the admit-delay names do NOT collide with
``avg_ttft_s`` / ``p95_ttft_s`` / ``p99_ttft_s``.
"""

from __future__ import annotations

import csv
import math
import os
import tempfile

import pytest

from simtool.event_loop import RequestRecord, Simulator
from simtool.metrics import (
    _all_finite_nonnegative,
    summarize,
    summarize_programs,
    write_summary_csv,
)
from simtool.trace_loader import load_trace

# Path to a real autellix_driver summary.csv, used only by
# test_csv_columns_match_and_avoid_ttft_collision to prove column-name parity.
# That file is NON-REDISTRIBUTABLE real benchmark data and is not shipped with
# this package; point REAL_SUMMARY_CSV at one via env var to run that test.
REAL_SUMMARY = os.environ.get("REAL_SUMMARY_CSV", "")


def _rec(rid, pid, arrival, admit, finish):
    return RequestRecord(
        request_id=rid,
        program_id=pid,
        arrival_time=arrival,
        admit_time=admit,
        finish_time=finish,
    )


# Latencies 1,2,3,4 ; admit delays 0.5,1.0,1.5,2.0 ; throughput window 4.0s.
def _four_records():
    return [
        _rec("a-0", "a", 0.0, 0.5, 1.0),  # latency 1.0, qdelay 0.5
        _rec("b-0", "b", 0.0, 1.0, 2.0),  # latency 2.0, qdelay 1.0
        _rec("c-0", "c", 0.0, 1.5, 3.0),  # latency 3.0, qdelay 1.5
        _rec("d-0", "d", 0.0, 2.0, 4.0),  # latency 4.0, qdelay 2.0
    ]


def _close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def test_summarize_matches_hand_computation():
    s = summarize(_four_records())
    # avg latency = (1+2+3+4)/4 = 2.5
    assert _close(s["avg_latency_s"], 2.5)
    # p95 latency: k=(4-1)*0.95=2.85 -> 3 + (4-3)*0.85 = 3.85
    assert _close(s["p95_s"], 3.85)
    # p99 latency: k=2.97 -> 3 + 1*0.97 = 3.97
    assert _close(s["p99_s"], 3.97)
    # avg admit delay = (0.5+1+1.5+2)/4 = 1.25
    assert _close(s["avg_admit_delay_s"], 1.25)
    # p95 admit: k=2.85 -> 1.5 + (2-1.5)*0.85 = 1.925
    assert _close(s["p95_admit_delay_s"], 1.925)
    # p99 admit: k=2.97 -> 1.5 + (2-1.5)*0.97 = 1.985
    assert _close(s["p99_admit_delay_s"], 1.985)
    # throughput = 4 / (4.0 - 0.0) = 1.0
    assert _close(s["throughput_rps"], 1.0)
    # No SLO requested -> no SLO keys.
    assert "slo_violations" not in s
    assert "slo_violation_rate" not in s


def test_slo_violation_counting_at_boundary():
    # slo=2.5 -> latencies 3.0 and 4.0 violate; 1.0 and 2.0 do not. Count = 2.
    s = summarize(_four_records(), slo_seconds=2.5)
    assert s["slo_violations"] == 2
    assert _close(s["slo_violation_rate"], 0.5)

    # A record exactly at the threshold must NOT count (strict >).
    recs = [_rec("x-0", "x", 0.0, 0.0, 2.5)]  # latency exactly 2.5
    s2 = summarize(recs, slo_seconds=2.5)
    assert s2["slo_violations"] == 0
    assert _close(s2["slo_violation_rate"], 0.0)


def test_summarize_programs_hand_computation():
    # Program X: 2 turns. min arrival 0.0, max finish 3.0 -> completion 3.0.
    # Program Y: 1 turn.  arrival 2.0, finish 4.0        -> completion 2.0.
    recs = [
        _rec("X-0", "X", 0.0, 0.5, 1.0),
        _rec("X-1", "X", 1.0, 1.2, 3.0),
        _rec("Y-0", "Y", 2.0, 2.1, 4.0),
    ]
    p = summarize_programs(recs)
    assert _close(p["per_program"]["X"], 3.0)
    assert _close(p["per_program"]["Y"], 2.0)
    # mean = (3.0 + 2.0)/2 = 2.5
    assert _close(p["program_completion_mean_s"], 2.5)
    # p95 over sorted [2.0, 3.0]: k=(2-1)*0.95=0.95 -> 2.0 + (3-2)*0.95 = 2.95
    assert _close(p["program_completion_p95_s"], 2.95)


def _real_summary_header():
    with open(REAL_SUMMARY, newline="") as f:
        return next(csv.reader(f))


@pytest.mark.skipif(
    not REAL_SUMMARY or not os.path.exists(REAL_SUMMARY),
    reason="requires a real autellix_driver summary.csv (set REAL_SUMMARY_CSV); "
    "non-redistributable benchmark data, not shipped with this package",
)
def test_csv_columns_match_and_avoid_ttft_collision():
    real_cols = set(_real_summary_header())
    # Sanity: the real file has the columns we claim to share and the ttft ones.
    for c in ("avg_latency_s", "p95_s", "p99_s", "throughput_rps",
              "slo_seconds", "slo_violations", "slo_violation_rate"):
        assert c in real_cols, f"real summary.csv missing expected column {c}"
    for c in ("avg_ttft_s", "p95_ttft_s", "p99_ttft_s"):
        assert c in real_cols

    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "sim_summary.csv")
        run_config = {
            "scheduler": "fcfs",
            "trace": "hand_built",
            "max_num_seqs": 8,
        }
        write_summary_csv(out, _four_records(), run_config, slo_seconds=2.5)

        with open(out, newline="") as f:
            reader = csv.DictReader(f)
            sim_cols = list(reader.fieldnames)
            rows = list(reader)
        assert len(rows) == 1

        sim_set = set(sim_cols)
        # Shared quantities reuse the real driver's exact names.
        for c in ("avg_latency_s", "p95_s", "p99_s", "throughput_rps",
                  "slo_seconds", "slo_violations", "slo_violation_rate"):
            assert c in sim_set, f"sim CSV missing shared column {c}"
        # Admit-delay columns must NOT collide with the real ttft names.
        for c in ("avg_ttft_s", "p95_ttft_s", "p99_ttft_s"):
            assert c not in sim_set, f"sim CSV must not use ttft column {c}"
        for c in ("avg_admit_delay_s", "p95_admit_delay_s", "p99_admit_delay_s"):
            assert c in sim_set
        # run_config columns are merged in.
        assert rows[0]["scheduler"] == "fcfs"
        assert rows[0]["max_num_seqs"] == "8"

        # Sidecar note exists and states the simulated / not-ttft caveats.
        note = out + ".note.txt"
        assert os.path.exists(note)
        text = open(note).read()
        assert "SIMULATED" in text
        assert "ttft" in text


def test_end_to_end_smoke():
    # Build a tiny 2-program trace subset, load it, simulate, summarize.
    lines = [
        '{"request_id": "p0-call_0", "prompt": "x", "prompt_len": 10, '
        '"output_len": 5, "arrival_time": 0.0}',
        '{"request_id": "p0-call_1", "prompt": "x", "prompt_len": 12, '
        '"output_len": 6, "arrival_time": 0.0}',
        '{"request_id": "p1-call_0", "prompt": "x", "prompt_len": 8, '
        '"output_len": 4, "arrival_time": 0.5}',
    ]
    with tempfile.TemporaryDirectory() as d:
        trace_path = os.path.join(d, "tiny.jsonl")
        with open(trace_path, "w") as f:
            f.write("\n".join(lines) + "\n")

        programs = load_trace(trace_path, program_id_delimiter="-")
        sim = Simulator(policy="fcfs", programs=programs, max_num_seqs=2)
        records = sim.run()
        assert len(records) == 3

        s = summarize(records, slo_seconds=100.0)
        assert _all_finite_nonnegative(s)
        assert s["throughput_rps"] > 0.0

        p = summarize_programs(records)
        assert _all_finite_nonnegative(p)

        out = os.path.join(d, "smoke_summary.csv")
        write_summary_csv(out, records, {"scheduler": "fcfs"}, slo_seconds=100.0)
        with open(out, newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert math.isfinite(float(rows[0]["avg_latency_s"]))
