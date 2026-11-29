# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Aggregate a ``list[RequestRecord]`` (what ``Simulator.run()`` returns) into
the same kind of summary the real ``autellix_driver.py`` produces -- using
column names that are honest about which quantities are actually equivalent to
the real driver's and which are not.

Naming decision (committed in ``Thesis/Claude MD Files/tool_log.md``,
2026-09-28 "Step 6 kickoff"): the real driver's post-fix
``ttft_s = first_token_time - arrival_wall_time`` bundles real admission-queue
wait *and* real prefill compute time. This simulator has no equivalent quantity
-- Step 3's timing model treats prefill as instantaneous, and
``RequestRecord.queueing_delay`` (``admit_time - arrival_time``) is only the
queueing delay until admission. So the admit-delay columns here are named
``avg_admit_delay_s`` / ``p95_admit_delay_s`` / ``p99_admit_delay_s`` and are
NOT the same quantity as the real driver's ``avg_ttft_s`` / ``p95_ttft_s`` /
``p99_ttft_s``; they must never reuse those names.

By contrast, ``RequestRecord.latency`` (``finish_time - arrival_time``) is meant
to mean the same thing as the real driver's post-fix ``latency_s``
(``finish_time - arrival_wall_time``), so the latency / throughput / SLO columns
DO reuse the real names (``avg_latency_s``, ``p95_s``, ``p99_s``,
``throughput_rps``, ``slo_seconds``, ``slo_violations``, ``slo_violation_rate``)
-- with the caveat, recorded in the CSV sidecar note, that those values are
*simulated*, not measured on hardware.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean
from typing import Any

from simtool.event_loop import RequestRecord


def percentile(vals: list[float], pct: float) -> float:
    """Exact copy of ``autellix_driver.percentile`` so simulated and real
    summaries use identical percentile semantics.

    Linear interpolation on the rank ``(n-1) * pct/100`` -- equivalent to
    numpy's default ``method="linear"`` percentile. The real driver does NOT use
    ``numpy``; it uses this hand-rolled function. Replicated here (rather than
    imported) so this module stays importable without pulling in the driver's
    heavyweight deps, and to honour the additive-only constraint.
    """
    if not vals:
        return float("nan")
    vals = sorted(vals)
    k = (len(vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    if f == c:
        return vals[int(k)]
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def summarize(
    records: list[RequestRecord], slo_seconds: float | None = None
) -> dict:
    """Aggregate per-request records into summary statistics.

    Latency stats come from ``RequestRecord.latency`` (finish - arrival);
    admit-delay stats come from ``RequestRecord.queueing_delay`` (admit -
    arrival) and are deliberately NOT labelled ttft. Throughput is
    ``len(records) / (max(finish_time) - min(arrival_time))``. When
    ``slo_seconds`` is given, an SLO violation is a record whose ``latency``
    exceeds it.
    """
    if not records:
        raise ValueError("summarize() requires at least one record")

    latencies = [r.latency for r in records]
    admit_delays = [r.queueing_delay for r in records]

    window = max(r.finish_time for r in records) - min(
        r.arrival_time for r in records
    )
    throughput = len(records) / window if window > 0 else 0.0

    out: dict[str, float] = {
        "avg_latency_s": mean(latencies),
        "p95_s": percentile(latencies, 95),
        "p99_s": percentile(latencies, 99),
        "avg_admit_delay_s": mean(admit_delays),
        "p95_admit_delay_s": percentile(admit_delays, 95),
        "p99_admit_delay_s": percentile(admit_delays, 99),
        "throughput_rps": throughput,
    }

    if slo_seconds is not None:
        violations = sum(1 for lat in latencies if lat > slo_seconds)
        out["slo_violations"] = violations
        out["slo_violation_rate"] = violations / len(latencies)

    return out


def summarize_programs(records: list[RequestRecord]) -> dict:
    """Per-program completion time plus its aggregate mean and p95.

    A program's completion time is ``max(finish_time)`` over that program's
    turns minus ``min(arrival_time)`` over that program's turns -- the same
    quantity ``research_log.md``'s 2026-09-20 PLAS table calls "program
    completion time mean/p95". Returns a dict with ``per_program`` (mapping
    ``program_id -> completion_s``) and the aggregates
    ``program_completion_mean_s`` / ``program_completion_p95_s``.
    """
    if not records:
        raise ValueError("summarize_programs() requires at least one record")

    finish_by_prog: dict[str, float] = {}
    arrival_by_prog: dict[str, float] = {}
    for r in records:
        pid = r.program_id
        if pid not in finish_by_prog:
            finish_by_prog[pid] = r.finish_time
            arrival_by_prog[pid] = r.arrival_time
        else:
            finish_by_prog[pid] = max(finish_by_prog[pid], r.finish_time)
            arrival_by_prog[pid] = min(arrival_by_prog[pid], r.arrival_time)

    per_program = {
        pid: finish_by_prog[pid] - arrival_by_prog[pid] for pid in finish_by_prog
    }
    completions = list(per_program.values())

    return {
        "per_program": per_program,
        "program_completion_mean_s": mean(completions),
        "program_completion_p95_s": percentile(completions, 95),
    }


# Metric columns whose names are shared with the real driver's summary.csv
# because the underlying quantity is equivalent (simulated vs. measured).
_SHARED_LATENCY_COLS = ("avg_latency_s", "p95_s", "p99_s")
# Metric columns deliberately renamed away from the real driver's
# avg_ttft_s / p95_ttft_s / p99_ttft_s -- not the same quantity.
_ADMIT_DELAY_COLS = ("avg_admit_delay_s", "p95_admit_delay_s", "p99_admit_delay_s")

_SIDECAR_NOTE = (
    "This summary was produced by benchmarks/simtool (a discrete-event\n"
    "simulator), NOT by a real hardware run of autellix_driver.py.\n"
    "\n"
    "- avg_latency_s / p95_s / p99_s / throughput_rps / slo_seconds /\n"
    "  slo_violations / slo_violation_rate use the SAME column names as the\n"
    "  real driver's summary.csv because they measure the equivalent quantity\n"
    "  (RequestRecord.latency == finish_time - arrival_time, meant to match the\n"
    "  driver's post-fix latency_s). BUT these values are SIMULATED, not\n"
    "  measured on hardware.\n"
    "- avg_admit_delay_s / p95_admit_delay_s / p99_admit_delay_s are the\n"
    "  admission queueing delay (admit_time - arrival_time). They are NOT the\n"
    "  same quantity as the real driver's avg_ttft_s / p95_ttft_s / p99_ttft_s:\n"
    "  the simulator's timing model treats prefill as instantaneous, so it has\n"
    "  no real time-to-first-token. The distinct names keep that visible.\n"
    "- program_completion_mean_s / program_completion_p95_s are the per-program\n"
    "  completion times aggregated (the research_log 2026-09-20 PLAS quantity).\n"
)


def write_summary_csv(
    path: str,
    records: list[RequestRecord],
    run_config: dict[str, Any],
    slo_seconds: float | None = None,
) -> None:
    """Write one summary row to ``path`` (CSV), merging ``run_config`` (a
    free-form dict of whatever the caller wants recorded -- policy name,
    max_num_seqs, trace path, ...) ahead of the computed metric columns.

    Column layout is chosen to maximally overlap with the real driver's
    summary.csv where the quantities are equivalent (shared names) and to use
    clearly distinct names where they are not (admit-delay, program completion).
    Appends if the file exists; writes the header first otherwise (same
    behaviour as ``autellix_driver.write_summary_row``). A sidecar
    ``<path>.note.txt`` is (over)written stating which columns are simulated and
    that the admit-delay columns are not ttft.
    """
    agg = summarize(records, slo_seconds=slo_seconds)
    progs = summarize_programs(records)

    row: dict[str, Any] = dict(run_config)
    # Shared latency names first, then the deliberately-distinct admit-delay
    # names in the slot the real driver puts ttft, then throughput, program
    # completion, and (if requested) SLO columns -- shared names again.
    row["avg_latency_s"] = f"{agg['avg_latency_s']:.4f}"
    row["p95_s"] = f"{agg['p95_s']:.4f}"
    row["p99_s"] = f"{agg['p99_s']:.4f}"
    row["avg_admit_delay_s"] = f"{agg['avg_admit_delay_s']:.4f}"
    row["p95_admit_delay_s"] = f"{agg['p95_admit_delay_s']:.4f}"
    row["p99_admit_delay_s"] = f"{agg['p99_admit_delay_s']:.4f}"
    row["throughput_rps"] = f"{agg['throughput_rps']:.4f}"
    row["program_completion_mean_s"] = f"{progs['program_completion_mean_s']:.4f}"
    row["program_completion_p95_s"] = f"{progs['program_completion_p95_s']:.4f}"
    if slo_seconds is not None:
        row["slo_seconds"] = slo_seconds
        row["slo_violations"] = int(agg["slo_violations"])
        row["slo_violation_rate"] = f"{agg['slo_violation_rate']:.4f}"

    summary_path = Path(path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    header = list(row.keys())
    file_exists = summary_path.exists()
    with summary_path.open("a", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=header)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    note_path = summary_path.with_name(summary_path.name + ".note.txt")
    note_path.write_text(_SIDECAR_NOTE, encoding="utf-8")


def _all_finite_nonnegative(summary: dict) -> bool:
    """Helper for smoke tests: every numeric value is finite and >= 0."""
    for v in summary.values():
        if isinstance(v, dict):
            if not _all_finite_nonnegative(v):
                return False
        elif isinstance(v, (int, float)):
            if not math.isfinite(v) or v < 0:
                return False
    return True
