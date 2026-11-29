# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Step 3 calibrated timing model.

Covers: load + monotonicity sanity, exact-match ValueError, and a gut-check
end-to-end simulation against real ``avg_latency_s`` for the seqs8_tok256
config. The gut-check is explicitly NOT the formal Step 7 calibration -- it is
an early sanity read on the queueing double-counting risk flagged in
``Thesis/Claude MD Files/tool_log.md`` (2026-09-28 "Step 3 kickoff").
"""

from __future__ import annotations

import csv
import json
import os

import pytest

from simtool.event_loop import Program, Simulator, Turn
from simtool.timing_model import DEFAULT_CALIBRATION_PATH, CalibratedTimingFn

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
# Default (Llama-3.2-1B @ A100-40GB) calibration shipped with the package.
CALIB_JSON = DEFAULT_CALIBRATION_PATH
# NOTE: the gut-check test below needs this project's real, non-redistributable
# LATS calibration data (results/ grid + eval trace), which is NOT shipped with
# this package. These paths are left exactly as-is per the packaging decision to
# carry test_gutcheck_sim_vs_real_avg_latency over unchanged (a known,
# documented, pre-existing failure -- see this file's module docstring); in a
# clean checkout that test errors on the missing data rather than running.
CALIB_DATA_DIR = os.path.join(
    BENCH, "results", "lats_resource_pressure_calibration"
)
TRACE_PATH = os.path.join(BENCH, "traces", "eval", "trace_lats_high.jsonl")

def _make_request_for(prompt_tokens: int, output_tokens: int):
    from simtool.policy_adapter import make_request

    return make_request(
        "r-0",
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        arrival_time=0.0,
    )


def test_loads_existing_config():
    fn = CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON)
    assert fn.key == "seqs8_tok256"
    # Sanity: a plausible mid-trace request yields a positive, finite duration.
    d = fn(_make_request_for(466, 72))
    assert d > 0.0


def test_monotonic_in_output_tokens():
    """Holding prompt fixed, longer requested output -> longer duration
    (decode_slope > 0 for every calibrated config)."""
    fn = CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON)
    prompt = 400
    durations = [fn(_make_request_for(prompt, out)) for out in (16, 64, 256)]
    assert durations[0] < durations[1] < durations[2]


def test_monotonic_in_prompt_tokens():
    """v2 restores the prefill term: holding requested output fixed, a longer
    prompt -> strictly longer duration (prefill_slope > 0 for the clean,
    zero-queueing fit). The signal is intentionally SMALL -- the prefill
    component rises only a few ms across the whole 64->900 prompt range -- so
    this asserts strict ordering plus a magnitude sanity band matched to that
    real ~4e-6 s/token slope, NOT the large contaminated slope that an earlier
    prefill-inclusive variant carried."""
    fn = CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON)
    output = 64
    prompts = (64, 400, 900)
    durations = [fn(_make_request_for(p, output)) for p in prompts]
    assert durations[0] < durations[1] < durations[2]
    # Magnitude check: the full-range prefill delta equals prefill_slope times
    # the prompt span, and must stay in the single-digit-ms band (real slope is
    # ~4.7e-6 s/tok at tok256). A tolerance sized for the old, contaminated
    # slope (orders of magnitude larger) would let a regression slip through.
    span_delta = durations[-1] - durations[0]
    expected = fn.prefill_slope * (prompts[-1] - prompts[0])
    assert span_delta == pytest.approx(expected, abs=1e-9)
    assert 0.0 < span_delta < 0.01


def test_prefill_component_small_relative_to_decode():
    """Regression guard against reintroducing the queueing-contaminated prefill
    magnitude (the ~1474x failure, tool_log 2026-10-11). For realistic prompt
    and output sizes the clean prefill component must stay a small fraction of a
    typical decode component -- here, under 10% of the decode time for a
    256-token output. (Measured: prefill(900) ~= 0.015s vs decode(256) ~= 1s.)"""
    fn = CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON)
    typical_decode = fn.decode_component(256)
    for prompt in (32, 256, 900):
        prefill = fn.prefill_component(prompt)
        assert 0.0 < prefill < 0.1 * typical_decode


def test_uncalibrated_combo_raises_with_available_keys():
    # seqs16_tok256 is one of the 3 missing grid points.
    with pytest.raises(ValueError) as excinfo:
        CalibratedTimingFn(16, 256, calibration_path=CALIB_JSON)
    msg = str(excinfo.value)
    assert "seqs16_tok256" in msg
    # The message must enumerate the actually-available calibrated DECODE keys
    # (the "seqs{N}_tok{M}" entries); non-decode entries such as the prefill
    # table and comment are intentionally not listed as decode configs.
    with open(CALIB_JSON) as f:
        available = [k for k in json.load(f).keys() if k.startswith("seqs")]
    for key in available:
        assert key in msg


def test_autellix_policy_uses_plas_decode_fit():
    """policy='autellix' at seqs8_tok256 must use the policy-specific PLAS
    decode coefficients from decode_by_policy, not the default FCFS fit."""
    with open(CALIB_JSON) as f:
        calib = json.load(f)
    plas = calib["decode_by_policy"]["autellix"]["seqs8_tok256"]

    fn = CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON, policy="autellix")
    assert fn.decode_source == "decode_by_policy['autellix']"
    assert fn.decode_slope == plas["decode_slope"]
    assert fn.decode_intercept == plas["decode_intercept"]
    # And it must differ from the default FCFS decode fit for the same config.
    assert fn.decode_slope != calib["seqs8_tok256"]["decode_slope"]


def test_fcfs_policy_unaffected_uses_default_decode_fit():
    """policy='fcfs' (and the no-arg default) must keep using the original
    default per-(seqs,tok) decode fit, unchanged."""
    with open(CALIB_JSON) as f:
        calib = json.load(f)
    default = calib["seqs8_tok256"]

    fn_default = CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON)
    fn_fcfs = CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON, policy="fcfs")
    for fn in (fn_default, fn_fcfs):
        assert fn.decode_source == "default"
        assert fn.decode_slope == default["decode_slope"]
        assert fn.decode_intercept == default["decode_intercept"]


def test_missing_policy_fit_falls_back_not_raises():
    """A (seqs,tok) with no policy-specific fit (seqs32_tok1024 has no autellix
    entry) must fall back to the default decode fit, NOT raise."""
    with open(CALIB_JSON) as f:
        calib = json.load(f)
    default = calib["seqs32_tok1024"]

    fn = CalibratedTimingFn(
        32, 1024, calibration_path=CALIB_JSON, policy="autellix"
    )
    assert fn.decode_source == "default"
    assert fn.decode_slope == default["decode_slope"]
    assert fn.decode_intercept == default["decode_intercept"]


def test_tp_size_1_identical_to_no_arg_and_baseline():
    """ZERO-REGRESSION PROOF. CalibratedTimingFn(8, 256) (no tp_size arg) and
    CalibratedTimingFn(8, 256, tp_size=1) must be byte-identical to each other
    AND to the committed single-GPU coefficients in timing_calibration.json."""
    with open(CALIB_JSON) as f:
        calib = json.load(f)
    base_decode = calib["seqs8_tok256"]
    base_prefill = calib["prefill_by_max_num_tokens"]["256"]

    fn_noarg = CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON)
    fn_tp1 = CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON, tp_size=1)

    # Keys unchanged for tp_size=1 (no "_tp" suffix).
    assert fn_noarg.key == "seqs8_tok256"
    assert fn_tp1.key == "seqs8_tok256"
    assert fn_noarg.tp_size == 1 and fn_tp1.tp_size == 1

    for fn in (fn_noarg, fn_tp1):
        assert fn.decode_slope == base_decode["decode_slope"]
        assert fn.decode_intercept == base_decode["decode_intercept"]
        assert fn.prefill_slope == base_prefill["prefill_slope"]
        assert fn.prefill_intercept == base_prefill["prefill_intercept"]

    # Identical end-to-end durations, and identical to each other.
    for prompt, out in ((466, 72), (64, 256), (900, 16)):
        req = _make_request_for(prompt, out)
        assert fn_noarg(req) == fn_tp1(req)


def test_tp_size_2_raises_no_silent_fallback():
    """CRITICAL no-silent-fallback guard. The tp_size=1 fit for seqs8_tok256
    EXISTS in the calibration, so a fallback-to-tp=1 bug would silently succeed.
    tp_size=2 must still raise ValueError naming tp_size=2 explicitly. This test
    would fail loudly if someone "fixes" the code to reuse the tp=1 data."""
    with open(CALIB_JSON) as f:
        calib = json.load(f)
    # Precondition: the tp=1 data this must NOT fall back to really is present.
    assert "seqs8_tok256" in calib
    assert "256" in calib["prefill_by_max_num_tokens"]
    # And no TP=2 data exists (would invalidate the test if it did).
    assert "seqs8_tok256_tp2" not in calib

    with pytest.raises(ValueError) as excinfo:
        CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON, tp_size=2)
    msg = str(excinfo.value)
    assert "tp_size=2" in msg
    # It must identify this as a missing TP fit / forbidden fallback, not have
    # quietly resolved to the tp=1 entry.
    assert "no fallback" in msg.lower() or "tp-aware" in msg.lower()


def test_fit_decode_tp_synthetic_records():
    """fit_decode_tp on small synthetic IN-MEMORY records produces a correctly-
    shaped, _tp{N}-suffixed decode entry (no files read)."""
    from simtool.fit_timing_model import fit_decode_tp

    # Decode y = latency - ttft is linear in output_len by construction here:
    # ttft fixed at 0.1, latency = 0.1 + 0.005*output_len -> decode slope 0.005.
    records = [
        {"request_id": "a", "ttft_s": 0.1, "latency_s": 0.1 + 0.005 * 10},
        {"request_id": "b", "ttft_s": 0.1, "latency_s": 0.1 + 0.005 * 20},
        {"request_id": "c", "ttft_s": 0.1, "latency_s": 0.1 + 0.005 * 40},
        {"request_id": "zz", "ttft_s": 0.1, "latency_s": 0.5},  # unjoined
    ]
    output_len = {"a": 10, "b": 20, "c": 40}

    tp_key, policy, entry = fit_decode_tp(
        [(records, output_len)], tp_size=2, cfg_key="seqs8_tok256"
    )
    assert tp_key == "seqs8_tok256_tp2"
    assert policy == "fcfs"
    assert entry["tp_size"] == 2
    assert entry["n"] == 3  # the unjoined "zz" record is dropped
    assert set(entry) >= {
        "decode_slope",
        "decode_intercept",
        "decode_r2",
        "n",
        "tp_size",
        "source",
    }
    assert entry["decode_slope"] == pytest.approx(0.005, abs=1e-9)
    assert entry["decode_r2"] == pytest.approx(1.0, abs=1e-9)

    # tp_size=1 is rejected: single GPU keeps the unsuffixed keys.
    with pytest.raises(ValueError):
        fit_decode_tp([(records, output_len)], tp_size=1, cfg_key="seqs8_tok256")


def test_fit_prefill_tp_synthetic_records():
    """fit_prefill_tp on synthetic records excludes ttft_s>0.1 warmup artifacts
    and produces a correctly-shaped '{T}_tp{N}' prefill entry."""
    from simtool.fit_timing_model import fit_prefill_tp

    # ttft = 0.01 + 1e-5*prompt_len for clean points; one artifact at ttft=0.5.
    records = [
        {"request_id": "a", "ttft_s": 0.01 + 1e-5 * 100},
        {"request_id": "b", "ttft_s": 0.01 + 1e-5 * 300},
        {"request_id": "c", "ttft_s": 0.01 + 1e-5 * 500},
        {"request_id": "d", "ttft_s": 0.5},  # ttft_s > 0.1 -> excluded artifact
    ]
    prompt_len = {"a": 100, "b": 300, "c": 500, "d": 700}

    tok_key, entry = fit_prefill_tp(
        [(records, prompt_len)], tp_size=2, max_num_tokens=256
    )
    assert tok_key == "256_tp2"
    assert entry["tp_size"] == 2
    assert entry["n"] == 3  # artifact "d" excluded
    assert entry["prefill_slope"] == pytest.approx(1e-5, abs=1e-10)


def _load_real_avg_latency(config_key: str) -> float:
    path = os.path.join(CALIB_DATA_DIR, config_key, "summary.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1, f"expected 1 summary row, got {len(rows)}"
    return float(rows[0]["avg_latency_s"])


def _load_trace_programs() -> list[Program]:
    """Build single-turn Programs directly from the real trace, reusing the
    Step 1/2 Program/Turn types (no second trace-loading library)."""
    programs = []
    with open(TRACE_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            programs.append(
                Program(
                    program_id=rec["request_id"],
                    turns=[
                        Turn(
                            prompt_tokens=int(rec["prompt_len"]),
                            output_tokens=int(rec["output_len"]),
                        )
                    ],
                    arrival_time=float(rec["arrival_time"]),
                )
            )
    return programs


def test_gutcheck_sim_vs_real_avg_latency():
    """GUT-CHECK -- NOT the formal Step 7 calibration.

    Runs the FULL 23,996-request trace (not a sample): the real avg_latency_s
    was measured on the whole trace at its native offered load, and queueing
    latency is load-dependent, so a subsample would compare against a different
    load regime and be meaningless. The full event loop is cheap (pure-Python
    heap over ~48k events).

    Compares the simulator's own mean RequestRecord.latency against the real
    seqs8_tok256 avg_latency_s and asserts within a generous 3x bound. If it is
    wildly off, that is a reported finding about the queueing double-count
    (tool_log 2026-09-28), not something to paper over by loosening the bound.
    """
    real_avg = _load_real_avg_latency("seqs8_tok256")
    # Verify the number from the file rather than trusting a paraphrase.
    assert abs(real_avg - 2.2372) < 1e-4, f"real_avg changed: {real_avg}"

    fn = CalibratedTimingFn(8, 256, calibration_path=CALIB_JSON)
    programs = _load_trace_programs()
    sim = Simulator(
        policy="fcfs",
        programs=programs,
        max_num_seqs=8,
        timing_fn=fn,
    )
    records = sim.run()
    assert len(records) == len(programs)
    sim_avg = sum(r.latency for r in records) / len(records)

    pct = 100.0 * (sim_avg - real_avg) / real_avg
    ratio = sim_avg / real_avg
    print(
        f"\n[gut-check] real avg_latency_s={real_avg:.4f}  "
        f"sim mean latency={sim_avg:.4f}  "
        f"delta={pct:+.1f}%  ratio={ratio:.2f}x"
    )
    assert 1.0 / 3.0 <= ratio <= 3.0, (
        f"sim mean latency {sim_avg:.4f}s is {ratio:.2f}x the real "
        f"{real_avg:.4f}s ({pct:+.1f}%) -- outside the 3x gut-check bound. "
        f"Reported as a finding, not suppressed."
    )
