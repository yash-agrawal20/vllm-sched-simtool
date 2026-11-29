# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fit an analytical timing model from real A100 FCFS benchmark logs.

Run ONCE to produce ``timing_calibration.json``; it is NOT imported at
simulation time. ``timing_model.CalibratedTimingFn`` consumes the JSON.

Data source (all real, already-collected single-A100 FCFS runs, see
``Thesis/Claude MD Files/tool_log.md`` 2026-09-28 "Step 3 kickoff"):

  benchmarks/results/lats_resource_pressure_calibration/seqs{N}_tok{M}/
      fcfs.json    -- per-request records (no prompt_len)
      summary.csv  -- aggregate stats

joined by ``request_id`` against
``benchmarks/traces/eval/trace_lats_high.jsonl`` (which carries prompt_len).

Two per-config OLS fits (both WITH intercept -- see below):

  * decode-rate fit: (latency_s - ttft_s) ~ output_len
      Approximates real per-token decode service time. Excludes ttft_s, which
      is the queueing-contaminated term, so this is the comparatively clean
      signal.

  * prefill/admission fit: ttft_s ~ prompt_len
      IMPORTANT LIMITATION (matching tool_log.md's framing): under FCFS this
      term CONFLATES real prefill compute with real internal-queueing delay
      inside vLLM's scheduler. A request past the driver's closed-loop
      semaphore can still wait in vLLM's own queue before its first token, so
      ttft_s is NOT pure prefill cost. It is kept as the prefill component only
      because it is the best available proxy; the resulting simulator therefore
      risks double-counting queueing (once here, once again in the event loop's
      admission cap). This is a stated, unresolved v1 limitation, surfaced for
      Step 7's end-to-end calibration to quantify -- not a clean signal.

Why intercept (not through-origin) for both: the two fixed intercepts sum to
the total per-request fixed overhead and the two slopes reconstruct
latency_s = (a_prefill + a_decode) + b_prefill*prompt + b_decode*output
additively, so no overhead is double-counted between the two components. R^2 is
reported per component so a poor fit is visible rather than assumed.
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)  # .../vllm/benchmarks
CALIB_DIR = os.path.join(
    BENCH, "results", "lats_resource_pressure_calibration"
)
TRACE_PATH = os.path.join(BENCH, "traces", "eval", "trace_lats_high.jsonl")
OUT_PATH = os.path.join(HERE, "calibration", "llama3_1b_a100_40gb.json")

POOR_R2 = 0.3  # below this a fit is called out explicitly in the report.

# --- Policy-specific decode fit (added for the PLAS decode-rate fix) ---------
#
# The per-(seqs,tok) 'decode_slope'/'decode_intercept' fields written by main()
# above are implicitly FCFS-derived (fit from the FCFS pressure-calibration
# runs). A real-PLAS scheduler decodes under different per-step batch
# composition (least-attained-service admission reorders which requests share a
# decode step), so its per-token decode service time differs. This step fits a
# SEPARATE decode rate from real PLAS (autellix admission_mode='plas') runs and
# stores it under a top-level 'decode_by_policy' dict, keyed by policy then by
# 'seqs{N}_tok{M}' -- parallel to how 'prefill_by_max_num_tokens' was added.
#
# Same decode-extraction method as fit_config(): decode_y = (latency_s -
# ttft_s), x = output_len (joined from the trace by request_id). Points from
# BOTH the LATS and ShareGPT PLAS runs are pooled before the OLS fit. This step
# MERGES into the existing timing_calibration.json; it never rewrites the FCFS
# grid or the prefill table.
PLAS_DECODE_SOURCES = [
    (
        "autellix",
        "seqs8_tok256",
        os.path.join(
            BENCH, "results", "lats_plas_seqs8_tok256_v2_openloop"
        ),
        os.path.join(BENCH, "traces", "eval", "trace_lats_high.jsonl"),
        os.path.join(
            BENCH, "results", "sharegpt_plas_seqs8_tok256_v2_openloop"
        ),
        os.path.join(
            BENCH, "traces", "eval", "trace_sharegpt_no_imsorry_high.jsonl"
        ),
    ),
]

_DECODE_FCFS_COMMENT = (
    "_comment_decode_fields_fcfs",
    "The per-(seqs,tok) 'decode_slope'/'decode_intercept'/'decode_r2' fields "
    "below were fit from FCFS runs (the lats_resource_pressure_calibration "
    "grid). They are the DEFAULT decode fit used by CalibratedTimingFn when no "
    "policy-specific fit matches. A policy-specific decode fit now lives under "
    "'decode_by_policy' (currently only autellix/seqs8_tok256, fit from real "
    "PLAS runs); CalibratedTimingFn(policy=...) prefers that when present and "
    "falls back to these FCFS fields otherwise.",
)


def ols_with_intercept(
    xs: list[float], ys: list[float]
) -> tuple[float, float, float]:
    """Ordinary least squares y = slope*x + intercept.

    Returns (slope, intercept, r2). r2 is the coefficient of determination
    (1 - SS_res/SS_tot); if the ys have zero variance r2 is returned as 0.0.
    """
    n = len(xs)
    if n < 2:
        raise ValueError("need at least 2 points to fit")
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    if sxx == 0.0:
        raise ValueError("x has zero variance; cannot fit slope")
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum(
        (y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys)
    )
    r2 = 0.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    return slope, intercept, r2


def load_prompt_lens(trace_path: str) -> dict[str, int]:
    prompt_len: dict[str, int] = {}
    with open(trace_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            prompt_len[rec["request_id"]] = int(rec["prompt_len"])
    return prompt_len


def load_output_lens(trace_path: str) -> dict[str, int]:
    """request_id -> output_len from a trace JSONL (the decode-fit target x)."""
    output_len: dict[str, int] = {}
    with open(trace_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            output_len[rec["request_id"]] = int(rec["output_len"])
    return output_len


def collect_decode_points(
    result_dir: str, trace_path: str
) -> tuple[list[float], list[float], int, int]:
    """Pool decode points from every ``plas.trial*.json`` in ``result_dir``.

    Returns (out_xs, decode_ys, n_negative, n_dropped_unjoined). Each point is
    (output_len_from_trace, latency_s - ttft_s), the same decode-extraction used
    by ``fit_config``. ``n_negative`` counts physically-impossible negative
    decode times (the decode analogue of the prefill ``ttft_s > 0.1`` warmup
    artifact check); they are reported, not silently kept.
    """
    output_len = load_output_lens(trace_path)
    out_xs: list[float] = []
    decode_ys: list[float] = []
    n_negative = 0
    n_dropped = 0
    trials = sorted(
        f for f in os.listdir(result_dir)
        if f.startswith("plas.trial") and f.endswith(".json")
    )
    if not trials:
        raise SystemExit(f"no plas.trial*.json under {result_dir}")
    for name in trials:
        with open(os.path.join(result_dir, name)) as f:
            records = json.load(f)
        for rec in records:
            rid = rec["request_id"]
            if rid not in output_len:
                n_dropped += 1
                continue
            dl = float(rec["latency_s"]) - float(rec["ttft_s"])
            if dl < 0.0:
                n_negative += 1
            out_xs.append(float(output_len[rid]))
            decode_ys.append(dl)
    return out_xs, decode_ys, n_negative, n_dropped


def fit_decode_by_policy() -> dict:
    """Fit each policy-specific pooled decode rate; return the
    ``decode_by_policy`` sub-dict (``{policy: {seqs_tok_key: {...}}}``)."""
    by_policy: dict[str, dict] = {}
    for policy, cfg_key, lats_dir, lats_trace, sg_dir, sg_trace in (
        PLAS_DECODE_SOURCES
    ):
        lats_x, lats_y, lats_neg, lats_drop = collect_decode_points(
            lats_dir, lats_trace
        )
        sg_x, sg_y, sg_neg, sg_drop = collect_decode_points(sg_dir, sg_trace)
        xs = lats_x + sg_x
        ys = lats_y + sg_y
        n_negative = lats_neg + sg_neg
        n_dropped = lats_drop + sg_drop
        slope, intercept, r2 = ols_with_intercept(xs, ys)
        rel_lats = os.path.relpath(lats_dir, BENCH)
        rel_sg = os.path.relpath(sg_dir, BENCH)
        entry = {
            "decode_slope": slope,
            "decode_intercept": intercept,
            "decode_r2": r2,
            "n": len(xs),
            "source": (
                f"pooled real-PLAS decode over 5 trials each of "
                f"benchmarks/{rel_lats}/plas.trial*.json and "
                f"benchmarks/{rel_sg}/plas.trial*.json, decode=(latency_s-"
                f"ttft_s)~output_len. No artifact exclusion needed "
                f"(n_negative_decode={n_negative}, n_dropped_unjoined="
                f"{n_dropped})."
            ),
        }
        by_policy.setdefault(policy, {})[cfg_key] = entry
        print(
            f"[decode_by_policy] {policy}/{cfg_key}: slope={slope:.6e} "
            f"int={intercept:.6f} R2={r2:.4f} n={len(xs)} "
            f"neg={n_negative} dropped={n_dropped}"
        )
    return by_policy


def main_decode_by_policy() -> None:
    """Merge the policy-specific decode fit into the existing calibration JSON.

    Loads ``timing_calibration.json``, adds/updates the top-level
    ``decode_by_policy`` dict and the clarifying FCFS-decode comment, and writes
    it back. Never touches the FCFS per-(seqs,tok) grid or the prefill table.
    """
    with open(OUT_PATH) as f:
        calibration = json.load(f)
    comment_key, comment_text = _DECODE_FCFS_COMMENT
    calibration[comment_key] = comment_text
    calibration["decode_by_policy"] = fit_decode_by_policy()
    with open(OUT_PATH, "w") as f:
        json.dump(calibration, f, indent=2, sort_keys=True)
    print(f"merged decode_by_policy into {OUT_PATH}")


# --- TP-aware fit (SCAFFOLDING: no real tp_size!=1 data exists yet) ----------
#
# Mirrors fit_decode_by_policy / main_decode_by_policy exactly, except the
# fitted entries are written under "_tp{N}"-suffixed keys so CalibratedTimingFn
# (tp_size=N) can find them:
#   * decode : decode_by_policy[policy]["seqs{S}_tok{T}_tp{N}"]
#   * prefill: prefill_by_max_num_tokens["{T}_tp{N}"]
# Decode extraction is identical to collect_decode_points ((latency_s-ttft_s) ~
# output_len, with the negative-decode artifact count). Prefill extraction
# mirrors the zero-queueing profiling convention that produced
# prefill_by_max_num_tokens (ttft_s ~ prompt_len, excluding ttft_s > 0.1 warmup
# artifacts). These functions are READY but MUST NOT be run until real
# TP=1/TP=2 result files exist -- running now would either fail (no files) or
# fabricate numbers from nothing. The pure-computation cores (fit_decode_tp /
# fit_prefill_tp) take ALREADY-LOADED in-memory records, so they are unit-
# testable with synthetic data and never read files themselves (the file IO
# lives in main_tp()).
#
# Populate TP_SOURCES with real run directories once hardware calibration lands;
# empty today on purpose so main_tp() refuses to run rather than invent data.
PREFILL_TTFT_ARTIFACT_S = 0.1  # ttft_s above this is a warmup artifact, dropped.

TP_SOURCES: list[dict] = []


def fit_decode_tp(
    record_sources: list[tuple[list[dict], dict[str, int]]],
    tp_size: int,
    cfg_key: str,
    policy: str = "fcfs",
    source: str = "",
) -> tuple[str, str, dict]:
    """Fit a TP-specific pooled decode rate from IN-MEMORY records.

    ``record_sources`` is a list of ``(records, output_len)`` pairs (one per
    pooled run), where ``records`` is a per-request record list (each with
    ``request_id``/``ttft_s``/``latency_s``) and ``output_len`` maps
    ``request_id -> output_len``. Pools every joinable point across all sources,
    fits ``(latency_s - ttft_s) ~ output_len`` with intercept (same extraction
    as ``collect_decode_points``), and returns ``(tp_key, policy, entry)`` where
    ``tp_key = f"{cfg_key}_tp{tp_size}"``. Raises ``ValueError`` for
    ``tp_size == 1`` (single GPU keeps the unsuffixed keys -- use ``main`` /
    ``main_decode_by_policy``).
    """
    if tp_size == 1:
        raise ValueError(
            "fit_decode_tp is for tp_size != 1; the tp_size=1 (single-GPU) fit "
            "uses the unsuffixed keys written by main()/main_decode_by_policy()"
        )
    xs: list[float] = []
    ys: list[float] = []
    n_negative = 0
    n_dropped = 0
    for records, output_len in record_sources:
        for rec in records:
            rid = rec["request_id"]
            if rid not in output_len:
                n_dropped += 1
                continue
            dl = float(rec["latency_s"]) - float(rec["ttft_s"])
            if dl < 0.0:
                n_negative += 1
            xs.append(float(output_len[rid]))
            ys.append(dl)
    slope, intercept, r2 = ols_with_intercept(xs, ys)
    tp_key = f"{cfg_key}_tp{tp_size}"
    entry = {
        "decode_slope": slope,
        "decode_intercept": intercept,
        "decode_r2": r2,
        "n": len(xs),
        "tp_size": tp_size,
        "source": source
        or (
            f"pooled real TP decode (tp_size={tp_size}), decode=(latency_s-"
            f"ttft_s)~output_len (n_negative_decode={n_negative}, "
            f"n_dropped_unjoined={n_dropped})"
        ),
    }
    return tp_key, policy, entry


def fit_prefill_tp(
    record_sources: list[tuple[list[dict], dict[str, int]]],
    tp_size: int,
    max_num_tokens: int,
    source: str = "",
) -> tuple[str, dict]:
    """Fit a TP-specific prefill rate from IN-MEMORY records.

    ``record_sources`` is a list of ``(records, prompt_len)`` pairs. Pools every
    joinable point, EXCLUDING ``ttft_s > 0.1`` warmup artifacts (the same
    convention that produced the clean, zero-queueing ``prefill_by_max_num_tokens``
    table), fits ``ttft_s ~ prompt_len`` with intercept, and returns
    ``(tok_key, entry)`` where ``tok_key = f"{max_num_tokens}_tp{tp_size}"``.
    Raises ``ValueError`` for ``tp_size == 1`` (single GPU keeps ``"{T}"``).
    """
    if tp_size == 1:
        raise ValueError(
            "fit_prefill_tp is for tp_size != 1; the tp_size=1 prefill fit uses "
            "the unsuffixed '{max_num_tokens}' keys"
        )
    xs: list[float] = []
    ys: list[float] = []
    n_artifact = 0
    n_dropped = 0
    for records, prompt_len in record_sources:
        for rec in records:
            rid = rec["request_id"]
            if rid not in prompt_len:
                n_dropped += 1
                continue
            ttft = float(rec["ttft_s"])
            if ttft > PREFILL_TTFT_ARTIFACT_S:
                n_artifact += 1
                continue
            xs.append(float(prompt_len[rid]))
            ys.append(ttft)
    slope, intercept, r2 = ols_with_intercept(xs, ys)
    tok_key = f"{max_num_tokens}_tp{tp_size}"
    entry = {
        "prefill_slope": slope,
        "prefill_intercept": intercept,
        "prefill_r2": r2,
        "n": len(xs),
        "tp_size": tp_size,
        "source": source
        or (
            f"pooled real TP prefill (tp_size={tp_size}), ttft_s~prompt_len, "
            f"ttft_s>{PREFILL_TTFT_ARTIFACT_S} artifacts excluded "
            f"(n_artifact={n_artifact}, n_dropped_unjoined={n_dropped})"
        ),
    }
    return tok_key, entry


def main_tp() -> None:
    """Merge real TP-specific decode/prefill fits into the calibration JSON.

    Refuses to run until ``TP_SOURCES`` is populated with real run directories
    (empty today -- there is no TP data yet). When populated, loads each run's
    records + trace, calls ``fit_decode_tp`` / ``fit_prefill_tp``, and writes the
    ``_tp{N}``-suffixed entries WITHOUT touching any tp_size=1 data.
    """
    if not TP_SOURCES:
        raise SystemExit(
            "no TP_SOURCES configured: no real tp_size!=1 result files exist "
            "yet. Populate TP_SOURCES after hardware calibration before running "
            "`fit_timing_model.py tp`. Refusing to fabricate TP data."
        )
    with open(OUT_PATH) as f:
        calibration = json.load(f)
    for src in TP_SOURCES:
        records = json.load(open(src["result_json"]))
        if src.get("kind") == "prefill":
            prompt_len = load_prompt_lens(src["trace"])
            tok_key, entry = fit_prefill_tp(
                [(records, prompt_len)], src["tp_size"], src["max_num_tokens"]
            )
            calibration.setdefault("prefill_by_max_num_tokens", {})[tok_key] = (
                entry
            )
            print(f"[tp prefill] wrote prefill_by_max_num_tokens[{tok_key!r}]")
        else:
            output_len = load_output_lens(src["trace"])
            tp_key, policy, entry = fit_decode_tp(
                [(records, output_len)],
                src["tp_size"],
                src["cfg_key"],
                src.get("policy", "fcfs"),
            )
            calibration.setdefault("decode_by_policy", {}).setdefault(
                policy, {}
            )[tp_key] = entry
            print(
                f"[tp decode] wrote decode_by_policy[{policy!r}][{tp_key!r}]"
            )
    with open(OUT_PATH, "w") as f:
        json.dump(calibration, f, indent=2, sort_keys=True)
    print(f"merged TP fits into {OUT_PATH}")


def discover_configs(calib_dir: str) -> list[str]:
    keys = []
    for name in sorted(os.listdir(calib_dir)):
        d = os.path.join(calib_dir, name)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "fcfs.json")):
            keys.append(name)
    return keys


def fit_config(
    config_dir: str, prompt_len: dict[str, int]
) -> tuple[dict, int, int]:
    """Fit one config directory. Returns (coeffs_dict, n_joined, n_dropped)."""
    with open(os.path.join(config_dir, "fcfs.json")) as f:
        records = json.load(f)

    prompt_xs: list[float] = []
    ttft_ys: list[float] = []
    out_xs: list[float] = []
    decode_ys: list[float] = []
    n_dropped = 0
    for rec in records:
        rid = rec["request_id"]
        if rid not in prompt_len:
            n_dropped += 1
            continue
        pl = prompt_len[rid]
        ol = rec["output_len"]
        ttft = rec["ttft_s"]
        lat = rec["latency_s"]
        prompt_xs.append(float(pl))
        ttft_ys.append(float(ttft))
        out_xs.append(float(ol))
        decode_ys.append(float(lat - ttft))

    p_slope, p_int, p_r2 = ols_with_intercept(prompt_xs, ttft_ys)
    d_slope, d_int, d_r2 = ols_with_intercept(out_xs, decode_ys)
    coeffs = {
        "prefill_slope": p_slope,
        "prefill_intercept": p_int,
        "prefill_r2": p_r2,
        "decode_slope": d_slope,
        "decode_intercept": d_int,
        "decode_r2": d_r2,
        "n": len(prompt_xs),
    }
    return coeffs, len(prompt_xs), n_dropped


def main() -> None:
    prompt_len = load_prompt_lens(TRACE_PATH)
    configs = discover_configs(CALIB_DIR)
    if not configs:
        raise SystemExit(f"no config dirs with fcfs.json under {CALIB_DIR}")

    calibration: dict[str, dict] = {}
    print(f"Fitting {len(configs)} configs from {CALIB_DIR}")
    print(f"trace prompt_len entries: {len(prompt_len)}")
    print("-" * 78)
    header = (
        f"{'config':<16} {'n':>7} {'drop':>5}  "
        f"{'prefill(ttft~prompt)':>28}  {'decode(dlat~output)':>28}"
    )
    print(header)
    for key in configs:
        coeffs, n_joined, n_dropped = fit_config(
            os.path.join(CALIB_DIR, key), prompt_len
        )
        calibration[key] = coeffs
        pre = (
            f"slope={coeffs['prefill_slope']:.3e} "
            f"int={coeffs['prefill_intercept']:.3f} "
            f"R2={coeffs['prefill_r2']:.3f}"
        )
        dec = (
            f"slope={coeffs['decode_slope']:.3e} "
            f"int={coeffs['decode_intercept']:.3f} "
            f"R2={coeffs['decode_r2']:.3f}"
        )
        print(f"{key:<16} {n_joined:>7} {n_dropped:>5}  {pre:>28}  {dec:>28}")

    with open(OUT_PATH, "w") as f:
        json.dump(calibration, f, indent=2, sort_keys=True)
    print("-" * 78)
    print(f"wrote {OUT_PATH}")

    # Fit-quality callout: name any component that fits poorly, plainly.
    poor = []
    for key, c in calibration.items():
        if c["prefill_r2"] < POOR_R2:
            poor.append(f"{key} prefill R2={c['prefill_r2']:.3f}")
        if c["decode_r2"] < POOR_R2:
            poor.append(f"{key} decode R2={c['decode_r2']:.3f}")
    if poor:
        print(f"POOR FITS (R2 < {POOR_R2}):")
        for p in poor:
            print(f"  {p}")
    else:
        print(f"All fits R2 >= {POOR_R2}.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "decode_by_policy":
        main_decode_by_policy()
    elif len(sys.argv) > 1 and sys.argv[1] == "tp":
        main_tp()
    else:
        main()
