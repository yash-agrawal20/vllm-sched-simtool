#!/usr/bin/env python3
import argparse
import asyncio
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any, List

from vllm import AsyncLLMEngine
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import SamplingParams

# Output schema version. Bumped when the meaning of a result field changes so a
# reader can tell which methodology produced a file without guessing.
# "v2_arrival_anchored": latency_s/ttft_s are measured from a request's true
# arrival_wall_time (arrival-time anchoring, 2026-09-28 fix), so they include
# admission-gate queue wait (also exposed as queue_wait_s). Older files (no
# marker, treat as v1) anchored these to the post-gate submit_time and hid that
# wait, making them NOT column-for-column comparable on latency_s/ttft_s.
DRIVER_SCHEMA_VERSION = "v2_arrival_anchored"

# Perfetto/Chrome trace helper
class ChromeTracer:
    """
    Minimal Chrome trace writer compatible with Perfetto UI.
    Emits events in microseconds. Use `save()` to write a single JSON array.
    """

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.pid = os.getpid()
        self.tid = 0

    @staticmethod
    def now_us() -> int:
        return int(time.time() * 1_000_000)

    def instant(self, name: str, ts_us: int | None = None, args: dict | None = None) -> None:
        self.events.append({
            "name": name,
            "ph": "i",
            "s": "t",
            "ts": ts_us if ts_us is not None else self.now_us(),
            "pid": self.pid,
            "tid": self.tid,
            "args": args or {},
        })

    def begin(self, name: str, ts_us: int | None = None, args: dict | None = None) -> None:
        self.events.append({
            "name": name,
            "ph": "B",
            "ts": ts_us if ts_us is not None else self.now_us(),
            "pid": self.pid,
            "tid": self.tid,
            "args": args or {},
        })

    def end(self, name: str, ts_us: int | None = None, args: dict | None = None) -> None:
        self.events.append({
            "name": name,
            "ph": "E",
            "ts": ts_us if ts_us is not None else self.now_us(),
            "pid": self.pid,
            "tid": self.tid,
            "args": args or {},
        })

    def counter(self, name: str, value: float | int, ts_us: int | None = None, args: dict | None = None) -> None:
        ev_args = {"value": value}
        if args:
            ev_args.update(args)
        self.events.append({
            "name": name,
            "ph": "C",
            "ts": ts_us if ts_us is not None else self.now_us(),
            "pid": self.pid,
            "tid": self.tid,
            "args": ev_args,
        })

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.events, f)

# Parses a comma-seperated string into a list of integers
# Used for CLI arguments like percentiles, decode quanta, service thresholds
def _parse_int_list(raw: str) -> List[int]:
    return [int(tok) for tok in raw.split(",") if tok]

def _trial_output_path(base: str, trial: int, num_trials: int) -> str:
    """Return the per-trial output path. For single-trial runs the base path is
    used unchanged (backward compatible); for multi-trial runs a `.trialN`
    suffix is inserted before the extension so trials do not clobber each other."""
    if num_trials == 1:
        return base
    root, ext = os.path.splitext(base)
    return f"{root}.trial{trial}{ext}"


async def _run_trial(
    args: argparse.Namespace,
    engine: "AsyncLLMEngine",
    trace: list[dict[str, Any]],
    trial: int,
    num_trials: int,
) -> dict[str, float] | None:
    """Replay the trace once against `engine` and return a metrics dict, or None
    if no request produced a latency. State (results, tracer, timing, RNG) is
    per-trial so repeated trials are independent."""

    # Per-trial noise RNG. Single-trial runs keep the historical seed exactly;
    # multi-trial runs vary the seed per trial via `--seed-base` so stochastic
    # elements (output-length noise) differ across trials.
    noise_seed = args.output_noise_seed if num_trials == 1 else args.seed_base + trial
    noise_rng = random.Random(noise_seed)

    tracer = ChromeTracer()
    tracer.instant("RUN_START", args={
        "trace": args.trace,
        "model": args.model,
        "policy": args.scheduler_policy,
        "beta": args.beta,
        "decode_quanta": args.decode_quanta,
        "service_thresholds": args.service_thresholds,
        "max_inflight": args.max_inflight,
        "max_num_seqs": args.max_num_seqs,
        "max_num_tokens": args.max_num_tokens,
        "slo_seconds": args.slo_seconds,
        "trial": trial,
        "num_trials": num_trials,
    })

    results: list[dict[str, Any]] = []
    tasks: list[asyncio.Task] = []

    # Semaphore to limit the number of in-flight requests
    limiter = asyncio.Semaphore(args.max_inflight)
    start_t = time.monotonic()
    # Wall-clock anchor paired with the monotonic `start_t`. Used to convert a
    # request's scheduled `arrival_time` (offset from run start) into an
    # absolute wall-clock instant, so latency/TTFT are measured from the true
    # arrival time rather than from a timestamp captured after the concurrency
    # gate (which hides admission-gate queueing when the semaphore is saturated).
    wall_start = time.time()
    tracer.counter("inflight", 0)

    async def launch(req: dict[str, Any]) -> None:
        async with limiter:
            await schedule_request(req)

    # Schedules a single request based on its arrival time
    async def schedule_request(req: dict[str, Any]) -> None:
        tracer.instant("ARRIVAL_SCHEDULED", args={
            "request_id": req["request_id"],
            "program_id": req["request_id"].split("-")[0],
            "arrival_time": req["arrival_time"],
            "output_len": req.get("output_len"),
        })
        await asyncio.sleep(max(0.0, start_t + req["arrival_time"] - time.monotonic()))

        # SJF priority: lower value = served sooner in PriorityRequestQueue
        if args.sjf_estimator == "prompt_only":
            req_priority = req["prompt_len"]
        elif args.sjf_estimator == "prompt_plus_output":
            true_output = req["output_len"]
            if args.output_noise_sigma > 0.0:
                # Log-normal noise: noisy = true * exp(N(0, sigma^2))
                # sigma=0.25 ~ 25% relative error; sigma=1.0 ~ order-of-magnitude errors
                noise = math.exp(noise_rng.gauss(0.0, args.output_noise_sigma))
                noisy_output = max(1, int(true_output * noise))
            else:
                noisy_output = true_output
            req_priority = req["prompt_len"] + noisy_output
        else:
            req_priority = 0

        sampling = SamplingParams(
            max_tokens=req["output_len"],
            ignore_eos=True,
            temperature=0.0,
            top_p=1.0,
            extra_args={"expected_output_tokens": req["output_len"]},
        )
        # Unique request id per trial so ids never collide inside the engine
        # across repeated trials. Recorded/traced id stays the original.
        gen_req_id = (
            req["request_id"] if num_trials == 1
            else f'{req["request_id"]}::t{trial}'
        )
        # True arrival: the instant this request was meant to enter the system
        # (run-start wall clock + its scheduled offset). `submitted` is captured
        # only *after* the concurrency semaphore was acquired and the arrival
        # sleep elapsed, so any wait for a free admission slot sits between
        # `arrival_wall` and `submitted`. Downstream latency/TTFT/SLO metrics are
        # measured from `arrival_wall` so that admission-gate queueing is visible.
        arrival_wall = wall_start + req["arrival_time"]
        submitted = time.time()
        submitted_us = int(submitted * 1_000_000)
        tracer.begin("REQUEST_GENERATION", ts_us=submitted_us, args={
            "request_id": req["request_id"],
            "program_id": req["request_id"].split("-")[0],
            "policy": args.scheduler_policy,
            "output_len": req.get("output_len"),
        })

        # Generate the output asynchronously and record the results
        try:
            first_token_emitted = False
            first_token_time = None
            async for _ in engine.generate(req["prompt"], sampling, request_id=gen_req_id, priority=req_priority):
                if not first_token_emitted:
                    first_token_time = time.time()
                    tracer.instant("FIRST_TOKEN", args={"request_id": req["request_id"]})
                    first_token_emitted = True
            finished = time.time()
            finished_us = int(finished * 1_000_000)
            tracer.end("REQUEST_GENERATION", ts_us=finished_us, args={"request_id": req["request_id"]})
            results.append(
                {
                    "schema_version": DRIVER_SCHEMA_VERSION,
                    "request_id": req["request_id"],
                    "pid": req["request_id"].split("-")[0],
                    "arrival_time": req["arrival_time"],
                    "arrival_wall_time": arrival_wall,
                    "submit_time": submitted,
                    "queue_wait_s": submitted - arrival_wall,
                    "first_token_time": first_token_time,
                    "finish_time": finished,
                    "ttft_s": (
                        (first_token_time - arrival_wall)
                        if first_token_time is not None
                        else None
                    ),
                    "latency_s": finished - arrival_wall,
                    "output_len": req["output_len"],
                }
            )
        except Exception as exc:
            results.append(
                {
                    "request_id": req["request_id"],
                    "pid": req["request_id"].split("-")[0],
                    "error": str(exc),
                }
            )
            print(f"[WARN] request {req['request_id']} failed: {exc}")

    # Launch all requests as tasks
    for req in trace:
        tasks.append(asyncio.create_task(launch(req)))

    # Wait for all tasks to complete
    await asyncio.gather(*tasks)

    # Write results to the output file (per-trial path when num_trials > 1)
    out_path = _trial_output_path(args.output_file, trial, num_trials)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {len(results)} results to {out_path}")

    # Save Perfetto/Chrome trace if requested
    if getattr(args, "perfetto_trace", None):
        tracer.instant("RUN_END")
        tracer.save(Path(_trial_output_path(args.perfetto_trace, trial, num_trials)))
        print(f"Perfetto trace written for trial {trial}")

    # Compute and print summary statistics.
    latencies = [r["latency_s"] for r in results if "latency_s" in r]
    ttfts = [r["ttft_s"] for r in results if r.get("ttft_s") is not None]
    if not latencies:
        return None

    slo_thresh = args.slo_seconds
    duration = max(r["finish_time"] for r in results if "latency_s" in r) - min(
        r["arrival_wall_time"] for r in results if "latency_s" in r
    )
    throughput = len(latencies) / duration if duration > 0 else 0.0
    violations = sum(lat > slo_thresh for lat in latencies)
    violation_rate = violations / len(latencies)

    avg_latency = mean(latencies)
    pct_vals = {pct: percentile(latencies, pct) for pct in args.report_percentiles}
    pct_fmt = "  |  ".join(f"P{int(pct)}: {pct_vals[pct]:.2f}s" for pct in args.report_percentiles)
    ttft_avg = mean(ttfts) if ttfts else float("nan")
    ttft_p95 = percentile(ttfts, 95) if ttfts else float("nan")
    ttft_p99 = percentile(ttfts, 99) if ttfts else float("nan")
    print(
        f"[trial {trial + 1}/{num_trials}] "
        f"Avg latency: {avg_latency:.2f}s  |  Throughput: {throughput:.2f} r/s  |  "
        f"SLO>{slo_thresh}s: {violations} ({violation_rate:.2%})  |  {pct_fmt}  |  "
        f"TTFT avg/p95/p99: {ttft_avg:.2f}/{ttft_p95:.2f}/{ttft_p99:.2f}s"
    )

    return {
        "avg_latency_s": avg_latency,
        "p95_s": pct_vals.get(95, float("nan")),
        "p99_s": pct_vals.get(99, float("nan")),
        "avg_ttft_s": ttft_avg,
        "p95_ttft_s": ttft_p95,
        "p99_ttft_s": ttft_p99,
        "throughput_rps": throughput,
        "slo_violations": float(violations),
        "slo_violation_rate": violation_rate,
    }


async def run_benchmark(args: argparse.Namespace) -> None:

    # Reads the trace file (JSONL), each line is a request dict with fields:
    # - arrival_time, prompt, output_len, request_id
    with open(args.trace, "r", encoding="utf-8") as f:
        trace = [json.loads(line) for line in f]
    print(f"Loaded {len(trace)} requests from {args.trace}")

    # Create the vLLM engine with the specified scheduler policy and Autellix parameters
    engine_args = AsyncEngineArgs(
        model=args.model,
        tensor_parallel_size=args.tp_size,
        pipeline_parallel_size=1,
        max_model_len=args.max_model_len,
    )

    vllm_config = engine_args.create_engine_config()

    # Configure the scheduler with the specified parameters
    scheduler_cfg = vllm_config.scheduler_config
    scheduler_cfg.max_num_seqs = args.max_num_seqs
    scheduler_cfg.max_num_batched_tokens = args.max_num_tokens
    scheduler_cfg.stream_interval = 1
    scheduler_cfg.policy = args.scheduler_policy

    # Configure Autellix-specific parameters for Autellix variants.
    if scheduler_cfg.policy in ("autellix", "autellix_hybrid"):
        auto_cfg = scheduler_cfg.autellix_config
        auto_cfg.starvation_ratio_beta = args.beta
        auto_cfg.decode_quanta = tuple(_parse_int_list(args.decode_quanta))
        auto_cfg.service_thresholds = tuple(_parse_int_list(args.service_thresholds))
        auto_cfg.short_prefill_token_threshold = args.short_prefill_threshold
        auto_cfg.prefill_decode_ratio = args.prefill_decode_ratio
        auto_cfg.size_aware_enabled = args.size_aware_enabled
        auto_cfg.expected_tokens_source = args.expected_tokens_source
        auto_cfg.short_remaining_threshold = args.short_remaining_threshold
        auto_cfg.medium_remaining_threshold = args.medium_remaining_threshold
        auto_cfg.small_request_boost_levels = args.small_request_boost_levels
        auto_cfg.medium_request_boost_levels = args.medium_request_boost_levels
        auto_cfg.starvation_max_wait_seconds = args.starvation_max_wait_seconds
        auto_cfg.admission_mode = args.autellix_admission

    # Create the asynchronous LLM engine (reused across trials)
    engine = AsyncLLMEngine.from_vllm_config(
        vllm_config,
        enable_log_requests=engine_args.enable_log_requests,
        disable_log_stats=getattr(engine_args, "disable_log_stats", False),
    )

    num_trials = max(1, args.num_trials)
    trial_metrics: list[dict[str, float]] = []
    for trial in range(num_trials):
        if trial > 0:
            # Reset the prefix cache between trials so a warm cache from an
            # earlier trial does not bias later ones (keeps trials independent).
            await engine.reset_prefix_cache()
        metrics = await _run_trial(args, engine, trace, trial, num_trials)
        if metrics is not None:
            trial_metrics.append(metrics)

    if args.summary_file and trial_metrics:
        if num_trials == 1:
            _write_single_trial_summary(args, trial_metrics[0])
        else:
            _write_aggregated_summary(args, trial_metrics)


# Metric keys aggregated across trials, in summary-column order.
_METRIC_KEYS = [
    "avg_latency_s",
    "p95_s",
    "p99_s",
    "avg_ttft_s",
    "p95_ttft_s",
    "p99_ttft_s",
    "throughput_rps",
    "slo_violations",
    "slo_violation_rate",
]


def _config_row(args: argparse.Namespace) -> dict[str, Any]:
    """Config columns shared by single-trial and aggregated summary rows."""
    return {
        "schema_version": DRIVER_SCHEMA_VERSION,
        "trace": args.trace,
        "scheduler": args.scheduler_policy,
        "sjf_estimator": args.sjf_estimator,
        "output_noise_sigma": args.output_noise_sigma,
        "beta": args.beta if args.scheduler_policy in ("autellix", "autellix_hybrid") else "-",
        "decode_quanta": args.decode_quanta,
        "service_thresholds": args.service_thresholds,
        "short_prefill_threshold": args.short_prefill_threshold,
        "prefill_decode_ratio": args.prefill_decode_ratio,
        "size_aware_enabled": args.size_aware_enabled,
        "expected_tokens_source": args.expected_tokens_source,
        "short_remaining_threshold": args.short_remaining_threshold,
        "medium_remaining_threshold": args.medium_remaining_threshold,
        "small_request_boost_levels": args.small_request_boost_levels,
        "medium_request_boost_levels": args.medium_request_boost_levels,
        "starvation_max_wait_seconds": args.starvation_max_wait_seconds,
        "autellix_admission": args.autellix_admission,
        "max_inflight": args.max_inflight,
        "max_num_seqs": args.max_num_seqs,
        "max_num_tokens": args.max_num_tokens,
    }


def _write_single_trial_summary(args: argparse.Namespace, m: dict[str, float]) -> None:
    """Write a single-trial summary row. Byte-identical schema to pre-trials
    behaviour so existing result files and parsers are unaffected."""
    row = _config_row(args)
    row.update({
        "avg_latency_s": f"{m['avg_latency_s']:.4f}",
        "p95_s": f"{m['p95_s']:.4f}",
        "p99_s": f"{m['p99_s']:.4f}",
        "avg_ttft_s": f"{m['avg_ttft_s']:.4f}",
        "p95_ttft_s": f"{m['p95_ttft_s']:.4f}",
        "p99_ttft_s": f"{m['p99_ttft_s']:.4f}",
        "throughput_rps": f"{m['throughput_rps']:.4f}",
        "slo_seconds": args.slo_seconds,
        "slo_violations": int(m["slo_violations"]),
        "slo_violation_rate": f"{m['slo_violation_rate']:.4f}",
    })
    write_summary_row(summary_path=Path(args.summary_file), row=row)


def _write_aggregated_summary(
    args: argparse.Namespace, trials: list[dict[str, float]]
) -> None:
    """Write one summary row aggregating N trials: each metric column holds the
    mean, with an adjacent `<metric>_std` column for the sample std dev."""
    row = _config_row(args)
    row["num_trials"] = len(trials)
    for key in _METRIC_KEYS:
        vals = [t[key] for t in trials]
        mu = mean(vals)
        sd = stdev(vals) if len(vals) > 1 else 0.0
        row[key] = f"{mu:.4f}"
        row[f"{key}_std"] = f"{sd:.4f}"
    row["slo_seconds"] = args.slo_seconds
    write_summary_row(summary_path=Path(args.summary_file), row=row)


def write_summary_row(summary_path: Path, row: dict[str, Any]) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    header = list(row.keys())
    file_exists = summary_path.exists()
    with summary_path.open("a", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=header)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

def percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return float("nan")
    vals = sorted(vals)
    k = (len(vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    if f == c:
        return vals[int(k)]
    return vals[f] + (vals[c] - vals[f]) * (k - f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--output-file", required=True)
    parser.add_argument(
        "--scheduler-policy",
        choices=["fcfs", "priority", "autellix", "autellix_hybrid"],
        default="fcfs",
    )
    parser.add_argument(
        "--sjf-estimator",
        choices=["none", "prompt_only", "prompt_plus_output"],
        default="none",
        help="SJF priority source: prompt_only=prompt_len, prompt_plus_output=prompt_len+output_len. Forces policy=priority when set.",
    )
    parser.add_argument(
        "--output-noise-sigma", type=float, default=0.0,
        help=(
            "Log-normal noise sigma applied to output_len when sjf_estimator=prompt_plus_output. "
            "0.0 (default) = oracle (exact output_len). "
            "0.25 = ~25%% relative error. 0.5 = ~50%% error. 1.0 = order-of-magnitude errors. "
            "Models an imperfect output-length predictor: noisy = output_len * exp(N(0, sigma^2))."
        ),
    )
    parser.add_argument(
        "--output-noise-seed", type=int, default=1337,
        help="RNG seed for output-length noise (ensures reproducible noise across runs).",
    )
    parser.add_argument(
        "--num-trials", type=int, default=1,
        help=(
            "Number of repeated trials of the same config against one engine. "
            "1 (default) = single trial, byte-identical output/summary to before. "
            ">1 = replay the trace N times (prefix cache reset between trials) and "
            "write one summary row with per-metric mean and <metric>_std columns."
        ),
    )
    parser.add_argument(
        "--seed-base", type=int, default=0,
        help=(
            "Base seed for per-trial stochastic elements (output-length noise RNG); "
            "trial i uses seed_base+i. Only used when --num-trials>1."
        ),
    )
    parser.add_argument("--beta", type=float, default=1.5)
    parser.add_argument("--decode-quanta", default="16,32,64,128")
    parser.add_argument("--service-thresholds", default="512,2048,8192")
    parser.add_argument("--short-prefill-threshold", type=int, default=512)
    parser.add_argument("--prefill-decode-ratio", type=int, default=2)
    parser.add_argument("--size-aware-enabled", action="store_true")
    parser.add_argument(
        "--expected-tokens-source",
        choices=["extra_args_or_max_tokens", "extra_args", "max_tokens"],
        default="extra_args_or_max_tokens",
    )
    parser.add_argument("--short-remaining-threshold", type=int, default=96)
    parser.add_argument("--medium-remaining-threshold", type=int, default=384)
    parser.add_argument("--small-request-boost-levels", type=int, default=2)
    parser.add_argument("--medium-request-boost-levels", type=int, default=1)
    parser.add_argument("--starvation-max-wait-seconds", type=float, default=2.0)
    parser.add_argument(
        "--autellix-admission",
        choices=["legacy", "plas"],
        default="legacy",
        help=(
            "Autellix waiting-queue admission ordering. legacy (default) = "
            "historical two-class prefill FIFO + decode MLFQ. plas = order "
            "fresh requests by their program's attained service "
            "(least-attained-service first), evaluated at dispatch."
        ),
    )
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--max-num-tokens", type=int, default=2048)
    parser.add_argument("--max-inflight", type=int, default=64)
    parser.add_argument("--slo-seconds", type=float, default=6.0)
    parser.add_argument("--summary-file", default=None)
    parser.add_argument("--report-percentiles", default="50,90,95,99")
    parser.add_argument("--perfetto-trace", default=None, help="Path to write Perfetto/Chrome trace JSON (optional)")
    args = parser.parse_args()
    args.report_percentiles = _parse_int_list(args.report_percentiles) or [95, 99]
    if args.sjf_estimator != "none" and args.scheduler_policy not in ("priority",):
        print(f"[INFO] --sjf-estimator={args.sjf_estimator} requires priority queue; forcing --scheduler-policy=priority")
        args.scheduler_policy = "priority"
    asyncio.run(run_benchmark(args))