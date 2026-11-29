# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate small, fully-synthetic example traces for vllm-sched-simtool.

These traces exist so a fresh user can run the simulator immediately without any
real (non-redistributable) benchmark data. They are NOT derived from ShareGPT,
BFCL, LATS, HotpotQA, Azure, or any other external dataset -- every field is
produced by a seeded pseudo-random generator from a fixed neutral filler string.

Output JSONL schema (the schema every simtool trace uses):
    request_id, prompt, prompt_len, output_len, arrival_time

Two traces are emitted:

  * ``singleton_programs.jsonl`` -- one call per program (no delimiter in the
    request_id), the BFCL/Azure-style singleton case.
  * ``multicall_programs.jsonl`` -- multi-call programs (``prog_{p}-call_{c}``),
    the LATS/ShareGPT-style agentic case. All calls of a program share one
    arrival time, matching the real multi-call trace semantics simtool models.

Run:
    python examples/gen_example_traces.py --out-dir examples/traces
"""

from __future__ import annotations

import argparse
import json
import os
import random

# Neutral filler used to synthesize prompt text. Not drawn from any dataset.
_FILLER_WORDS = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
    "omicron pi rho sigma tau upsilon phi chi psi omega node edge token batch "
    "queue policy request program schedule latency throughput window service"
).split()


def _synth_prompt(rng: random.Random, prompt_len: int) -> str:
    """A deterministic neutral text of roughly ``prompt_len`` filler words."""
    return " ".join(rng.choice(_FILLER_WORDS) for _ in range(prompt_len))


def gen_singleton(rng: random.Random, n: int) -> list[dict]:
    """``n`` singleton programs: one call each, request_id has no delimiter so
    each request is its own program (the BFCL/Azure-style case)."""
    records = []
    arrival = 0.0
    for i in range(n):
        prompt_len = rng.randint(16, 512)
        output_len = rng.randint(8, 256)
        records.append(
            {
                "request_id": f"single_{i:04d}",
                "prompt": _synth_prompt(rng, prompt_len),
                "prompt_len": prompt_len,
                "output_len": output_len,
                "arrival_time": round(arrival, 3),
            }
        )
        # Poisson-like spacing via exponential inter-arrival (seeded).
        arrival += rng.expovariate(2.0)
    return records


def gen_multicall(rng: random.Random, n_programs: int) -> list[dict]:
    """``n_programs`` multi-call programs (``prog_{p}-call_{c}``). Each program
    has 1-8 calls; all calls of a program share one arrival time (the real
    multi-call trace semantics simtool reproduces as a simultaneous burst)."""
    records = []
    arrival = 0.0
    for p in range(n_programs):
        n_calls = rng.randint(1, 8)
        prog_arrival = round(arrival, 3)
        for c in range(n_calls):
            prompt_len = rng.randint(16, 512)
            output_len = rng.randint(8, 256)
            records.append(
                {
                    "request_id": f"prog_{p:03d}-call_{c}",
                    "prompt": _synth_prompt(rng, prompt_len),
                    "prompt_len": prompt_len,
                    "output_len": output_len,
                    "arrival_time": prog_arrival,
                }
            )
        arrival += rng.expovariate(1.0)
    return records


def _write(path: str, records: list[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(records)} requests -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces"),
    )
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--singleton-requests", type=int, default=300)
    ap.add_argument("--multicall-programs", type=int, default=80)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    _write(
        os.path.join(args.out_dir, "singleton_programs.jsonl"),
        gen_singleton(rng, args.singleton_requests),
    )
    _write(
        os.path.join(args.out_dir, "multicall_programs.jsonl"),
        gen_multicall(rng, args.multicall_programs),
    )


if __name__ == "__main__":
    main()
