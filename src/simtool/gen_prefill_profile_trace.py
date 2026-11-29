# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate a low-concurrency prefill-profiling trace.

Goal: isolate real prefill compute time from queueing delay. The real driver
(``benchmarks/autellix_driver.py``) calls ``engine.generate(req["prompt"], ...)``
with the literal prompt *text* -- the model tokenizes it internally, so a trace's
``prompt_len`` field is only metadata. To hit an EXACT real tokenized length we
build each prompt from the real model's tokenizer:

  1. encode a long filler text,
  2. slice it to (target - reserved) tokens,
  3. decode to a text string,
  4. RE-ENCODE the decoded text with ``add_special_tokens=True`` (exactly how
     vLLM tokenizes a raw-string generate call, which prepends BOS) and check the
     length. Tokenizer merges at the decode/encode boundary can shift the count
     by a token or two, so we iterate: adjust the slice by the observed delta and
     retry until the re-encoded length equals the target (or we give up after a
     few tries and record the ACTUAL verified length, never the nominal target).

The emitted ``prompt_len`` is the VERIFIED real tokenized length, so it is
trustworthy for the later prefill regression fit.

Each (length, repetition) point uses a DIFFERENT filler seed phrase so the model
does not get an unrealistic prefix-cache hit across repetitions.

Output JSONL schema (matches every other trace in this project):
    request_id, prompt, prompt_len, output_len, arrival_time

request_id encodes the sweep point as ``plen{target}_rep{rep}`` so results can be
joined and grouped without a sidecar; ``prompt_len`` carries the verified count.
"""

from __future__ import annotations

import argparse
import json
import os

# A chunk of neutral English prose used as filler. Deliberately generic and
# repetitive-free enough to tokenize densely; repeated to build a long pool.
_FILLER_BASE = (
    "The history of computing spans many centuries and involves countless "
    "inventors, mathematicians, and engineers who each contributed a small "
    "piece to the larger puzzle. Early mechanical calculators gave way to "
    "electromechanical relays, which in turn were replaced by vacuum tubes, "
    "then transistors, and finally integrated circuits packing billions of "
    "devices onto a single sliver of silicon. Along the way, the theory of "
    "computation matured from informal recipes into a rigorous mathematical "
    "discipline with deep connections to logic, information theory, and the "
    "physical limits of measurement and energy. Modern systems coordinate "
    "enormous numbers of parallel operations across distributed machines, "
    "balancing latency, throughput, fairness, and cost under constantly "
    "shifting workloads that no single designer could ever fully anticipate. "
)

# Distinct seed phrases per repetition so the leading tokens differ, preventing
# a shared-prefix cache hit across the five reps at the same length.
_REP_SEEDS = [
    "Observation alpha regarding sequence one: ",
    "Distinct preamble beta covering variant two: ",
    "A separate gamma introduction for case three: ",
    "Unique delta heading describing instance four: ",
    "Independent epsilon opener for sample five: ",
    "Sixth zeta prologue noting trial six: ",
    "Seventh eta foreword marking round seven: ",
    "Eighth theta prelude for iteration eight: ",
]


def build_prompt_exact(tok, target_len: int, rep: int, max_iters: int = 12):
    """Build a prompt text whose real tokenized length (with special tokens, as
    vLLM tokenizes a raw-string generate) equals ``target_len`` exactly where
    possible. Returns (text, verified_len)."""
    seed = _REP_SEEDS[rep % len(_REP_SEEDS)]
    # Build a large filler token pool (no special tokens) to slice from.
    pool_text = seed + (_FILLER_BASE * (max(1, target_len // 20 + 4)))
    pool_ids = tok.encode(pool_text, add_special_tokens=False)

    # Initial guess: reserve 1 slot for BOS that add_special_tokens adds.
    take = max(1, target_len - 1)
    text = ""
    verified = -1
    for _ in range(max_iters):
        take = max(1, min(take, len(pool_ids)))
        sliced = pool_ids[:take]
        text = tok.decode(sliced, skip_special_tokens=True)
        verified = len(tok.encode(text, add_special_tokens=True))
        if verified == target_len:
            return text, verified
        # Adjust slice by the observed delta and retry.
        take += (target_len - verified)
    return text, verified


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument(
        "--lengths",
        default="32,64,128,256,384,512,640,768,896",
        help="Comma-separated target prompt-token lengths (real, with special tokens).",
    )
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--output-len", type=int, default=8)
    ap.add_argument("--arrival-spacing", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)

    lengths = [int(x) for x in args.lengths.split(",") if x]
    records = []
    arrival = 0.0
    n_exact = 0
    n_total = 0
    for target in lengths:
        for rep in range(args.reps):
            text, verified = build_prompt_exact(tok, target, rep)
            n_total += 1
            if verified == target:
                n_exact += 1
            records.append(
                {
                    "request_id": f"plen{target}_rep{rep}",
                    "prompt": text,
                    "prompt_len": verified,  # VERIFIED real length, not nominal
                    "target_len": target,    # nominal sweep point (extra field, harmless)
                    "output_len": args.output_len,
                    "arrival_time": round(arrival, 3),
                }
            )
            arrival += args.arrival_spacing

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(records)} requests to {args.out}")
    print(f"Exact-length hits: {n_exact}/{n_total}")
    print("Per-point verified lengths (target -> [verified x reps]):")
    for target in lengths:
        vs = [r["prompt_len"] for r in records if r["target_len"] == target]
        print(f"  target {target:4d}: {vs}")


if __name__ == "__main__":
    main()
