# Calibrating for a new model or GPU

The two shipped calibrations (`src/simtool/calibration/llama3_1b_a100_40gb.json`,
`qwen2_5_7b_a100_40gb_tp.json`) are specific to the exact model, GPU, and
engine configurations they were fit from. They will not transfer to a
different model size or hardware. This document is the actual methodology
used to build them — including the two times it was tried wrong first, kept
here because the failure modes are the useful part.

## The model: two components, fit independently

```
duration = prefill_component(num_prompt_tokens) + decode_component(max_tokens)
```

Both components are simple linear fits (`slope * x + intercept`), but they
have to be extracted from real hardware data very differently.

### Decode component

Fit from `(latency_s - ttft_s) ~ output_len`, pooled from real request logs
collected under **any** real load — this subtraction cancels out queueing
delay by construction (`latency_s` and `ttft_s` are both measured from the
same arrival-time anchor, so whatever that anchor is, it drops out of the
difference). This is why decode calibration worked cleanly on the very first
attempt, every time, regardless of how loaded the system was when the data
was collected.

### Prefill component — the part that actually needs care

**Do not try to fit `ttft_s ~ prompt_len` from ordinary load-test data.**
Every attempt at this across this project's whole calibration history came
back with R² ≈ 0 — TTFT under any real contention is dominated by queueing
delay, not prefill compute, and a resource-pressure or arrival-rate sweep
essentially never reaches a point light enough to separate the two cleanly
(checked directly, more than once: even the lightest rate in a deliberately
designed sub-capacity sweep still showed 80%+ SLO violations and R² ≈ 0 on
the prefill regression).

The fix that actually works: isolate it by construction, not by finding a
light-enough real load point.

1. Build synthetic prompts at exact, controlled token lengths using the real
   model's own tokenizer (`src/simtool/gen_prefill_profile_trace.py` — encode
   filler text, slice to the target length, decode back to a string, then
   re-tokenize and correct for any off-by-one drift from the tokenizer's own
   merge behavior at the boundary). Sweep a range of lengths bracketing what
   your real traces actually use.
2. Run that trace through the real benchmarking harness with
   `--max-inflight 1` and several seconds of spacing between requests, so
   each request's prefill and short decode fully complete before the next
   one arrives. This guarantees `queue_wait_s ≈ 0` for every request —
   verify this directly in the output rather than assuming it.
3. Expect the first request and the first request at each new sequence
   length to show an inflated TTFT (one-time CUDA graph compilation for that
   shape, not real per-request prefill cost) — exclude these before fitting
   (a simple `ttft_s > ~10x the steady-state value` threshold works; check
   `queue_wait_s` stays near zero on the excluded points too, confirming
   it's a compute-side one-time cost, not hidden contention).
4. Fit `ttft_s ~ prompt_len` on what remains. This is the only methodology
   that has produced a usable prefill signal (R² > 0.2, generally much
   higher) across every model/engine-config combination tried.

## Fitting per engine configuration and policy

- **Decode rate is fit per `(max_num_seqs, max_num_tokens)` pair**, and
  separately per scheduling policy if you have real data for one — different
  policies produce different real GPU batch composition over time, which
  measurably shifts the effective per-token decode rate. If you only have
  FCFS data, every other policy will silently reuse the FCFS fit; this is a
  documented, deliberate fallback (see `timing_model.py`'s docstring), not a
  silent assumption that policies don't matter.
- **Prefill is fit per `max_num_tokens` only** (the chunked-prefill budget),
  independent of concurrency and policy — it was profiled one request at a
  time by construction, so it has no concurrency or policy dimension to be
  keyed by.
- **Tensor-parallel degree is a third, independent key.** A `tp_size != 1`
  calibration never silently falls back to the `tp_size=1` numbers if it's
  missing — it raises clearly instead. This is intentional: unlike the
  policy fallback above, reusing a different TP degree's timing would be a
  confidently wrong number, not a documented approximation.
- **Different model = a different calibration file entirely**, not a new key
  in the existing one. The calibration JSON schema has no model-identity
  dimension by design choice — it was simpler and lower-risk to keep each
  model's calibration in its own file (point `CalibratedTimingFn`'s
  `calibration_path` at the right one) than to extend the key schema and
  risk a silent collision between two models' entries.

## What "done" looks like

A calibration isn't trustworthy until it's checked against a real end-to-end
run it wasn't fit from — run the same trace/config through both the
simulator and the real hardware harness, and compare mean/p95/p99 latency
directly. Every number in this project's own validated-accuracy table came
from doing exactly that, including the honest cases where the first attempt
was off by orders of magnitude before the actual bug was found and fixed.
Don't skip this step and don't loosen it to force a pass — an honestly bad
number is more useful than a quietly wrong one.
