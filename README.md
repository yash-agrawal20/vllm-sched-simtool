# simtool

A discrete-event simulator for [vLLM](https://github.com/vllm-project/vllm)
scheduling policies (FCFS, priority/SJF, and a program-aware policy called
PLAS, from [Autellix](https://arxiv.org/abs/2502.13965)) that predicts
latency and throughput without a GPU run for every configuration. It does
this by driving vLLM's actual scheduling code with a timing model calibrated
from real hardware.

Most LLM-serving simulators reimplement a scheduling policy from a
description of how it's supposed to work. That's risky: the simulated policy
can quietly diverge from what the real system does. We hit this ourselves —
a scheduler had been running as plain FCFS for months before anyone noticed,
because nothing checked it against the real code. simtool avoids the problem
by construction: it calls the real queue classes directly and only predicts
how long a request takes, never which request gets picked next.

## Why reuse real code instead of reimplementing it

Simulators like Microsoft's [Vidur](https://github.com/microsoft/vidur)
(MLSys '24) and newer agent-serving simulators such as
[AgentServeSim](https://arxiv.org/abs/2606.09613) profile hardware timing,
then reimplement each policy's decision logic from its spec. simtool imports
the real `RequestQueue` classes from a patched vLLM checkout (see
[`patches/`](patches/)) and drives them through a discrete-event loop with
simulated time. The dispatch decision is never guessed at — only duration is.

## Validated accuracy

Every number below is a measured comparison against a real hardware run.

**FCFS, [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct),
single A100-40GB:**

| workload | engine config | error |
|---|---|---|
| [LATS](https://arxiv.org/abs/2310.04406) (agentic, high load) | `max_num_seqs=8, max_num_tokens=256` | +4.6% |
| [LATS](https://arxiv.org/abs/2310.04406) (agentic, high load) | `max_num_seqs=32, max_num_tokens=1024` | +2.7% |
| ShareGPT (multi-turn chat) | `max_num_seqs=8, max_num_tokens=256` | −4.8% |
| [BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) (function-calling) | `max_num_seqs=8, max_num_tokens=256` | +2.8% |
| Mixed (heterogeneous programs) | `max_num_seqs=8, max_num_tokens=256` | −3.8% |

**Program-aware (PLAS) policy, same model/hardware.** The first version of
this reused the FCFS decode-rate fit unmodified and was off by up to −14.7%.
Fitting decode rate from PLAS's own real runs instead brought that down to:

| workload | error |
|---|---|
| LATS | +3.3% |
| ShareGPT | −3.8% |

**Tensor-parallel (TP=2), [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct),
2×A100-40GB**, five policy variants at one real load point (in-sample — see
[Limitations](#limitations)):

| policy | error |
|---|---|
| FCFS | −2.0% |
| SJF (priority = prompt length) | −2.3% |
| PLAS, no starvation guard | −2.3% |
| PLAS, 15s starvation guard | −4.9% |
| PLAS, 25s starvation guard | −5.1% |

## Install

simtool needs a **patched** vLLM, not `pip install vllm`. The PLAS policy
doesn't exist in upstream vLLM — it's added by
[`patches/0001-autellix-plas-scheduler.patch`](patches/0001-autellix-plas-scheduler.patch).
A plain PyPI install will work for FCFS and priority (both use unmodified
vLLM classes) and then raise `ImportError` as soon as you request `"autellix"`.

```bash
# 1. Patch vLLM (see patches/README.md for the exact target commit)
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout fecae12cd7deb969dcbba37fda9d2d234697a944
git apply /path/to/patches/0001-autellix-plas-scheduler.patch
pip install -e .

# 2. Install simtool into the same environment
cd /path/to/vllm-sched-simtool
pip install -e .
```

## Quickstart

Two synthetic example traces ship in [`examples/traces/`](examples/traces/)
so you can run this without any real benchmark dataset: one with singleton
requests, one with multi-call "programs" so you can actually see PLAS do
something.

```python
from simtool import load_trace, Simulator, summarize
from simtool.timing_model import CalibratedTimingFn

programs = load_trace("examples/traces/multicall_programs.jsonl")

timing_fn = CalibratedTimingFn(max_num_seqs=8, max_num_tokens=256)  # Llama-3.2-1B / A100-40GB
sim = Simulator(policy="autellix", programs=programs, max_num_seqs=8, timing_fn=timing_fn)
records = sim.run()

print(summarize(records))
```

Swap `policy="autellix"` for `"fcfs"` or `"priority"` to compare policies on
the same trace.

## Architecture

![Architecture: a trace loads into Programs/Turns, which feed the Simulator's discrete-event loop. The Simulator calls policy_adapter (real vLLM RequestQueue classes) to decide which request runs next, and timing_model (a calibrated duration function) to decide how long it takes. Output goes through RequestRecords into metrics.summarize().](docs/architecture.svg)

- **`policy_adapter`** builds real vLLM `Request` objects and the real
  `RequestQueue` subclasses (`FCFSRequestQueue`, `PriorityRequestQueue`,
  `AutellixRequestQueue`), substituting simulated time only where a queue
  reads a clock (PLAS's starvation guard).
- **`event_loop`** is the discrete-event loop: arrivals, admission under a
  concurrency cap, completion, and release of a program's next call once its
  prior call finishes — or true simultaneous-burst replay for traces that
  record every call's real arrival time.
- **`timing_model`** is the calibrated per-request duration model
  (`prefill_component + decode_component`), selectable by engine config,
  scheduling policy, and tensor-parallel degree.
- **`trace_loader`** reads this project's trace schema
  (`request_id, prompt, prompt_len, output_len, arrival_time`) into the
  `Program`/`Turn` objects the event loop consumes.
- **`metrics`** computes latency/throughput/SLO statistics in a format
  directly comparable to a real benchmarking harness's output.

## Calibrating for your own model/hardware

Two calibrations ship in
[`src/simtool/calibration/`](src/simtool/calibration/): Llama-3.2-1B-Instruct
and Qwen2.5-7B-Instruct, both on A100-40GB. Neither will be accurate for a
different model or GPU. See [`CALIBRATION.md`](CALIBRATION.md) for the
methodology and how to fit your own.

## Limitations

- **No KV-cache eviction/retention modeling.** Out of scope by design.
- **TP=2 timing is decode-only.** Every real load point tested so far was
  queueing-dominated enough that prefill time couldn't be separated from
  queueing delay, so prefill is zero for TP configs until a real
  zero-concurrency profiling run is done for them.
- **The TP=2 table above is in-sample, not held-out.** The load point used
  for validation was also one of several pooled into the decode-rate fit —
  this shows the calibration pipeline works end to end, not that it
  generalizes to an unseen load level.
- **Calibrated on one small model and one GPU type.** Nothing here has been
  checked against a 70B-class model, H100s, or any config we haven't run
  ourselves.
- **Program identity vs. arrival timing.** The loader keeps these separate
  correctly for traces that record each call's real arrival time. A
  synthetic multi-call trace with no per-call timing falls back to
  releasing a program's later calls one at a time instead of as a burst —
  check which case your data is before trusting PLAS results on it.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). simtool derives directly from
vLLM (also Apache-2.0); the patch in `patches/` modifies vLLM source under
the same license.
