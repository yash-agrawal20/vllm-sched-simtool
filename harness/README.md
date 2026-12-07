# Live-engine benchmark harness

The scripts that produced the paper's GPU measurements. The `simtool`
simulator in `src/` is a separate tool and is not needed to reproduce them.

## Contents

| File | Role |
|---|---|
| `autellix_driver.py` | Trace-replay client. Builds an in-process vLLM `AsyncLLMEngine`, sets the scheduler policy, replays a trace open-loop, and writes per-request JSON (`latency_s`, `queue_wait_s`, `arrival_wall_time`, `finish_time`, `pid`). |
| `ispass_analysis.py` | Recomputes all reported metrics from the per-trial JSON: mean/p50/p95/p99/max, program completion, heavy/light ratio, request- and program-level deadline-miss curves, program goodput, and FCFS-vs-alternative Welch + Mann-Whitney U tests with Holm correction. |
| `jobs/*.slurm` | The SLURM scripts behind each result set. Before running, set `VENV_PATH`, `REPO_ROOT`, `HF_HOME` and your SLURM account. |

## Engine

Apply `../patches/0001-agentix-plas-scheduler-full.patch` to vLLM commit
`fecae12cd7deb969dcbba37fda9d2d234697a944` (0.11.2.dev375). It modifies 3
files and adds 1:

- `vllm/config/scheduler.py`
- `vllm/v1/core/sched/request_queue.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/autellix_policy.py` (new)

The older `0001-autellix-plas-scheduler.patch` leaves out `scheduler.py`.
Without that file, PLAS runs with a default config and never records
attained service. Do not use it for live-engine runs.

Copy `autellix_driver.py` and `ispass_analysis.py` into `benchmarks/` of the
patched tree. Traces go in `benchmarks/traces/eval/`; see `../traces/`.

## Which script produced which result

| Result directory (`../results/`) | Script(s) | Setup |
|---|---|---|
| `lats_calibrated_rerun/rate20_slo15` (paper Exp 1, gated sensitivity check) | `grace_lats_calibrated_rerun_A.slurm` (fcfs, sjf_prompt, plas_noguard), `_B.slurm` (plas_guard_t5, plas_guard_t10) | Llama-3.2-1B-Instruct, 1x A100-PCIe-40GB, `trace_lats_high_rate20`, max_num_seqs=8, max_num_batched_tokens=256, `--max-inflight 64`, 5 trials |
| `qwen7b_tp2_comparison/rate8_slo40` (paper Exp 2, Table 2) | `grace_qwen7b_tp2_comparison.slurm`, run once per `CONFIG` | Qwen2.5-7B-Instruct, TP=2 on 2x A100-PCIe-40GB (PCIe, no NVLink), `trace_lats_high_rate8`, seqs=8, tok=256, `--max-inflight 64`, 5 trials |
| `azure_multitrial/azure_*_syn` (Azure table) | `grace_multitrial_prod.slurm` | Llama-3.2-1B, 1 GPU, **max_num_seqs=128, max_num_batched_tokens=2048**, `--max-inflight 64`, 5 trials. Run 2026-09-12 with an earlier driver revision whose `latency_s` = finish − submit. Submits stayed within 73 ms of the trace schedule, so the gate never bound. Its `autellix.*` files used the `legacy` admission mode, which is not PLAS; they are not reported. |
| `azure_{,plas_}seqs8_tok256_v2_openloop` (Azure PLAS data point) | `grace_azure{,_plas}_seqs8_tok256_v2_openloop.slurm` | Azure code-high, seqs=8, tok=256, 5 trials. PLAS with driver-default guard (T=2 s, beta=1.5). |
| `bfcl_*seqs8_tok256_v2_openloop`, `sharegpt_*seqs8_tok256_v2_openloop` (BFCL/ShareGPT controls) | `grace_{bfcl,sharegpt}{,_plas}_seqs8_tok256_v2_openloop.slurm` | Llama-3.2-1B, 1 GPU, seqs=8, tok=256, `--max-inflight 64`, 5 trials. PLAS here uses the driver defaults (absolute guard T=2 s, ratio beta=1.5). Exp 1 PLAS sets both to 0, or sets T explicitly. |
| `lats_nogate_rerun/rate20_slo15` (paper Exp 1, Table 1, primary) | `grace_lats_nogate_A.slurm`, `_B.slurm` | Same setup as the gated run, but `--max-inflight 30000` so the client gate never binds. Guard thresholds T=5/10 s kept from the gated run for comparability |
| `lats_nogate_rerun/rate20_slo15/plas_guard_t3.*` (guard T=3 s protocol check) | `grace_lats_nogate_guard_t3.slurm` | Same as the no-gate run, guard T=3 s (just below the no-guard median), 5 trials |
| `lats_loadsweep/rate{14,25}` (Exp 1 load sensitivity) | `grace_lats_loadsweep.slurm`, run with `RATE=14` and `RATE=25` | Same as the no-gate run at 14 / 25 rps (ρ≈0.49 / 0.88), fcfs, sjf_prompt, plas_noguard, 3 trials. Traces are `trace_lats_high_rate20` with arrival times rescaled (identical calls) |

Reproduce a table:

```bash
python benchmarks/ispass_analysis.py benchmarks/results/lats_nogate_rerun/rate20_slo15
```

## Caveat: client admission gate

`autellix_driver.py` acquires an `asyncio.Semaphore(--max-inflight)` before
it submits each request. Waiters are released in trace order, so at
`--max-inflight 64` every policy admits requests to the engine FIFO. The
engine policy can reorder only the ≤64 requests already admitted. Latency is
measured from trace arrival, so time spent at the gate is counted. The
`lats_nogate_rerun` scripts remove this gate.
