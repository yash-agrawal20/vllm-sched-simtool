# Workload traces

The exact trace files used to produce every table and figure in the arXiv
paper "Does Non-FCFS Scheduling Help Agentic LLM Serving? A
Calibration-First Reproduction Study Across Model Scale and Tensor
Parallelism." Each is a JSON-lines file of synthetic request records
(prompt/output length, program ID, arrival time). SHA-256 checksums are in
`CHECKSUMS.txt`.

| File | Paper reference |
|---|---|
| `trace_lats_high_rate20.jsonl` | Table 1, Experiment 1 (LATS, Llama-3.2-1B, rate=20rps) |
| `trace_lats_high_rate8.jsonl` | Table 2, Experiment 2 (LATS, Qwen2.5-7B, TP=2, rate=8rps) |
| `trace_lats_high_rate14.jsonl`, `trace_lats_high_rate25.jsonl` | Experiment 1 load sensitivity (ρ≈0.49, 0.88); same calls as `rate20`, arrival times rescaled |
| `trace_azure_code_low_syn.jsonl` / `_med_syn` / `_high_syn` | Azure sub-trace table, §4.1 |
| `trace_azure_conv_med_syn.jsonl` | Azure sub-trace table, §4.1 |
| `trace_azure_code_high.jsonl` | Azure code-high FCFS vs PLAS control, §4.1. Same arrival times and output lengths as `_high_syn`, different synthesized prompt text (mean prompt_len 885 vs 1,597) |
| `trace_bfcl_multi_turn_base_high.jsonl` | BFCL singleton-control result, §4.1 |
| `trace_sharegpt_no_imsorry_high.jsonl` | ShareGPT control result, §4.1 |

The generation scripts for the synthetic LATS and Azure-style traces
(`benchmarks/traces/generate_autellix_traces.py` and
`generate_azure_trace.py` in the main vLLM fork, not in this repository)
do not fix a random seed, so re-running them will not reproduce these
exact files bit-for-bit. These trace files themselves are therefore the
canonical input, not just documentation of how they were built.
