# Raw results

Raw per-trial result files backing the tables and figures in the arXiv
paper "Does Non-FCFS Scheduling Help Agentic LLM Serving? A
Calibration-First Reproduction Study Across Model Scale and Tensor
Parallelism." JSON files are gzip-compressed (`*.json.gz`); each is a flat
list of per-request records (`request_id`, `pid`, `arrival_wall_time`,
`finish_time`, `latency_s`, `output_len`, ...). `summary.csv` in each
directory holds the aggregated mean/std columns.

| Directory | Paper reference |
|---|---|
| `lats_nogate_rerun/rate20_slo15/` | Table 1, Experiment 1 primary result (LATS, Llama-3.2-1B, single A100, rate=20rps, no client admission gate). Three summaries: `summary_A.csv` (fcfs, sjf_prompt, plas_noguard), `summary_B.csv` (guard T=5/10 s), `summary_t3.csv` (guard T=3 s protocol check, run afterwards) |
| `lats_loadsweep/rate{14,25}/` | Experiment 1 load sensitivity: same setup as `lats_nogate_rerun` at 14 and 25 rps (ρ≈0.49, 0.88), fcfs / sjf_prompt / plas_noguard, 3 trials each |
| `lats_calibrated_rerun/rate20_slo15/` | Experiment 1 gated sensitivity check (same setup, 64-request client admission gate); also the Exp 1 side of the Exp 1 vs Exp 2 guard comparison |
| `qwen7b_tp2_comparison/rate8_slo40/` | Table 2, Experiment 2 (LATS, Qwen2.5-7B, TP=2, rate=8rps) |
| `azure_multitrial/azure_{code_low,code_med,code_high,conv_med}_syn/` | Table (Azure sub-traces), §4.1 |
| `lats_resource_pressure_calibration/seqs8_tok256/` | Closed-loop case study (pre-fix TTFT number), §3.3 |
| `lats_seqs8_tok256_v2_openloop/` | Closed-loop case study (corrected, open-loop TTFT number), §3.3 |
| `azure_seqs8_tok256_v2_openloop/`, `azure_plas_seqs8_tok256_v2_openloop/` | Azure code-high, FCFS vs PLAS at seqs=8/tok=256 (§4.1 text) |
| `bfcl_seqs8_tok256_v2_openloop/`, `bfcl_plas_seqs8_tok256_v2_openloop/` | BFCL control, FCFS vs PLAS (§4.1 text) |
| `sharegpt_seqs8_tok256_v2_openloop/`, `sharegpt_plas_seqs8_tok256_v2_openloop/` | ShareGPT control, FCFS vs PLAS (§4.1 text) |

This is the subset of raw data backing figures/tables cited by file or
number in the paper text. Other collected-but-not-fully-reported data (the
Mixed trace, BFCL at other load levels, other engine configurations) is
available from the authors on request; see the paper's Data and Code
Availability section.

**Note on `azure_multitrial/*/autellix.*`.** These files were produced by an
earlier `legacy` admission mode of the patch (the driver default at the
time), which does not use program attained service. They are **not** PLAS
and are not reported in the paper. For PLAS on Azure, use
`azure_plas_seqs8_tok256_v2_openloop/`.
