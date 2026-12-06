#!/bin/bash
#SBATCH --job-name=bfcl_plas_s8t256_v2
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=256G
#SBATCH --time=00:30:00
#SBATCH --output=logs/bfcl_plas_s8t256_v2_%j.out
#SBATCH --error=logs/bfcl_plas_s8t256_v2_%j.err

set -euo pipefail

# ============================================================================
# Real-hardware calibration point for the program-aware (PLAS) admission
# policy on BFCL. Engine config is IDENTICAL to the FCFS v2 open-loop ground
# truth (grace_bfcl_... FCFS point, bfcl_seqs8_tok256_v2_openloop) so PLAS vs.
# FCFS is a clean, single-variable comparison:
#     max_num_seqs=8, max_num_tokens=256,
#     trace_bfcl_multi_turn_base_high.jsonl (200 reqs),
#     max-inflight=64, max-model-len=4096, SLO=6.0s,
#     model meta-llama/Llama-3.2-1B-Instruct, 5 trials.
#
# What changed vs. the FCFS point, ON PURPOSE:
#   --scheduler-policy autellix --autellix-admission plas
# Every other Autellix flag is left at its driver default so this matches the
# simulator's own default AutellixPolicyConfig() exactly:
#     --beta 1.5, --decode-quanta 16,32,64,128,
#     --starvation-max-wait-seconds 2.0, etc.
# NOTE: admission mode is set EXPLICITLY to plas. The driver default is
# 'legacy', a known-different non-PLAS mode that must NOT be used here.
#
# NOTE: BFCL is a SINGLETON-program trace (every request is its own one-call
# program per trace_loader.py), so PLAS has no multi-call program structure to
# differentiate on -- expect PLAS ~ FCFS here, by trace structure, not bug.
#
# NEW output dir (below) so the FCFS v1/v2 data stays untouched.
#
# Submit:  sbatch jobs/grace_bfcl_plas_seqs8_tok256_v2_openloop.slurm
#          (--account is set via #SBATCH above; the login default is the
#           exhausted Sarin account and must not be relied on.)
# ============================================================================

VENV_PATH="${VENV_PATH:-/path/to/vllm-venv/bin/activate}"
REPO_ROOT="${REPO_ROOT:-/path/to/vllm}"
HF_HOME_DEFAULT="${HF_HOME:-/path/to/hf-cache}"
MODEL_DEFAULT="meta-llama/Llama-3.2-1B-Instruct"

NUM_TRIALS="${NUM_TRIALS:-5}"
SEED_BASE="${SEED_BASE:-0}"

# ==========================
# Module + environment setup (libffi.so.8 fix -- see grace_env_setup.sh).
# ==========================
if [ -f /etc/profile.d/modules.sh ]; then
    . /etc/profile.d/modules.sh
fi

if command -v module >/dev/null 2>&1; then
    module restore vllm 2>/dev/null || {
        echo "[INFO] No saved 'vllm' collection — loading modules explicitly"
        module load GCCcore/13.3.0 || echo "[WARN] Could not load GCCcore/13.3.0"
        module load Python/3.12.3  || echo "[WARN] Could not load Python/3.12.3"
        module load CUDA/12.6.0    || echo "[WARN] Could not load CUDA/12.6.0"
    }
fi

export CUDA_HOME="${CUDA_HOME:-/sw/eb/sw/CUDA/12.6.0}"

_LIBFFI_FOUND=0
for _DIR in \
    /sw/eb/sw/Mamba/23.11.0-0/lib \
    /sw/eb/sw/Miniconda3/24.11.1/lib; do
    if [[ -f "$_DIR/libffi.so.8" ]]; then
        export LD_LIBRARY_PATH="$_DIR:${LD_LIBRARY_PATH:-}"
        echo "[INFO] libffi.so.8 loaded from: $_DIR"
        _LIBFFI_FOUND=1
        break
    fi
done
if [[ $_LIBFFI_FOUND -eq 0 ]]; then
    echo "[WARN] libffi.so.8 not found at known paths — torch import may fail"
fi

source "$VENV_PATH"
cd "$REPO_ROOT"

mkdir -p logs

export HF_HOME="${HF_HOME:-$HF_HOME_DEFAULT}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
MODEL="${MODEL:-$MODEL_DEFAULT}"

TRACE="benchmarks/traces/eval/trace_bfcl_multi_turn_base_high.jsonl"
if [[ ! -f "$TRACE" ]]; then
    echo "[ERROR] Trace not found: $TRACE" >&2; exit 1
fi

# NEW output dir -- PLAS, does not collide with the FCFS seqs8_tok256 dirs.
RESULTS_BASE="${RESULTS_BASE:-benchmarks/results/bfcl_plas_seqs8_tok256_v2_openloop}"
mkdir -p "$RESULTS_BASE"

# Fixed parameters -- identical to the FCFS seqs8_tok256 v2 calibration run.
SEQS=8
TOKS=256
MAX_INFLIGHT=64
MAX_MODEL_LEN=4096
SLO_SECONDS=6.0
REPORT_PCTS="50,90,95,99"

OUT_DIR="$RESULTS_BASE"
SUMMARY="${OUT_DIR}/summary.csv"
OUT_JSON="${OUT_DIR}/plas.json"

echo "[INFO] Job:        ${SLURM_JOB_ID:-nojob}"
echo "[INFO] Account:    <your-account>"
echo "[INFO] Trace:      $TRACE"
echo "[INFO] Out dir:    $OUT_DIR"
echo "[INFO] Config:     max_num_seqs=$SEQS max_num_tokens=$TOKS autellix/plas"
echo "[INFO] Trials:     $NUM_TRIALS  (seed-base $SEED_BASE)"
echo "[INFO] Model:      $MODEL"
python --version 2>&1 | sed 's/^/[INFO] /'
nvidia-smi -L | head -n 1 | sed 's/^/[INFO] GPU: /' || true

export TORCHINDUCTOR_CACHE_DIR="${REPO_ROOT}/.cache/bfcl_plas_seqs8_tok256_v2_openloop/inductor"
export VLLM_CACHE_ROOT="${REPO_ROOT}/.cache/bfcl_plas_seqs8_tok256_v2_openloop/vllm"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"

echo ""
echo "===== PLAS v2 open-loop  max_num_seqs=${SEQS} max_num_tokens=${TOKS} -> $OUT_DIR ====="
python benchmarks/autellix_driver.py \
    --trace "$TRACE" \
    --scheduler-policy autellix \
    --autellix-admission plas \
    --sjf-estimator none \
    --model "$MODEL" \
    --output-file "$OUT_JSON" \
    --summary-file "$SUMMARY" \
    --max-inflight "$MAX_INFLIGHT" \
    --max-num-seqs "$SEQS" \
    --max-num-tokens "$TOKS" \
    --max-model-len "$MAX_MODEL_LEN" \
    --slo-seconds "$SLO_SECONDS" \
    --report-percentiles "$REPORT_PCTS" \
    --num-trials "$NUM_TRIALS" \
    --seed-base "$SEED_BASE"

echo ""
echo "[DONE] PLAS v2 open-loop calibration complete. Results under: $RESULTS_BASE"
