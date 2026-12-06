#!/bin/bash
#SBATCH --job-name=qwen7b_tp2_cmp
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=256G
#SBATCH --time=07:00:00
#SBATCH --output=logs/qwen7b_tp2_cmp_%j.out
#SBATCH --error=logs/qwen7b_tp2_cmp_%j.err

set -euo pipefail

# ============================================================================
# ROBUSTNESS CHECK -- full policy comparison at the TP=2 calibrated sub-capacity
# point, Qwen2.5-7B-Instruct on two A100-PCIE-40GB (NCCL over PCIe).
# Point: trace_lats_high_rate8.jsonl (rate=8 r/s, rho~0.72 vs measured TP=2
# capacity ~11.1 r/s), seqs=8, tok=256, SLO=40.0s (mirrors the 1B log's SLO=15s
# choice: ~13.5% FCFS violations; 7B latencies run ~2.6x larger so SLO scales up).
# 5 trials per config. Methodology identical to grace_lats_calibrated_rerun_{A,B}.
#
# One policy per job via CONFIG env:
#   CONFIG=fcfs | sjf_prompt | plas_noguard | plas_guard_tN  (N = guard seconds)
# Guard thresholds (Phase B) are chosen AFTER reading plas_noguard's median/p95
# at this rate, same as the 1B rerun.
#   Submit: CONFIG=fcfs sbatch --export=ALL jobs/grace_qwen7b_tp2_comparison.slurm
# ============================================================================

VENV_PATH="${VENV_PATH:-/path/to/vllm-venv/bin/activate}"
REPO_ROOT="${REPO_ROOT:-/path/to/vllm}"
HF_HOME_DEFAULT="${HF_HOME:-/path/to/hf-cache}"
MODEL_DEFAULT="Qwen/Qwen2.5-7B-Instruct"

TP_SIZE=2
SEQS=8
TOKS=256
NUM_TRIALS="${NUM_TRIALS:-5}"
SEED_BASE="${SEED_BASE:-0}"
CONFIG="${CONFIG:?Set CONFIG=fcfs|sjf_prompt|plas_noguard|plas_guard_tN}"

if [ -f /etc/profile.d/modules.sh ]; then . /etc/profile.d/modules.sh; fi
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
for _DIR in /sw/eb/sw/Mamba/23.11.0-0/lib /sw/eb/sw/Miniconda3/24.11.1/lib; do
    if [[ -f "$_DIR/libffi.so.8" ]]; then
        export LD_LIBRARY_PATH="$_DIR:${LD_LIBRARY_PATH:-}"
        echo "[INFO] libffi.so.8 loaded from: $_DIR"; _LIBFFI_FOUND=1; break
    fi
done
if [[ $_LIBFFI_FOUND -eq 0 ]]; then echo "[WARN] libffi.so.8 not found"; fi

source "$VENV_PATH"
cd "$REPO_ROOT"
mkdir -p logs

export HF_HOME="${HF_HOME:-$HF_HOME_DEFAULT}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
MODEL="${MODEL:-$MODEL_DEFAULT}"

export TORCHINDUCTOR_CACHE_DIR="${REPO_ROOT}/.cache/qwen7b_tp${TP_SIZE}/inductor"
export VLLM_CACHE_ROOT="${REPO_ROOT}/.cache/qwen7b_tp${TP_SIZE}/vllm"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"

RATE="${RATE:-8}"
TRACE="benchmarks/traces/eval/trace_lats_high_rate${RATE}.jsonl"
if [[ ! -f "$TRACE" ]]; then echo "[ERROR] Trace not found: $TRACE" >&2; exit 1; fi

RESULTS_BASE="${RESULTS_BASE:-benchmarks/results/qwen7b_tp2_comparison}"
OUT_DIR="${RESULTS_BASE}/rate${RATE}_slo40"
SUMMARY="${OUT_DIR}/summary.csv"
mkdir -p "$OUT_DIR"

MAX_INFLIGHT=64
MAX_MODEL_LEN=4096
SLO_SECONDS="${SLO_SECONDS:-40.0}"
REPORT_PCTS="50,90,95,99"
ST="512,2048,8192"
DQ="16,32,64"

# Map CONFIG -> driver args
case "$CONFIG" in
    fcfs)
        ARGS=(--scheduler-policy fcfs --sjf-estimator none) ;;
    sjf_prompt)
        ARGS=(--scheduler-policy priority --sjf-estimator prompt_only) ;;
    plas_noguard)
        ARGS=(--scheduler-policy autellix --sjf-estimator none --autellix-admission plas
              --beta 0 --starvation-max-wait-seconds 0 --decode-quanta "$DQ" --service-thresholds "$ST") ;;
    plas_guard_t*)
        GT="${CONFIG#plas_guard_t}"
        ARGS=(--scheduler-policy autellix --sjf-estimator none --autellix-admission plas
              --beta 0 --starvation-max-wait-seconds "$GT" --decode-quanta "$DQ" --service-thresholds "$ST") ;;
    *)
        echo "[ERROR] Unknown CONFIG=$CONFIG" >&2; exit 1 ;;
esac

OUT_JSON="${OUT_DIR}/${CONFIG}.json"
LAST_TRIAL=$((NUM_TRIALS - 1))
ROOT="${OUT_JSON%.json}"
if [[ "$NUM_TRIALS" -eq 1 ]]; then CHECK_FILE="$OUT_JSON"; else CHECK_FILE="${ROOT}.trial${LAST_TRIAL}.json"; fi

echo "[INFO] Job: ${SLURM_JOB_ID:-nojob}  CONFIG=$CONFIG  Trace=$TRACE  SLO=$SLO_SECONDS  trials=$NUM_TRIALS"
echo "[INFO] Model=$MODEL  tp=$TP_SIZE  seqs=$SEQS tok=$TOKS"
nvidia-smi -L | sed 's/^/[INFO] GPU: /' || true

if [[ -s "$CHECK_FILE" ]]; then
    echo "[SKIP] Already complete: $CHECK_FILE"
    exit 0
fi

echo ""
echo "===== TP=2 comparison : CONFIG=$CONFIG rate=$RATE SLO=$SLO_SECONDS x$NUM_TRIALS trials ====="
python benchmarks/autellix_driver.py \
    --trace "$TRACE" "${ARGS[@]}" \
    --model "$MODEL" --tp-size "$TP_SIZE" \
    --output-file "$OUT_JSON" --summary-file "$SUMMARY" \
    --max-inflight "$MAX_INFLIGHT" --max-num-seqs "$SEQS" --max-num-tokens "$TOKS" \
    --max-model-len "$MAX_MODEL_LEN" --slo-seconds "$SLO_SECONDS" \
    --report-percentiles "$REPORT_PCTS" --num-trials "$NUM_TRIALS" --seed-base "$SEED_BASE"

echo ""
echo "[DONE] CONFIG=$CONFIG -> $OUT_DIR"
