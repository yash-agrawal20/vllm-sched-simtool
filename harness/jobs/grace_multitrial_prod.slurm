#!/bin/bash
#SBATCH --job-name=mt_prod
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --output=logs/mt_prod_%j.out
#SBATCH --error=logs/mt_prod_%j.err

set -euo pipefail

# ============================================================================
# Multi-trial production run: 5-way scheduling-policy comparison, one Azure
# synthetic trace per job (parallelize across the 4 traces by submitting this
# script 4 times with different TRACE_KEY).
#
# Reproduces job_19006941 (single-trial, 2026-07-07) but with --num-trials 5.
# Policies (5): fcfs, priority-default, sjf-prompt, sjf-total, autellix.
# Model: meta-llama/Llama-3.2-1B-Instruct (do not change).
#
# Submit (parallel, one per trace) e.g.:
#   sbatch --time=08:00:00 --export=ALL,TRACE_KEY=low  jobs/grace_multitrial_prod.slurm
#   sbatch --time=05:00:00 --export=ALL,TRACE_KEY=med  jobs/grace_multitrial_prod.slurm
#   sbatch --time=04:00:00 --export=ALL,TRACE_KEY=high jobs/grace_multitrial_prod.slurm
#   sbatch --time=05:00:00 --export=ALL,TRACE_KEY=conv jobs/grace_multitrial_prod.slurm
# ============================================================================

VENV_PATH="${VENV_PATH:-/path/to/vllm-venv/bin/activate}"
REPO_ROOT="${REPO_ROOT:-/path/to/vllm}"
HF_HOME_DEFAULT="${HF_HOME:-/path/to/hf-cache}"
MODEL_DEFAULT="meta-llama/Llama-3.2-1B-Instruct"

TRACE_KEY="${TRACE_KEY:?Set TRACE_KEY=low|med|high|conv}"
NUM_TRIALS="${NUM_TRIALS:-5}"
SEED_BASE="${SEED_BASE:-0}"

# ==========================
# Module + environment setup (libffi.so.8 fix — see grace_env_setup.sh)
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

# ==========================
# Per-trace map: path, label, time budget already set via --time at submit.
# ==========================
AZURE_DIR="benchmarks/traces/azure"
case "$TRACE_KEY" in
    low)  TRACE="${AZURE_DIR}/trace_azure_code_low_syn.jsonl";  LABEL="azure_code_low_syn"  ;;
    med)  TRACE="${AZURE_DIR}/trace_azure_code_med_syn.jsonl";  LABEL="azure_code_med_syn"  ;;
    high) TRACE="${AZURE_DIR}/trace_azure_code_high_syn.jsonl"; LABEL="azure_code_high_syn" ;;
    conv) TRACE="${AZURE_DIR}/trace_azure_conv_med_syn.jsonl";  LABEL="azure_conv_med_syn"  ;;
    *) echo "[ERROR] Unknown TRACE_KEY=$TRACE_KEY (use low|med|high|conv)" >&2; exit 1 ;;
esac

if [[ ! -f "$TRACE" ]]; then
    echo "[ERROR] Trace not found: $TRACE" >&2; exit 1
fi

# ==========================
# Isolated compile cache per trace-label. First policy in this job pays the
# cold torch.compile cost (~22 min on a cold node); the remaining 4 policies
# reuse the warmed cache (~70-130s init). Isolating per label prevents
# concurrent parallel jobs from racing on a shared cache dir, and lets a
# resubmit of the same trace reuse the already-warm cache.
# ==========================
export TORCHINDUCTOR_CACHE_DIR="${REPO_ROOT}/.cache/multitrial_prod/${LABEL}/inductor"
export VLLM_CACHE_ROOT="${REPO_ROOT}/.cache/multitrial_prod/${LABEL}/vllm"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"

# ==========================
# Output directory (do NOT overwrite job_19006941 or _trialcheck).
# ==========================
RESULTS_BASE="${RESULTS_BASE:-benchmarks/results/multitrial_prod}"
TRACE_OUT_DIR="${RESULTS_BASE}/${LABEL}"
SUMMARY="${TRACE_OUT_DIR}/summary.csv"
mkdir -p "$TRACE_OUT_DIR"

# Shared benchmark parameters (match job_19006941 exactly).
MAX_INFLIGHT=64
MAX_NUM_SEQS=128
MAX_NUM_TOKENS=2048
MAX_MODEL_LEN=4096
SLO_SECONDS=6.0
REPORT_PCTS="50,90,95,99"
AUTELLIX_BETA=2.0
AUTELLIX_DQ="16,32,64"
AUTELLIX_ST="512,2048,8192"

echo "[INFO] Job:        ${SLURM_JOB_ID:-nojob}"
echo "[INFO] Trace key:  $TRACE_KEY"
echo "[INFO] Trace:      $TRACE"
echo "[INFO] Out dir:    $TRACE_OUT_DIR"
echo "[INFO] Trials:     $NUM_TRIALS  (seed-base $SEED_BASE)"
echo "[INFO] Model:      $MODEL"
echo "[INFO] Inductor cache: $TORCHINDUCTOR_CACHE_DIR"
python --version 2>&1 | sed 's/^/[INFO] /'
nvidia-smi -L | head -n 1 | sed 's/^/[INFO] GPU: /' || true

# ==========================
# Resume-safe run function.
# NOTE: multi-trial mode writes <name>.trial0.json .. .trialN.json, so the
# skip-check looks for the LAST trial's file (trial N-1). This correctly skips
# a config only if all its trials completed, avoiding the known skip-check gap
# where checking <name>.json (never written in multi-trial mode) would silently
# re-run and re-append rows on a resubmit.
# ==========================
run_once() {
    local OUT_JSON=$1
    shift
    local LAST_TRIAL=$((NUM_TRIALS - 1))
    local ROOT="${OUT_JSON%.json}"
    local CHECK_FILE
    if [[ "$NUM_TRIALS" -eq 1 ]]; then
        CHECK_FILE="$OUT_JSON"
    else
        CHECK_FILE="${ROOT}.trial${LAST_TRIAL}.json"
    fi
    if [[ -s "$CHECK_FILE" ]]; then
        echo "[SKIP] Already complete: $CHECK_FILE"
        return 0
    fi
    echo "[RUN] $OUT_JSON"
    python benchmarks/autellix_driver.py "$@" \
        --model "$MODEL" \
        --output-file "$OUT_JSON" \
        --summary-file "$SUMMARY" \
        --max-inflight "$MAX_INFLIGHT" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-tokens "$MAX_NUM_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --slo-seconds "$SLO_SECONDS" \
        --report-percentiles "$REPORT_PCTS" \
        --num-trials "$NUM_TRIALS" \
        --seed-base "$SEED_BASE"
}

echo ""
echo "===== $LABEL (5 policies x $NUM_TRIALS trials) ====="

# 1. FCFS
run_once "${TRACE_OUT_DIR}/fcfs.json" \
    --trace "$TRACE" --scheduler-policy fcfs --sjf-estimator none

# 2. Priority (default priority=0)
run_once "${TRACE_OUT_DIR}/priority_default.json" \
    --trace "$TRACE" --scheduler-policy priority --sjf-estimator none

# 3. SJF-prompt: priority = prompt_len
run_once "${TRACE_OUT_DIR}/sjf_prompt.json" \
    --trace "$TRACE" --scheduler-policy priority --sjf-estimator prompt_only

# 4. SJF-total: priority = prompt_len + output_len
run_once "${TRACE_OUT_DIR}/sjf_total.json" \
    --trace "$TRACE" --scheduler-policy priority --sjf-estimator prompt_plus_output

# 5. Autellix (program-aware, best-known config; matches job_19006941)
run_once "${TRACE_OUT_DIR}/autellix.json" \
    --trace "$TRACE" --scheduler-policy autellix --sjf-estimator none \
    --beta "$AUTELLIX_BETA" \
    --decode-quanta "$AUTELLIX_DQ" \
    --service-thresholds "$AUTELLIX_ST"

echo ""
echo "[DONE] $LABEL complete. Summary: $SUMMARY"
