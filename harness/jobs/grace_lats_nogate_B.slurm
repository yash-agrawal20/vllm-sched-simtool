#!/bin/bash
#SBATCH --job-name=lats_nogateB
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --output=logs/lats_nogateB_%j.out
#SBATCH --error=logs/lats_nogateB_%j.err

set -euo pipefail

# ============================================================================
# NO-GATE RERUN (ISPASS Phase A follow-up): identical to grace_lats_calibrated_rerun_B.slurm
# except MAX_INFLIGHT=30000 (client FIFO gate never binds) and output dir.
# Original header: STAGE 2, PHASE B -- starvation-guard configs at the calibrated point.
# Trace trace_lats_high_rate20.jsonl (rate=20 rps), seqs=8, tok=256, SLO=15.0s,
# 5 trials each. Guard thresholds chosen to bracket Phase A plas_noguard's real
# typical latency (median p50=5.94s, mean=8.83s, p95=26.7s at this rate/SLO):
#   1. plas_guard_t5    (plas, beta 0, max-wait 5s  -- just below the median call)
#   2. plas_guard_t10   (plas, beta 0, max-wait 10s -- above the mean, below p95)
# Output: benchmarks/results/lats_calibrated_rerun/rate20_slo15/
#   Submit: sbatch --account=<your-account> jobs/grace_lats_nogate_B.slurm
# ============================================================================

VENV_PATH="${VENV_PATH:-/path/to/vllm-venv/bin/activate}"
REPO_ROOT="${REPO_ROOT:-/path/to/vllm}"
HF_HOME_DEFAULT="${HF_HOME:-/path/to/hf-cache}"
MODEL_DEFAULT="meta-llama/Llama-3.2-1B-Instruct"

SEQS=8
TOKS=256
NUM_TRIALS=5
SEED_BASE=0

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

TRACE="benchmarks/traces/eval/trace_lats_high_rate20.jsonl"
if [[ ! -f "$TRACE" ]]; then echo "[ERROR] Trace not found: $TRACE" >&2; exit 1; fi

export TORCHINDUCTOR_CACHE_DIR="${REPO_ROOT}/.cache/lats_resource_pressure/seqs${SEQS}_tok${TOKS}/inductor"
export VLLM_CACHE_ROOT="${REPO_ROOT}/.cache/lats_resource_pressure/seqs${SEQS}_tok${TOKS}/vllm"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"

RESULTS_BASE="${RESULTS_BASE:-benchmarks/results/lats_nogate_rerun}"
OUT_DIR="${RESULTS_BASE}/rate20_slo15"
SUMMARY="${OUT_DIR}/summary_B.csv"
mkdir -p "$OUT_DIR"

MAX_INFLIGHT=30000   # > 23996 total calls: client gate never binds
MAX_MODEL_LEN=4096
SLO_SECONDS=15.0
REPORT_PCTS="50,90,95,99"
ST="512,2048,8192"
DQ="16,32,64"

echo "[INFO] Job: ${SLURM_JOB_ID:-nojob}  Trace: $TRACE  Out: $OUT_DIR"
echo "[INFO] seqs=$SEQS tok=$TOKS SLO=$SLO_SECONDS trials=$NUM_TRIALS model=$MODEL"
python --version 2>&1 | sed 's/^/[INFO] /'
nvidia-smi -L | head -n 1 | sed 's/^/[INFO] GPU: /' || true
nvidia-smi --query-gpu=name,driver_version,power.limit,power.max_limit,clocks.max.sm,clocks.applications.graphics,clocks.sm --format=csv 2>&1 | sed "s/^/[HW] /" || true
nvidia-smi topo -m 2>&1 | sed "s/^/[HW] /" || true

run_once() {
    local OUT_JSON=$1; shift
    local LAST_TRIAL=$((NUM_TRIALS - 1))
    local ROOT="${OUT_JSON%.json}"
    local CHECK_FILE="${ROOT}.trial${LAST_TRIAL}.json"
    if [[ -s "$CHECK_FILE" ]]; then echo "[SKIP] Already complete: $CHECK_FILE"; return 0; fi
    echo "[RUN] $OUT_JSON"
    python benchmarks/autellix_driver.py "$@" \
        --model "$MODEL" --output-file "$OUT_JSON" --summary-file "$SUMMARY" \
        --max-inflight "$MAX_INFLIGHT" --max-num-seqs "$SEQS" --max-num-tokens "$TOKS" \
        --max-model-len "$MAX_MODEL_LEN" --slo-seconds "$SLO_SECONDS" \
        --report-percentiles "$REPORT_PCTS" --num-trials "$NUM_TRIALS" --seed-base "$SEED_BASE"
}

echo ""
echo "===== STAGE 2 PHASE B (rate20, SLO15) : 2 guard configs x $NUM_TRIALS trials ====="

run_once "${OUT_DIR}/plas_guard_t5.json" \
    --trace "$TRACE" --scheduler-policy autellix --sjf-estimator none \
    --autellix-admission plas --beta 0 --starvation-max-wait-seconds 5 \
    --decode-quanta "$DQ" --service-thresholds "$ST"

run_once "${OUT_DIR}/plas_guard_t10.json" \
    --trace "$TRACE" --scheduler-policy autellix --sjf-estimator none \
    --autellix-admission plas --beta 0 --starvation-max-wait-seconds 10 \
    --decode-quanta "$DQ" --service-thresholds "$ST"

echo ""
echo "[DONE] Phase B complete. Summary: $SUMMARY"
