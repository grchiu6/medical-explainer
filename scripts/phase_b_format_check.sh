#!/bin/bash
#
# SLURM job: Phase B attempt 2 format check (performance_eval/docs/2026-12-08-phase-b-revision-replay-plan.md).
# One job per model, on the 300 Hindi + 300 English dev items (never the 388 MILU items).
#
# Usage (repo root on PACE):
#     sbatch scripts/phase_b_format_check.sh [--smoke] base
#     sbatch scripts/phase_b_format_check.sh [--smoke] selfreplay /home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/train/term_sft_95_selfreplay
#     sbatch scripts/phase_b_format_check.sh [--smoke] noreplay   /home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/train/term_sft_95_noreplay
# Attempt 3 (2026-12-10): labels mcqall / mcqcorrect with $S/train/term_sft_95_<label>.
# --smoke: 8 items per set, output under format_check_smoke/. The adapter is the checkpoint named by the 95% run's
# selection.json. Resumable (re-run the same command). ~1 h per model on an H100.
# GPU: one H100 by default; override with e.g. sbatch --gres=gpu:a100:1 (never mi210/v100/rtx_6000).
#
# Output: /home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/format_check/<label>_{hi,en}.jsonl, <label>_summary.json

#SBATCH --job-name=phase-b-fmtcheck
#SBATCH --output=/home/hice1/gchiu6/scratch/logs/phase-b-fmtcheck-%x-%j.out
#SBATCH --error=/home/hice1/gchiu6/scratch/logs/phase-b-fmtcheck-%x-%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1

set -euo pipefail

SUB="format_check"
ARGS=()
if [ "${1:-}" == "--smoke" ]; then SUB="format_check_smoke"; ARGS=(--limit 8); shift; fi
LABEL="${1:-}"
case "$LABEL" in
    base) [ "$#" -eq 1 ] || { echo "ERROR: base takes no adapter dir"; exit 1; } ;;
    selfreplay|noreplay|mcqall|mcqcorrect) [ "$#" -eq 2 ] && [ -f "$2/selection.json" ] || { echo "ERROR: $LABEL needs a 95% training dir containing selection.json"; exit 1; } ;;
    *) echo "ERROR: usage: sbatch $0 [--smoke] base | {selfreplay|noreplay|mcqall|mcqcorrect} <train_dir>"; exit 1 ;;
esac
ADAPTER=()
if [ "$LABEL" != "base" ]; then ADAPTER=(--adapter-run "$2"); fi

SCRATCH="/home/hice1/gchiu6/scratch"
OUT_DIR="$SCRATCH/performance_eval_outputs/phase_b/$SUB"
mkdir -p "$OUT_DIR" "$SCRATCH/logs"

echo "=== Phase B format check: $LABEL ==="
echo "Output:  $OUT_DIR   Adapter run: ${ADAPTER[*]:-none}"
echo "Started: $(date)   Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv 2>/dev/null || echo "  (nvidia-smi not available)"

cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$SCRATCH/hf_cache"
export TRITON_CACHE_DIR="$SCRATCH/triton_cache"
export PIP_CACHE_DIR="$SCRATCH/pip_cache"
export XDG_CACHE_HOME="$SCRATCH/xdg_cache"
export TORCH_HOME="$SCRATCH/torch_cache"
export TMPDIR="$SCRATCH/tmp"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TMPDIR"

source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
echo "Python: $(which python) $(python --version)"
for f in performance_eval/data/phase_b/format_dev_hi.jsonl performance_eval/data/phase_b/format_dev_en.jsonl; do
    [ -f "$f" ] || { echo "ERROR: $f not found (git pull?)"; exit 1; }
done

python -m performance_eval.term_sft.format_check run --label "$LABEL" --out-dir "$OUT_DIR" ${ADAPTER[@]+"${ADAPTER[@]}"} ${ARGS[@]+"${ARGS[@]}"}

echo "=== Job complete at $(date) ==="
ls "$OUT_DIR"
