#!/bin/bash
#
# SLURM job: Phase B6 LoRA SFT of HiMed-8B on the term data
# (performance_eval/docs/2026-11-30-phase-b1-b6-term-sft-plan.md, Task 6).
#
# Usage (repo root on PACE):
#     sbatch scripts/phase_b_train.sh <train_jsonl> <run_name> [--val <val_jsonl>]
#     sbatch scripts/phase_b_train.sh --smoke <train_jsonl> <run_name> [--val <val_jsonl>]
# The two real runs (submit together):
#     sbatch scripts/phase_b_train.sh performance_eval/data/phase_b/sft_train.jsonl term_sft_95 --val performance_eval/data/phase_b/sft_val.jsonl
#     sbatch scripts/phase_b_train.sh performance_eval/data/phase_b/sft_train_full.jsonl term_sft_100
# GPU: defaults to one H100. If the H100 queue is long, override on the command line (needs >= 40 GB, bf16):
#     sbatch --gres=gpu:a100:1 scripts/phase_b_train.sh ...      (or gpu:l40s:1, gpu:h200:1; never mi210/v100/rtx_6000)
#
# Output: /home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/train/<run_name>/
#   checkpoint-<step>/ (LoRA adapter every half epoch), run_info.json, log_history.json,
#   and for the run with --val: recall.csv, selection.json.

#SBATCH --job-name=phase-b-train
#SBATCH --output=/home/hice1/gchiu6/scratch/logs/phase-b-train-%j.out
#SBATCH --error=/home/hice1/gchiu6/scratch/logs/phase-b-train-%j.err
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1

set -euo pipefail

SMOKE=()
if [ "${1:-}" == "--smoke" ]; then SMOKE=(--smoke); shift; fi
if [ "$#" -lt 2 ]; then
    echo "ERROR: usage: sbatch $0 [--smoke] <train_jsonl> <run_name> [--val <val_jsonl>]"
    exit 1
fi
TRAIN="$1"
RUN_NAME="$2"
shift 2
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ ]]; then
    echo "ERROR: run_name must match ^[A-Za-z0-9_.-]+\$, got '$RUN_NAME'"
    exit 1
fi
if [ "${#SMOKE[@]}" -gt 0 ]; then RUN_NAME="smoke_$RUN_NAME"; fi

SCRATCH="/home/hice1/gchiu6/scratch"
OUT_DIR="$SCRATCH/performance_eval_outputs/phase_b/train/$RUN_NAME"
mkdir -p "$OUT_DIR" "$SCRATCH/logs"

echo "=== Phase B6 LoRA training ==="
echo "Train:   $TRAIN"
echo "Run:     $RUN_NAME   Extra: $*"
echo "Output:  $OUT_DIR"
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
if ! python -c "import peft" 2>/dev/null; then
    echo "ERROR: peft is not installed in .venv. On a login node run:"
    echo "       PIP_CACHE_DIR=$SCRATCH/pip_cache .venv/bin/pip install 'peft>=0.13'"
    exit 1
fi
[ -f "$TRAIN" ] || { echo "ERROR: $TRAIN not found (git pull?)"; exit 1; }

python -m performance_eval.term_sft.train_lora --train "$TRAIN" --out "$OUT_DIR" ${SMOKE[@]+"${SMOKE[@]}"} "$@"

echo "=== Job complete at $(date) ==="
ls "$OUT_DIR"
