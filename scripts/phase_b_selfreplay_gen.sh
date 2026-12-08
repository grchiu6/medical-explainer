#!/bin/bash
#
# SLURM job: Phase B attempt 2 - base HiMed-8B generates its own greedy answers to the replay prompts
# (performance_eval/docs/2026-12-08-phase-b-revision-replay-plan.md).
#
# Usage (repo root on PACE):
#     sbatch scripts/phase_b_selfreplay_gen.sh --smoke     # 16 prompts, ~10-15 min (mostly model loading)
#     sbatch scripts/phase_b_selfreplay_gen.sh             # all 5,200 prompts, ~1.5-3 h on an H100
# Resumable: re-run the same command and finished prompt ids are skipped.
# GPU: one H100 by default; override with e.g. sbatch --gres=gpu:a100:1 (never mi210/v100/rtx_6000).
#
# Output: /home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/selfreplay/gens.jsonl (smoke_gens.jsonl)

#SBATCH --job-name=phase-b-selfreplay
#SBATCH --output=/home/hice1/gchiu6/scratch/logs/phase-b-selfreplay-%j.out
#SBATCH --error=/home/hice1/gchiu6/scratch/logs/phase-b-selfreplay-%j.err
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1

set -euo pipefail

NAME="gens.jsonl"
ARGS=()
if [ "${1:-}" == "--smoke" ]; then NAME="smoke_gens.jsonl"; ARGS=(--limit 16); shift; fi

SCRATCH="/home/hice1/gchiu6/scratch"
OUT_DIR="$SCRATCH/performance_eval_outputs/phase_b/selfreplay"
mkdir -p "$OUT_DIR" "$SCRATCH/logs"

echo "=== Phase B self-replay generation ==="
echo "Output:  $OUT_DIR/$NAME   Extra: ${ARGS[*]:-} $*"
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
[ -f performance_eval/data/phase_b/selfreplay_prompts.jsonl ] || { echo "ERROR: selfreplay_prompts.jsonl not found (git pull?)"; exit 1; }

python -m performance_eval.term_sft.selfreplay generate --out "$OUT_DIR/$NAME" ${ARGS[@]+"${ARGS[@]}"} "$@"

echo "=== Job complete at $(date) ==="
python - "$OUT_DIR/$NAME" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
print("rows:", len(rows), " hit token limit:", sum(r["hit_limit"] for r in rows),
      " has ## Response:", sum("## Response" in r["text"] for r in rows))
PY
