#!/bin/bash
#
# SLURM job: Phase B attempt 3 - base HiMed-8B answers the MCQ replay prompts
# (performance_eval/docs/2026-12-10-phase-b-attempt3-mcq-replay-design.md).
#
# Usage (repo root on PACE):
#     sbatch scripts/phase_b_mcq_replay_gen.sh --smoke hi     # 16 prompts, ~10-15 min (mostly model loading)
#     sbatch scripts/phase_b_mcq_replay_gen.sh --smoke en
#     sbatch scripts/phase_b_mcq_replay_gen.sh hi 0 2         # Hindi half 1 of 2 (~6.5k prompts)
#     sbatch scripts/phase_b_mcq_replay_gen.sh hi 1 2         # Hindi half 2 of 2
#     sbatch scripts/phase_b_mcq_replay_gen.sh en             # 3,000 English prompts
# Resumable: re-run the same command and finished prompt ids are skipped.
# GPU: one H100 by default; override with e.g. sbatch --gres=gpu:a100:1 (never mi210/v100/rtx_6000).
#
# Output: /home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/mcq_replay/gens_<lang>[_<K>of<N>].jsonl
#         (smoke: smoke_gens_<lang>.jsonl)

#SBATCH --job-name=phase-b-mcqreplay
#SBATCH --output=/home/hice1/gchiu6/scratch/logs/phase-b-mcqreplay-%j.out
#SBATCH --error=/home/hice1/gchiu6/scratch/logs/phase-b-mcqreplay-%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1

set -euo pipefail

PREFIX=""
ARGS=()
if [ "${1:-}" == "--smoke" ]; then PREFIX="smoke_"; ARGS=(--limit 16); shift; fi
LANG_="${1:-}"
case "$LANG_" in
    hi|en) ;;
    *) echo "ERROR: usage: sbatch $0 [--smoke] {hi|en} [K N]"; exit 1 ;;
esac
NAME="${PREFIX}gens_${LANG_}.jsonl"
if [ "$#" -eq 3 ]; then
    [[ "$2" =~ ^[0-9]+$ && "$3" =~ ^[0-9]+$ && "$2" -lt "$3" ]] || { echo "ERROR: need 0 <= K < N, got K=$2 N=$3"; exit 1; }
    NAME="${PREFIX}gens_${LANG_}_${2}of${3}.jsonl"
    ARGS+=(--shard "$2" --num-shards "$3")
elif [ "$#" -ne 1 ]; then
    echo "ERROR: usage: sbatch $0 [--smoke] {hi|en} [K N]"; exit 1
fi

SCRATCH="/home/hice1/gchiu6/scratch"
OUT_DIR="$SCRATCH/performance_eval_outputs/phase_b/mcq_replay"
mkdir -p "$OUT_DIR" "$SCRATCH/logs"

echo "=== Phase B attempt-3 MCQ replay generation ==="
echo "Output:  $OUT_DIR/$NAME   Args: --lang $LANG_ ${ARGS[*]:-}"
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
[ -f performance_eval/data/phase_b/mcq_replay_prompts.jsonl ] || { echo "ERROR: mcq_replay_prompts.jsonl not found (git pull?)"; exit 1; }

python -m performance_eval.term_sft.mcq_replay generate --lang "$LANG_" --out "$OUT_DIR/$NAME" ${ARGS[@]+"${ARGS[@]}"}

echo "=== Job complete at $(date) ==="
python - "$OUT_DIR/$NAME" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
print("rows:", len(rows), " hit token limit:", sum(r["hit_limit"] for r in rows),
      " has ## Response:", sum("## Response" in r["text"] for r in rows))
PY
