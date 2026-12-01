#!/bin/bash
#
# SLURM job: Phase B0.1 term probe (performance_eval/docs/2026-11-30-phase-b0-direction-checks-plan.md).
# Asks HiMed-8B for the English word of 48 pre-registered Hindi terms (greedy, default Hindi system message).
#
# Usage (repo root on PACE):
#     sbatch scripts/phase_b0_probe.sh [terms_csv] [out_name]
# Defaults: performance_eval/data/phase_b/term_probe_terms.csv, himed_term_probe_raw.csv
# Smoke test (first 3 terms only, output smoke_term_probe_raw.csv; delete it afterwards):
#     sbatch scripts/phase_b0_probe.sh --smoke
#
# Output: /home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/<out_name>
# Resume: re-run the same command; terms already in the CSV are skipped.

#SBATCH --job-name=phase-b0-probe
#SBATCH --output=/home/hice1/gchiu6/scratch/logs/phase-b0-probe-%j.out
#SBATCH --error=/home/hice1/gchiu6/scratch/logs/phase-b0-probe-%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1

set -euo pipefail

SCRATCH="/home/hice1/gchiu6/scratch"
OUTPUT_DIR="$SCRATCH/performance_eval_outputs/phase_b"
LOGS_DIR="$SCRATCH/logs"
mkdir -p "$OUTPUT_DIR" "$LOGS_DIR"

SMOKE=0
if [ "${1:-}" == "--smoke" ]; then SMOKE=1; shift; fi
TERMS="${1:-performance_eval/data/phase_b/term_probe_terms.csv}"
OUT_NAME="${2:-himed_term_probe_raw.csv}"
if [ "$SMOKE" == 1 ]; then OUT_NAME="smoke_term_probe_raw.csv"; fi
OUT_CSV="$OUTPUT_DIR/$OUT_NAME"

echo "=== Phase B0.1 term probe ==="
echo "Terms:   $TERMS"
echo "Output:  $OUT_CSV"
echo "Smoke:   $SMOKE"
echo "Started: $(date)   Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv 2>/dev/null || echo "  (nvidia-smi not available)"

cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$SCRATCH/hf_cache"
export TRITON_CACHE_DIR="$SCRATCH/triton_cache"
export PIP_CACHE_DIR="$SCRATCH/pip_cache"
export XDG_CACHE_HOME="$SCRATCH/xdg_cache"
export TMPDIR="$SCRATCH/tmp"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR"

source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
echo "Python: $(which python) $(python --version)"

if [ "$SMOKE" == 1 ]; then
    # 3 terms only, bypassing the 24-per-group check of load_terms
    python - "$TERMS" "$OUT_CSV" <<'PY'
import sys
from pathlib import Path
from models import himed
from performance_eval.run import build_gen_kwargs
from performance_eval.term_probe import load_terms, run_probe
terms = load_terms(Path(sys.argv[1]))[:3]
run_probe(terms, himed.get_answer, build_gen_kwargs(False, max_new_tokens=512), Path(sys.argv[2]))
PY
else
    python -m performance_eval.term_probe run --terms "$TERMS" --out "$OUT_CSV"
fi

echo "=== Job complete at $(date) ==="
python - "$OUT_CSV" <<'PY'
import csv, sys
with open(sys.argv[1], newline="", encoding="utf-8") as f:
    print("Rows:", sum(1 for _ in csv.DictReader(f)))
PY
