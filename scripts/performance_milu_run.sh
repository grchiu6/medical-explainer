#!/bin/bash
#
# SLURM FULL RUN for the MILU Hindi Health-and-Medicine MCQ performance track.
# Runs all test items for ONE model + condition (no --limit).
#
# Usage:
#     sbatch scripts/performance_milu_run.sh <model> <condition> [extra run.py flags...]
#
# Ladder example (copy-paste; one job per model per condition):
#     # C0 baseline
#     sbatch scripts/performance_milu_run.sh himed c0_baseline
#     sbatch scripts/performance_milu_run.sh nanda c0_baseline
#     # C2 chain-of-thought. HiMed thinks at length ("## Thinking ... ## Response"),
#     # so it gets 2048; Nanda starts at 768. Confirm from the smoke-test output
#     # lengths; truncated reasoning shows up as a high no-marker rate in results.
#     sbatch scripts/performance_milu_run.sh himed c2_cot --use-cot --max-new-tokens 2048
#     sbatch scripts/performance_milu_run.sh nanda c2_cot --use-cot --max-new-tokens 768
#     # C3 few-shot. Add --use-cot (and its --max-new-tokens) ONLY if C2 was kept.
#     sbatch scripts/performance_milu_run.sh himed c3_fewshot --use-fewshot
#     sbatch scripts/performance_milu_run.sh himed c3_fewshot_cot --use-fewshot --use-cot --max-new-tokens 2048
#     # C4 decoding (on top of the kept conditions' flags). Use a new label per setting;
#     # vary --gen-seed (never --seed) to measure the sampling noise floor.
#     sbatch scripts/performance_milu_run.sh himed c4_t0.7_rp1.1_g1 --sample-decoding --temperature 0.7 --repetition-penalty 1.1 --gen-seed 1
#     sbatch scripts/performance_milu_run.sh himed c4_t0.7_rp1.1_g2 --sample-decoding --temperature 0.7 --repetition-penalty 1.1 --gen-seed 2
#     # Position-bias check: shuffled option order, under its own condition label.
#     sbatch scripts/performance_milu_run.sh himed c0_shuffled --shuffle-options
#     # RAG (see performance_eval/docs/2026-11-16-rag-design.md). Retrieval first: sbatch scripts/rag_retrieve.sh
#     sbatch scripts/performance_milu_run.sh himed rag_rand_k5 --passages-file /home/hice1/gchiu6/scratch/performance_eval_outputs/milu_hi_med/passages_rag_rand_k5.jsonl
#     sbatch scripts/performance_milu_run.sh himed rag_k5 --passages-file /home/hice1/gchiu6/scratch/performance_eval_outputs/milu_hi_med/passages_rag_k5.jsonl
#     # Step 1 diagnostic (performance_eval/docs/2026-11-22-step1-diagnostic-plan.md):
#     # English translations of the same 388 kept items. Hindi c0_baseline runs are reused as-is.
#     sbatch scripts/performance_milu_run.sh himed c0_en_google --language en --exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv --translations performance_eval/data/milu_en/translations_google.jsonl
#     sbatch scripts/performance_milu_run.sh nanda c0_en_google --language en --exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv --translations performance_eval/data/milu_en/translations_google.jsonl
#     # (after the Gemini translation exists) same with c0_en_gemini + translations_gemini.jsonl
#     # Phase A gap localization (performance_eval/docs/phase_a_pace_runbook.md): 5 HiMed jobs.
#     EX="--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv"
#     sbatch scripts/performance_milu_run.sh himed c0_mix_qhi_oen_google --language hi_q_en_opts $EX --translations performance_eval/data/milu_en/translations_google.jsonl
#     sbatch scripts/performance_milu_run.sh himed c0_mix_qen_ohi_google --language en_q_hi_opts $EX --translations performance_eval/data/milu_en/translations_google.jsonl
#     sbatch scripts/performance_milu_run.sh himed c0_mix_qhi_oen_gemini --language hi_q_en_opts $EX --translations performance_eval/data/milu_en/translations_gemini.jsonl
#     sbatch scripts/performance_milu_run.sh himed c0_mix_qen_ohi_gemini --language en_q_hi_opts $EX --translations performance_eval/data/milu_en/translations_gemini.jsonl
#     sbatch scripts/performance_milu_run.sh himed c2_cot_sysneutral --use-cot --system-prompt neutral --max-new-tokens 2048 $EX
#     sbatch scripts/performance_milu_run.sh himed c2_cot_en_sysneutral --use-cot --system-prompt neutral --reasoning-language en --max-new-tokens 2048 $EX
#
# Then compare conditions. The analyze mode must match the condition:
# first_letter for non-CoT conditions, after_marker for CoT conditions.
# --family-size is the pre-registered Bonferroni m (default 3: C2, C3, C4 per model).
#     python -m performance_eval.analyze --model himed --family-size 3 --ladder c0_baseline:first_letter c2_cot:after_marker --raw-dir /home/hice1/gchiu6/scratch/performance_eval_outputs/milu_hi_med
#
# HUGGING FACE AUTH (MILU is gated): before the first run, do ONE of
#     HF_HOME=/home/hice1/gchiu6/scratch/hf_cache huggingface-cli login   # once, on PACE
#     export HF_TOKEN=...          # in your shell before sbatch
# The script only checks that credentials exist; it never prints the token.
#
# Output CSV: /home/hice1/gchiu6/scratch/performance_eval_outputs/milu_hi_med/<model>_<condition>_raw.csv
# Logs:       /home/hice1/gchiu6/scratch/logs/perf-milu-*.out / .err
#
# RESUME SUPPORT: if killed, re-run the same sbatch command; the runner skips
# item_ids already present in the output CSV.
# WARNING: Resume skips item_ids already in the CSV. If you change ANY flag for a condition, use a new --condition label or delete that CSV (and its .config.json) first; run.py refuses to resume under a different config.
#
# Requested wall time: 4 hours; adjust after the smoke test gives real timing.

# ---------- SLURM resource requests ----------
#SBATCH --job-name=perf-milu
#SBATCH --output=/home/hice1/gchiu6/scratch/logs/perf-milu-%x-%j.out
#SBATCH --error=/home/hice1/gchiu6/scratch/logs/perf-milu-%x-%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
# Nanda is ~20GB in bfloat16 — needs a GPU with at least 24GB VRAM.
# #SBATCH --gres=gpu:A100:1
# #SBATCH --partition=ice-gpu
# #SBATCH --account=your-account-here

# ---------- Validate input (before any cluster-specific work) ----------
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "ERROR: usage: sbatch $0 <model> <condition> [extra run.py flags...]"
    echo "       model:     himed | nanda | himed_lora (needs HIMED_ADAPTER=<checkpoint dir>)"
    echo "       condition: label used in the output filename, e.g. c0_baseline"
    exit 1
fi

MODEL="$1"
CONDITION="$2"
if [[ "$MODEL" != "himed" && "$MODEL" != "nanda" && "$MODEL" != "himed_lora" ]]; then
    echo "ERROR: model must be 'himed', 'nanda' or 'himed_lora', got '$MODEL'"
    exit 1
fi
if [[ "$MODEL" == "himed_lora" && ! -d "${HIMED_ADAPTER:-/nonexistent}" ]]; then
    echo "ERROR: himed_lora needs HIMED_ADAPTER set to an existing LoRA checkpoint dir (sbatch --export=ALL,HIMED_ADAPTER=...)"
    exit 1
fi
if [[ "$CONDITION" == --* ]]; then
    echo "ERROR: condition label expected as 2nd argument, got flag '$CONDITION'"
    exit 1
fi
if [[ ! "$CONDITION" =~ ^[A-Za-z0-9_.-]+$ ]]; then
    echo "ERROR: condition label must match ^[A-Za-z0-9_.-]+\$ (it becomes part of the output filename), got '$CONDITION'"
    exit 1
fi
shift 2   # remaining args are forwarded verbatim to performance_eval.run

SCRATCH="/home/hice1/gchiu6/scratch"
OUTPUT_DIR="$SCRATCH/performance_eval_outputs/milu_hi_med"
LOGS_DIR="$SCRATCH/logs"

mkdir -p "$OUTPUT_DIR" "$LOGS_DIR"
OUT_CSV="$OUTPUT_DIR/${MODEL}_${CONDITION}_raw.csv"

echo "=== MILU Hindi Med MCQ Full Run ==="
echo "Model:      $MODEL"
echo "Condition:  $CONDITION"
echo "Extra args: $*"
echo "Started:    $(date)"
echo "Node:       $(hostname)"
echo "Output dir: $OUTPUT_DIR"
echo ""
echo "GPU info:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv 2>/dev/null \
    || echo "  (nvidia-smi not available)"
echo ""

# ---------- Environment setup ----------
cd "$SLURM_SUBMIT_DIR"

export HF_HOME="$SCRATCH/hf_cache"
export TRITON_CACHE_DIR="$SCRATCH/triton_cache"
export PIP_CACHE_DIR="$SCRATCH/pip_cache"

mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$PIP_CACHE_DIR"

# MILU is gated: fail fast if no HF credentials. Existence check only; the
# token is never read or printed.
# Only HF_TOKEN or $HF_HOME/token count: HF_HOME is overridden above, so
# ~/.cache/huggingface/token would NOT be read by the job.
if [ -z "${HF_TOKEN:-}" ] && [ ! -f "$HF_HOME/token" ]; then
    echo "ERROR: no Hugging Face credentials found (MILU is a gated dataset)."
    echo "       Run once on PACE: HF_HOME=/home/hice1/gchiu6/scratch/hf_cache huggingface-cli login"
    echo "       (or export HF_TOKEN=...), then resubmit."
    exit 1
fi

source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
echo "Python: $(which python) $(python --version)"
python -c "import torch; print('PyTorch:', torch.__version__)"
echo ""

# ---------- FULL RUN ----------
python -m performance_eval.run \
    --model "$MODEL" \
    --condition "$CONDITION" \
    --output-dir "$OUTPUT_DIR" \
    "$@"

echo ""
echo "=== Job complete at $(date) ==="
echo "Output: $OUT_CSV"
# csv-aware count (responses may contain newlines, so wc -l would overcount)
python - "$OUT_CSV" <<'PY'
import csv, sys
with open(sys.argv[1], newline="", encoding="utf-8") as f:
    print("Rows:", sum(1 for _ in csv.DictReader(f)))
PY
