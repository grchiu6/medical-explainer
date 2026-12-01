# Phase B (B5 + B6) on PACE: glossary-from-list run and LoRA training

Plan: `2026-11-30-phase-b1-b6-term-sft-plan.md`. Design: `2026-11-30-phase-b-term-pair-sft-design.md`.
Everything below is committed data; nothing is generated with Gemini on PACE.

| job | what | output (under `/home/hice1/gchiu6/scratch/performance_eval_outputs/`) |
|---|---|---|
| 1 | B5 `c0_gloss_list`: the 388 items glossed from our own term list (no training) | `milu_hi_med/himed_c0_gloss_list_raw.csv` |
| 2 | B6 LoRA, 95% of terms + val (val loss, val term recall, checkpoint choice) | `phase_b/train/term_sft_95/` |
| 3 | B6 LoRA, 100% of terms, same settings (the model that will be scored) | `phase_b/train/term_sft_100/` |

Jobs 2 and 3 use identical settings and save a LoRA checkpoint every half epoch. Job 2's
`selection.json` names the half-epoch point with the best validation term recall; the scored model is job 3's
checkpoint at that same point. This replaces "wait for the 95% run, then retrain" so both can queue at once.

## 0. Get the branch and install peft (PACE login node, repo root)

```bash
git fetch origin && git checkout perf/step1-diagnostic && git pull
ls performance_eval/data/phase_b/{glossed_items_list,sft_train,sft_val,sft_train_full}.jsonl
PIP_CACHE_DIR=/home/hice1/gchiu6/scratch/pip_cache .venv/bin/pip install "peft>=0.13"
.venv/bin/python -c "import peft, transformers; print(peft.__version__, transformers.__version__)"
```

## 1. Smoke tests (≈10–15 min each, mostly model loading)

```bash
EX="--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv"
sbatch scripts/performance_milu_run.sh himed smoke_gloss_list --item-overrides performance_eval/data/phase_b/glossed_items_list.jsonl $EX --limit 3
sbatch scripts/phase_b_train.sh --smoke performance_eval/data/phase_b/sft_train.jsonl term_sft_95 --val performance_eval/data/phase_b/sft_val.jsonl
```

Check:
- `milu_hi_med/himed_smoke_gloss_list_raw.csv`: 3 rows; `question_with_options` has English in parentheses.
- `phase_b/train/smoke_term_sft_95/`: `checkpoint-2/`, `checkpoint-4/`, `recall.csv` (base + 2 rows), `selection.json`;
  the `.err` log shows decreasing `loss` lines and no CUDA OOM; `run_info.json` records the transformers version.

Then delete them:
```bash
rm -r /home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/train/smoke_term_sft_95 \
      /home/hice1/gchiu6/scratch/performance_eval_outputs/milu_hi_med/himed_smoke_gloss_list_raw.csv*
```

## 2. The three jobs (submit together)

```bash
EX="--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv"
sbatch scripts/performance_milu_run.sh himed c0_gloss_list --item-overrides performance_eval/data/phase_b/glossed_items_list.jsonl $EX
sbatch scripts/phase_b_train.sh performance_eval/data/phase_b/sft_train.jsonl term_sft_95 --val performance_eval/data/phase_b/sft_val.jsonl
sbatch scripts/phase_b_train.sh performance_eval/data/phase_b/sft_train_full.jsonl term_sft_100
```

GPU: the training script asks for one H100. If that queue is slow, override on the command line, e.g.
`sbatch --gres=gpu:a100:1 scripts/phase_b_train.sh ...` (also fine: `h200`; `l40s` works but may approach the 8 h limit — add `--time=12:00:00`; not `v100`, `rtx_6000`, `mi210`).
Expected: 388 rows for job 1 (resume = re-run the same command); jobs 2–3 each finish in well under 8 h.
Training does not resume mid-run: if a training job dies, re-submit it (it starts over).

## 3. Copy back (laptop, worktree root)

```bash
mkdir -p performance_eval/outputs/phase_b/train
scp '<pace-login>:/home/hice1/gchiu6/scratch/performance_eval_outputs/milu_hi_med/himed_c0_gloss_list_raw.csv*' performance_eval/outputs/milu_hi_med/
scp '<pace-login>:/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/train/term_sft_95/{recall.csv,selection.json,run_info.json,log_history.json}' performance_eval/outputs/phase_b/train/
```

The B5 result is read like B0.2: `c0_gloss_list` vs `c0_baseline`, exact McNemar (B0 report tooling).

## 4. B7 scoring — DO NOT RUN until the B0 report exists and the user says go

One scored attempt on the 388 items (design B7). Pick the checkpoint: `selection.json` → `best.epoch_fraction`;
in `term_sft_100/`, use the checkpoint whose step / total steps (total = last checkpoint's step) is nearest to that
fraction. Checkpoints sit at 0.5, 1.0, 1.5 and 2.0 epochs; when an epoch has an odd number of steps, the trainer also
saves a final checkpoint 1–2 steps after the 2.0-epoch one — treat those two as the same point.

```bash
EX="--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv"
export HIMED_ADAPTER=/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/train/term_sft_100/checkpoint-<STEP>
sbatch scripts/performance_milu_run.sh himed_lora c0_baseline $EX
sbatch scripts/performance_milu_run.sh himed_lora c0_en_google --language en $EX --translations performance_eval/data/milu_en/translations_google.jsonl
```

(`sbatch` passes the exported `HIMED_ADAPTER` to the job; the run config records it as `himed_adapter`.)
