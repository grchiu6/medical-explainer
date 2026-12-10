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

---

# Attempt 2 (replay revision) — plan `2026-12-08-phase-b-revision-replay-plan.md`

Order matters: nothing here touches the 388 items until step 7, which needs the user's go.
`S=/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b` below. Run every `sbatch` from the repo root on PACE after `git pull`.
The prompts (`selfreplay_prompts.jsonl`) and the two dev sets (`format_dev_{hi,en}.jsonl`) are already committed.

## 1. Smoke tests (≈10–15 min each; submit together)

```bash
sbatch scripts/phase_b_selfreplay_gen.sh --smoke
sbatch scripts/phase_b_format_check.sh --smoke base
```
Check:
- `$S/selfreplay/smoke_gens.jsonl`: 16 rows; the job's last line prints `hit token limit` / `has ## Response` counts (most rows should have `## Response`).
- `$S/format_check_smoke/base_summary.json` exists with `hi` and `en` blocks (n = 8 each); the `.err` log has no CUDA OOM.
Then `rm -r $S/selfreplay/smoke_gens.jsonl $S/format_check_smoke`.

## 2. Generation + base format check (submit together; independent)

```bash
sbatch scripts/phase_b_selfreplay_gen.sh        # 5,200 prompts, resumable (re-run the same command if killed)
sbatch scripts/phase_b_format_check.sh base
```

## 2b. Base re-run on the new Hindi dev set (MMMLU; replaced 2026-12-09)

The first base run used the old Hindi set (HiMed-West corpus). Keep its files for the record, then re-run; the English
half resumes from `base_en.jsonl` (all 300 done, only the model load is repeated):
```bash
git pull
F=/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/format_check
mv $F/base_hi.jsonl $F/old_himedwest_base_hi.jsonl && mv $F/base_summary.json $F/old_himedwest_base_summary.json
rm -r /home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/format_check_smoke
sbatch --time=01:00:00 scripts/phase_b_format_check.sh base
```
Read `hi.accuracy` in the printed summary: the Hindi set counts as MILU-like only if it is between 53.4% and 73.4%
(base HiMed scores 63.4% on the 388). Report the summary before anything else is decided.

## 3. Copy back, build the training files (laptop, worktree root)

```bash
scp '<pace-login>:/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/selfreplay/gens.jsonl' performance_eval/data/phase_b/raw/selfreplay_gens.jsonl
PYTHONPATH=. venv/bin/python -m performance_eval.term_sft.selfreplay build
```
Read `analysis_outputs/phase_b/b8_selfreplay_data_card.md` (kept count, drop reasons, median length should be near base HiMed's ~315 characters,
not attempt 1's 2,077). If it stops with `replay pool N < needed M` (the 100% mix needs ≈4,058): build more prompts and generate only the new ones, then rebuild:
```bash
PYTHONPATH=. venv/bin/python -m performance_eval.term_sft.selfreplay prompts --n 7000   # same seed: the first 5,200 are unchanged
# commit + push the prompts file (ask first), git pull on PACE, then re-run: sbatch scripts/phase_b_selfreplay_gen.sh
```
Commit the four `sft_*_{selfreplay,noreplay}.jsonl` files and the card, push (ask first), `git pull` on PACE.

## 3b–5b. As actually run (2026-12-09): no-replay only

Self-replay kept only 842 answers (needed ≈4,058) and they are long, so only `noreplay` is trained (plan doc,
"Decisions after the base re-run"). The no-replay files and the data card are committed; on PACE just `git pull`, then:
```bash
D=performance_eval/data/phase_b
sbatch scripts/phase_b_train.sh --smoke $D/sft_train_noreplay.jsonl term_sft_95_noreplay --val $D/sft_val.jsonl
```
Check `$S/train/smoke_term_sft_95_noreplay/`: `checkpoint-2`, `checkpoint-4`, `recall.csv`, `selection.json`; `.err`
has no OOM. Then (optional, checks the adapter path end to end) `sbatch scripts/phase_b_format_check.sh --smoke noreplay $S/train/smoke_term_sft_95_noreplay`, and:
```bash
rm -r $S/train/smoke_term_sft_95_noreplay $S/format_check_smoke
sbatch scripts/phase_b_train.sh $D/sft_train_noreplay.jsonl term_sft_95_noreplay --val $D/sft_val.jsonl
```
After it finishes: `sbatch scripts/phase_b_format_check.sh noreplay $S/train/term_sft_95_noreplay`, copy back
`noreplay_summary.json` next to `base_summary.json` and run `compare` as in section 5. Sections 4–5 below are the
original two-variant version, kept for the record; skip their selfreplay commands.

## 4. Train both 95% variants (smoke first)

```bash
D=performance_eval/data/phase_b
sbatch scripts/phase_b_train.sh --smoke $D/sft_train_selfreplay.jsonl term_sft_95_selfreplay --val $D/sft_val.jsonl
```
Check as in section 1 (`$S/train/smoke_term_sft_95_selfreplay/`: `checkpoint-2`, `checkpoint-4`, `recall.csv`, `selection.json`). Then:
```bash
sbatch scripts/phase_b_train.sh $D/sft_train_selfreplay.jsonl term_sft_95_selfreplay --val $D/sft_val.jsonl
sbatch scripts/phase_b_train.sh $D/sft_train_noreplay.jsonl   term_sft_95_noreplay   --val $D/sft_val.jsonl
```
Same LoRA settings, `max_len`, lr, epochs and seed as attempt 1 (they come from `train_lora.CFG`; nothing to pass). ~2.5 h each, parallel.
Optional while waiting: `sbatch scripts/phase_b_format_check.sh --smoke selfreplay $S/train/smoke_term_sft_95_selfreplay` checks the adapter path end to end.

## 5. Format check of both variants (after both trainings finish)

```bash
sbatch scripts/phase_b_format_check.sh selfreplay $S/train/term_sft_95_selfreplay
sbatch scripts/phase_b_format_check.sh noreplay   $S/train/term_sft_95_noreplay
```
Each uses the checkpoint named in its own `selection.json`. Copy back and compare (laptop):
```bash
mkdir -p performance_eval/outputs/phase_b/format_check
scp '<pace-login>:/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/format_check/*_summary.json' performance_eval/outputs/phase_b/format_check/
PYTHONPATH=. venv/bin/python -m performance_eval.term_sft.format_check compare --dir performance_eval/outputs/phase_b/format_check
```
Writes `analysis_outputs/phase_b/b8_format_check.md` and prints the chosen variant. If it prints NONE: stop and report; do not go on.

## 6. Train the chosen variant at 100% (`<v>` = `selfreplay` or `noreplay`)

```bash
sbatch scripts/phase_b_train.sh performance_eval/data/phase_b/sft_train_full_<v>.jsonl term_sft_100_<v>
```
Then pick the scored checkpoint (laptop or PACE; same rule as section 4 above):
```bash
python -m performance_eval.term_sft.pick_checkpoint --selection $S/train/term_sft_95_<v>/selection.json --run $S/train/term_sft_100_<v>
```

## 7. B7 attempt 2 scoring — DO NOT RUN until the user says go

Exactly the section-4 commands with the new checkpoint, under NEW condition labels (`himed_lora_c0_baseline_raw.csv` and
`himed_lora_c0_en_google_raw.csv` hold attempt 1 and run.py refuses to resume under a different adapter):
```bash
EX="--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv"
export HIMED_ADAPTER=<path printed by pick_checkpoint>
sbatch scripts/performance_milu_run.sh himed_lora c0_baseline_attempt2 $EX
sbatch scripts/performance_milu_run.sh himed_lora c0_en_google_attempt2 --language en $EX --translations performance_eval/data/milu_en/translations_google.jsonl
```
No `--limit` smoke on the 388 is needed: the adapter loading path was already exercised by the format check.

---

# Attempt 3 (MCQ self-replay) — design `2026-12-10-phase-b-attempt3-mcq-replay-design.md`, plan `2026-12-10-phase-b-attempt3-mcq-replay-plan.md`

Nothing here touches the 388 items until step 7, which needs the user's go **and** the user's answer to the design's
open questions (p < 0.025; 3 pp tie → `mcqall`; with `mcqcorrect`, the control comparison decides).
`S=/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b`, `D=performance_eval/data/phase_b`. Every `sbatch` from
the repo root on PACE after `git pull`. The prompts file `$D/mcq_replay_prompts.jsonl` (12,858 Hindi + 3,000 English)
is committed.

## 1. Smoke tests (≈10–15 min each; submit together)

```bash
sbatch scripts/phase_b_mcq_replay_gen.sh --smoke hi
sbatch scripts/phase_b_mcq_replay_gen.sh --smoke en
```
Check the last lines of each `.out` log (`$SCRATCH/logs/phase-b-mcqreplay-<jobid>.out`): `rows: 16`, `hit token limit`
0–1, `has ## Response` ≈ 16. The `.err` log has no CUDA OOM. Then `rm $S/mcq_replay/smoke_gens_*.jsonl`.

## 2. Generation (3 jobs, submit together; each resumable by re-running the same command)

```bash
sbatch scripts/phase_b_mcq_replay_gen.sh hi 0 2
sbatch scripts/phase_b_mcq_replay_gen.sh hi 1 2
sbatch scripts/phase_b_mcq_replay_gen.sh en
```
≈2–3 h each on an H100 (6,429 / 6,429 / 3,000 prompts). If one is killed at the 6 h limit, re-submit the same line.

## 3. Copy back, build the training files (laptop, worktree root)

```bash
scp '<pace-login>:/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/mcq_replay/gens_*.jsonl' performance_eval/data/phase_b/raw/
PYTHONPATH=. ../../venv/bin/python -m performance_eval.term_sft.mcq_replay build \
    --gens performance_eval/data/phase_b/raw/gens_hi_0of2.jsonl performance_eval/data/phase_b/raw/gens_hi_1of2.jsonl performance_eval/data/phase_b/raw/gens_en.jsonl
```
Read `analysis_outputs/phase_b/b9_mcq_replay_data_card.md`: `not_generated` should be 0; well-formed median length near
base (hi ≈ 380, en ≈ 1,375 chars). If it prints **STOP** (a pool is short), stop and report. Otherwise commit the five
`sft_*mcq*.jsonl` files and the card, push (ask first), and `git pull` on PACE.

## 4. Train both 95% variants (smoke first)

```bash
sbatch scripts/phase_b_train.sh --smoke $D/sft_train_mcqall.jsonl term_sft_95_mcqall --val $D/sft_val.jsonl
```
Check `$S/train/smoke_term_sft_95_mcqall/`: `checkpoint-2`, `checkpoint-4`, `recall.csv`, `selection.json`; no OOM.
Optional end-to-end adapter check: `sbatch scripts/phase_b_format_check.sh --smoke mcqall $S/train/smoke_term_sft_95_mcqall`.
Then:
```bash
rm -r $S/train/smoke_term_sft_95_mcqall $S/format_check_smoke
sbatch scripts/phase_b_train.sh $D/sft_train_mcqall.jsonl     term_sft_95_mcqall     --val $D/sft_val.jsonl
sbatch scripts/phase_b_train.sh $D/sft_train_mcqcorrect.jsonl term_sft_95_mcqcorrect --val $D/sft_val.jsonl
```
Settings come from `train_lora.CFG` (same as attempts 1–2). ≈2.5 h each, in parallel.

## 5. Format check of both variants (after both trainings finish)

Base HiMed's dev summary from attempt 2 is reused (same dev sets, same base model, same decoding); do not re-run it.
```bash
sbatch scripts/phase_b_format_check.sh mcqall     $S/train/term_sft_95_mcqall
sbatch scripts/phase_b_format_check.sh mcqcorrect $S/train/term_sft_95_mcqcorrect
```
Copy back and choose (laptop):
```bash
scp '<pace-login>:/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/format_check/mcq*_summary.json' performance_eval/outputs/phase_b/format_check/
PYTHONPATH=. ../../venv/bin/python -m performance_eval.term_sft.format_check compare --attempt 3 --dir performance_eval/outputs/phase_b/format_check
```
Writes `analysis_outputs/phase_b/b9_format_check.md`. If it prints NONE: stop and report; nothing runs on the 388.

## 6. Train the chosen variant at 100% (`<v>` = `mcqall` or `mcqcorrect`)

```bash
sbatch scripts/phase_b_train.sh $D/sft_train_full_<v>.jsonl term_sft_100_<v>
# only if <v> = mcqcorrect, in the same submit: the replay-only control
sbatch scripts/phase_b_train.sh $D/sft_replayonly_full_mcqcorrect.jsonl replay_only_100_mcqcorrect
```
Pick the scored checkpoint(s) (same epoch fraction as the 95% run's `selection.json`):
```bash
python -m performance_eval.term_sft.pick_checkpoint --selection $S/train/term_sft_95_<v>/selection.json --run $S/train/term_sft_100_<v>
python -m performance_eval.term_sft.pick_checkpoint --selection $S/train/term_sft_95_mcqcorrect/selection.json --run $S/train/replay_only_100_mcqcorrect   # control only
```

## 7. Scoring on the 388 — DO NOT RUN until the user says go

```bash
EX="--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv"
export HIMED_ADAPTER=<term_sft_100_<v> checkpoint printed by pick_checkpoint>
sbatch scripts/performance_milu_run.sh himed_lora c0_baseline_attempt3 $EX
sbatch scripts/performance_milu_run.sh himed_lora c0_en_google_attempt3 --language en $EX --translations performance_eval/data/milu_en/translations_google.jsonl
# only if <v> = mcqcorrect: the control, same commands
export HIMED_ADAPTER=<replay_only_100_mcqcorrect checkpoint printed by pick_checkpoint>
sbatch scripts/performance_milu_run.sh himed_lora c0_baseline_attempt3_control $EX
sbatch scripts/performance_milu_run.sh himed_lora c0_en_google_attempt3_control --language en $EX --translations performance_eval/data/milu_en/translations_google.jsonl
```
(`sbatch` takes the exported `HIMED_ADAPTER` at submit time, so export before each pair.)

## 8. Verdict (laptop)

```bash
scp '<pace-login>:/home/hice1/gchiu6/scratch/performance_eval_outputs/milu_hi_med/himed_lora_c0_*attempt3*_raw.csv*' performance_eval/outputs/phase_b/
PYTHONPATH=. ../../venv/bin/python -m performance_eval.term_sft.attempt3_report --chosen <v> \
    --base-hi performance_eval/outputs/milu_hi_med/himed_c0_baseline_raw.csv \
    --base-en performance_eval/outputs/milu_en_med/himed_c0_en_google_raw.csv \
    --cand-hi performance_eval/outputs/phase_b/himed_lora_c0_baseline_attempt3_raw.csv \
    --cand-en performance_eval/outputs/phase_b/himed_lora_c0_en_google_attempt3_raw.csv \
    --out performance_eval/analysis_outputs/phase_b/b9_attempt3_report.md
# mcqcorrect adds: --control-hi performance_eval/outputs/phase_b/himed_lora_c0_baseline_attempt3_control_raw.csv \
#                  --control-en performance_eval/outputs/phase_b/himed_lora_c0_en_google_attempt3_control_raw.csv
```
