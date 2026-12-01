# Phase B0 on PACE: direction pre-checks

Plan: `2026-11-30-phase-b0-direction-checks-plan.md`. Design: `2026-11-30-phase-b-term-pair-sft-design.md` (B0).
Two HiMed GPU jobs, then one report on the laptop. The Hindi `c0_baseline` run already exists and is reused.

| job | what | output (under `/home/hice1/gchiu6/scratch/performance_eval_outputs/`) | compared with |
|---|---|---|---|
| 1 | B0.1 term probe: English word for 48 pre-registered Hindi terms | `phase_b/himed_term_probe_raw.csv` | error vs comparison group |
| 2 | B0.2 `c0_gloss_gemini`: the 388 items with inline English glosses | `milu_hi_med/himed_c0_gloss_gemini_raw.csv` | `c0_baseline` |

The glossed items (`performance_eval/data/phase_b/glossed_items_gemini.jsonl`) and the probe terms
(`performance_eval/data/phase_b/term_probe_terms.csv`) are committed on the branch; nothing is generated on PACE.

## 0. Get the branch (PACE, repo root)

```bash
git fetch origin
git checkout perf/step1-diagnostic
git pull
ls performance_eval/data/phase_b/term_probe_terms.csv performance_eval/data/phase_b/glossed_items_gemini.jsonl
```

## 1. Smoke tests (≈5–10 min each, mostly model loading)

```bash
EX="--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv"
sbatch scripts/phase_b0_probe.sh --smoke
sbatch scripts/performance_milu_run.sh himed smoke_gloss --item-overrides performance_eval/data/phase_b/glossed_items_gemini.jsonl $EX --limit 3
```

Check:
- `phase_b/smoke_term_probe_raw.csv`: 3 rows; each `model_answer` has a `## Response` part.
- `milu_hi_med/himed_smoke_gloss_raw.csv`: 3 rows; `question_with_options` contains English glosses in parentheses.

Then delete them:
`rm /home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/smoke_term_probe_raw.csv /home/hice1/gchiu6/scratch/performance_eval_outputs/milu_hi_med/himed_smoke_gloss_raw.csv*`

## 2. The two jobs

```bash
EX="--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv"
sbatch scripts/phase_b0_probe.sh
sbatch scripts/performance_milu_run.sh himed c0_gloss_gemini --item-overrides performance_eval/data/phase_b/glossed_items_gemini.jsonl $EX
```

Expected rows: 48 (probe) and 388 (gloss run). Resume: re-run the same command.

## 3. Copy back (laptop, repo root of the worktree)

Replace `<pace-login>` with your PACE login host.

```bash
mkdir -p performance_eval/outputs/phase_b
scp '<pace-login>:/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b/himed_term_probe_raw.csv' performance_eval/outputs/phase_b/
scp '<pace-login>:/home/hice1/gchiu6/scratch/performance_eval_outputs/milu_hi_med/himed_c0_gloss_gemini_raw.csv*' performance_eval/outputs/milu_hi_med/
```

## 4. Report (laptop)

```bash
python -m performance_eval.b0_report \
    --terms performance_eval/data/phase_b/term_probe_terms.csv \
    --probe-raw performance_eval/outputs/phase_b/himed_term_probe_raw.csv \
    --baseline-raw performance_eval/outputs/milu_hi_med/himed_c0_baseline_raw.csv \
    --glossed-raw performance_eval/outputs/milu_hi_med/himed_c0_gloss_gemini_raw.csv \
    --glossed-items performance_eval/data/phase_b/glossed_items_gemini.jsonl \
    --out performance_eval/analysis_outputs/phase_b/b0_report.md
```

If the B0.2 verdict is "no support", stop: Phase B1+ is not planned until discussed.
