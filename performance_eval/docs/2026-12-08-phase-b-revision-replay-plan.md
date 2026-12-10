# Phase B revision (attempt 2): fix the replay data, pick by format checks, one scored run

Status: agreed with the user 2026-12-08; to be built by a fresh session. Branch `perf/step1-diagnostic`,
worktree `.worktrees/step1`. Read first: `performance_eval/analysis_outputs/phase_b/b5_b6_b7_report.md` (what failed),
design `performance_eval/docs/2026-11-30-phase-b-term-pair-sft-design.md` (section B7 = the pre-registered rules),
build plan `performance_eval/docs/2026-11-30-phase-b1-b6-term-sft-plan.md`, runbook `performance_eval/docs/phase_b_pace_runbook.md`.

## Why this revision exists

Attempt 1 (`term_sft_100/checkpoint-631`) failed two B7 guards: English accuracy −12.9 pp (limit 3), unparseable
+24.5 pp (limit 2). Hindi 63.4% → 53.4%. The tuned model writes long Hindi reasoning, glosses common words in English,
loops, and hits the 1,024-token limit before `## Response`.

Cause: the replay examples (20% of examples, most of the tokens). They are HiMed-West_Corpus `Complex_CoT` +
`ground_truth`: median ~2,077 characters of machine-translated, gloss-heavy reasoning (~32 English parentheticals per
example). Base HiMed's real inference output is ~315 characters. Replay taught a style the model does not use.
The term examples (pairs, usage sentences; ~100-character reasoning) are not the cause.

Held-out term recall worked (32.8% → 63.2%), so the term data is kept as is.

## Rules that bind this revision (from design B7; decided by the user)

- **One revision only, informed only by the failed guards, never by accuracy on the 388 MILU items.** Do not look at
  per-item 388 results from attempt 1 to choose anything. Every choice below uses only non-388 data.
- **Exactly one more scored run on the 388 items.** Same commands, prompt, greedy decoding, `max_new_tokens` 1,024,
  exclusions and scorer as attempt 1 / `c0_baseline`. Do not raise the token limit.
- Same guards: English (`c0_en_google`) drop ≤ 3 pp vs 83.5%; unparseable rise ≤ 2 pp vs 1.5%; `## Thinking` share drop
  ≤ 5 pp. Success = exact McNemar p < 0.05 and Δ > 0 vs 63.4%. If guards pass and Δ is not significant, that is the
  stage-1 result: no further tuning.
- **Change only the replay content.** Keep LoRA settings, `max_len` 1,792, lr, epochs, seed, term data, and the
  checkpoint-selection rule (`selection.json`: best held-out recall, tie → lower val loss) unchanged.

## Variants (95% runs, trained in parallel)

| name | train data |
|---|---|
| `term_sft_95_selfreplay` | the 95% term examples + **self-generated replay** (below), replay = 20% of examples |
| `term_sft_95_noreplay` | the 95% term examples only (every `kind != "replay"` row of `sft_train.jsonl`) |

Both use `--val performance_eval/data/phase_b/sft_val.jsonl`.

### Self-generated replay
- Prompts: HiMed-West_Corpus records (`FreedomIntelligence/HiMed`, `data/HiMed-West_Corpus.json`) that are **not**
  MCQs (`build_sft.is_mcq` on the prompt) and do not share an 8-gram with the 388 items (`build_sft.test_ngrams` /
  `ngram_overlap`). Same pool as `build_sft._replay_pool` minus its length filter. Take ~5,200 prompts (seed 42),
  enough for the 100% mix (~4,058 needed) after filtering.
- Targets: **base HiMed-8B's own greedy answers** to those prompts, generated exactly as at inference
  (`models.himed._format_for_himed` with the default system prompt, `_DEFAULT_GEN_KWARGS`, i.e. greedy, 1,024 new tokens).
  Use batched generation with left padding (as `train_lora._recall` does); plain one-by-one generation runs at ~9 s/item,
  ~13 h for 5,200. Split across 2 jobs if needed. Resumable (append JSONL, skip done ids).
- Keep an answer only if it has `## Thinking` and `## Response`, did not hit the token limit, and has no repeated
  loop (e.g. no 8-gram repeated ≥ 4 times). Record the drop counts.
- Training example = `{"kind": "replay_self", "user": prompt, "assistant": <the generated text verbatim>}`, same
  fields as other rows (`id`, `split="train"`, `en=None`, `term_kind=None`). Do not reformat it.
- Write `performance_eval/data/phase_b/sft_train_selfreplay.jsonl` (95%) and `sft_train_full_selfreplay.jsonl` (100%)
  with the existing mix rule (`build_sft.mix`, replay share 20%), and a short data card in
  `analysis_outputs/phase_b/`. Also `sft_train_noreplay.jsonl` / `sft_train_full_noreplay.jsonl`.

## Format check (choose the variant; no 388 items involved)

Run each variant's **selected checkpoint** (from its own `selection.json`) and **base HiMed** on:
1. **Hindi dev set:** 300 items from OpenAI MMMLU Hindi (`openai/MMMLU`, `test/mmlu_HI-IN.csv`, revision pinned in
   `format_check.MMMLU`; human-translated MMLU, MIT, answer key), subjects anatomy, clinical knowledge, medical
   genetics, nutrition, virology (question length close to MILU's: median 64–76 vs 60 characters; professional/college
   medicine and biology left out), seed 42, decontaminated against the 388 by 8-gram, rendered with `build_prompt`.
   *Changed 2026-12-09 (user decision), before any tuned model was checked:* the original source, HiMed-West_Corpus
   MCQs, had no answer key and gloss-heavy machine-translated Hindi; base HiMed was 37% unparseable / 31% cut off on it
   vs 1.5% on the 388, so it did not stand in for MILU.
   **Comparability gate (set before the base re-run):** base HiMed's Hindi dev accuracy must be within ±10 pp of its
   63.4% on the 388 (53.4–73.4%). If not, stop and report; do not choose a variant from this set. The Hindi unparseable
   rule (≤ 2 pp) is revisited only after the base re-run and before any variant is checked.
2. **English dev set:** 300 English MedMCQA validation items (not train; seed 42), rendered with the same prompt builder
   `run.py` uses for `c0_en_google` (`--language en`).

A small script `performance_eval/term_sft/format_check.py` + SLURM wrapper is enough (it can reuse `run.py` if
`--item-overrides` or an items-file option fits; otherwise load items directly). Report per model: unparseable rate,
share with `## Response`, share that hit the token limit, median answer length, `## Thinking` share, and accuracy.

**Pass** (vs base HiMed on the same dev items): Hindi and English unparseable rise ≤ 2 pp, English dev accuracy drop
≤ 3 pp, `## Thinking` share drop ≤ 5 pp, median answer length within 0.5×–2× of base.
**Choose:** the variant that passes. If both pass, choose `selfreplay` (safer for the English guard).
If neither passes, stop and report to the user; do not run on the 388.

## Decisions after the base re-run and generation (2026-12-09, user; before any tuned model was checked)

- **Hindi gate failed, set kept for format only.** Base HiMed scored 46.0% on the MMMLU Hindi dev set (gate 53.4–73.4%),
  but its format there matches the 388 (1.0% unparseable, 99.3% with `## Response`, 0.3% cut off, median 380 chars).
  The Hindi set feeds only format rules, so it stays; Hindi dev accuracy is reported descriptively. The Hindi
  unparseable rule stays at ≤ 2 pp (base is 1.0%, so it is not noisy). `format_check compare` no longer blocks on the gate.
- **Self-replay dropped; only `noreplay` is trained.** Base HiMed's greedy answers to the 5,200 open-ended prompts:
  kept 842 (3,879 cut off at 1,024 tokens, 479 loops), vs 3,904 / 4,058 needed for the 20% share. Kept answers have a
  median of 1,849 chars (p90 2,071), about as long as attempt 1's replay targets, so they would not remove the cause.
  Base HiMed itself rambles and loops on open-ended prompts. `sft_train{,_full}_selfreplay.jsonl` are not written
  (`b8_selfreplay_data_card.md`). The format check is run on `noreplay` only; it is chosen only if it passes every rule.

## Then
1. Train the chosen variant at 100% (`sft_train_full_<variant>.jsonl`, run name `term_sft_100_<variant>`).
2. Scored checkpoint = the 100% run's checkpoint at the chosen 95% run's `best.epoch_fraction` (runbook section 4 rule).
3. **Ask the user for go**, then run the two B7 commands from runbook section 4 with that `HIMED_ADAPTER`.
4. Score with the same method as `b5_b6_b7_report.md` (`first_letter`, paired on the 388; English paired on 388).
   Add "Attempt 2" to that report: guards, primary result, recovered share R = Δ / 20.1 (google) and / 21.4 (gemini),
   the format-check table for both variants (no-replay is reported as a comparison even if not chosen), and the
   descriptive items from design B7 (21 terminology-flip items; items with vs without a listed term) **only if guards pass**.

## Constraints
- PACE: everything (HF cache, outputs, logs, tmp) under `/home/hice1/gchiu6/scratch`; NVIDIA GPUs only (H100/H200/A100/
  L40S/RTX PRO 6000; never mi210, v100, rtx_6000). Follow the existing scripts' env setup (`scripts/phase_b_train.sh`).
- The user runs PACE jobs themselves. Give them exact `sbatch` commands, smoke-test first (`--smoke` / `--limit`).
- Ask before `git push`. Commit with the repo's configured identity.
- No Gemini calls are needed. If any become needed, the global cap is `GEMINI_BUDGET_USD=8.22` (spent $4.62).
- Tests for new code (pytest, `tests/test_term_sft_*.py` style). Known pre-existing failures: four modules need `wordfreq`,
  `test_gemini.py` (live API), two tests in `test_score_mcq.py`.
- Local Python with scipy/pandas: the repo's `venv` (`PYTHONPATH=.` when running scripts from the worktree).

## GPU estimate
Generation ~1–3 h batched; two 95% trainings ~2.5 h each (parallel; no-replay is shorter); format check ~1 h per model
(3 models); one 100% training ~2.5 h; two scoring jobs ~1 h each.
