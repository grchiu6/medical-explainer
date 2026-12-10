# Phase B attempt 3 (MCQ self-replay) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the data, selection rule, PACE scripts, runbook and verdict tooling for attempt 3: base HiMed's own MCQ answers as replay, two variants (`mcqall`, `mcqcorrect`), chosen on dev sets only.

**Architecture:** A new module `term_sft/mcq_replay.py` (prompts → GPU generation → build) mirrors `selfreplay.py` and reuses
`gen.py`, `selfreplay.reject_reason`, `build_sft` n-gram helpers and `format_check._item`. `format_check.py` gains the
attempt-3 labels and the accuracy-based choice rule. A small `attempt3_report.py` fixes the 388 verdict in code before
any scoring. Training, checkpoint picking and 388 scoring reuse the existing scripts unchanged.

**Tech Stack:** Python 3, pytest, HF `datasets`/`huggingface_hub`, transformers + peft (GPU side, unchanged), SLURM on PACE.

**Spec:** `performance_eval/docs/2026-12-10-phase-b-attempt3-mcq-replay-design.md`

## Global Constraints

- Worktree `.worktrees/step1`, branch `perf/step1-diagnostic`. Run Python as `PYTHONPATH=. ../../venv/bin/python`.
- Nothing touches the 388 items except decontamination, until the user says go (runbook step 7).
- Seed 42 everywhere; replay share 20% (`build_sft.REPLAY_SHARE`), split 75% Hindi / 25% English.
- Generation: base HiMed-8B, greedy, 1,024 new tokens, default system prompt (`gen.load(None)`, `gen.generate_resumable`).
- Hindi prompts: MMMLU Hindi (`format_check.MMMLU`, same revision), every subject **except** `format_check.HI_SUBJECTS`.
- English prompts: MedMCQA `train`, 3,000 sampled with seed 42.
- Drop any prompt sharing an 8-gram with the 388 (Hindi + `data/milu_en/translations_google.jsonl`) or either dev set.
- Rendered with `prompts.build_prompt` via `format_check._item(..., language)`.
- Well-formed = `selfreplay.reject_reason(rec) is None` and `first_letter` parses a letter. Correct = well-formed and letter == key.
- Choice: both checked with `format_check.check` vs base; among passers, higher Hindi dev accuracy; gap < 3 pp → `mcqall`; none pass → stop.
- 388 success: exact McNemar p < 0.025 and Δ > 0; guards English drop ≤ 3 pp, Hindi unparseable rise ≤ 2 pp, Hindi `## Thinking` drop ≤ 5 pp.
- PACE: every path under `/home/hice1/gchiu6/scratch`; NVIDIA GPUs only (H100 default). Ask before any push.

## Review Focus

- Template n-grams: rendered prompts share `build_prompt`'s instruction text, so decontamination must look at question + options only, or every prompt is dropped.
- Short items (< 8 tokens) have no 8-grams: a MedMCQA train question identical to a dev/test question would slip through, so add an exact normalized-question check.
- Option labels: `first_letter` must be scored with each item's own `n_options` and key, not a default `"A"` (the attempt-2 `summarize` default).
- Sharded generation: shards must be disjoint and together cover all prompts; build must read every shard and report prompts never generated.
- Pool too small: build must write no attempt-3 file when either language pool is short, and say which.

---

### Task 1: MCQ replay prompts (+ generation CLI and PACE script)

**Files:**
- Create: `performance_eval/term_sft/mcq_replay.py`
- Create: `scripts/phase_b_mcq_replay_gen.sh` (copy of `phase_b_selfreplay_gen.sh`, adapted)
- Test: `tests/test_term_sft_mcq_replay.py`

**Interfaces:**
- Consumes: `format_check._item`, `format_check.MMMLU`, `format_check.HI_SUBJECTS`, `format_check.DEV`, `build_sft.test_ngrams`, `build_sft.ngram_overlap`, `build_sft._tokens`, `data_milu._clean`, `gloss_items._test_items`, `gen.load`, `gen.generate_resumable`.
- Produces:
  - `PROMPTS_FILE = DATA / "mcq_replay_prompts.jsonl"`; `N_EN = 3000`; `HI_SHARE = 0.75`
  - `parse_qwo(qwo: str, n_options: int) -> tuple[str, dict[str, str]]` (inverse of `data_milu._format_qwo`)
  - `contamination() -> tuple[set, set]` = (8-grams, exact normalized question strings) from the 388 Hindi items, their Google English translations, and both dev sets
  - `is_contaminated(question: str, options: dict, grams: set, exact: set) -> bool`
  - `hi_prompts(rows: list[dict], grams: set, exact: set, rng) -> tuple[list[dict], Counter]` — ids `mmmlu_hi:{Subject}:{row['']}`
  - `en_prompts(rows: list[dict], grams: set, exact: set, n: int, rng) -> tuple[list[dict], Counter]` — ids `mmcqa_en:{id}`, dedup on normalized question
  - `shard(records: list, k: int, n: int) -> list` = `records[k::n]`
  - Prompt record = `format_check._item` output (`id, language, question_with_options, answer_letter, n_options, raw_prompt, user`).

- [ ] **Step 1: Write failing tests** in `tests/test_term_sft_mcq_replay.py`:
  - `test_parse_qwo_roundtrip`: `parse_qwo(_format_qwo(q, opts), 4) == (q, opts)`, including a question with an internal newline.
  - `test_is_contaminated_ignores_template`: grams built from one item's question; a different item whose rendered `user` contains the full `build_prompt` instruction text is **not** contaminated; the item sharing an 8-word span in an option **is**.
  - `test_is_contaminated_exact_short_question`: question `"Drug of choice for X"` (< 8 tokens) in `exact` → True; with different casing/whitespace → True.
  - `test_hi_prompts_excludes_dev_subjects_and_bad_rows`: rows with Subject in `HI_SUBJECTS`, Answer `"E"`, empty option, and an 8-gram hit are dropped with reasons `dev_subject`, `bad_row`, `bad_row`, `decontam`; kept rows have `language == "hi"`, `answer_letter` from the row, and an id prefixed `mmmlu_hi:`; same rng seed → same order.
  - `test_en_prompts_samples_n_and_dedups`: 10 valid rows incl. two with the same question, `n=5` → 5 records, ids prefixed `mmcqa_en:`, `answer_letter == "ABCD"[cop]`, no duplicate question; reasons counted.
  - `test_shard_disjoint_and_complete`: for `n=2,3`, union of `shard(r, k, n)` over k == r and pairwise disjoint.
- [ ] **Step 2: Run** `PYTHONPATH=. ../../venv/bin/python -m pytest tests/test_term_sft_mcq_replay.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement** the functions above. Normalization for `exact` = `" ".join(_tokens(question))`. `contamination()` reads the 388 via `_test_items([excluded_items.csv, bad_translation_items.csv], None)`, the translations JSONL (`question`, `options`), and the dev sets through `parse_qwo(r["question_with_options"], r["n_options"])`. CLI subcommands:
  - `prompts [--out]` (laptop; HF + MILU): Hindi from the pinned MMMLU CSV, English from `load_dataset("openlifescienceai/medmcqa", split="train")`, Hindi first then English, written to `PROMPTS_FILE`; prints kept counts and drop reasons per language.
  - `generate --lang {hi,en} --out PATH [--shard K --num-shards N] [--limit M] [--batch-size 32]`: prompts of that language in file order → `shard` → `[:limit]` → `gen.generate_resumable(records, out, *gen.load(None), batch_size)`.
- [ ] **Step 4: Write `scripts/phase_b_mcq_replay_gen.sh`**: usage `sbatch scripts/phase_b_mcq_replay_gen.sh [--smoke] {hi|en} [K N]`; output dir `$SCRATCH/performance_eval_outputs/phase_b/mcq_replay/`, file `gens_<lang>.jsonl` or `gens_<lang>_<K>of<N>.jsonl`, smoke = `--limit 16` and `smoke_` prefix; `--time=06:00:00`; same env exports, venv check and prompts-file check as the self-replay script; end-of-job summary prints rows, hit-limit count, `## Response` count. `bash -n` it.
- [ ] **Step 5: Run tests** → PASS. Then run `prompts` locally; expect ≈13,070 Hindi minus a few decontam drops, exactly 3,000 English.
- [ ] **Step 6: Commit** module, test, script, and `performance_eval/data/phase_b/mcq_replay_prompts.jsonl`:
  `feat(term_sft): attempt-3 MCQ replay prompts (MMMLU-hi non-dev subjects + MedMCQA train) and generation job`

### Task 2: Build the two variants' training files and the data card

**Files:**
- Modify: `performance_eval/term_sft/mcq_replay.py` (add `build`)
- Test: `tests/test_term_sft_mcq_replay.py`

**Interfaces:**
- Consumes: `selfreplay.reject_reason`, `selfreplay.self_replay_example`, `score.score_rows`, `build_sft._in_mix`, `build_sft.REPLAY_SHARE`, `build_sft.SEED`.
- Produces:
  - `parsed_letter(rec: dict) -> str | None` (`first_letter` with the record's own `n_options` and `answer_letter`)
  - `classify(rec: dict, grams: set) -> tuple[str | None, bool]` = (drop reason or None, correct). Reasons: `reject_reason`'s, then `no_letter`, then `decontam` (generated text vs the 388 grams).
  - `mcq_example(rec: dict, correct: bool) -> dict` = `self_replay_example(rec)` with `kind="replay_mcq"`, plus `language`, `correct`, `answer_letter`
  - `mix_lang(terms: list, pools: dict[str, list], rng_seed: int = SEED) -> list` — n_replay = `round(n_terms * 0.2 / 0.8)`, n_hi = `round(n_replay * HI_SHARE)`, n_en = rest; `random.Random(seed).sample` from each pool; shuffle with `random.Random(seed)`; `ValueError("hi pool 812 < needed 2928")` naming the short language.
  - Files in `DATA`: `sft_train_mcqall.jsonl`, `sft_train_full_mcqall.jsonl`, `sft_train_mcqcorrect.jsonl`, `sft_train_full_mcqcorrect.jsonl`, `sft_replayonly_full_mcqcorrect.jsonl` (= the `replay_mcq` rows of `sft_train_full_mcqcorrect`, same order).
  - Card: `analysis_outputs/phase_b/b9_mcq_replay_data_card.md`.

- [ ] **Step 1: Write failing tests:**
  - `test_classify_reasons_and_correct`: well-formed with right letter → `(None, True)`; wrong letter → `(None, False)`; `hit_limit` → `("hit_token_limit", False)`; `## Response` with no letter → `("no_letter", False)`; 3-option item answering "D" is `no_letter` or wrong, never correct.
  - `test_mix_lang_counts`: 15,615 term rows (kind `pair_hi2en`) and pools of 5,000 hi / 2,000 en → 3,904 replay rows, 2,928 hi, 976 en; 16,232 terms → 3,044 hi, 1,014 en; deterministic across calls.
  - `test_mix_lang_short_pool_names_language`: en pool 500 → `ValueError` whose message contains `"en pool 500"`.
  - `test_build_writes_nothing_when_short(tmp_path, monkeypatch)`: `DATA` and card path monkeypatched to `tmp_path`, tiny pools → `SystemExit`, no `sft_*mcq*.jsonl` in `tmp_path`.
  - `test_replayonly_equals_full_correct_replay_rows`: from a small successful build in `tmp_path`, replay-only file == the `replay_mcq` rows of `sft_train_full_mcqcorrect.jsonl`; every row there has `correct is True`; `mcqall` files contain some `correct is False`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `build --gens PATH [PATH ...] [--prompts]`: read all gens (dict by id; error if an id appears twice with different text), walk prompts in file order, `not_generated` counted; pools per (language, variant); term rows = every `kind != "replay"` row of `sft_train.jsonl` / `sft_train_full.jsonl` (assert `_in_mix`). Build all four mixes first; on any `ValueError` print the card's yield section plus the error and `raise SystemExit(1)` before writing any file. Card: per language prompts / generated / well-formed / correct and drop reasons; median and p90 characters of well-formed answers vs base dev medians (hi 380, en 1,375; read from `outputs/phase_b/format_check/base_summary.json` if present, else say n/a); file table with total rows, hi replay, en replay, and share of replay rows that are correct.
- [ ] **Step 4: Run** all `tests/test_term_sft_*` → PASS.
- [ ] **Step 5: Commit** `feat(term_sft): attempt-3 build (mcqall / mcqcorrect mixes, replay-only control file, B9 data card)`

### Task 3: Format check — attempt-3 labels and choice rule

**Files:**
- Modify: `performance_eval/term_sft/format_check.py`
- Modify: `scripts/phase_b_format_check.sh` (accept `mcqall|mcqcorrect` labels)
- Test: `tests/test_term_sft_format_check.py`

**Interfaces:**
- Produces:
  - `ATTEMPT3 = ("mcqall", "mcqcorrect")`; `TIE_PP = 0.03`; `REPORT3 = Path("performance_eval/analysis_outputs/phase_b/b9_format_check.md")`
  - `choose_by_accuracy(results: dict[str, dict], cands: dict[str, dict]) -> str | None` — results = `check()` outputs, cands = summaries
  - `run --label` choices = `base, *VARIANTS, *ATTEMPT3`; `compare --attempt {2,3}` (default 2; 3 → variants `ATTEMPT3`, rule `choose_by_accuracy`, report `REPORT3`, title "B9 format check (Phase B attempt 3; no 388 items)").

- [ ] **Step 1: Write failing tests:**
  - `test_choose_by_accuracy`: none pass → None; only `mcqcorrect` passes → `mcqcorrect`; both pass, hi acc 0.50 vs 0.52 → `mcqall`; 0.50 vs 0.53 (exactly 9/300 apart, built as `159/300` vs `150/300`) → `mcqcorrect`; `mcqall` higher → `mcqall`.
  - `test_compare_attempt3_writes_b9(tmp_path)`: summaries for base/mcqall/mcqcorrect written as JSON, `main(["compare", "--attempt", "3", "--dir", tmp, "--report", tmp/"r.md"])` → report contains `Chosen variant: mcqall` and both variants' PASS/FAIL lines; attempt-2 default still reads `selfreplay`/`noreplay` only.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement**; keep attempt-2 output unchanged (`choose`, `VARIANTS`, `REPORT` untouched). Report line for attempt 3: "Rule: among passing variants, higher Hindi dev accuracy; gap < 3 pp → mcqall."
- [ ] **Step 4: Update the shell script's `case`** to `selfreplay|noreplay|mcqall|mcqcorrect)`; `bash -n`. Run tests → PASS.
- [ ] **Step 5: Commit** `feat(term_sft): attempt-3 format-check labels and accuracy-based choice (3 pp tie -> mcqall)`

### Task 4: Attempt-3 verdict on the 388 (fixed before scoring)

**Files:**
- Create: `performance_eval/term_sft/attempt3_report.py`
- Test: `tests/test_term_sft_attempt3_report.py`

**Interfaces:**
- Consumes: `analyze.score_raw_csv`, `analyze.compare_conditions`.
- Produces:
  - `ALPHA = 0.025`
  - `guards(base: dict, cand: dict) -> dict[str, tuple[bool, float]]` on summaries `{"acc_hi", "acc_en", "unparseable_hi", "thinking_hi"}`: `English drop <= 3 pp`, `Hindi unparseable rise <= 2 pp`, `Hindi thinking drop <= 5 pp` (inclusive, eps 1e-9)
  - `verdict(guard_res: dict, primary: dict) -> str` — primary = `compare_conditions` output; `"does not count: guards fail"` / `"success"` (p < ALPHA and Δ > 0) / `"no significant gain"`
  - CLI: `--base-hi --base-en --cand-hi --cand-en --chosen {mcqall,mcqcorrect} [--control-hi --control-en] --out`. Primary comparison: chosen vs base if `mcqall`; chosen vs control if `mcqcorrect` (`--control-hi` required, error otherwise), with chosen vs base and control vs base reported too. Errors if a run does not cover the same item ids as the base.

- [ ] **Step 1: Write failing tests:** `test_guards_boundaries` (exactly −3.0 / +2.0 / −5.0 pp pass, a hair beyond fails); `test_verdict` (guard fail beats a significant gain; p = 0.024 Δ>0 success; p = 0.03 no gain; p = 0.001 Δ<0 no gain); `test_cli_requires_control_for_mcqcorrect`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(term_sft): attempt-3 388 verdict (p < 0.025, guards, replay-only control)`

### Task 5: Runbook "Attempt 3" and status

**Files:**
- Modify: `performance_eval/docs/phase_b_pace_runbook.md` (append section)
- Modify: the design doc's Status line (link this plan)

- [ ] **Step 1: Append "# Attempt 3 (MCQ self-replay)"** with `S=/home/hice1/gchiu6/scratch/performance_eval_outputs/phase_b` and these steps, each with what to check:
  1. Smoke (together): `sbatch scripts/phase_b_mcq_replay_gen.sh --smoke hi` and `--smoke en`; check 16 rows each, most with `## Response`; `rm $S/mcq_replay/smoke_*`.
  2. Generation (3 jobs, together): `hi 0 2`, `hi 1 2`, `en`. Resumable by re-running the same command.
  3. Laptop: `scp` the three `gens_*.jsonl` to `performance_eval/data/phase_b/raw/`, `mcq_replay build --gens ...`, read the card; commit the five files + card; push only after asking; `git pull` on PACE.
  4. Training: `phase_b_train.sh --smoke $D/sft_train_mcqall.jsonl term_sft_95_mcqall --val $D/sft_val.jsonl`, check, `rm`, then both 95% runs together.
  5. Format check: `phase_b_format_check.sh mcqall $S/train/term_sft_95_mcqall` and `mcqcorrect ...` (base summary from attempt 2 is reused: same dev sets, same base); copy summaries; `format_check compare --attempt 3`. NONE → stop.
  6. Train the chosen variant at 100% (`sft_train_full_<v>.jsonl`, `term_sft_100_<v>`); if `mcqcorrect`, also `sft_replayonly_full_mcqcorrect.jsonl replay_only_100_mcqcorrect` in the same submit; `pick_checkpoint` for each against `term_sft_95_<v>/selection.json`.
  7. **DO NOT RUN until the user says go:** `himed_lora c0_baseline_attempt3` and `c0_en_google_attempt3` (section-4 flags); control: `c0_baseline_attempt3_control`, `c0_en_google_attempt3_control`.
  8. `attempt3_report` command with the raw CSV paths → `analysis_outputs/phase_b/b9_attempt3_report.md`.
- [ ] **Step 2: Run full test suite** `PYTHONPATH=. ../../venv/bin/python -m pytest tests/test_term_sft_*.py -q` → all pass.
- [ ] **Step 3: Commit** `docs(phase_b): attempt-3 runbook and plan link`. Ask the user before pushing.
