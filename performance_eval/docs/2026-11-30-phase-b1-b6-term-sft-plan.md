# Phase B1–B6 Term-Pair SFT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the independent term list (B1–B3), the step-0(b) glossed items (B5), the SFT data (B4) and the LoRA
training job (B6), and get the B5 run and both training runs submitted to PACE while B0 is still queued.

**Architecture:** Gemini stages (term extraction, Hindi variants, usage sentences) run on the laptop, as B0.2 did,
under per-stage spending caps inside the global $8.22 cap; each writes a committed JSONL/CSV under
`performance_eval/data/phase_b/` and resumes by key. PACE only runs GPU jobs: the B5 glossed run (existing runner,
`--item-overrides`) and LoRA training (new script, HF `Trainer` + `peft`). A new `models/himed_lora` module lets
the unchanged runner score an adapter later.

**Tech Stack:** Python 3, `google-genai` via `models/gemini_flash.py`, `datasets`, `pypdf` (NCERT text layer),
`transformers` 4.5x + `peft` (PACE), SLURM.

**Spec:** `performance_eval/docs/2026-11-30-phase-b-term-pair-sft-design.md` (B1–B6; B7 is only prepared here).

## Global Constraints

- Order change (user, 2026-11-30): B1–B6 are built **before** the B0 verdict to save queue time. The design rule
  "stop if B0.2 is null" now applies to **scoring on the 388** (B7), not to building. No tuned model is scored on
  the 388 items until the B0 report exists and the user says go.
- Gemini: `gemini-3.8-flash`, temperature 0, thinking LOW (`models/gemini_flash.get_answer`); every call counts
  toward `performance_eval/outputs/gemini_total_usage.json`; run with `GEMINI_BUDGET_USD=8.22`. Spent before this
  plan: $2.70 → $5.52 left. Stage caps (spend measured from the stage's start): **B1 $1.20, B2 $0.70, B4 $2.80**,
  reserve $0.82. Each stage prints a projected cost from its first batch and stops at its cap.
- MILU is never an input to B1–B4 (except the B4 decontamination filter and the descriptive coverage report).
- Items: the 388 = `--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv`.
- PACE: every cache/log/output under `/home/hice1/gchiu6/scratch`; NVIDIA GPUs only; scripts `cd "$SLURM_SUBMIT_DIR"`
  and `source .venv/bin/activate` like `scripts/phase_b0_probe.sh`.
- HiMed chat template + default Hindi system message from `models/himed.py` (`_format_for_himed`) for every
  training example; loss on assistant tokens only.
- A and B answers use `## Thinking\n<1–2 Hindi sentences>\n\n## Response\n<answer>`.
- No MCQ-format examples anywhere in training data.
- Seeds: 42 everywhere (sampling, splits, training).
- Commits: default repo identity; push only after the user says so.

## Review Focus

1. Gemini returns JSON whose keys differ from the sent terms by case/whitespace/quotes → variants silently lost.
   Keys are matched after `normalize_en`; terms still missing are retried once, then listed in the stage report (Task 2 test).
2. A short or everyday variant (`रूप`, `के लिए`, 1–2 letters) from **either** source would gloss/teach noise → the
   B3 filters apply to Gemini variants too, not only CSTT (Task 3 test).
3. Overlapping matches in B5 glossing (`विपथन` inside `मानसिक विपथन`; a word already followed by `(English)`) →
   longest match wins, no double gloss, existing parentheticals kept; every item passes `validate_gloss` (Task 4 test).
4. A training example longer than `max_len` would lose all its assistant tokens → zero-label example. Such examples
   are dropped and counted, never truncated into the answer (Task 6 test).
5. A Gemini stage interrupted by the cap or a crash → re-running skips finished batches and never bills them twice
   (resume test in Task 1, reused by Tasks 2 and 5).

---

### Task 1: Gemini JSON helper + B1 English term list

**Files:**
- Create: `performance_eval/term_sft/__init__.py`, `performance_eval/term_sft/gemini_json.py`,
  `performance_eval/term_sft/english_terms.py`
- Test: `tests/test_term_sft_gemini_json.py`, `tests/test_term_sft_english_terms.py`
- Output (committed): `performance_eval/data/phase_b/english_terms.csv`,
  `performance_eval/data/phase_b/ncert_en_chapters.csv` (chapter URL, class, title, kept), raw extraction JSONL
  under `performance_eval/data/phase_b/raw/`; report `performance_eval/analysis_outputs/phase_b/b1_term_list.md`

**Interfaces:**
- Produces:
  - `parse_json(text: str) -> dict | list | None` (strips ``` fences)
  - `class StageBudget(cap_usd: float)`: `.check()` raises `gemini_flash.BudgetExceeded` once
    `gemini_flash.total_cost() - start >= cap`; `.spent() -> float`
  - `run_batches(batches: list[tuple[str, str]], call_fn, out_path: Path, budget: StageBudget, parse=parse_json) -> None`
    — `batches` = (batch_key, prompt); appends `{"key", "data"}` per batch to JSONL; skips keys already present;
    one retry on parse failure, then writes `data: null`; prints projected stage cost after the first billed batch
    (`spent × n_batches`).
  - `normalize_en(term: str) -> str` (lowercase, strip quotes/punctuation at ends, collapse spaces, simple plural
    `-s`/`-es`/`-ies` → singular unless the word ends in `ss`/`us`/`is`)
  - `english_terms.csv` columns: `en,sources,medmcqa_df` (`sources` = `|`-joined subset of `ncert_en|medmcqa`)

- [ ] **Step 1: Failing tests**
  - `test_parse_json_strips_fences`: ```` ```json\n{"a": 1}\n``` ```` → `{"a": 1}`; `"nope"` → `None`.
  - `test_run_batches_resumes_without_rebilling`: fake `call_fn` counts calls; run 3 batches, then re-run → call count stays 3.
  - `test_run_batches_retries_once_then_null`: `call_fn` always returns `"x"` → 2 calls, record `data is None`.
  - `test_stage_budget_stops`: monkeypatch `total_cost` to 0.0 then 1.3; `StageBudget(1.2).check()` raises on the second.
  - `test_normalize_en`: `"Platelets"`→`"platelet"`, `"diabetes"`→`"diabetes"`, `"virus"`→`"virus"`,
    `"arteries"`→`"artery"`, `" 'Osteoporosis' "`→`"osteoporosis"`.
  - `test_medmcqa_doc_freq_whole_word`: `doc_freq(["cyst"], ["a cyst here", "cystic", "Cyst."])` → `{"cyst": 2}`.
- [ ] **Step 2:** `pytest tests/test_term_sft_gemini_json.py tests/test_term_sft_english_terms.py -v` → FAIL (import errors).
- [ ] **Step 3: Implement `gemini_json.py`** per Interfaces (calls `models.gemini_flash.get_answer(prompt)`).
- [ ] **Step 4: Implement `english_terms.py`** with subcommands:
  - `ncert`: probe chapter PDFs `https://ncert.nic.in/textbook/pdf/{prefix}{NN}.pdf` for prefixes
    `fecu1` (6), `gesc1` (7), `hesc1` (8), `iesc1` (9), `jesc1` (10), `kebo1` (11 bio), `lebo1` (12 bio), NN=01..25,
    stop a prefix at the first 404 (if a class-6/7/8 prefix returns nothing, log it and continue). Text via `pypdf`
    (cache PDFs under the scratchpad, not the repo). Chunks of ~4,000 words.
  - `medmcqa`: seeded (42) sample of 2,000 `openlifescienceai/medmcqa` **train** questions, `question` + 4 options,
    50 per batch.
  - Extraction prompt (both sources): "List the medical, biological, anatomical, disease, nutrition and health
    terms (and physics-of-light/radiation terms used in medicine) in the text below. Single concepts only (1–4
    words), no people, places, numbers or generic words (e.g. 'body', 'cell' is fine, 'process' is not). Return a
    JSON list of strings." Run both through `run_batches` under one `StageBudget(1.20)`; the `ncert` command prints
    the projection and **stops before calling** if `chars/4 × $0.75/M + est. output` > $0.70 (then drop classes 6–8 first).
  - `build`: normalize + dedupe; `doc_freq` over the **full** MedMCQA train split (question + options, whole-word,
    lowercase); keep all NCERT terms + MedMCQA terms by `medmcqa_df` descending until the list has **3,000**
    unique terms (budget-driven, lower end of the design's 3,000–6,000).
  - `report`: counts per source/overlap; descriptive coverage = how many of the 21 Phase A terminology items' English
    translations (`performance_eval/data/milu_en/translations_gemini.jsonl`) and of the 388 contain a listed term
    (whole-word). Written **after** the list is frozen; no filtering.
- [ ] **Step 5:** tests PASS.
- [ ] **Step 6: Run** `GEMINI_BUDGET_USD=8.22 python -m performance_eval.term_sft.english_terms ncert|medmcqa|build|report`.
  Expected: `english_terms.csv` with 3,000 rows; stage spend ≤ $1.20.
- [ ] **Step 7: Commit** `feat(performance_eval): B1 English term list from NCERT-en and MedMCQA`.

### Task 2: B2 Hindi variants

**Files:** Create `performance_eval/term_sft/hindi_variants.py`; Test `tests/test_term_sft_hindi_variants.py`;
Output `performance_eval/data/phase_b/hindi_variants.jsonl` (`{"en", "variants": [...]}`), report
`performance_eval/analysis_outputs/phase_b/b2_variants.md`.

**Interfaces:**
- Consumes: `run_batches`, `StageBudget`, `normalize_en` (Task 1); `term_probe.load_terms`, `cstt_glossary.hi_letters`.
- Produces: `VARIANT_PROMPT` (design B2 prompt, **verbatim**), `build_variant_prompt(terms: list[str]) -> str`,
  `collect_variants(raw_records, terms) -> tuple[dict[str, list[str]], list[str]]` (variants by normalized term, missing terms).

- [ ] **Step 1: Failing tests**
  - `test_prompt_verbatim`: `VARIANT_PROMPT` contains `"Prefer the formal (shuddh/Sanskritized) Hindi term;"` and
    `build_variant_prompt(["a","b"])` ends with `"a\nb\n\nReturn only the JSON object."`.
  - `test_collect_matches_keys_loosely`: raw `{"Osteoporosis ": ["अस्थिसुषिरता"]}` for term `"osteoporosis"` → found, missing `[]`.
  - `test_collect_reports_missing`: term `"rickets"` absent → in missing.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement** batches of 25; `check24` subcommand: the 24 `group == error` rows of
  `performance_eval/data/phase_b/term_probe_terms.csv` (English = first `accepted` entry), one batch of 24 → hit if
  any variant `hi_letters`-equals `term_hi`. **Gate: ≥ 15/24, else stop and report.** `run`: all 3,000 terms,
  `StageBudget(0.70)` (check24 spend included), one retry batch for missing terms.
- [ ] **Step 4:** tests PASS; run `check24` (expect ≈17/24), then `run`. Report: gate score, terms with 0 variants, spend.
- [ ] **Step 5: Commit** `feat(performance_eval): B2 Gemini formal Hindi variants (check24 x/24)`.

### Task 3: B3 merge with CSTT

**Files:** Create `performance_eval/term_sft/merge_terms.py`; Test `tests/test_term_sft_merge_terms.py`;
Output `performance_eval/data/phase_b/term_list.jsonl`; report `performance_eval/analysis_outputs/phase_b/b3_term_list_card.md`.

**Interfaces:**
- Consumes: `hindi_variants.jsonl`, `english_terms.csv`, `cstt_glossary.jsonl`, `cstt_glossary.hi_letters`.
- Produces: `term_list.jsonl` records
  `{"en": str, "en_synonyms": [str], "variants": [{"hi": str, "sources": ["gemini"|"cstt"]}], "kind": "b1"|"cstt_sample", "split": "train"|"val"}`;
  `keep_variant(hi: str) -> bool`; `STOPLIST: set[str]`.

- [ ] **Step 1: Failing tests**
  - `test_keep_variant`: `"रूप"`, `"के लिए"`, `"अम"` → False; `"अस्थिसुषिरता"` → True.
  - `test_filters_apply_to_gemini_too` (Review Focus 2).
  - `test_cstt_ocr_flag_dropped_unless_gemini_agrees`: CSTT variant with `tess_agree: false` kept only if Gemini
    produced the same `hi_letters`.
  - `test_merge_joins_by_synonym`: CSTT `en="thrombocyte", en_synonyms=["platelet"]` merges into B1 `"platelet"`; sources union.
  - `test_cstt_sample_size_and_kind`: random CSTT sample ≤ number of B1 terms, `kind == "cstt_sample"`, seeded (same twice).
  - `test_val_split_by_term`: 5% of `b1` terms `split == "val"` (seed 42); `cstt_sample` all train.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** tests PASS; run `python -m performance_eval.term_sft.merge_terms`.
  Card: term/variant counts by source, the Gemini–CSTT agreement share (design B3 quality estimate), val size.
- [ ] **Step 5: Commit** `feat(performance_eval): B3 merged term list (Gemini + CSTT)`.

### Task 4: B5 glossed items from the term list (first PACE job)

**Files:** Create `performance_eval/term_sft/gloss_from_list.py`; Test `tests/test_term_sft_gloss_from_list.py`;
Output `performance_eval/data/phase_b/glossed_items_list.jsonl` (same schema as `glossed_items_gemini.jsonl`).

**Interfaces:**
- Consumes: `term_list.jsonl` (`kind == "b1"` only — the independent list, not the random CSTT sample),
  `cstt_glossary.find_terms`, `gloss_items.validate_gloss`, `gloss_items._test_items`.
- Produces: `gloss_text(text: str, index: list[tuple[str, str]]) -> tuple[str, int]` where `index` = (hi variant, English), sorted longest-first.

- [ ] **Step 1: Failing tests** (Review Focus 3)
  - `test_gloss_inserts_after_suffix`: `"अस्थिसुषिरता से"` → `"अस्थिसुषिरता (osteoporosis) से"`, n=1.
  - `test_longest_match_wins`: index has `मानसिक विपथन`→A and `विपथन`→B → only `(A)` inserted.
  - `test_existing_gloss_not_doubled`: `"हृदय (heart)"` unchanged, n=0.
  - `test_every_output_validates`: on 3 sample items, `validate_gloss(item, glossed) == (True, n)`.
- [ ] **Step 2:** FAIL. **Step 3:** implement (English shown = the entry's `en`; if a variant maps to several
  English terms, use the `b1` entry with the highest `medmcqa_df`, ties alphabetical). **Step 4:** PASS; run
  `python -m performance_eval.term_sft.gloss_from_list --out performance_eval/data/phase_b/glossed_items_list.jsonl $EX`.
  Expected: 388 records, all `gloss_ok`; print glosses/item and items with 0 glosses.
- [ ] **Step 5: Commit** `data(performance_eval): B5 glossed items from the independent term list`.
- [ ] **Step 6:** add the `c0_gloss_list` command to the runbook (Task 6) and, with the user's OK, push so the user can submit:
  `sbatch scripts/performance_milu_run.sh himed c0_gloss_list --item-overrides performance_eval/data/phase_b/glossed_items_list.jsonl $EX`.

### Task 5: B4 training data

**Files:** Create `performance_eval/term_sft/build_sft.py`; Test `tests/test_term_sft_build_sft.py`;
Output `performance_eval/data/phase_b/sft_train.jsonl`, `sft_val.jsonl`, `sft_train_full.jsonl` (train+val terms,
for the 100% run), raw usage sentences `performance_eval/data/phase_b/raw/usage_sentences.jsonl`, data card
`performance_eval/analysis_outputs/phase_b/b4_sft_data_card.md`.

**Interfaces:**
- Consumes: `term_list.jsonl`; `run_batches`, `StageBudget`; HiMed corpus `FreedomIntelligence/HiMed`
  `data/HiMed-West_Corpus.json` (fields `prompt`, `Complex_CoT`, `Response`; Apache-2.0); the 388 items via `gloss_items._test_items`.
- Produces: records `{"id", "kind": "pair"|"usage"|"replay", "en", "split", "user": str, "assistant": str}`;
  `pair_examples(entry, rng) -> list[dict]`, `usage_examples(entry, sentences) -> list[dict]`,
  `replay_example(rec) -> dict` (`assistant = "## Thinking\n{Complex_CoT}\n\n## Response\n{Response}"`),
  `ngram_overlap(text: str, test_ngrams: set) -> bool` (8-word spans, whitespace tokens after `clean_hi`).

- [ ] **Step 1: Failing tests**
  - `test_pair_both_directions_and_shape`: one entry, 2 variants → hi→en examples per variant + one en→hi example
    listing all variants; every assistant matches `^## Thinking\n.+\n\n## Response\n.+`.
  - `test_usage_example_has_paren_then_bare`: assistant Response contains `"<hi> (<en>)"` in sentence 1 and bare `<hi>` in sentence 2.
  - `test_no_mcq_format`: no assistant/user contains `"A)"`/`"(A)"`/`"विकल्प"` option layouts.
  - `test_decontam_drops_8gram`: example sharing an 8-word span with a test item is dropped and counted.
  - `test_mixture`: with fixed pools, output shares are 40/40/20 ± 1 pp (A down-sampled to B's count; replay = ¼ of A+B).
  - `test_val_terms_absent_from_train`: no `en` with `split == "val"` appears in `sft_train.jsonl`.
- [ ] **Step 2:** FAIL. **Step 3:** implement.
  - Pair templates (≥ 3 per direction), e.g. `‘{hi}’ का अंग्रेज़ी चिकित्सा शब्द क्या है?`,
    `चिकित्सा शब्द ‘{hi}’ को अंग्रेज़ी में क्या कहते हैं?`, `‘{en}’ के लिए हिंदी पारिभाषिक शब्द क्या है?`.
    Thinking: `‘{hi}’ एक औपचारिक हिंदी चिकित्सा शब्द है; अंग्रेज़ी में इसे {en} कहते हैं।`
  - Usage sentences: Gemini, 20 terms per batch, `b1` terms only (cstt_sample gets pairs only), first variant per
    term: "For each Hindi medical term (English in brackets), write exactly 2 short, factually correct Hindi
    sentences explaining what it is. Sentence 1 uses the term followed by the English in parentheses; sentence 2
    uses the term without English. Return JSON {"<English>": ["s1", "s2"]}." `StageBudget(2.80)`; if the projection
    from batch 1 exceeds the cap, process terms in `medmcqa_df`/NCERT order and stop at the cap (report how many got sentences).
    Usage user prompt: `{hi} क्या है?`; Thinking: `‘{hi}’ ({en}) …` one sentence.
  - Replay: seeded sample from HiMed-West_Corpus, examples ≤ 1,024 tokens after templating (Review Focus 4 at build time).
  - Decontam all three kinds against the 388 items (question + options).
- [ ] **Step 4:** PASS; run `GEMINI_BUDGET_USD=8.22 python -m performance_eval.term_sft.build_sft`. Card: counts per
  kind/split, dropped by decontam, terms with sentences, Gemini spend, running total.
- [ ] **Step 5: Commit** `data(performance_eval): B4 term SFT data (pairs + usage + HiMed replay)`.

### Task 6: B6 LoRA training job, adapter loader, runbook

**Files:** Create `performance_eval/term_sft/train_lora.py`, `models/himed_lora.py`, `scripts/phase_b_train.sh`,
`performance_eval/docs/phase_b_pace_runbook.md`; Modify `scripts/performance_milu_run.sh` (accept model
`himed_lora`), `requirements.txt` (`peft>=0.13`, `pypdf>=4`); Test `tests/test_term_sft_train_lora.py`.

**Interfaces:**
- Consumes: `sft_*.jsonl` (Task 5), `term_list.jsonl` val terms, `models.himed._format_for_himed`,
  `term_probe.build_probe_prompt`, `term_probe.score_response`.
- Produces:
  - `encode_example(ex: dict, tokenizer, max_len: int) -> dict | None` → `input_ids`, `labels` (−100 except the
    assistant answer + end-of-turn token); `None` if the full assistant part does not fit.
  - CLI `python -m performance_eval.term_sft.train_lora --train F --val F --out DIR [--eval-recall-only]`.
  - `models/himed_lora.get_answer(prompt, gen_kwargs=None, system_prompt=None)` = `himed.get_answer` with
    `PeftModel.from_pretrained(base, os.environ["HIMED_ADAPTER"])`; raises if `HIMED_ADAPTER` is unset.
    `MODEL_ID` includes the adapter path so the run config records it.

- [ ] **Step 1: Failing tests** (tokenizer: a tiny local Llama-3-style tokenizer fixture, or skip if the HiMed tokenizer
  is not cached — mark `@pytest.mark.skipif`)
  - `test_labels_cover_exactly_assistant`: decode of label tokens ≠ −100 == assistant text + `<|eot_id|>`.
  - `test_too_long_returns_none` (Review Focus 4).
  - `test_himed_lora_requires_adapter_env`: without `HIMED_ADAPTER`, `get_answer` raises `RuntimeError`.
- [ ] **Step 2:** FAIL. **Step 3: Implement** `train_lora.py`: LoRA r=16, alpha=32, dropout 0.05, targets
  `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`; lr 2e-4 cosine, warmup 3%, 2 epochs, effective batch
  16, max_len 1024, bf16, gradient checkpointing, seed 42; `eval_strategy`/`save_strategy` every half epoch
  (`steps`), val loss logged. After training: **val term recall** for the base model (step 0) and each saved
  checkpoint — greedy, `build_probe_prompt(first variant)`, `score_response` vs `[en] + en_synonyms`,
  `max_new_tokens 512` → `recall.csv` + `selection.json` (best = highest recall, tie → lower val loss).
  **Selection rule for the 100% model (Claude's call, replaces sequential retrain to save queue time):** the 95%
  and 100% runs use identical settings and save at the same half-epoch fractions; the scored 100% model is the
  100% run's checkpoint at the fraction `selection.json` names. Documented in the runbook and the eventual report.
- [ ] **Step 4:** `scripts/phase_b_train.sh <train_jsonl> <run_name> [--val F]`: `#SBATCH --time=08:00:00`,
  `--mem=64G`, `--gres=gpu:h100:1` (comment: override on the command line with `--gres=gpu:a100:1` or `l40s`; never
  mi210/v100), all caches under scratch, output `$SCRATCH/performance_eval_outputs/phase_b/train/<run_name>/`,
  `pip show peft` check with a clear message. `--smoke` = 40 examples, 5 steps, recall on 5 terms.
- [ ] **Step 5: Runbook** `phase_b_pace_runbook.md`: pull branch; `pip install "peft>=0.13"` in PACE `.venv`;
  smoke; then submit together:
  ```bash
  sbatch scripts/performance_milu_run.sh himed c0_gloss_list --item-overrides performance_eval/data/phase_b/glossed_items_list.jsonl $EX
  sbatch scripts/phase_b_train.sh performance_eval/data/phase_b/sft_train.jsonl term_sft_95 --val performance_eval/data/phase_b/sft_val.jsonl
  sbatch scripts/phase_b_train.sh performance_eval/data/phase_b/sft_train_full.jsonl term_sft_100
  ```
  plus copy-back commands. The B7 scoring command (`HIMED_ADAPTER=… sbatch scripts/performance_milu_run.sh
  himed_lora c0_baseline $EX`, and `c0_en_google` for the guard) is listed under a **"Do not run until the B0
  report exists and the user says go"** heading.
- [ ] **Step 6:** tests PASS; `bash -n scripts/phase_b_train.sh`; full `pytest -q` passes.
- [ ] **Step 7: Commit** `feat(performance_eval): B6 LoRA training job, himed_lora adapter loader, PACE runbook`.

### Task 7: Hand-off

- [ ] Update the design doc status line (B1–B6 built; order change noted) and the SDD ledger.
- [ ] Ask the user to OK the push; after push, give the three `sbatch` lines (smoke first).
