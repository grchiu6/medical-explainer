# Phase B0: Direction Pre-Checks — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Before building any term list, test whether term knowledge is HiMed's bottleneck: (B0.1) can HiMed translate the formal Hindi terms behind its errors vs. comparable terms it handles, and (B0.2) does glossing formal terms inline (`अस्थिसुषिरता (osteoporosis)`) raise its accuracy on the 388 items?

**Architecture:** A small `term_probe` module asks HiMed for the English word of 48 pre-registered Hindi terms (GPU, PACE) and scores the `## Response` part against accepted answers written in advance. A `gloss_items` module has Gemini insert English glosses into all 388 items (laptop), validated so that removing the glosses returns the original text exactly. `run.py` gains `--item-overrides` so the glossed items run through the unchanged baseline pipeline. `b0_report` scores both and applies the fixed bar.

**Tech Stack:** Python, existing `performance_eval` (run / analyze / score), `models/himed.py`, `models/gemini_flash.py`, scipy (Fisher), PACE Slurm.

**Spec:** `performance_eval/docs/2026-11-30-phase-b-term-pair-sft-design.md`, section **B0** (also Constraints, Budget). This plan covers B0 only; B1–B7 get their own plan after B0's result.

## Global Constraints

- Items: the same 388 — `--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv`.
- Gemini cap: `GEMINI_BUDGET_USD=8.22` on every Gemini command (running total in `performance_eval/outputs/gemini_total_usage.json`, now $2.38).
- PACE: all outputs/caches under `/home/hice1/gchiu6/scratch`; NVIDIA GPUs only. Commit as `grchiu6@gmail.com` (repo default). Ask the user before pushing.
- HiMed: default Hindi system message and chat template (`models/himed.py`), greedy decoding.
- The existing `c0_baseline` prompt text must stay byte-identical; existing tests stay green.
- B0 uses terms from the test items as a diagnostic; every report says so.
- Fixed bar (B0.2): significant (exact McNemar, two-sided, α = 0.05) and Δ > 0 = support; accuracy ≥ 70% = strong support; otherwise "stop and discuss before building the term list".
- Local data paths (main checkout, untracked): `../../performance_eval/outputs/milu_hi_med/himed_c0_baseline_scored.csv`, `../../performance_eval/outputs/milu_en_med/himed_c0_en_google_scored.csv`.

## Review Focus

1. Gemini "helpfully" fixes a spelling or drops a word while glossing → the item must fail validation, not silently change the test.
2. An original MILU item already contains a Latin parenthetical (e.g. `विटामिन (Vitamin) C`) → validation still passes when only new glosses were added.
3. HiMed's probe answer is cut off inside `## Thinking` (no `## Response`) → scored incorrect, no crash.
4. An accepted answer occurring inside a longer word (`cyst` in `cystitis`) → not a match.
5. The gloss run stops midway (budget cap, network) → the JSONL holds only complete records; re-running resumes; `run.py` refuses an overrides file that is missing items, with a clear message.

---

### Task 1: Probe scoring and prompt (`term_probe` core)

**Files:**
- Create: `performance_eval/term_probe.py`
- Test: `tests/test_term_probe.py`

**Interfaces:**
- Produces:
  - `PROBE_TEMPLATE = "‘{term}’ का अंग्रेज़ी चिकित्सा शब्द क्या है?"` (spec B0.1, verbatim)
  - `load_terms(path: Path) -> list[dict]` — rows `{"group": "error"|"comparison", "term_hi": str, "item_id": str, "accepted": list[str]}`; CSV columns `group,term_hi,item_id,accepted` with `accepted` pipe-separated. Raises `ValueError` unless exactly 24 rows per group, no duplicate `term_hi`, every `accepted` non-empty.
  - `build_probe_prompt(term_hi: str) -> str`
  - `score_response(raw: str, accepted: list[str]) -> bool`

- [ ] **Step 1: Write the failing tests**

```python
def test_score_uses_response_part_only():
    raw = "## Thinking\nशायद osteoporosis…\n## Response\nosteomalacia"
    assert score_response(raw, ["osteoporosis"]) is False

def test_score_accepts_synonym_case_and_devanagari():
    assert score_response("## Thinking\nx\n## Response\nCystic sac.", ["cyst", "cystic sac"]) is True
    assert score_response("## Thinking\nx\n## Response\nऑस्टियोपोरोसिस", ["osteoporosis", "ऑस्टियोपोरोसिस"]) is True

def test_score_rejects_match_inside_longer_word():
    assert score_response("## Thinking\nx\n## Response\ncystitis", ["cyst"]) is False

def test_score_truncated_thinking_is_incorrect():
    assert score_response("## Thinking\nosteoporosis की ओर…", ["osteoporosis"]) is False

def test_build_probe_prompt():
    assert build_probe_prompt("अस्थिसुषिरता") == "‘अस्थिसुषिरता’ का अंग्रेज़ी चिकित्सा शब्द क्या है?"

def test_load_terms_requires_24_per_group(tmp_path): ...  # 23 error rows -> ValueError
def test_load_terms_rejects_duplicate_term(tmp_path): ...
def test_load_terms_splits_accepted(tmp_path): ...       # "cyst|cystic sac" -> ["cyst", "cystic sac"]
```

- [ ] **Step 2: Run** `pytest tests/test_term_probe.py -v` — expected: FAIL (module missing).
- [ ] **Step 3: Implement** in `performance_eval/term_probe.py`. Split with `literacy_eval.analysis.clean.extract_answer` (returns `("", thinking)` when truncated → False). Normalize both sides: NFC, lowercase, hyphens → spaces, collapse whitespace. Match boundaries: Latin accepted → `(?<![a-z])…(?![a-z])`; Devanagari accepted → no Devanagari char (`ऀ-ॿ`) on either side.
- [ ] **Step 4: Run** `pytest tests/test_term_probe.py -v` — expected: PASS.
- [ ] **Step 5: Commit** `feat(performance_eval): term probe scoring for Phase B0.1`

### Task 2: Pre-registered probe terms (data, committed before any probe run)

**Files:**
- Create: `performance_eval/data/phase_b/term_probe_terms.csv`

**Interfaces:**
- Consumes: `load_terms` (Task 1).
- Produces: the CSV Task 3 and Task 7 read.

- [ ] **Step 1: Error group (24 rows).** One row per term from the Phase A terminology items, with `item_id` from `performance_eval/analysis_outputs/phase_a/flips_himed_google.csv` (category `terminology`): अवतल, उत्तल, यौवनारम्भ, पीयूषिका, अवरक्त, खुरपका मुंहपका, अस्थिसुषिरता, वाष्पदावी, आंत्रेतर, विषाणु, जीवाणु, प्रतिरक्षी, प्रतिजन, ओष्ठविदरण, प्रदाह, प्रतिजैविक, प्रतिस्कंदी, निकट दृष्टि दोष, अरक्तता, ऊष्मायन, सूखा रोग, अन्नप्रणाली, पट्टिकाणु, गेहूं के बीज का तेल. Use the exact surface form that appears in the item text.
- [ ] **Step 2: Comparison group (24 rows).** From items correct in **both** `himed_c0_baseline_scored.csv` and `himed_c0_en_google_scored.csv` (paths in Global Constraints), pick 24 formal/Sanskritized Hindi medical terms similar in kind to the error group (not everyday words, not Devanagari transliterations of English). One term per item where possible. Rater: the implementing agent; note this in the commit message.
- [ ] **Step 3: Accepted answers for all 48.** English term + common synonyms + plural, and the common Devanagari transliterations (e.g. `osteoporosis|ऑस्टियोपोरोसिस|ओस्टियोपोरोसिस`). Written now; never edited after the probe runs.
- [ ] **Step 4: Validate:** `python -c "from pathlib import Path; from performance_eval.term_probe import load_terms; print(len(load_terms(Path('performance_eval/data/phase_b/term_probe_terms.csv'))))"` — expected: `48`.
- [ ] **Step 5: Commit** `data(performance_eval): pre-registered B0.1 probe terms (single LLM rater, before any probe run)`

### Task 3: Probe runner + PACE script

**Files:**
- Modify: `performance_eval/term_probe.py` (add `run_probe`, `main`)
- Create: `scripts/phase_b0_probe.sh`
- Test: `tests/test_term_probe.py`

**Interfaces:**
- Consumes: `load_terms`, `build_probe_prompt` (Task 1); `models.himed.get_answer(prompt, gen_kwargs)`; `performance_eval.run.build_gen_kwargs(False, max_new_tokens=512)`.
- Produces: `run_probe(terms: list[dict], get_answer_fn, gen_kwargs: dict, out_path: Path) -> None` writing CSV columns `group,term_hi,item_id,prompt,model_answer`; resume skips `term_hi` already present. CLI: `python -m performance_eval.term_probe run --terms CSV --out CSV`.

- [ ] **Step 1: Write the failing tests** — `test_run_probe_writes_one_row_per_term` (fake `get_answer_fn` returning `"## Thinking\nx\n## Response\nfoo"`; 48 rows, prompts equal `build_probe_prompt`) and `test_run_probe_resumes` (pre-written CSV with 10 terms → fake called 38 times).
- [ ] **Step 2: Run** `pytest tests/test_term_probe.py -v` — expected: the 2 new tests FAIL.
- [ ] **Step 3: Implement** `run_probe` and `main` (lazy-import `models.himed` inside `main`; flush after each row).
- [ ] **Step 4: Run** `pytest tests/test_term_probe.py -v` — expected: PASS.
- [ ] **Step 5: Create `scripts/phase_b0_probe.sh`** by copying the SLURM header, scratch env setup and venv activation from `scripts/performance_milu_run.sh` (no HF-token check needed: HiMed is not gated); it runs `python -m performance_eval.term_probe run --terms performance_eval/data/phase_b/term_probe_terms.csv --out $SCRATCH/performance_eval_outputs/phase_b/himed_term_probe_raw.csv`; `--time=01:00:00`. Verify: `bash -n scripts/phase_b0_probe.sh` — expected: no output.
- [ ] **Step 6: Commit** `feat(performance_eval): B0.1 probe runner and PACE script`

### Task 4: Gloss validation and Gemini glossing

**Files:**
- Create: `performance_eval/gloss_items.py`
- Test: `tests/test_gloss_items.py`

**Interfaces:**
- Consumes: `models.gemini_flash.get_answer(prompt)` (budget-guarded, temperature 0, thinking LOW); `run.py`'s item loading (`load_milu_hindi_medicine`, `split_test_fewshot(items, fewshot_n=10, seed=42)`, `apply_exclusions`) to get the same 388 items.
- Produces:
  - `strip_glosses(text: str) -> str` — removes every parenthetical that contains a Latin letter and no Devanagari, plus the whitespace before it; collapses whitespace.
  - `validate_gloss(item: dict, glossed: dict) -> tuple[bool, int]` — `(ok, n_new_glosses)`; ok iff option keys equal and `strip_glosses` of question and of each option equals `strip_glosses` of the original.
  - `build_gloss_prompt(item: dict) -> str` (text below, verbatim)
  - CLI `python -m performance_eval.gloss_items run --out performance_eval/data/phase_b/glossed_items_gemini.jsonl` + the two exclusion flags + optional `--limit N` (first N items, for smoke runs). One JSONL line per item, appended and flushed after each item: `{"item_id", "question", "options", "gloss_ok", "n_glosses", "attempts"}`. Up to 3 attempts per item; after 3 failures write the **original** text with `gloss_ok: false`. Resume skips item_ids already in the file.

Prompt (verbatim; `{item_json}` = `json.dumps({"question": ..., "options": ...}, ensure_ascii=False)`):

```
Below is a Hindi multiple-choice question as JSON. After each formal or Sanskritized Hindi medical or
scientific term (for example अस्थिसुषिरता, विषाणु, प्रतिजैविक), insert its standard English term in
parentheses, like: अस्थिसुषिरता (osteoporosis). Do not gloss everyday words, names, numbers, words
already in English, Devanagari transliterations of English words, or words already followed by English
in parentheses. Change NOTHING else: keep every other character, space and punctuation exactly as in the
original; do not translate, correct, or reorder anything. Return only JSON with the same keys:
{"question": "...", "options": {"A": "...", ...}}

Item:
{item_json}
```

- [ ] **Step 1: Write the failing tests**

```python
ITEM = {"question": "अस्थिसुषिरता किसकी कमी से होता है?", "options": {"A": "कैल्शियम", "B": "विटामिन (Vitamin) C"}}

def test_validate_accepts_added_gloss():
    g = {"question": "अस्थिसुषिरता (osteoporosis) किसकी कमी से होता है?", "options": ITEM["options"]}
    assert validate_gloss(ITEM, g) == (True, 1)

def test_validate_keeps_original_latin_parenthetical():
    assert validate_gloss(ITEM, ITEM) == (True, 0)

def test_validate_rejects_changed_hindi():
    g = {"question": "अस्थिसुशिरता (osteoporosis) किसकी कमी से होता है?", "options": ITEM["options"]}
    assert validate_gloss(ITEM, g)[0] is False

def test_validate_rejects_option_key_change():
    assert validate_gloss(ITEM, {"question": ITEM["question"], "options": {"A": "कैल्शियम"}})[0] is False

def test_gloss_run_falls_back_to_original_after_3_failures(tmp_path): ...  # fake Gemini returns altered text
def test_gloss_run_resumes(tmp_path): ...                                  # existing line -> item skipped
```

- [ ] **Step 2: Run** `pytest tests/test_gloss_items.py -v` — expected: FAIL.
- [ ] **Step 3: Implement.** Parse Gemini output by stripping a ```` ```json ```` fence if present; a JSON error counts as a failed attempt. `n_glosses` = parentheticals in the glossed text minus those in the original. Inject the Gemini call as a parameter so tests use a fake.
- [ ] **Step 4: Run** `pytest tests/test_gloss_items.py -v` — expected: PASS.
- [ ] **Step 5: Commit** `feat(performance_eval): B0.2 inline gloss generation with exact-text validation`

### Task 5: `--item-overrides` in the runner

**Files:**
- Modify: `performance_eval/data_milu.py` (add `load_item_overrides`)
- Modify: `performance_eval/run.py` (flag, validation, sidecar key)
- Test: `tests/test_performance_data_milu.py`, `tests/test_performance_run.py`

**Interfaces:**
- Produces: `load_item_overrides(path, items: list[dict]) -> list[dict]` — replaces `question`/`options` from the JSONL (Task 4 format), rebuilds `question_with_options` with `_format_qwo`, keeps `id`, `answer_letter`, `n_options`. Raises `ValueError` naming missing ids or option-key mismatches. Run flag `--item-overrides PATH` (only with `--language hi`; `parser.error` otherwise). Sidecar key `item_overrides_sha256`, `None` when the flag is absent (so existing CSVs still resume).

- [ ] **Step 1: Write the failing tests** — `test_overrides_replace_text_keep_gold`, `test_overrides_missing_item_raises` (message contains the missing id), `test_overrides_option_key_mismatch_raises`, `test_run_rejects_overrides_with_non_hindi_language`, `test_sidecar_overrides_key_none_by_default`.
- [ ] **Step 2: Run** them — expected: FAIL.
- [ ] **Step 3: Implement.** In `run.main`, apply overrides after exclusions and `--limit`, before building prompts; `--limit` with overrides is allowed (smoke runs) and only the limited items need to be present.
- [ ] **Step 4: Run** `pytest tests/ -q` — expected: all PASS (existing prompt tests unchanged).
- [ ] **Step 5: Commit** `feat(performance_eval): --item-overrides for glossed-item runs`

### Task 6: Generate the glossed items (laptop, Gemini ~$0.30)

**Files:**
- Create: `performance_eval/data/phase_b/glossed_items_gemini.jsonl`

- [ ] **Step 1: Smoke:** run Task 4's CLI with `GEMINI_BUDGET_USD=8.22` and `--limit 5` to a scratch file; eyeball the 5 records: glosses only on formal terms, nothing else changed.
- [ ] **Step 2: Full run:** `GEMINI_BUDGET_USD=8.22 python -m performance_eval.gloss_items run --out performance_eval/data/phase_b/glossed_items_gemini.jsonl --exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv`. Expected: 388 lines; print `gloss_ok` count, total `n_glosses`, items with 0 glosses, and the running Gemini total.
- [ ] **Step 3: Check** with `load_item_overrides` against the 388 items — expected: no error.
- [ ] **Step 4: Commit** the JSONL with the counts in the message.

### Task 7: B0 report

**Files:**
- Create: `performance_eval/b0_report.py`
- Test: `tests/test_b0_report.py`

**Interfaces:**
- Consumes: `load_terms`, `score_response` (Task 1); `analyze.score_raw_csv(raw, "first_letter", scored)`, `analyze.compare_conditions`; `scipy.stats.fisher_exact`; glossed JSONL (Task 4).
- Produces: `glossary_verdict(delta: float, p: float, acc: float) -> str` returning exactly one of `"strong support"` (p < 0.05, Δ > 0, acc ≥ 0.70), `"support"` (p < 0.05, Δ > 0), `"no support: stop and discuss before building the term list"`. `probe_reading(err_acc: float, cmp_acc: float, p: float) -> str` returning the spec's B0.1 reading (fails error terms but knows comparison → "strong support for term training"; both high → "known in isolation, not used in context: keep B + A, shift mix toward usage (B)"; otherwise "inconclusive (n = 24 per group)"). Thresholds: "fails" = < 50%, "knows"/"high" = ≥ 70%, difference needs Fisher p < 0.05. CLI: `python -m performance_eval.b0_report --terms ... --probe-raw ... --baseline-raw ... --glossed-raw ... --glossed-items ... --out performance_eval/analysis_outputs/phase_b/b0_report.md`.

- [ ] **Step 1: Write the failing tests** for `glossary_verdict` (the three branches, including acc = 0.70 → strong, p = 0.05 → no support) and `probe_reading` (each branch), and `test_report_excludes_gloss_failures` (an item with `gloss_ok: false` is dropped from both arms; n_paired reported).
- [ ] **Step 2: Run** — expected: FAIL.
- [ ] **Step 3: Implement.** Report sections: probe table (group, n, correct, %), Fisher p, reading; glossary table (baseline acc, glossed acc, Δ, flips +/−, McNemar p, n_paired, gloss failures excluded), verdict; per-item probe responses (term, accepted, Response text, correct); fixed lines: "Terms come from the test items; diagnostic only, nothing was trained on them." and "Comparison-group terms and accepted answers: single LLM rater, written before the probe ran."
- [ ] **Step 4: Run** `pytest tests/test_b0_report.py -v` — expected: PASS.
- [ ] **Step 5: Commit** `feat(performance_eval): B0 report with pre-registered verdicts`

### Task 8: PACE runbook, runs, and report

**Files:**
- Create: `performance_eval/docs/phase_b0_pace_runbook.md`

- [ ] **Step 1: Write the runbook** (style of `phase_a_pace_runbook.md`): pull branch; smoke (`--limit 3` for the gloss run via `scripts/performance_milu_run.sh himed smoke_gloss --item-overrides performance_eval/data/phase_b/glossed_items_gemini.jsonl $EX --limit 3`; probe smoke by running the script on a 3-row copy of the terms CSV); the two jobs: `sbatch scripts/phase_b0_probe.sh` and `sbatch scripts/performance_milu_run.sh himed c0_gloss_gemini --item-overrides performance_eval/data/phase_b/glossed_items_gemini.jsonl $EX`; files to copy back; the `b0_report` command.
- [ ] **Step 2: Ask the user before pushing**, then push `perf/step1-diagnostic` so PACE can pull.
- [ ] **Step 3: (user, PACE)** run the smoke tests, then the two jobs; copy the two raw CSVs back.
- [ ] **Step 4: Run `b0_report`** and commit `analysis_outputs/phase_b/b0_report.md`.
- [ ] **Step 5: Bring the verdict to the user.** If "no support", stop: Phase B1+ is not planned until discussed.
