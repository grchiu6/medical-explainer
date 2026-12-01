# Phase B: Term-Pair SFT for HiMed — Design

Status: approved 2026-11-30. B1–B6 built 2026-12-01 (plan `2026-11-30-phase-b1-b6-term-sft-plan.md`) **before** the B0 verdict, by the user's choice, to save queue time; the B0 stop rule now gates B7 scoring on the 388, not building. Builder rulings (selection 1,500 NCERT + 1,500 MedMCQA, max_len 1,792, mixture 51/15/14/20, parallel 95%/100% runs) are in the plan's ledger and the B4 data card. Branch `perf/step1-diagnostic`, worktree `.worktrees/step1`.
Context: `analysis_outputs/phase_a/phase_a_summary.md` (why), `analysis_outputs/phase_b/cstt_*.md` (CSTT glossary work).

## Why

HiMed-8B scores 63.4% on the 388 kept MILU Hindi medical MCQs and ~84% on English translations of the same items
(gap G = 20.1 pp google / 21.4 pp gemini). Phase A localized about two thirds of G to the **Hindi answer-option terms**:
HiMed knows the medicine in English but often does not recognize the formal (Sanskritized) Hindi word for a concept
(अस्थिसुषिरता, पट्टिकाणु, प्रतिजैविक …). Phase B fine-tunes HiMed on data that ties each formal Hindi medical term
to its English equivalent and to what the term means, so the Hindi word activates the knowledge the model already has.

## Goals, non-goals, anti-goals

- **Goal (stage 1, this document):** does term-pair SFT raise HiMed's accuracy on the 388 MILU items with the unchanged
  Hindi baseline prompt? A realistic good result is +5 to +10 pp; the Phase A ceiling (English options) was +14 pp.
- **Non-goal:** stage 2 (does it generalize — held-out terms, a second test set). Planned only if stage 1 works.
- **Non-goal:** other models (Nanda etc.), RAG, prompt engineering beyond step 0.
- **Anti-goals (a "success" that would not count):**
  - the term list or training text was built by reading the test items (leakage);
  - the gain comes from MCQ-format practice rather than term knowledge (so no MCQs in training);
  - the gain comes with broken general ability: English accuracy or answer format collapses.

## Constraints

- No human Hindi reviewer; all checks are automatic or single-LLM-rater, and reports must say so.
- Gemini 3.8 Flash is the only paid model. Running total is tracked in `performance_eval/outputs/gemini_total_usage.json`
  (now $2.38; cap $8.22, see Budget).
- GPUs on PACE only (NVIDIA; every cache/output under `/home/hice1/gchiu6/scratch`).
- Items: the same 388 (`--exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv`).

## Approaches considered (decided with the user, 2026-11-30)

**Term source**
- CSTT official glossary (done: 10,712 pairs). Official, but covers only ~9 of the 21 Phase A terminology items exactly;
  often a different Hindi word than MILU (बिम्बाणु vs पट्टिकाणु) or the concept is missing (antibiotic, rickets).
- NCERT Hindi textbooks. Class 6–10 has ~4/21 of MILU's words; class 12 matches better (प्रतिरक्षी) but half the books are in
  a legacy font. Dropped as a Hindi source.
- **Chosen: English term list → Gemini formal Hindi variants, merged with cleaned CSTT.** On the 24 key English terms
  from the Phase A terminology items, Gemini (prompted for the formal Hindi term a Hindi-medium student sees, up to 3
  variants) produced MILU's word 17/24 strictly, ~19/24 allowing spelling variants; Google Translate 5/24 (it transliterates).
  This test used test-derived terms, so it validates the translation step only, not coverage.
- English source: **both** English NCERT science/biology (school level) and MedMCQA (clinical level), each term tagged.

**Training example format**
- A. bare bidirectional term pairs — cheap, but may stay an isolated "translation skill".
- B. short Hindi sentences that use the term (English in parentheses) — ties the Hindi word to the knowledge.
- C. synthetic Hindi MCQs — closest to the test but confounds term learning with MCQ practice; would need a control run.
- **Chosen: B + A, plus a small share of general instruction (replay) data.** No MCQs.

## Design

### B1. English term list (independent of MILU)
- **NCERT English**: science classes 6–10 and biology classes 11–12 chapter PDFs from `ncert.nic.in/textbook/pdf/`
  (they have a text layer). Keep health/medicine/biology/human-body/disease/nutrition/physics-of-light-and-radiation terms.
- **MedMCQA** (Hugging Face `openlifescienceai/medmcqa`, train split only): extract medical terms from question + options.
- Extraction: Gemini over text chunks returns candidate terms; normalize (lowercase, singular where obvious), dedupe.
  MedMCQA terms are ranked by number of questions they appear in; keep the top N so the total list is ~3,000–6,000 terms
  (exact N is the builder's call). Every term keeps its source tag(s): `ncert_en`, `medmcqa`.
- MILU is never an input. After the list is final, report (descriptively, no filtering) how many of the 21 Phase A
  terminology items and of the 388 items contain a listed term.

### B2. Hindi variants
- Gemini 3.8 Flash, temperature 0, thinking LOW, batches of ~25 terms (the tested setup was one batch of 24), with
  this prompt verbatim (tested 2026-11-30; 17/24 strict MILU-word hits):

  ```
  For each English medical/science term below, give the Hindi term(s) a Hindi-medium student
  would see in Indian textbooks and competitive exams. Prefer the formal (shuddh/Sanskritized) Hindi term;
  list up to 3 variants per term, most standard first. Do not give only a Devanagari transliteration of the
  English word unless no Hindi term exists.
  Return JSON: {"<english term>": ["variant1", "variant2", ...], ...}

  Terms:
  <one term per line>

  Return only the JSON object.
  ```
  Keep **all** variants (MILU's word was sometimes the 2nd). Re-run the 24-term check from 2026-11-30 with the final
  batch size and confirm ≥ 15/24 strict before generating the full list. *(Call made by Claude, builder check.)*

### B3. Merge with CSTT
- Merge by English term (CSTT `en` + `en_synonyms`); each Hindi variant carries its source tags (`gemini`, `cstt`).
- CSTT cleaning: drop OCR-flagged entries (`tess_agree: false`) unless Gemini produced the same variant; drop variants
  with < 3 Devanagari letters and a small stoplist of function/everyday words (के लिए, रूप, समय, …).
- Balance: include every CSTT entry whose English term is in the B1 list, plus a random sample of the remaining CSTT
  entries no larger than the B1 list. Seeded. The random-sample entries get **pair examples (A) only**: no Gemini
  variants and no usage sentences, which keeps Gemini cost tied to the B1 list. *(Claude's call.)*
- Quality estimate (no human): on terms in both sources, the share where Gemini's variants include a CSTT variant
  (letter-level match). Reported in the data card.

### B4. Training data
- **A (pairs):** for each (Hindi variant, English term) both directions, using several Hindi instruction templates
  (e.g. "‘अस्थिसुषिरता’ का अंग्रेज़ी चिकित्सा शब्द क्या है?" → "osteoporosis"; reverse with the Hindi variants listed).
- **B (usage):** Gemini writes per term 2 short factual Hindi sentences that use the formal term — first mention with the
  English term in parentheses, second without — as a Hindi instruction/answer pair (e.g. "अस्थिसुषिरता क्या है?").
- **Replay:** general instruction data so HiMed keeps its chat/answer behavior. Prefer HiMed's own SFT data if public;
  otherwise a public Hindi instruction dataset.
- Mixture (builder may tune on the validation split, must record it): roughly 40% A, 40% B, 20% replay.
- Every example uses HiMed's official chat template and its default Hindi system message (as in `models/himed.py`);
  loss on assistant tokens only.
- **Answer shape:** HiMed answers in `## Thinking … ## Response …` form (487/489 `c0_baseline` outputs). Every A and B
  assistant answer uses the same shape, so training does not teach it to drop the Thinking block. The Thinking part is
  one or two short Hindi sentences that state the link (e.g. "‘अस्थिसुषिरता’ अंग्रेज़ी में osteoporosis है, यानी …"); the
  Response holds the pair answer or the usage sentences. Replay examples keep whatever shape their source has.
  *(Claude's call, builder check.)*
- **No MCQ-format examples** in any part.
- **Decontamination:** drop any generated example that shares an 8-word (or longer) span with any of the 388 items;
  report how many were dropped.
- Hold out 5% of English terms (all their examples) as a validation split.

### B0. Direction pre-checks — run FIRST, before building the term list (B1–B4)
Both are cheap, need no training, and decide whether the term direction is worth paying for. They use terms from the
test items; that is fine for a diagnostic (nothing is trained on them) and the write-up says so.

**B0.1 Term probe (does HiMed know the Hindi words?)**
- Error group: the 24 key formal Hindi terms of the Phase A terminology flip items (the 2026-11-30 list).
- Comparison group: 24 formal/Sanskritized Hindi medical terms from items HiMed answers correctly in **both** Hindi and
  English (`c0_baseline` and `c0_en_google`), similar in kind to the error group (no everyday words). Chosen by one LLM
  rater (Claude) before any probe runs; the write-up says so.
- Before running, write an accepted-answers list per term (synonyms count: "cyst", "cystic sac").
- Prompt: HiMed, its default system message and chat template, greedy, one Hindi question per term ("‘<term>’ का अंग्रेज़ी
  चिकित्सा शब्द क्या है?"). Score only the `## Response` part against the accepted list.
- Report % correct per group and Fisher's exact test. With 24 per group only a large difference (~30 pp+) is reliable;
  read it as directional.
- What it changes: if HiMed fails the error-group terms but knows the comparison terms → strong support for term training.
  If it translates both well → the word is known in isolation but not used in context; keep B + A but shift the mix
  toward usage (B) examples. It argues against Phase B only together with a null B0.2.

**B0.2 Glossary in the prompt, version (a) — inline term glosses on all 388 items**
- Gemini inserts the English term in parentheses after each formal Hindi medical term in the stem and options
  (`अस्थिसुषिरता (osteoporosis)`), changing nothing else. Validate automatically: removing the parentheticals must give
  back the original item text exactly; failures are re-run, then excluded and reported.
- HiMed, unchanged baseline prompt otherwise, greedy, 388 items; compare with `c0_baseline` (exact McNemar, two-sided).
- **Fixed bar:** significant and Δ > 0 = support; accuracy ≥ 70% = strong support (English options alone gave ~77%).
- Rule: if not significant or Δ ≤ 0, **stop and discuss with the user before building the term list.**

### B5. Step 0 (b) — glossary from our independent term list (after B3)
- Same as B0.2, but glosses come only from the B3 term list (`cstt_glossary.find_terms`, whole-word), placed inline the
  same way. Compare with `c0_baseline` and report alongside B0.2.
- Reading: (a) helps and (b) does not → the list misses the right terms (fix the list before training);
  both help → proceed to B6. Same McNemar test; (b) does not by itself block training.

### B6. Training
- LoRA SFT on `FreedomIntelligence/HiMed-8B`, bf16, single PACE NVIDIA GPU. Hyperparameters are the builder's call
  (starting point r = 16, lr 1e-4–2e-4, 1–2 epochs), chosen on validation loss and validation term recall
  (does the tuned model give the right English term for held-out Hindi variants), never on the 388 items.
- After hyperparameters are chosen on the 95% run, **retrain on 100% of terms** with the same settings; the 100% model is
  the one scored on the 388 items. Validation term recall is reported from the 95% run. A random 5% hold-out would
  otherwise drop test-relevant terms by chance. *(Claude's call.)*
- The existing runner (`performance_eval/run.py`) must be able to load the adapter; everything else about the run
  (prompt, greedy decoding, scoring) is unchanged from `c0_baseline`.

### B7. Pre-registered evaluation (fixed before any training run)
- **Primary:** tuned HiMed, `c0` Hindi baseline prompt, greedy, 388 items vs `c0_baseline` (63.4%).
  Exact McNemar, two-sided, α = 0.05. **Success = significant and Δ > 0.** Also report the recovered share R = Δ / G
  for G = 20.1 (google) and 21.4 (gemini).
- **Guards (must hold for the result to count):** English accuracy (`c0_en_google`) drops by no more than 3 pp;
  unparseable-answer rate does not rise by more than 2 pp; share of outputs with a `## Thinking` block does not drop
  by more than 5 pp (baseline 487/489).
- **Descriptive:** accuracy on the 21 terminology flip items; on items with vs without a listed term; flips by category.
- **Optional ablation** (if GPU time allows): same training without CSTT pairs, to see whether CSTT adds anything.
  Descriptive only; the success rule does not apply to it.
- **Attempts on the 388 items (decided by the user, 2026-11-30):** one scored attempt. One revision is allowed only if a
  guard fails, and that revision may be informed only by the failed guard (e.g. more replay data), never by 388
  accuracy. If guards pass and Δ is not significant, that is the stage-1 result; no further tuning. The report lists
  every attempt scored on the 388 items.
- Disclosure in the report: the term-source choice was informed by coverage checks against the test items
  (source-level, not term-level); stage 2 is where generalization gets tested.

### Budget
- **Gemini cap: $8.22 total running spend (set by the user, 2026-11-30)**, passed as `GEMINI_BUDGET_USD=8.22`; scripts
  stop at the cap. Spent so far $2.38, leaving $5.84. Estimate: B0.2 glosses ~$0.3, term extraction ~$2–3, Hindi
  variants ~$0.5, usage sentences ~$2–3. If the estimate runs over, shrink the MedMCQA top-N first.
- GPU: B0 = 2 inference jobs (probe, glossary a); step 0 (b) = 1; training = 95% run + 100% retrain (+1 ablation);
  evaluation = 2–3 inference jobs per trained model.

## Left to the builder
Chunking and prompts for term extraction; exact top-N; stoplist contents; instruction templates; LoRA hyperparameters
within B6; replay dataset if HiMed's own data is not public; file layout under `performance_eval/`.
