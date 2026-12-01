# B4 term SFT data card

- Term list: 2996 B1 terms (150 val) + 2996 random CSTT entries (pairs only).
- Usage sentences (Gemini, 2 per term, first variant): 2996 terms returned; 1 rejected by the format check (term missing or no English in sentence 1).
- Dropped before mixing: {'mcq_format': 22} (8-word-span decontamination vs the 388 items; MCQ-format filter).
- Replay: HiMed-West_Corpus (HiMed's own SFT data, Apache-2.0), ≤ 1792 tokens, no MCQ layouts, decontaminated; skipped while sampling: {'mcq_format': 80346, 'missing_field': 9310, 'too_long': 5381, 'decontam': 7}.
- Mix rule: every hi→en pair (B1 + CSTT sample), en→hi pairs of B1 terms only, every usage example; replay = 20% of examples.

| file | examples | mix |
|---|---:|---|
| sft_train.jsonl (95% terms) | 19519 | pair_hi2en 9939 (51%), pair_en2hi 2846 (15%), usage 2830 (14%), replay 3904 (20%) |
| sft_val.jsonl (5% held-out terms) | 617 | pair_hi2en 319 (52%), pair_en2hi 150 (24%), usage 148 (24%) |
| sft_train_full.jsonl (100% terms) | 20290 | pair_hi2en 10258 (51%), pair_en2hi 2996 (15%), usage 2978 (15%), replay 4058 (20%) |

Answers use HiMed's `## Thinking` / `## Response` shape. Gemini running total $4.62.
Single LLM source for sentences; no human Hindi review.
