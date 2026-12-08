# Phase B: B5 (glosses from our term list), B6 (LoRA training), B7 (scored attempt 1)

Design: `performance_eval/docs/2026-11-30-phase-b-term-pair-sft-design.md`. B0 verdicts: `b0_report.md`.
All accuracies use the 388 kept MILU items, `first_letter` scoring, the same scorer as `b0_report.md`.

## B5. Inline English glosses from the B3 term list (no training, no per-item Gemini)

Run `himed_c0_gloss_list` (job 7599065), items `data/phase_b/glossed_items_list.jsonl` (388/388 glossed, mean 4.6 glosses/item).

| condition | accuracy | Δ vs baseline | flips (+/−) | McNemar p | unparseable |
|---|---|---|---|---|---|
| c0_baseline | 63.4% | | | | 1.5% |
| c0_gloss_gemini (B0.2, Gemini picks words) | 70.0% | +6.7 pp | +50 / −24 | 0.003 | 4.7% |
| **c0_gloss_list** | **65.5%** | **+2.1 pp** | +53 / −45 | 0.48 | **13.7%** |

- The list also glosses common words (रक्त (blood), ऑक्सीजन (oxygen), विटामिन (vitamin)). HiMed copies the glosses
  into its reasoning and loops until the token limit (32 items, no `## Response`), or answers with option text instead
  of a letter (21 items).
- On the 332 items where both runs gave a letter: 66.3% → 76.2% (descriptive; selection-biased).
- Reading: a fixed-list lookup does not reproduce the Gemini-gloss gain as built; the bottleneck is output format,
  not term knowledge. B5 is a comparison point, not a gate.

## B6. LoRA training

| run | train examples (skipped > 1,792 tokens) | steps | wall time | final train loss |
|---|---|---|---|---|
| term_sft_95 (job 7599066) | 19,429 (90) | 2,430 | 2 h 13 m (H100) | ~0.52 |
| term_sft_100 | 20,197 (93) | 2,526 | 2 h 16 m (H100) | ~0.52 |

Validation (95% run, 125 held-out terms whose Hindi word never appears in training):

| checkpoint | epoch | val loss | term recall |
|---|---|---|---|
| base | 0 | | 32.8% |
| **607** | **0.5** | 0.195 | **63.2%** (selected) |
| 1214 | 1.0 | 0.184 | 62.4% |
| 1821 | 1.5 | 0.183 | 61.6% |
| 2428 / 2430 | 2.0 | 0.180 | 61.6% / 62.4% |

- Checkpoints after 0.5 epoch are within 1–2 terms of each other (noise).
- The base model already answers the probe with a single English word, just the wrong one
  (प्रत्यूर्जता → "PARALYSIS"), so the recall gain is term recognition, not learning the answer format.
- Scored model: `term_sft_100/checkpoint-631` (epoch 0.4999).

## B7. Scored attempt 1 (pre-registered rules)

Runs `himed_lora_c0_baseline` and `himed_lora_c0_en_google`, adapter `term_sft_100/checkpoint-631`. Run configs
match the baseline runs except for the adapter (same exclusions, greedy, max_new_tokens 1,024, same translations).

| | baseline HiMed | tuned HiMed | change |
|---|---|---|---|
| Hindi accuracy (primary) | 63.4% | **53.4%** | **−10.1 pp** (+47 / −86, McNemar p = 0.0009) |
| English accuracy (`c0_en_google`) | 83.5% | 70.6% | −12.9 pp (p = 2.5e-6) |
| Hindi unparseable | 1.5% | 26.0% | +24.5 pp |
| English unparseable | 1.3% | 19.6% | +18.3 pp |
| outputs with `## Thinking` | 99.7% | 100% | +0.3 pp |
| mean answer length, Hindi (chars) | 315 | 1,537 | ×4.9 |

**Guards:** English drop ≤ 3 pp: **FAIL** (−12.9). Unparseable rise ≤ 2 pp: **FAIL** (+24.5). Thinking-block share
drop ≤ 5 pp: pass. **Two guards fail, so attempt 1 does not count as the stage-1 result.** The design allows one
revision, informed only by the failed guards.

### What failed
- 85 of 101 unparseable Hindi answers (71 of 76 English) never reach `## Response`: the model writes long Hindi
  reasoning with English glosses after common words and loops until the 1,024-token limit
  (e.g. "यह हृदय (heart) की धड़कन के साथ कुछ हो सकता है।" repeated). The rest answer in free text with no option letter.
- English questions are now also reasoned about in glossed Hindi.
- Cause: the replay data. HiMed-West_Corpus `Complex_CoT` targets are long (median 2,077 characters of reasoning) and
  gloss-heavy (median 32 English parentheticals per example; machine-translated, e.g. "इन्द्रिय (sense) बनाता है"
  for "makes sense"). They are 20% of examples but most of the training tokens. Base HiMed's actual inference
  output is short (median ~315 characters), so replay pulled the model toward a style it does not use at inference.
  The term data (median thinking ~100 characters) is not the source of the length.

### Descriptive only (not a result; guards failed)
On items where both models gave a letter: Hindi 66.2% → 72.2% (n = 284), English 84.7% → 87.7% (n = 308).
Selection-biased (looping items may be the harder ones); not used for the revision decision.

## Attempts scored on the 388 items
1. `term_sft_100/checkpoint-631`: guards fail (English −12.9 pp, unparseable +24.5 pp). Hindi 53.4%.
