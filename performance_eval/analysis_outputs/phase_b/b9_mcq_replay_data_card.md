# B9 MCQ replay data card (Phase B attempt 3)

Design: `performance_eval/docs/2026-12-10-phase-b-attempt3-mcq-replay-design.md`.
Targets: base HiMed-8B's own greedy answers (default system prompt, 1,024 new tokens), batched, left padding.
Well-formed = `## Thinking` and `## Response`, not cut off, no loop, `first_letter` finds a letter, and no 8-word span shared with the 388 items. Correct = well-formed and the letter matches the key.

| language | prompts | well-formed | correct | median chars | p90 chars | base dev median chars | dropped |
|---|---:|---:|---:|---:|---:|---:|---|
| hi | 12858 | 12583 | 5407 | 413 | 723 | 380 | {'no_thinking': 48, 'no_letter': 44, 'hit_token_limit': 90, 'loop': 90, 'decontam': 1, 'no_response': 2} |
| en | 3000 | 2844 | 2283 | 1366 | 1799 | 1375 | {'hit_token_limit': 44, 'loop': 95, 'no_letter': 14, 'decontam': 1, 'no_thinking': 2} |

| file | rows | hi replay | en replay | replay rows correct |
|---|---:|---:|---:|---:|
| sft_train_mcqall.jsonl | 19519 | 2928 | 976 | 51.6% |
| sft_train_mcqcorrect.jsonl | 19519 | 2928 | 976 | 100.0% |
| sft_train_full_mcqall.jsonl | 20290 | 3044 | 1014 | 51.5% |
| sft_train_full_mcqcorrect.jsonl | 20290 | 3044 | 1014 | 100.0% |
| sft_replayonly_full_mcqcorrect.jsonl | 4058 | 3044 | 1014 | 100.0% |

Replay share 20% of examples (75% Hindi / 25% English), sampled with seed 42 from each pool. Targets are model output, not human-verified; `mcqall` keeps wrong answers on purpose.
`sft_replayonly_full_mcqcorrect.jsonl` = the replay rows of the 100% `mcqcorrect` mix (control model; only trained if `mcqcorrect` is chosen).
