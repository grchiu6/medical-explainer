# B8 self-generated replay data card (Phase B attempt 2)

Plan: `performance_eval/docs/2026-12-08-phase-b-revision-replay-plan.md`.

- Prompts: 5200 HiMed-West_Corpus prompts (not MCQ-format, no 8-word span shared with the 388 items).
- Targets: base HiMed-8B's own greedy answers (default system prompt, 1,024 new tokens, repetition_penalty 1.0, batched with left padding); generated for 5200 prompts.
- Kept 842; dropped {'hit_token_limit': 3879, 'loop': 479} (rules: `## Thinking` and `## Response` present, not cut off at the token limit, no 8-word span repeated ≥ 4 times, no 8-word span shared with the 388 items).
- Kept answer length (characters): median 1849, p90 2071. Attempt-1 replay targets: median reasoning 2,077.
- Replay share 20% via `build_sft.mix`.

| file | examples | self-replay examples |
|---|---:|---:|
| sft_train_noreplay.jsonl | 15615 | 0 |
| sft_train_full_noreplay.jsonl | 16232 | 0 |

- sft_train_selfreplay: not written (replay pool 842 < needed 3904)
- sft_train_full_selfreplay: not written (replay pool 842 < needed 4058)

Targets are model output, not human-verified; they carry whatever errors base HiMed makes.
