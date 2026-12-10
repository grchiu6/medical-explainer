# Phase B attempt 3: MCQ self-replay (design, approved)

Status: drafted 2026-12-10 from the user's proposal; user approved it for implementation 2026-12-10; built 2026-12-10 per
`2026-12-10-phase-b-attempt3-mcq-replay-plan.md` (runbook "Attempt 3"). The two open questions at the end (Bonferroni threshold, 3 pp tie rule) must be confirmed by the
user before anything is scored on the 388; they do not block building. Branch `perf/step1-diagnostic`,
worktree `.worktrees/step1`. Background: `analysis_outputs/phase_b/b5_b6_b7_report.md` (B7 attempt 1, B8 attempt 2).

## Why

Replay sets the answer format. Attempt 1's replay (HiMed-West corpus reasoning, ~2,077 chars, gloss-heavy) made
answers long and looping. Attempt 2 had no replay, and the model copied the term examples' one-line template (answers
0.46× / 0.14× base length, Hindi unparseable +8.3 pp). Attempt 2's self-replay failed because it used **open-ended**
prompts, where base HiMed rambles (84% cut off or looping). On **MCQ** prompts base HiMed answers briefly and almost always
formats correctly (MMMLU Hindi dev: 1.0% unparseable, median 380 chars). So the replay here is base HiMed's own answers
to MCQs, which is exactly the format it should keep.

This is a **new attempt** beyond the one revision the original design allowed. It is reported as attempt 3 alongside
attempts 1 and 2. It overrides the earlier "no MCQs in training" choice (user decision, 2026-12-10).

## What stays the same

Term data (every `kind != "replay"` row of `sft_train.jsonl` / `sft_train_full.jsonl`), LoRA settings, `max_len` 1,792,
lr, epochs, seed, replay share 20% (`build_sft.mix`), checkpoint selection (`selection.json`), the format-check dev
sets and pass rules (`format_check.py`), the B7 scoring commands, prompt, greedy decoding, 1,024 new tokens, exclusions
and the `first_letter` scorer.

## Replay prompts (75% Hindi / 25% English)

- **Hindi:** OpenAI MMMLU Hindi (`format_check.MMMLU`, same pinned revision), **all subjects except the five dev-set
  subjects** (anatomy, clinical knowledge, medical genetics, nutrition, virology). Leaving those whole subjects out, not
  just the 300 dev items, keeps the dev check fair. Otherwise the correct-only variant would have practised the same
  subjects it is judged on. About 13,000 questions.
- **English:** MedMCQA **train** split, 3,000 questions sampled with seed 42.
- Drop any prompt sharing an 8-gram with the 388 items (Hindi and the English translations) or with either dev set.
- Render with the same prompt builder as the dev sets / `run.py` (`build_prompt`, `--language` hi/en).

## Generation (one job, both variants use it)

Base HiMed-8B, greedy, 1,024 new tokens, default system prompt, batched with left padding (`term_sft/gen.py`, resumable).
Each record keeps the answer key, so both filters below run on the same generations.

**Well-formed** = has `## Thinking` and `## Response`, not cut off, no loop (`selfreplay.reject_reason`), and the
`first_letter` scorer finds a letter. **Correct** = well-formed and the letter matches the key.

## Variants (95% runs, trained in parallel)

| name | replay rows (20% of examples; 75% hi / 25% en) |
|---|---|
| `term_sft_95_mcqall` | well-formed answers, right or wrong |
| `term_sft_95_mcqcorrect` | well-formed **and correct** answers only |

Replay rows are sampled with seed 42 from each filtered pool (95% mix ≈ 2,928 hi + 976 en; 100% mix ≈ 3,044 + 1,015).
Expected supply: Hindi ≈ 13k well-formed, ≈ 6k correct; English ≈ 2,900 well-formed, ≈ 1,600 correct. The data card
records yields, drop reasons and length distributions vs base. If a pool is short, stop and report.

## Choosing the variant (dev sets only; never the 388)

1. Each variant's selected checkpoint goes through the existing format check (`format_check.py`, same pass rules vs base).
2. Among variants that pass: choose the one with higher **Hindi dev accuracy** (MMMLU Hindi, 300 items). If the gap is
   < 3 pp (about the noise level at n = 300), choose `mcqall`, because its gain can be credited to the terms directly.
3. If neither passes: stop and report; nothing runs on the 388.

Only the chosen variant is ever scored on the 388. Scoring both and keeping the better one would be two tries at
the test set, so a "significant" result could be luck.

## If `mcqcorrect` is chosen: replay-only control

Training on its own correct MCQ answers can raise accuracy without any terms. So also train
`replay_only_100_mcqcorrect` (the same correct-only replay rows as the 100% mix, no term rows; same settings, checkpoint at
the same epoch fraction) and score it on the 388 with the same commands. Term effect = (chosen model) − (control),
paired McNemar on the 388. Not needed if `mcqall` is chosen: answers the model already gives carry no new knowledge.

## Scoring on the 388 (needs the user's go)

Same as B7: train the chosen variant at 100%, pick the checkpoint by the 95% run's epoch fraction (`pick_checkpoint`),
run `c0_baseline` and `c0_en_google` under new labels (`..._attempt3`). Same guards (English drop ≤ 3 pp, unparseable
rise ≤ 2 pp, `## Thinking` drop ≤ 5 pp). **Success threshold: exact McNemar p < 0.025 and Δ > 0** (Bonferroni for two
scored attempts on the 388: attempt 1 and this one). All attempts are reported.

## Cost

GPU: generation ≈ 16k short MCQ answers (≈ 2–3 h batched, can split in two jobs), two 95% trainings (parallel),
two format checks, one 100% training, two scoring jobs (+ one control training and one scoring job if `mcqcorrect`
wins). No Gemini calls.

## Open questions for the user

- Approve the Bonferroni threshold (p < 0.025)?
- Approve the 3 pp tie rule favouring `mcqall`?
