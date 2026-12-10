# B8 format check (Phase B attempt 2; no 388 items)

Dev sets: 300 Hindi MMMLU items (anatomy, clinical knowledge, medical genetics, nutrition, virology), 300 English MedMCQA validation items.
Hindi comparability gate: base HiMed Hindi dev accuracy 46.0% vs 63.4% on the 388 -> harder than MILU; accepted 2026-12-09 for format rules only (Hindi accuracy is descriptive).
Checkpoint per variant = its own `selection.json` best; greedy, 1,024 new tokens.

| model | set | unparseable | has `## Response` | hit token limit | has `## Thinking` | median chars | accuracy |
|---|---|---|---|---|---|---|---|
| base HiMed | hi | 1.0% | 99.3% | 0.3% | 99.7% | 380 | 46.0% |
| base HiMed | en | 3.3% | 97.7% | 2.3% | 100.0% | 1375 | 56.0% |
| noreplay | hi | 9.3% | 92.0% | 0.0% | 100.0% | 176 | 44.0% |
| noreplay | en | 4.0% | 96.3% | 0.0% | 100.0% | 196 | 58.3% |

## Pass rules (vs base HiMed on the same dev items)

**noreplay**: FAIL
- FAIL: hi unparseable rise <= 2 pp (change +8.3%)
- pass: hi thinking-share drop <= 5 pp (change +0.3%)
- FAIL: hi median length 0.5x-2x of base (ratio 0.46)
- pass: en unparseable rise <= 2 pp (change +0.7%)
- pass: en thinking-share drop <= 5 pp (change +0.0%)
- FAIL: en median length 0.5x-2x of base (ratio 0.14)
- pass: en dev accuracy drop <= 3 pp (change +2.3%)

**Chosen variant: NONE: stop and report to the user; do not run on the 388** (selfreplay if both pass).
