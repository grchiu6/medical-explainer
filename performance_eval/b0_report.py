"""Phase B0 report: term probe (B0.1) + inline-gloss glossary in the prompt (B0.2), with the verdicts fixed
in performance_eval/docs/2026-11-30-phase-b-term-pair-sft-design.md before any run.

  python -m performance_eval.b0_report \\
      --terms performance_eval/data/phase_b/term_probe_terms.csv \\
      --probe-raw <himed_term_probe_raw.csv> \\
      --baseline-raw <himed_c0_baseline_raw.csv> --glossed-raw <himed_c0_gloss_gemini_raw.csv> \\
      --glossed-items performance_eval/data/phase_b/glossed_items_gemini.jsonl \\
      --out performance_eval/analysis_outputs/phase_b/b0_report.md
"""

import argparse
import csv
import json
import tempfile
from pathlib import Path

from scipy.stats import fisher_exact

from literacy_eval.analysis.clean import extract_answer as _split_thinking
from performance_eval.analyze import compare_conditions, score_raw_csv
from performance_eval.term_probe import GROUPS, load_terms, score_response

ALPHA = 0.05
STRONG_ACC = 0.70
NO_SUPPORT = "no support: stop and discuss before building the term list"


def glossary_verdict(delta: float, p: float, acc: float) -> str:
    if p < ALPHA and delta > 0:
        return "strong support" if acc >= STRONG_ACC else "support"
    return NO_SUPPORT


def probe_reading(err_acc: float, cmp_acc: float, p: float) -> str:
    if p < ALPHA and err_acc < 0.5 and cmp_acc >= 0.7:
        return "strong support for term training"
    if err_acc >= 0.7 and cmp_acc >= 0.7:
        return "known in isolation, not used in context: keep B + A, shift mix toward usage (B)"
    return "inconclusive (n = 24 per group)"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build_report(terms_path, probe_raw, baseline_raw, glossed_raw, glossed_items, work_dir) -> tuple[str, dict]:
    work_dir = Path(work_dir)
    terms = {t["term_hi"]: t for t in load_terms(Path(terms_path))}
    with open(probe_raw, newline="", encoding="utf-8") as f:
        probe_rows = list(csv.DictReader(f))
    scored_probe = []
    for r in probe_rows:
        t = terms[r["term_hi"]]
        scored_probe.append({**r, "accepted": t["accepted"], "correct": score_response(r["model_answer"], t["accepted"])})
    probe = {}
    for g in GROUPS:
        rows = [r for r in scored_probe if r["group"] == g]
        n_expected = sum(t["group"] == g for t in terms.values())
        if len(rows) != n_expected:
            raise ValueError(f"probe CSV has {len(rows)} {g!r} rows, expected {n_expected} (24 per group); "
                             "is the probe run complete?")
        probe[g] = {"n": len(rows), "correct": sum(r["correct"] for r in rows),
                    "no_response": sum(not _split_thinking(r["model_answer"])[0] for r in rows)}
        probe[g]["acc"] = probe[g]["correct"] / probe[g]["n"]
    e, c = probe["error"], probe["comparison"]
    _, fisher_p = fisher_exact([[e["correct"], e["n"] - e["correct"]], [c["correct"], c["n"] - c["correct"]]])
    reading = probe_reading(e["acc"], c["acc"], fisher_p)

    recs = [json.loads(line) for line in Path(glossed_items).read_text(encoding="utf-8").splitlines() if line.strip()]
    failed = {r["item_id"] for r in recs if not r["gloss_ok"]}
    base = [r for r in score_raw_csv(Path(baseline_raw), "first_letter", work_dir / "b0_baseline_scored.csv")
            if r["item_id"] not in failed]
    gl = [r for r in score_raw_csv(Path(glossed_raw), "first_letter", work_dir / "b0_glossed_scored.csv")
          if r["item_id"] not in failed]
    gl_ids = {r["item_id"] for r in gl}
    expected_ids = {r["item_id"] for r in recs} - failed
    if gl_ids != expected_ids:
        raise ValueError(f"glossed run has {len(gl_ids)} scored items, expected {len(expected_ids)} "
                         f"(the glossed-items JSONL minus gloss failures); is the run complete?")
    cmp_ = compare_conditions(base, gl)
    if cmp_["n_paired"] != len(expected_ids):
        raise ValueError(f"only {cmp_['n_paired']} of {len(expected_ids)} glossed run items are in the baseline")
    ids = {r["item_id"] for r in base} & {r["item_id"] for r in gl}
    acc_base = sum(bool(r["is_correct"]) for r in base if r["item_id"] in ids) / max(len(ids), 1)
    acc_gl = sum(bool(r["is_correct"]) for r in gl if r["item_id"] in ids) / max(len(ids), 1)
    unparsed_gl = sum(not r["parsed_letter"] for r in gl if r["item_id"] in ids) / max(len(ids), 1)
    verdict = glossary_verdict(cmp_["accuracy_delta"], cmp_["mcnemar_p"], acc_gl)

    lines = [
        "# Phase B0: direction pre-checks",
        "",
        "Design: `performance_eval/docs/2026-11-30-phase-b-term-pair-sft-design.md` (B0). Model: HiMed-8B, greedy,",
        "default Hindi system message. Terms come from the test items; diagnostic only, nothing was trained on them.",
        "",
        "## B0.1 Term probe",
        "",
        "| group | n | correct | % | no Response (cut off while thinking; scored wrong) |",
        "|---|---|---|---|---|",
        *[f"| {g} | {probe[g]['n']} | {probe[g]['correct']} | {_pct(probe[g]['acc'])} | {probe[g]['no_response']} |"
          for g in GROUPS],
        "",
        f"Fisher's exact test p = {fisher_p:.4g}. **Reading: {reading}.**",
        "",
        "Comparison-group terms and accepted answers: single LLM rater, written before the probe ran. Many comparison",
        "terms sit in distractor options, while error-group terms carry the answer.",
        "",
        "## B0.2 Inline glosses in the prompt",
        "",
        "| baseline | glossed | Δ | flips (+/−) | McNemar p | n paired | gloss failures excluded | glossed unparseable |",
        "|---|---|---|---|---|---|---|---|",
        f"| {_pct(acc_base)} | {_pct(acc_gl)} | {100 * cmp_['accuracy_delta']:+.1f} pp | "
        f"+{cmp_['only_new_correct']} / −{cmp_['only_prior_correct']} | {cmp_['mcnemar_p']:.4g} | {cmp_['n_paired']} | "
        f"{len(failed)} | {_pct(unparsed_gl)} |",
        "",
        f"**Verdict (fixed bar: significant and Δ > 0 = support; ≥ 70% = strong support): {verdict}.**",
        "",
        "Both arms are re-scored here with the current scorer, so the baseline may differ slightly from older reports.",
        "Gemini chose which words to gloss (single LLM, no human check); it also glossed some common words.",
        "",
        "## Probe responses",
        "",
        "| group | term | accepted | Response | correct |",
        "|---|---|---|---|---|",
    ]
    for r in scored_probe:
        resp = _split_thinking(r["model_answer"])[0].replace("\n", " ").replace("|", "/")[:80]
        lines.append(f"| {r['group']} | {r['term_hi']} | {' / '.join(r['accepted'][:3])} | {resp} | "
                     f"{'✓' if r['correct'] else '✗'} |")
    summary = {"probe": probe, "fisher_p": fisher_p, "probe_reading": reading, "n_paired": cmp_["n_paired"],
               "gloss_failed": len(failed), "acc_base": acc_base, "acc_glossed": acc_gl,
               "delta": cmp_["accuracy_delta"], "mcnemar_p": cmp_["mcnemar_p"], "verdict": verdict}
    return "\n".join(lines) + "\n", summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--terms", "--probe-raw", "--baseline-raw", "--glossed-raw", "--glossed-items", "--out"):
        ap.add_argument(a, type=Path, required=True)
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        md, summary = build_report(args.terms, args.probe_raw, args.baseline_raw, args.glossed_raw,
                                   args.glossed_items, tmp)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "probe"}, indent=1, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
