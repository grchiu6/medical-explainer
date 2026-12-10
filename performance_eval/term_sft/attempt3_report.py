"""Phase B attempt 3: verdict on the 388 MILU items, fixed in code before any attempt-3 scoring
(design performance_eval/docs/2026-12-10-phase-b-attempt3-mcq-replay-design.md, "Scoring on the 388").

  python -m performance_eval.term_sft.attempt3_report --chosen mcqall \\
      --base-hi <himed_c0_baseline_raw.csv> --base-en <himed_c0_en_google_raw.csv> \\
      --cand-hi <himed_lora_c0_baseline_attempt3_raw.csv> --cand-en <himed_lora_c0_en_google_attempt3_raw.csv> \\
      [--control-hi <..._attempt3_control_raw.csv> --control-en <...>] --out <md>

Guards (chosen model vs base HiMed): English accuracy drop <= 3 pp, Hindi unparseable rise <= 2 pp, Hindi
`## Thinking` share drop <= 5 pp. Success: exact McNemar p < ALPHA and delta > 0 on the Hindi 388, where the
comparison is chosen vs base for `mcqall` and chosen vs the replay-only control for `mcqcorrect` (the control isolates
the terms from training on the model's own correct answers). ALPHA = 0.025: Bonferroni for two scored attempts
(attempt 1 and this one). first_letter scoring, as in every earlier Phase B report.
"""

import argparse
import tempfile
from pathlib import Path

ALPHA = 0.025
EPS = 1e-9
# Stored base runs predate the exclusions (489 rows); every run is cut to the kept items before comparing.
EXCLUDE = [Path("performance_eval/data/excluded_items.csv"), Path("performance_eval/data/bad_translation_items.csv")]


def summarize(scored: list[dict]) -> dict:
    n = len(scored)
    return {"n": n, "acc": sum(bool(r["is_correct"]) for r in scored) / n,
            "unparseable": sum(not r["parsed_letter"] for r in scored) / n,
            "thinking": sum("## Thinking" in r["model_answer"] for r in scored) / n}


def guards(base: dict, cand: dict) -> dict[str, tuple[bool, float]]:
    """base/cand = {"acc_hi", "acc_en", "unparseable_hi", "thinking_hi"} (fractions). Values are cand - base."""
    d = {k: cand[k] - base[k] for k in base}
    return {"English drop <= 3 pp": (d["acc_en"] >= -0.03 - EPS, d["acc_en"]),
            "Hindi unparseable rise <= 2 pp": (d["unparseable_hi"] <= 0.02 + EPS, d["unparseable_hi"]),
            "Hindi thinking drop <= 5 pp": (d["thinking_hi"] >= -0.05 - EPS, d["thinking_hi"])}


def verdict(guard_res: dict, primary: dict) -> str:
    """primary = analyze.compare_conditions output for the deciding comparison."""
    if not all(ok for ok, _ in guard_res.values()):
        return "does not count: guards fail"
    if primary["mcnemar_p"] < ALPHA and primary["accuracy_delta"] > 0:
        return "success"
    return "no significant gain"


def _score(path: Path, work: Path, name: str, excluded: set) -> list[dict]:
    from performance_eval.analyze import score_raw_csv

    return [r for r in score_raw_csv(path, "first_letter", work / f"{name}_scored.csv") if r["item_id"] not in excluded]


def _same_ids(ref: list[dict], other: list[dict], name: str) -> None:
    a, b = {r["item_id"] for r in ref}, {r["item_id"] for r in other}
    if a != b:
        raise SystemExit(f"{name}: {len(b)} items vs {len(a)} in the base run ({len(a - b)} missing); is it complete?")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--base-hi", "--base-en", "--cand-hi", "--cand-en"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--control-hi", type=Path)
    ap.add_argument("--control-en", type=Path)
    ap.add_argument("--chosen", required=True, choices=["mcqall", "mcqcorrect"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude-file", type=Path, action="append", default=None, help=f"default: {EXCLUDE}")
    args = ap.parse_args(argv)
    if args.chosen == "mcqcorrect" and not (args.control_hi and args.control_en):
        ap.error("mcqcorrect needs --control-hi and --control-en (the replay-only control runs)")

    from performance_eval.analyze import compare_conditions
    from performance_eval.exclusions import load_exclusions

    excluded = {i for p in (args.exclude_file or EXCLUDE) for i in load_exclusions(p)}

    work = Path(tempfile.mkdtemp())
    runs = {"base": (args.base_hi, args.base_en), "chosen": (args.cand_hi, args.cand_en)}
    if args.chosen == "mcqcorrect":
        runs["control"] = (args.control_hi, args.control_en)
    scored = {(m, l): _score(p, work, f"{m}_{l}", excluded) for m, ps in runs.items() for l, p in zip(("hi", "en"), ps)}
    for (m, l), rows in scored.items():
        if m != "base":
            _same_ids(scored[("base", l)], rows, f"{m} {l}")
    summ = {k: summarize(v) for k, v in scored.items()}
    g = {m: {"acc_hi": summ[(m, "hi")]["acc"], "acc_en": summ[(m, "en")]["acc"],
             "unparseable_hi": summ[(m, "hi")]["unparseable"], "thinking_hi": summ[(m, "hi")]["thinking"]} for m in runs}
    gres = guards(g["base"], g["chosen"])
    cmps = {"chosen vs base": compare_conditions(scored[("base", "hi")], scored[("chosen", "hi")])}
    if "control" in runs:
        cmps["chosen vs control (term effect)"] = compare_conditions(scored[("control", "hi")], scored[("chosen", "hi")])
        cmps["control vs base"] = compare_conditions(scored[("base", "hi")], scored[("control", "hi")])
    primary_name = "chosen vs control (term effect)" if args.chosen == "mcqcorrect" else "chosen vs base"
    v = verdict(gres, cmps[primary_name])

    pct = lambda x: f"{x:.1%}"  # noqa: E731
    lines = [f"# Phase B attempt 3 on the 388 (chosen variant: {args.chosen})", "",
             "Design: `performance_eval/docs/2026-12-10-phase-b-attempt3-mcq-replay-design.md`. first_letter scoring.", "",
             "| model | Hindi acc | English acc | Hindi unparseable | Hindi `## Thinking` | n |", "|---|---|---|---|---|---|"]
    lines += [f"| {m} | {pct(summ[(m, 'hi')]['acc'])} | {pct(summ[(m, 'en')]['acc'])} | "
              f"{pct(summ[(m, 'hi')]['unparseable'])} | {pct(summ[(m, 'hi')]['thinking'])} | {summ[(m, 'hi')]['n']} |"
              for m in runs]
    lines += ["", "## Guards (chosen vs base)", ""]
    lines += [f"- {'pass' if ok else 'FAIL'}: {rule} (change {val * 100:+.1f} pp)" for rule, (ok, val) in gres.items()]
    lines += ["", "## Paired comparisons (Hindi, exact McNemar)", "",
              "| comparison | Δ | flips (+/−) | p | n |", "|---|---|---|---|---|"]
    lines += [f"| {name}{' (decides)' if name == primary_name else ''} | {c['accuracy_delta'] * 100:+.1f} pp | "
              f"+{c['only_new_correct']} / −{c['only_prior_correct']} | {c['mcnemar_p']:.4g} | {c['n_paired']} |"
              for name, c in cmps.items()]
    lines += ["", f"**Verdict (p < {ALPHA}, Δ > 0, guards pass): {v}.**"]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
