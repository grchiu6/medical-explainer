"""Phase B attempt 2: format check that picks the replay variant WITHOUT touching the 388 MILU items.

  python -m performance_eval.term_sft.format_check devsets                       # no GPU; writes the two dev sets
  python -m performance_eval.term_sft.format_check run --label base --out-dir D  # GPU: base HiMed on both dev sets
  python -m performance_eval.term_sft.format_check run --label selfreplay --adapter-run <term_sft_95_selfreplay dir> ...
  python -m performance_eval.term_sft.format_check compare --dir D               # no GPU; applies the pass rules

Dev sets (300 each, seed 42, rendered with performance_eval.prompts.build_prompt, the builder run.py uses):
  Hindi:   OpenAI MMMLU Hindi (human-translated MMLU, with answer key), subjects HI_SUBJECTS, 8-gram-decontaminated
           against the 388 items. (Until 2026-12-09 this was HiMed-West_Corpus MCQs: no answer key, gloss-heavy machine
           Hindi on which base HiMed was 37% unparseable vs 1.5% on the 388, so it was replaced.)
  English: MedMCQA validation items (4 options, with answer key), language="en" prompt.
"""

import argparse
import json
import random
import statistics
from pathlib import Path

from performance_eval.term_sft.english_terms import DATA

SEED = 42
N_DEV = 300
DEV = {"hi": DATA / "format_dev_hi.jsonl", "en": DATA / "format_dev_en.jsonl"}
REPORT = Path("performance_eval/analysis_outputs/phase_b/b8_format_check.md")
VARIANTS = ("selfreplay", "noreplay")  # preference order when both pass
# Attempt 3 (design 2026-12-10-phase-b-attempt3-mcq-replay-design.md): among passing variants, the higher Hindi dev
# accuracy wins; a gap under TIE_PP goes to mcqall (its gain can be credited to the terms directly).
ATTEMPT3 = ("mcqall", "mcqcorrect")
TIE_PP = 0.03
REPORT3 = Path("performance_eval/analysis_outputs/phase_b/b9_format_check.md")
# Hindi dev source (2026-12-09): OpenAI MMMLU, human-translated MMLU, MIT; pinned revision.
MMMLU = ("openai/MMMLU", "test/mmlu_HI-IN.csv", "325a01dc3e173cac1578df94120499aaca2e2504")
# Medical subjects whose question length matches MILU's (median 64-76 vs 60 chars). Left out: professional_medicine
# (long vignettes, median 580), college_medicine (long passages), the biology subjects.
HI_SUBJECTS = ("anatomy", "clinical_knowledge", "medical_genetics", "nutrition", "virology")
# Comparability gate (set before any run): base HiMed's Hindi dev accuracy must be within this many pp of its
# 63.4% on the 388 for the Hindi set to count as MILU-like; otherwise stop and report.
BASE_HI_ACC_388, COMPARABLE_PP = 0.634, 0.10

def _item(item_id: str, question: str, options: dict, answer: str | None, language: str, raw: str | None = None) -> dict:
    from performance_eval.data_milu import _format_qwo
    from performance_eval.prompts import build_prompt

    qwo = _format_qwo(question, options)
    return {"id": item_id, "language": language, "question_with_options": qwo, "answer_letter": answer,
            "n_options": len(options), "raw_prompt": raw, "user": build_prompt(qwo, len(options), language=language)}


def build_hi(rows: list[dict], grams: set, n: int, rng: random.Random) -> list[dict]:
    """MMMLU Hindi rows (columns '', Question, A-D, Answer, Subject) in HI_SUBJECTS, 8-gram-decontaminated vs the 388."""
    from performance_eval.data_milu import _clean
    from performance_eval.term_sft.build_sft import ngram_overlap

    ok = [r for r in rows if r.get("Subject") in HI_SUBJECTS and r.get("Answer") in ("A", "B", "C", "D")
          and all(isinstance(r.get(k), str) and r[k].strip() for k in ("Question", "A", "B", "C", "D"))
          and not ngram_overlap(" ".join(r[k] for k in ("Question", "A", "B", "C", "D")), grams)]
    rng.shuffle(ok)
    return [_item(f"mmmlu_hi:{r['Subject']}:{r['']}", _clean(r["Question"]), {l: _clean(r[l]) for l in "ABCD"},
                  r["Answer"], "hi") for r in ok[:n]]


def build_en(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    from performance_eval.data_milu import _clean

    ok = [r for r in rows if all(isinstance(r.get(k), str) and r[k].strip() for k in ("question", "opa", "opb", "opc", "opd"))
          and r.get("cop") in (0, 1, 2, 3)]
    rng.shuffle(ok)
    return [_item(f"fden:{r['id']}", _clean(r["question"]), {l: _clean(r[f"op{l.lower()}"]) for l in "ABCD"},
                  "ABCD"[r["cop"]], "en") for r in ok[:n]]


def cmd_devsets(args) -> None:
    import csv

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    from performance_eval.gloss_items import _test_items
    from performance_eval.term_sft.build_sft import test_ngrams

    grams = test_ngrams(_test_items([Path("performance_eval/data/excluded_items.csv"),
                                     Path("performance_eval/data/bad_translation_items.csv")], None))
    path = hf_hub_download(MMMLU[0], MMMLU[1], repo_type="dataset", revision=MMMLU[2])
    with open(path, encoding="utf-8", newline="") as f:
        hi = build_hi(list(csv.DictReader(f)), grams, N_DEV, random.Random(SEED))
    en = build_en(list(load_dataset("openlifescienceai/medmcqa", split="validation")), N_DEV, random.Random(SEED))
    for lang, rows in (("hi", hi), ("en", en)):
        DEV[lang].write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{lang}: {len(rows)} items -> {DEV[lang]}")


# ---------- metrics and pass rules (pure) ----------

def summarize(rows: list[dict], has_key: bool) -> dict:
    """rows: generation rows (text, n_new_tokens, hit_limit, answer_letter, n_options)."""
    from performance_eval.score import score_rows

    scored = score_rows([{"item_id": r["id"], "reference_answer": r["answer_letter"] or "A", "n_options": r["n_options"],
                          "model_answer": r["text"]} for r in rows], "first_letter")
    n = len(rows)
    share = lambda f: sum(map(f, rows)) / n  # noqa: E731
    return {"n": n,
            "unparseable": sum(s["parsed_letter"] is None for s in scored) / n,
            "response_share": share(lambda r: "## Response" in r["text"]),
            "thinking_share": share(lambda r: "## Thinking" in r["text"]),
            "hit_limit_share": share(lambda r: r["hit_limit"]),
            "median_chars": statistics.median(len(r["text"]) for r in rows),
            "accuracy": (sum(s["is_correct"] for s in scored) / n) if has_key else None}


def check(base: dict, cand: dict) -> dict:
    """Pass rules vs base HiMed on the same dev items. base/cand = {"hi": summary, "en": summary}.
    Returns {rule: (passed, value)}; all values are fractions (pp = value * 100) except the length ratio."""
    eps = 1e-9
    res = {}
    for lang in ("hi", "en"):
        b, c = base[lang], cand[lang]
        res[f"{lang} unparseable rise <= 2 pp"] = (c["unparseable"] - b["unparseable"] <= 0.02 + eps,
                                                   c["unparseable"] - b["unparseable"])
        res[f"{lang} thinking-share drop <= 5 pp"] = (b["thinking_share"] - c["thinking_share"] <= 0.05 + eps,
                                                      c["thinking_share"] - b["thinking_share"])
        ratio = c["median_chars"] / b["median_chars"] if b["median_chars"] else float("inf")
        res[f"{lang} median length 0.5x-2x of base"] = (0.5 - eps <= ratio <= 2 + eps, ratio)
    res["en dev accuracy drop <= 3 pp"] = (base["en"]["accuracy"] - cand["en"]["accuracy"] <= 0.03 + eps,
                                           cand["en"]["accuracy"] - base["en"]["accuracy"])
    return res


def hi_comparable(base: dict) -> bool:
    """Base HiMed's Hindi dev accuracy within COMPARABLE_PP of its accuracy on the 388 (pre-set gate)."""
    acc = base["hi"]["accuracy"]
    return acc is not None and abs(acc - BASE_HI_ACC_388) <= COMPARABLE_PP + 1e-9


def choose(results: dict[str, dict]) -> str | None:
    """results: variant -> check() output. selfreplay if it passes every rule, else noreplay if it does, else None."""
    for v in VARIANTS:
        if v in results and all(ok for ok, _ in results[v].values()):
            return v
    return None


def choose_by_accuracy(results: dict[str, dict], cands: dict[str, dict]) -> str | None:
    """Attempt 3. results: variant -> check() output; cands: variant -> summary. None if no variant passes."""
    passing = [v for v in ATTEMPT3 if v in results and all(ok for ok, _ in results[v].values())]
    if len(passing) < 2:
        return passing[0] if passing else None
    gap = cands["mcqcorrect"]["hi"]["accuracy"] - cands["mcqall"]["hi"]["accuracy"]
    return "mcqcorrect" if gap >= TIE_PP - 1e-9 else "mcqall"


# ---------- GPU run ----------

def resolve_adapter(run_dir: Path) -> Path:
    sel = json.loads((run_dir / "selection.json").read_text())
    return run_dir / sel["best"]["checkpoint"]


def cmd_run(args) -> None:
    from performance_eval.term_sft import gen

    adapter = resolve_adapter(args.adapter_run) if args.adapter_run else None
    print(f"label={args.label} adapter={adapter}", flush=True)
    model, tok = gen.load(str(adapter) if adapter else None)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"label": args.label, "adapter": str(adapter) if adapter else None}
    for lang in ("hi", "en"):
        items = [json.loads(l) for l in DEV[lang].read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]
        out = args.out_dir / f"{args.label}_{lang}.jsonl"
        gen.generate_resumable(items, out, model, tok, args.batch_size)
        rows = [r for r in gen.read_jsonl(out) if r["id"] in {i["id"] for i in items}]
        summary[lang] = summarize(rows, has_key=True)
    (args.out_dir / f"{args.label}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def cmd_compare(args) -> None:
    load = lambda label: json.loads((args.dir / f"{label}_summary.json").read_text())  # noqa: E731
    base = load("base")
    variants = ATTEMPT3 if args.attempt == 3 else VARIANTS
    missing = [f"{v}_summary.json" for v in variants if not (args.dir / f"{v}_summary.json").exists()]
    if args.attempt == 3 and missing:  # the accuracy rule compares both variants; never choose with one missing
        raise SystemExit(f"missing {', '.join(missing)} in {args.dir}: run/copy both format checks first")
    cands = {v: load(v) for v in variants if (args.dir / f"{v}_summary.json").exists()}
    results = {v: check(base, c) for v, c in cands.items()}
    # 2026-12-09 (user decision, before any variant was checked): base failed the gate (46%), but its Hindi format
    # matches MILU's, and the Hindi set feeds only format rules, so the gate is reported, not used to block the pick.
    pick = choose_by_accuracy(results, cands) if args.attempt == 3 else choose(results)
    pct = lambda x: "n/a" if x is None else f"{x:.1%}"  # noqa: E731
    title = ("# B9 format check (Phase B attempt 3; no 388 items)" if args.attempt == 3
             else "# B8 format check (Phase B attempt 2; no 388 items)")
    lines = [title, "",
             "Dev sets: 300 Hindi MMMLU items (anatomy, clinical knowledge, medical genetics, nutrition, virology), "
             "300 English MedMCQA validation items.",
             f"Hindi comparability gate: base HiMed Hindi dev accuracy {pct(base['hi']['accuracy'])} vs {BASE_HI_ACC_388:.1%} "
             f"on the 388 -> {'MILU-like' if hi_comparable(base) else 'harder than MILU; accepted 2026-12-09 for format rules only (Hindi accuracy is descriptive)'}.",
             "Checkpoint per variant = its own `selection.json` best; greedy, 1,024 new tokens.", "",
             "| model | set | unparseable | has `## Response` | hit token limit | has `## Thinking` | median chars | accuracy |",
             "|---|---|---|---|---|---|---|---|"]
    for label, s in {"base HiMed": base, **cands}.items():
        for lang in ("hi", "en"):
            m = s[lang]
            lines.append(f"| {label} | {lang} | {pct(m['unparseable'])} | {pct(m['response_share'])} | {pct(m['hit_limit_share'])} "
                         f"| {pct(m['thinking_share'])} | {m['median_chars']:.0f} | {pct(m['accuracy'])} |")
    lines += ["", "## Pass rules (vs base HiMed on the same dev items)", ""]
    for v, res in results.items():
        lines.append(f"**{v}**: {'PASS' if all(ok for ok, _ in res.values()) else 'FAIL'}")
        lines += [f"- {'pass' if ok else 'FAIL'}: {rule} (change {val:+.1%})" if "length" not in rule
                  else f"- {'pass' if ok else 'FAIL'}: {rule} (ratio {val:.2f})" for rule, (ok, val) in res.items()]
        lines.append("")
    rule = (f" (rule: among passing variants, higher Hindi dev accuracy; gap < {TIE_PP * 100:.0f} pp -> mcqall)"
            if args.attempt == 3 else " (selfreplay if both pass).")
    lines.append(f"**Chosen variant: {pick or 'NONE: stop and report to the user; do not run on the 388'}**{rule}")
    if args.attempt == 3 and len(cands) == 2:
        gap = cands["mcqcorrect"]["hi"]["accuracy"] - cands["mcqall"]["hi"]["accuracy"]
        lines.append(f"Hindi dev accuracy gap (mcqcorrect - mcqall): {gap * 100:+.1f} pp.")
    report = args.report or (REPORT3 if args.attempt == 3 else REPORT)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devsets")
    r = sub.add_parser("run")
    r.add_argument("--label", required=True, choices=["base", *VARIANTS, *ATTEMPT3])
    r.add_argument("--adapter-run", type=Path, default=None, help="the 95-percent training dir (has selection.json); omit for base")
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--batch-size", type=int, default=32)
    r.add_argument("--limit", type=int, default=None, help="smoke test: first N items per set")
    c = sub.add_parser("compare")
    c.add_argument("--dir", type=Path, required=True)
    c.add_argument("--attempt", type=int, choices=[2, 3], default=2)
    c.add_argument("--report", type=Path, default=None, help="default: b8_format_check.md (2) / b9_format_check.md (3)")
    args = ap.parse_args(argv)
    if args.cmd == "run" and (args.label == "base") == (args.adapter_run is not None):
        ap.error("--label base takes no --adapter-run; a variant label needs --adapter-run")
    {"devsets": cmd_devsets, "run": cmd_run, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
