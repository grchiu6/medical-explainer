"""Phase B2: formal Hindi variants for the B1 English terms (Gemini 3.8 Flash, temperature 0, thinking LOW).

  GEMINI_BUDGET_USD=8.22 python -m performance_eval.term_sft.hindi_variants check24   # gate: >= 15/24
  GEMINI_BUDGET_USD=8.22 python -m performance_eval.term_sft.hindi_variants run
"""

import argparse
import csv
import json
from pathlib import Path

from performance_eval.cstt_glossary import hi_letters
from performance_eval.term_sft.english_terms import DATA, RAW, load_english_terms
from performance_eval.term_sft.gemini_json import StageBudget, normalize_en, run_batches

# design doc B2, verbatim (tested 2026-11-30)
VARIANT_PROMPT = """For each English medical/science term below, give the Hindi term(s) a Hindi-medium student
would see in Indian textbooks and competitive exams. Prefer the formal (shuddh/Sanskritized) Hindi term;
list up to 3 variants per term, most standard first. Do not give only a Devanagari transliteration of the
English word unless no Hindi term exists.
Return JSON: {"<english term>": ["variant1", "variant2", ...], ...}

Terms:
{terms}

Return only the JSON object."""

BATCH = 25
STAGE_CAP = 0.70
GATE = 15
OUT = DATA / "hindi_variants.jsonl"


def build_variant_prompt(terms: list[str]) -> str:
    return VARIANT_PROMPT.replace("{terms}", "\n".join(terms))


def collect_variants(raw_records, terms: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    """Variants per requested term (keys matched after normalize_en), and the terms with none."""
    by_norm = {}
    for rec in raw_records:
        data = rec.get("data")
        if not isinstance(data, dict):
            continue
        for k, vs in data.items():
            if not isinstance(vs, list):
                vs = [vs]
            clean = by_norm.setdefault(normalize_en(k), [])
            for v in vs:
                if isinstance(v, str) and v.strip() and v.strip() not in clean:
                    clean.append(v.strip())
    found, missing = {}, []
    for t in terms:
        vs = by_norm.get(normalize_en(t))
        if vs:
            found[t] = vs
        else:
            missing.append(t)
    return found, missing


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _budget() -> StageBudget:
    """One B2 cap across check24 and run: the start total is stored on first use."""
    start_file = RAW / "b2_stage_start.json"
    b = StageBudget(STAGE_CAP)
    if start_file.exists():
        b.start = json.loads(start_file.read_text())["total_at_start"]
    else:
        start_file.parent.mkdir(parents=True, exist_ok=True)
        start_file.write_text(json.dumps({"total_at_start": b.start}))
    return b


def cmd_check24(args) -> None:
    from models import gemini_flash as gf

    rows = [r for r in csv.DictReader(open(DATA / "term_probe_terms.csv", encoding="utf-8")) if r["group"] == "error"]
    en = [r["accepted"].split("|")[0] for r in rows]
    raw = RAW / "b2_check24_raw.jsonl"
    run_batches([("check24", build_variant_prompt(en))], gf.get_answer, raw, _budget())
    found, _ = collect_variants(_read(raw), en)
    hits = []
    for r, e in zip(rows, en):
        ok = any(hi_letters(v) == hi_letters(r["term_hi"]) for v in found.get(e, []))
        hits.append(ok)
        print(f"{'HIT ' if ok else 'miss'} {e:<28} MILU {r['term_hi']:<16} Gemini {found.get(e, [])}")
    n = sum(hits)
    print(f"check24: {n}/24 strict (gate >= {GATE})")
    (RAW / "b2_check24_result.json").write_text(json.dumps({"hits": n, "of": 24, "gate": GATE}))
    if n < GATE:
        raise SystemExit("gate failed: stop and report before generating the full list")


def cmd_run(args) -> None:
    from models import gemini_flash as gf

    res = json.loads((RAW / "b2_check24_result.json").read_text())
    if res["hits"] < GATE:
        raise SystemExit("check24 gate not passed")
    terms = [t["en"] for t in load_english_terms()]
    budget = _budget()
    raw = RAW / "b2_variants_raw.jsonl"
    batches = [(f"b{i // BATCH}", build_variant_prompt(terms[i:i + BATCH])) for i in range(0, len(terms), BATCH)]
    run_batches(batches, gf.get_answer, raw, budget)
    found, missing = collect_variants(_read(raw), terms)
    if missing:  # one retry pass for terms Gemini skipped or renamed
        retry = [(f"retry{i // BATCH}", build_variant_prompt(missing[i:i + BATCH])) for i in range(0, len(missing), BATCH)]
        run_batches(retry, gf.get_answer, raw, budget)
        found, missing = collect_variants(_read(raw), terms)
    with open(OUT, "w", encoding="utf-8") as f:
        for t in terms:
            f.write(json.dumps({"en": t, "variants": found.get(t, [])}, ensure_ascii=False) + "\n")
    n_var = sum(len(v) for v in found.values())
    lines = [
        "# B2 Hindi variants", "",
        f"Model: {gf.MODEL_ID}, temperature 0, thinking LOW, batches of {BATCH}; prompt = design doc B2 verbatim.",
        f"Gate (24 Phase A key terms, strict letter match to MILU's word): {res['hits']}/24 (needed >= {GATE}).", "",
        f"- Terms: {len(terms)}; with >= 1 variant: {len(found)}; with none after one retry: {len(missing)}",
        f"- Variants: {n_var} (mean {n_var / max(len(found), 1):.2f} per term)",
        f"- B2 stage spend ${budget.spent():.3f} (cap ${STAGE_CAP}); Gemini running total ${gf.total_cost():.2f}", "",
        "Terms with no variant: " + (", ".join(missing[:60]) + (" …" if len(missing) > 60 else "") if missing else "none"),
        "", "Single LLM source; no human Hindi review.",
    ]
    Path("performance_eval/analysis_outputs/phase_b/b2_variants.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:9]))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check24")
    sub.add_parser("run")
    args = ap.parse_args(argv)
    {"check24": cmd_check24, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
