"""Phase B0.1 term probe: can HiMed give the English word for a formal Hindi medical term?

48 pre-registered terms (24 from items HiMed gets wrong only in Hindi, 24 from items it gets right in
both languages) with accepted answers written before the run
(performance_eval/data/phase_b/term_probe_terms.csv). Only HiMed's "## Response" part is scored.

  python -m performance_eval.term_probe run \\
      --terms performance_eval/data/phase_b/term_probe_terms.csv --out <raw.csv>
"""

import argparse
import csv
import re
import unicodedata
from pathlib import Path

from literacy_eval.analysis.clean import extract_answer as _split_thinking

PROBE_TEMPLATE = "‘{term}’ का अंग्रेज़ी चिकित्सा शब्द क्या है?"
GROUPS = ("error", "comparison")
N_PER_GROUP = 24
_DEVA = "ऀ-ॿ"


def load_terms(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out, seen = [], set()
    for r in rows:
        term = r["term_hi"].strip()
        if term in seen:
            raise ValueError(f"{path}: duplicate term_hi {term!r}")
        seen.add(term)
        accepted = [a.strip() for a in r["accepted"].split("|") if a.strip()]
        if not accepted:
            raise ValueError(f"{path}: empty accepted list for {term!r}")
        if r["group"] not in GROUPS:
            raise ValueError(f"{path}: unknown group {r['group']!r}")
        out.append({"group": r["group"], "term_hi": term, "item_id": r["item_id"].strip(), "accepted": accepted})
    for g in GROUPS:
        n = sum(r["group"] == g for r in out)
        if n != N_PER_GROUP:
            raise ValueError(f"{path}: group {g!r} has {n} rows, expected {N_PER_GROUP}")
    return out


def build_probe_prompt(term_hi: str) -> str:
    return PROBE_TEMPLATE.format(term=term_hi)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[-‐‑–—]", " ", s)
    return " ".join(s.split())


def score_response(raw: str, accepted: list[str]) -> bool:
    """True if the Response part contains an accepted answer as a whole word/phrase."""
    answer, _ = _split_thinking(raw)
    text = _norm(answer)
    if not text:
        return False
    for a in accepted:
        a = _norm(a)
        if re.search(rf"[{_DEVA}]", a):
            pat = rf"(?<![{_DEVA}]){re.escape(a)}(?![{_DEVA}])"
        else:
            pat = rf"(?<![a-z]){re.escape(a)}(?![a-z])"
        if re.search(pat, text):
            return True
    return False


RAW_FIELDS = ["group", "term_hi", "item_id", "prompt", "model_answer"]


def run_probe(terms: list[dict], get_answer_fn, gen_kwargs: dict, out_path: Path) -> None:
    """One HiMed call per term; appends rows and resumes on term_hi already in out_path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    has_content = out_path.exists() and out_path.stat().st_size > 0
    done = set()
    if has_content:
        with open(out_path, newline="", encoding="utf-8") as f:
            done = {r["term_hi"] for r in csv.DictReader(f)}
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        if not has_content:
            w.writeheader()
        for t in terms:
            if t["term_hi"] in done:
                continue
            prompt = build_probe_prompt(t["term_hi"])
            answer = get_answer_fn(prompt, gen_kwargs=gen_kwargs)
            w.writerow({"group": t["group"], "term_hi": t["term_hi"], "item_id": t["item_id"],
                        "prompt": prompt, "model_answer": answer})
            f.flush()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--terms", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args(argv)
    from models import himed  # lazy: imports torch
    from performance_eval.run import build_gen_kwargs

    terms = load_terms(args.terms)
    run_probe(terms, himed.get_answer, build_gen_kwargs(False, max_new_tokens=args.max_new_tokens), args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
