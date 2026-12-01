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
