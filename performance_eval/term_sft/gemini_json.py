"""Shared helpers for the Phase B Gemini stages: JSON parsing, per-stage spend cap, resumable batches.

Every call goes through models.gemini_flash (temperature 0, thinking LOW) and counts toward the global
running total; StageBudget additionally caps what one stage may spend, measured from the stage's start.
"""

import json
import re
from pathlib import Path

from models import gemini_flash as gf


def parse_json(text: str):
    """dict/list from a model answer (``` fences allowed), else None."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, (dict, list)) else None


class StageBudget:
    def __init__(self, cap_usd: float):
        self.cap = cap_usd
        self.start = gf.total_cost()

    def spent(self) -> float:
        return gf.total_cost() - self.start

    def check(self) -> None:
        spent = self.spent()
        if spent >= self.cap:
            raise gf.BudgetExceeded(f"stage spend ${spent:.4f} >= stage cap ${self.cap:.2f}")


def run_batches(batches: list[tuple[str, str]], call_fn, out_path: Path, budget: StageBudget,
                parse=parse_json) -> None:
    """Call call_fn(prompt) per (key, prompt); append {"key", "data"} to out_path; skip keys already there.

    One retry when the answer does not parse, then data = null. Prints the projected stage cost after the
    first billed batch (spend so far x number of batches still to run + already spent).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["key"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [(k, p) for k, p in batches if k not in done]
    print(f"{len(batches)} batches, {len(done)} already done, {len(todo)} to run")
    run_start = budget.spent()
    with open(out_path, "a", encoding="utf-8") as f:
        for i, (key, prompt) in enumerate(todo):
            budget.check()
            data = parse(call_fn(prompt))
            if data is None:
                data = parse(call_fn(prompt))
            f.write(json.dumps({"key": key, "data": data}, ensure_ascii=False) + "\n")
            f.flush()
            if i == 0:
                per = budget.spent() - run_start
                print(f"projected stage cost ≈ ${run_start + per * len(todo):.3f} (cap ${budget.cap:.2f})")
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(todo)} batches, stage spend ${budget.spent():.4f}")


# words that end in -s but are not plurals (or whose plural is the usual form of the term)
_NO_SINGULAR = {"diabetes", "herpes", "rabies", "scabies", "caries", "species", "series", "measles", "mumps",
                "rickets", "faeces", "feces", "lens", "pancreas", "tetanus", "ascites", "genitalia", "biceps",
                "triceps", "glottis", "testes", "aids", "hiv/aids", "physics", "genetics", "economics"}


def normalize_en(term: str) -> str:
    """Lowercase, trim quotes/punctuation, collapse spaces, naive plural -> singular on the last word."""
    t = " ".join(str(term).strip().strip("\"'`‘’“”.,;:()[]").lower().split())
    if not t:
        return t
    words = t.split(" ")
    w = words[-1]
    if w in _NO_SINGULAR:
        pass
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("ches", "shes", "xes", "sses")) and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is", "ics")) and len(w) > 3:
        w = w[:-1]
    words[-1] = w
    return " ".join(words)
