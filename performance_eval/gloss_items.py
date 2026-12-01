"""Phase B0.2: insert English glosses after formal Hindi medical terms in the 388 MILU items.

Gemini adds "(English term)" after each formal/Sanskritized term and must change nothing else; an item is
kept only if removing the new parentheticals gives back the original text exactly (after 3 failed
attempts the original, unglossed text is written with gloss_ok: false and the report excludes it).

  GEMINI_BUDGET_USD=8.22 python -m performance_eval.gloss_items run \\
      --out performance_eval/data/phase_b/glossed_items_gemini.jsonl \\
      --exclude-file performance_eval/data/excluded_items.csv \\
      --exclude-file performance_eval/data/bad_translation_items.csv
"""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

PROMPT_TEMPLATE = """Below is a Hindi multiple-choice question as JSON. After each formal or Sanskritized Hindi medical or
scientific term (for example अस्थिसुषिरता, विषाणु, प्रतिजैविक), insert its standard English term in
parentheses, like: अस्थिसुषिरता (osteoporosis). Do not gloss everyday words, names, numbers, words
already in English, Devanagari transliterations of English words, or words already followed by English
in parentheses. Change NOTHING else: keep every other character, space and punctuation exactly as in the
original; do not translate, correct, or reorder anything. Return only JSON with the same keys:
{{"question": "...", "options": {{"A": "...", ...}}}}

Item:
{item_json}"""

MAX_ATTEMPTS = 3
# a parenthetical with at least one Latin letter and no Devanagari, plus the whitespace before it
_GLOSS_RE = re.compile(r"\s*\((?=[^()]*[A-Za-z])[^()ऀ-ॿ]*\)")


def strip_glosses(text: str) -> str:
    return " ".join(_GLOSS_RE.sub("", text).split())


def _glosses(text: str) -> Counter:
    return Counter(m.group(0).strip() for m in _GLOSS_RE.finditer(text))


def validate_gloss(item: dict, glossed: dict) -> tuple[bool, int]:
    """(ok, n_new_glosses): same option keys, same text once glosses are removed, original glosses kept."""
    if not isinstance(glossed.get("question"), str) or not isinstance(glossed.get("options"), dict):
        return False, 0
    if sorted(glossed["options"]) != sorted(item["options"]):
        return False, 0
    pairs = [(item["question"], glossed["question"])] + [
        (item["options"][k], glossed["options"][k]) for k in sorted(item["options"])]
    n_new = 0
    for orig, new in pairs:
        if not isinstance(new, str) or strip_glosses(orig) != strip_glosses(new):
            return False, 0
        g_orig, g_new = _glosses(orig), _glosses(new)
        if g_orig - g_new:  # an original parenthetical was dropped
            return False, 0
        n_new += sum((g_new - g_orig).values())
    return True, n_new


def build_gloss_prompt(item: dict) -> str:
    item_json = json.dumps({"question": item["question"], "options": item["options"]}, ensure_ascii=False)
    return PROMPT_TEMPLATE.format(item_json=item_json)


def _parse(text: str) -> dict | None:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def gloss_all(items: list[dict], call_fn, out_path: Path) -> None:
    """Gloss each item with call_fn(prompt) -> str; append one JSON line per item; resume by item_id."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(line)["item_id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    with open(out_path, "a", encoding="utf-8") as f:
        for item in items:
            if item["id"] in done:
                continue
            prompt = build_gloss_prompt(item)
            rec = None
            for attempt in range(1, MAX_ATTEMPTS + 1):
                data = _parse(call_fn(prompt))
                ok, n = validate_gloss(item, data) if data is not None else (False, 0)
                if ok:
                    rec = {"question": data["question"], "options": {k: data["options"][k] for k in sorted(item["options"])},
                           "gloss_ok": True, "n_glosses": n, "attempts": attempt}
                    break
            if rec is None:
                rec = {"question": item["question"], "options": dict(item["options"]),
                       "gloss_ok": False, "n_glosses": 0, "attempts": MAX_ATTEMPTS}
            f.write(json.dumps({"item_id": item["id"], **rec}, ensure_ascii=False) + "\n")
            f.flush()


def _test_items(exclude_files: list[Path], limit: int | None) -> list[dict]:
    """The same test items as performance_eval.run (split seed 42, few-shot pool 10, exclusions)."""
    from dotenv import load_dotenv

    from performance_eval.data_milu import load_milu_hindi_medicine, split_test_fewshot
    from performance_eval.exclusions import apply_exclusions, load_exclusions

    load_dotenv()
    items = load_milu_hindi_medicine(hf_token=os.environ.get("HF_TOKEN"))
    test, _ = split_test_fewshot(items, fewshot_n=10, seed=42)
    for p in exclude_files:
        test = apply_exclusions(test, load_exclusions(p))
    return test[:limit] if limit is not None else test


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--exclude-file", type=Path, action="append", default=[])
    r.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    from models import gemini_flash as gf

    items = _test_items(args.exclude_file, args.limit)
    print(f"{len(items)} items")
    gloss_all(items, gf.get_answer, args.out)
    recs = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines() if line.strip()]
    ok = sum(r["gloss_ok"] for r in recs)
    print(f"records {len(recs)}; gloss_ok {ok}; failed {len(recs) - ok}; "
          f"total glosses {sum(r['n_glosses'] for r in recs)}; items with 0 glosses "
          f"{sum(1 for r in recs if r['gloss_ok'] and r['n_glosses'] == 0)}; "
          f"running Gemini total ${gf.total_cost():.4f}")


if __name__ == "__main__":
    main()
