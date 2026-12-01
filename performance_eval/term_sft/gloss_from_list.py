"""Phase B5 (step 0 (b)): inline English glosses on the 388 items, taken only from the independent B3 term list.

Same output schema as glossed_items_gemini.jsonl, so it runs with `performance_eval.run --item-overrides`.
Only `kind == "b1"` entries are used (the random CSTT balance sample is excluded). Deterministic, no Gemini.

  python -m performance_eval.term_sft.gloss_from_list --out performance_eval/data/phase_b/glossed_items_list.jsonl \\
      --exclude-file performance_eval/data/excluded_items.csv --exclude-file performance_eval/data/bad_translation_items.csv
"""

import argparse
import json
import re
from pathlib import Path

from performance_eval.cstt_glossary import _DEVA, _SUFFIXES, clean_hi
from performance_eval.gloss_items import validate_gloss

_SUF = "|".join(map(re.escape, sorted(_SUFFIXES, key=len, reverse=True)))
_ALREADY = re.compile(r"\s*\((?=[^()]*[A-Za-z])[^()ऀ-ॿ]*\)")


def build_index(term_list: list[dict]) -> list[tuple[str, str]]:
    """(hi variant, English) for b1 entries, longest variant first. A variant listed under several English
    terms gets the one where it is listed earliest (most standard), then highest medmcqa_df, then alphabetical."""
    best = {}
    for e in term_list:
        if e["kind"] != "b1":
            continue
        for pos, v in enumerate(e["variants"]):
            hi = clean_hi(v["hi"])
            key = (pos, -e["medmcqa_df"], e["en"])
            if hi not in best or key < best[hi][0]:
                best[hi] = (key, e["en"])
    return sorted(((hi, en) for hi, (_, en) in best.items()), key=lambda x: (-len(x[0]), x[0]))


def gloss_text(text: str, index: list[tuple[str, str]]) -> tuple[str, int]:
    """Insert ' (English)' after each listed Hindi term (whole word, optional plural/oblique ending).
    Longest match wins; terms already followed by an English parenthetical are left alone."""
    taken, spans = [], []
    for hi, en in index:
        if hi not in text:
            continue
        pat = rf"(?<![{_DEVA}]){re.escape(hi)}(?:{_SUF})?(?![{_DEVA}])"
        for m in re.finditer(pat, text):
            s, e = m.span()
            if any(s < te and ts < e for ts, te in taken):
                continue
            taken.append((s, e))
            if _ALREADY.match(text, e):
                continue
            spans.append((e, en))
    out = text
    for e, en in sorted(spans, reverse=True):
        out = out[:e] + f" ({en})" + out[e:]
    return out, len(spans)


def gloss_item(item: dict, index: list[tuple[str, str]]) -> dict:
    q, n = gloss_text(item["question"], index)
    opts = {}
    for k in sorted(item["options"]):
        opts[k], m = gloss_text(item["options"][k], index)
        n += m
    rec = {"question": q, "options": opts}
    ok, n_valid = validate_gloss(item, rec)
    if not ok or n_valid != n:
        rec = {"question": item["question"], "options": dict(item["options"])}
        return {"item_id": item["id"], **rec, "gloss_ok": False, "n_glosses": 0, "attempts": 1}
    return {"item_id": item["id"], **rec, "gloss_ok": True, "n_glosses": n, "attempts": 1}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terms", type=Path, default=Path("performance_eval/data/phase_b/term_list.jsonl"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude-file", type=Path, action="append", default=[])
    args = ap.parse_args(argv)
    from performance_eval.gloss_items import _test_items

    terms = [json.loads(l) for l in args.terms.read_text(encoding="utf-8").splitlines() if l.strip()]
    index = build_index(terms)
    items = _test_items(args.exclude_file, None)
    recs = [gloss_item(it, index) for it in items]
    with open(args.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in recs if r["gloss_ok"]]
    print(f"{len(recs)} items; gloss_ok {len(ok)}; glosses {sum(r['n_glosses'] for r in ok)} "
          f"(mean {sum(r['n_glosses'] for r in ok) / max(len(ok), 1):.2f}/item); items with 0 glosses "
          f"{sum(r['n_glosses'] == 0 for r in ok)}; index {len(index)} Hindi variants")


if __name__ == "__main__":
    main()
