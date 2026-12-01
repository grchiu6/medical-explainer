"""Phase B3: merge Gemini Hindi variants (B2) with the cleaned CSTT glossary into the term list.

  python -m performance_eval.term_sft.merge_terms
Output: performance_eval/data/phase_b/term_list.jsonl, analysis_outputs/phase_b/b3_term_list_card.md
"""

import json
import random
import re
from pathlib import Path

from performance_eval.cstt_glossary import clean_hi, hi_letters
from performance_eval.term_sft.english_terms import DATA, load_english_terms
from performance_eval.term_sft.gemini_json import normalize_en

VAL_SHARE = 0.05
# function words / everyday words that CSTT lists as headwords or that a variant can collapse to
STOPLIST = {clean_hi(w) for w in (
    "के लिए", "रूप", "समय", "प्रत्येक", "सभी", "कोई", "द्वारा", "साथ", "बिना", "अधिक", "कम", "बड़ा", "छोटा",
    "भाग", "प्रकार", "स्थिति", "कार्य", "सामान्य", "विशेष", "वाला", "होना", "करना", "पूर्ण", "आंशिक", "एक",
    "दो", "तीन", "नया", "पुराना", "ऊपर", "नीचे", "अंदर", "बाहर", "पहले", "बाद", "मात्रा", "संख्या", "स्तर")}
# base letters only (independent vowels + consonants, incl. nukta forms), not vowel signs or viramas
_BASE = re.compile(r"[ऄ-हक़-ॡॲ-ॿ]")


def keep_variant(hi: str) -> bool:
    h = clean_hi(hi)
    return len(_BASE.findall(h)) >= 3 and h not in STOPLIST


def _cstt_index(cstt: list[dict]) -> dict[str, list[int]]:
    idx = {}
    for i, e in enumerate(cstt):
        for k in [e["en"], *e.get("en_synonyms", [])]:
            idx.setdefault(normalize_en(k), []).append(i)
    return idx


def merge(b1_terms: list[dict], gemini: dict[str, list[str]], cstt: list[dict], seed: int = 42) -> list[dict]:
    """Term list records; see the plan's Task 3 Interfaces. Terms left with no variant are dropped."""
    idx = _cstt_index(cstt)
    used = set()
    out = []
    for t in b1_terms:
        en = t["en"]
        g = [v for v in gemini.get(en, []) if keep_variant(v)]
        g_letters = {hi_letters(v) for v in g}
        variants = [{"hi": clean_hi(v), "sources": ["gemini"]} for v in g]
        syn = []
        for i in idx.get(normalize_en(en), []):
            used.add(i)
            e = cstt[i]
            syn += [s for s in [e["en"], *e.get("en_synonyms", [])] if normalize_en(s) != normalize_en(en) and s not in syn]
            for v in e["hi_variants"]:
                if not keep_variant(v):
                    continue
                if not e["tess_agree"] and hi_letters(v) not in g_letters:
                    continue
                hit = next((x for x in variants if hi_letters(x["hi"]) == hi_letters(v)), None)
                if hit:
                    if "cstt" not in hit["sources"]:
                        hit["sources"].append("cstt")
                else:
                    variants.append({"hi": clean_hi(v), "sources": ["cstt"]})
        if variants:
            out.append({"en": en, "en_synonyms": syn, "variants": variants, "kind": "b1", "split": "train",
                        "medmcqa_df": t["medmcqa_df"], "sources_en": t["sources"]})
    rng = random.Random(seed)
    val_n = round(len(out) * VAL_SHARE)
    for i in rng.sample(range(len(out)), val_n):
        out[i]["split"] = "val"
    # balance: random CSTT entries not linked to B1, no more than the B1 list, OCR-agreeing variants only
    pool = []
    for i, e in enumerate(cstt):
        if i in used or not e["tess_agree"]:
            continue
        vs = [clean_hi(v) for v in e["hi_variants"] if keep_variant(v)]
        if vs and re.search(r"[a-z]", e["en"]):
            pool.append((e, vs))
    for e, vs in rng.sample(pool, min(len(out), len(pool))):
        out.append({"en": e["en"], "en_synonyms": list(e.get("en_synonyms", [])),
                    "variants": [{"hi": v, "sources": ["cstt"]} for v in vs], "kind": "cstt_sample",
                    "split": "train", "medmcqa_df": 0, "sources_en": "cstt"})
    return out


def agreement(term_list: list[dict]) -> tuple[int, int]:
    """(b1 terms with both a Gemini and a CSTT variant that agree, b1 terms having both sources at all)."""
    both = agree = 0
    for e in term_list:
        if e["kind"] != "b1":
            continue
        srcs = [set(v["sources"]) for v in e["variants"]]
        if any("gemini" in s for s in srcs) and any("cstt" in s for s in srcs):
            both += 1
            agree += any({"gemini", "cstt"} <= s for s in srcs)
    return agree, both


def main() -> None:
    b1 = load_english_terms()
    gemini = {}
    for line in (DATA / "hindi_variants.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        gemini[r["en"]] = r["variants"]
    cstt = [json.loads(l) for l in Path("performance_eval/data/cstt/cstt_glossary.jsonl").read_text(encoding="utf-8").splitlines()]
    out = merge(b1, gemini, cstt, seed=42)
    with open(DATA / "term_list.jsonl", "w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    b1o = [e for e in out if e["kind"] == "b1"]
    samp = [e for e in out if e["kind"] == "cstt_sample"]
    nv = lambda es, s: sum(s in v["sources"] for e in es for v in e["variants"])
    agree, both = agreement(out)
    lines = [
        "# B3 term list (data card)", "",
        f"- B1 English terms: {len(b1)}; kept with >= 1 Hindi variant: {len(b1o)} "
        f"(val split: {sum(e['split'] == 'val' for e in b1o)}, 5%, seed 42)",
        f"- B1 variants: {sum(len(e['variants']) for e in b1o)} (from Gemini {nv(b1o, 'gemini')}, from CSTT {nv(b1o, 'cstt')}; a variant can have both)",
        f"- B1 terms linked to a CSTT entry: {sum(any('cstt' in v['sources'] for v in e['variants']) for e in b1o)}",
        f"- Random CSTT balance sample (pairs only, train): {len(samp)} entries, {sum(len(e['variants']) for e in samp)} variants",
        f"- Gemini–CSTT agreement (quality estimate, no human): {agree}/{both} B1 terms that have variants from both "
        f"sources share at least one variant (letter-level) = {agree / max(both, 1):.0%}", "",
        "Filters: variants with < 3 Devanagari base letters or in the stoplist dropped (both sources); CSTT variants "
        "from OCR-disagreeing entries kept only when Gemini produced the same word.",
    ]
    Path("performance_eval/analysis_outputs/phase_b/b3_term_list_card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
