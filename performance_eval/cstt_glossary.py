"""CSTT "Medical Sciences: A Fundamental Glossary (English-Hindi)" -> term-pair JSONL (Phase B).

The source PDF is a scan (no text layer); see data/cstt/SOURCE.md. Each page is transcribed by
Gemini vision (structured JSON) and, independently, by Tesseract (Hindi, whole page). An entry is
`tess_agree` when Gemini's Hindi letters appear in Tesseract's text. In the 3-page pilot the
disagreements caught all 4 real Gemini misreadings, plus ~8 Tesseract misreads (~12% flagged).

  # 1. OCR every page (resumable; per-page cache in data/cstt/pages/)
  GEMINI_BUDGET_USD=3 python -m performance_eval.cstt_glossary extract
  # 2. merge pages -> data/cstt/cstt_glossary.jsonl + page-coverage report
  python -m performance_eval.cstt_glossary build
  # 3. how many of the 388 MILU items contain a glossary term
  python -m performance_eval.cstt_glossary coverage \\
      --scored performance_eval/outputs/milu_hi_med/himed_c0_baseline_scored.csv \\
      --exclude-file performance_eval/data/excluded_items.csv \\
      --exclude-file performance_eval/data/bad_translation_items.csv \\
      --flips performance_eval/analysis_outputs/phase_a/flips_himed_google.csv
"""

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
import threading
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data" / "cstt"
PDF_PATH = DATA_DIR / "cstt_medical_fundamental_glossary_2010.pdf"
PAGES_DIR = DATA_DIR / "pages"
GLOSSARY_PATH = DATA_DIR / "cstt_glossary.jsonl"
REPORT_DIR = Path(__file__).resolve().parent / "analysis_outputs" / "phase_b"
N_PDF_PAGES = 348
DPI = 300

PROMPT = """This is a scanned page from an official English-Hindi medical glossary (CSTT).
Each row has an English term (left column) and its Hindi equivalent(s) (right column).
Transcribe EVERY entry exactly as printed, top to bottom. Do not translate, correct, or add anything.
Rules:
- Skip the running header (two bold words at the top) but report them separately.
- If a Hindi cell wraps onto a second line, join it into the same entry.
- Keep numbered senses ("1. ... 2. ...") and commas exactly as printed in "hi_raw".
- Keep any parenthetical in the English term as printed in "en_raw".
- If the page is not a glossary page (cover, preface, blank), return an empty "entries" list.
Return JSON: {"page_number": <printed page number or null>, "header": [first, last],
"entries": [{"en_raw": "...", "hi_raw": "..."}]}"""

_ZW = dict.fromkeys(map(ord, "‌‍﻿"), None)
_DASHES = str.maketrans({"–": "-", "—": "-", "‑": "-"})
_DEVA = r"ऀ-ॿ"
# plural / oblique endings so विषाणु also matches विषाणुओं; kept short on purpose
_SUFFIXES = ("ओं", "ों", "ें", "एँ", "एं", "ाओं", "ाएँ", "ाएं", "ियों", "ियाँ", "ियां")


# ---------- text helpers ----------

def clean_hi(s: str) -> str:
    """NFC, drop zero-width joiners, unify dashes, collapse whitespace."""
    s = unicodedata.normalize("NFC", s).translate(_ZW).translate(_DASHES)
    return " ".join(s.split())


def hi_letters(s: str) -> str:
    """Only Devanagari letters and signs (no digits, danda, spaces, punctuation): for OCR comparison."""
    s = clean_hi(s)
    return "".join(ch for ch in s if "ऀ" <= ch <= "ॣ" or "ॱ" <= ch <= "ॿ")


def split_variants(hi_raw: str) -> list[str]:
    """'1. अश्मरी, पथरी 2. कलन' -> ['अश्मरी', 'पथरी', 'कलन']. Trailing dashes (combining forms) dropped."""
    s = clean_hi(hi_raw)
    s = re.sub(r"(?:^|\s)[0-9०-९]+\s*[.)]\s*", ",", s)
    out = []
    for part in re.split(r"[,;]", s):
        part = part.strip().strip("-").strip()
        if part and part not in out:
            out.append(part)
    return out


def split_en(en_raw: str) -> tuple[str, list[str]]:
    """'caecoptosis (=typhloptosis)' -> ('caecoptosis', ['typhloptosis'])."""
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", en_raw.strip())
    if not m:
        return en_raw.strip(), []
    syn = [x.strip().lstrip("=").strip() for x in m.group(2).split(",")]
    return m.group(1).strip(), [x for x in syn if x]


def build_entry(e: dict, tess_text: str, pdf_page: int, printed_page) -> dict:
    en, en_syn = split_en(e["en_raw"])
    return {
        "en": en,
        "en_synonyms": en_syn,
        "hi_variants": split_variants(e["hi_raw"]),
        "en_raw": e["en_raw"],
        "hi_raw": e["hi_raw"],
        "tess_agree": hi_letters(e["hi_raw"]) in hi_letters(tess_text),
        "pdf_page": pdf_page,
        "printed_page": printed_page,
    }


def find_terms(text: str, variants: list[str]) -> list[str]:
    """Variants that occur in text as whole words (optionally with a plural/oblique ending)."""
    text = clean_hi(text)
    suf = "|".join(map(re.escape, _SUFFIXES))
    found = []
    for v in variants:
        if clean_hi(v) not in text:  # cheap pre-filter; the regex below adds word boundaries
            continue
        pat = rf"(?<![{_DEVA}]){re.escape(clean_hi(v))}(?:{suf})?(?![{_DEVA}])"
        if re.search(pat, text):
            found.append(v)
    return found


# ---------- extract ----------

def _render(pdf_page: int, out_dir: Path) -> Path:
    prefix = out_dir / f"p{pdf_page:03d}"
    subprocess.run(["pdftoppm", "-f", str(pdf_page), "-l", str(pdf_page), "-r", str(DPI), "-png",
                    "-singlefile", str(PDF_PATH), str(prefix)], check=True)
    return prefix.with_suffix(".png")


def _tesseract(png: Path, tessdata: str | None) -> str:
    cmd = ["tesseract", str(png), "-", "-l", "hin", "--psm", "6"]
    if tessdata:
        cmd += ["--tessdata-dir", tessdata]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


_record_lock = threading.Lock()


def _gemini(png: Path) -> dict:
    from google.genai import types

    from models import gemini_flash as gf

    with _record_lock:
        spent = gf.total_cost()
        if spent >= gf._budget():
            raise gf.BudgetExceeded(f"Gemini spend ${spent:.4f} >= budget ${gf._budget():.2f}")
    config = types.GenerateContentConfig(
        temperature=0, response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_level=gf.DEFAULT_THINKING_LEVEL))
    contents = [types.Part.from_bytes(data=png.read_bytes(), mime_type="image/png"), PROMPT]
    last = None
    for _ in range(3):  # retry on transient errors and on unparseable JSON
        try:
            resp = gf._get_client().models.generate_content(model=gf.MODEL_ID, contents=contents, config=config)
        except Exception as e:  # noqa: BLE001
            last = e
            continue
        with _record_lock:
            gf._record(resp)
        try:
            data = json.loads(resp.text)
            if isinstance(data.get("entries"), list):
                return data
            last = ValueError("no entries list")
        except (TypeError, ValueError) as e:
            last = e
    raise RuntimeError(f"Gemini failed on {png.name}: {last}")


def _extract_page(pdf_page: int, tessdata: str | None) -> str:
    out = PAGES_DIR / f"p{pdf_page:03d}.json"
    if out.is_file():
        return "cached"
    with tempfile.TemporaryDirectory() as tmp:
        png = _render(pdf_page, Path(tmp))
        tess = _tesseract(png, tessdata)
        data = _gemini(png)
    data["pdf_page"] = pdf_page
    data["tesseract_text"] = tess
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return f"{len(data['entries'])} entries"


def cmd_extract(args) -> None:
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    pages = range(args.first, (args.last or N_PDF_PAGES) + 1)
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_extract_page, p, args.tessdata): p for p in pages}
        for fut in as_completed(futs):
            p = futs[fut]
            try:
                print(f"page {p}: {fut.result()}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed.append(p)
                print(f"page {p}: FAILED {e}", flush=True)
    from models import gemini_flash as gf
    print(f"done; running Gemini total ${gf.total_cost():.4f}; failed pages: {sorted(failed) or 'none'}")
    if failed:
        sys.exit(1)


# ---------- build ----------

def _printed_page(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def cmd_build(args) -> None:
    entries, printed, empty = [], Counter(), []
    for path in sorted(PAGES_DIR.glob("p*.json")):
        page = json.loads(path.read_text(encoding="utf-8"))
        pp = _printed_page(page.get("page_number"))
        if not page["entries"]:
            empty.append(page["pdf_page"])
            continue
        printed[pp] += 1
        for e in page["entries"]:
            if not e.get("en_raw", "").strip() or not e.get("hi_raw", "").strip():
                continue
            entries.append(build_entry(e, page["tesseract_text"], page["pdf_page"], pp))
    entries.sort(key=lambda r: (r["printed_page"] or 0, r["pdf_page"]))
    with open(GLOSSARY_PATH, "w", encoding="utf-8") as f:
        for r in entries:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    nums = sorted(p for p in printed if p is not None)
    lo, hi = (nums[0], nums[-1]) if nums else (0, -1)
    missing = [p for p in range(lo, hi + 1) if p not in printed]
    dup = sorted(p for p, c in printed.items() if c > 1)
    n_agree = sum(r["tess_agree"] for r in entries)
    n_var = sum(len(r["hi_variants"]) for r in entries)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CSTT glossary extraction",
        "",
        f"- Source: `{PDF_PATH.name}` ({N_PDF_PAGES} PDF pages); output `{GLOSSARY_PATH.relative_to(DATA_DIR.parents[2])}`.",
        f"- Glossary pages: {sum(printed.values())}; non-glossary pages (cover/preface/blank): {len(empty)} {empty}.",
        f"- Printed page numbers {lo}–{hi}; missing: {missing or 'none'}; seen twice: {dup or 'none'}; "
        f"unreadable page number: {printed.get(None, 0)} page(s).",
        f"- Entries: {len(entries)}; Hindi variants: {n_var}; unique English terms: {len({r['en'].lower() for r in entries})}.",
        f"- Tesseract agrees with Gemini's Hindi: {n_agree}/{len(entries)} ({n_agree / max(len(entries), 1):.1%}). "
        "Disagreements are flagged (`tess_agree: false`), not dropped: in the pilot about 1 in 3 was a real "
        "Gemini misreading, the rest Tesseract errors.",
    ]
    out = REPORT_DIR / "cstt_extraction_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------- coverage ----------

def _load_items(scored: Path, exclude_files: list[Path]) -> list[dict]:
    from performance_eval.exclusions import load_exclusions

    excluded = {}
    for p in exclude_files:
        excluded.update(load_exclusions(p))
    with open(scored, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["item_id"] not in excluded]
    return [{"id": r["item_id"], "text": r["question_with_options"]} for r in rows]


def cmd_coverage(args) -> None:
    gl = [json.loads(line) for line in GLOSSARY_PATH.read_text(encoding="utf-8").splitlines()]
    # variant -> English terms; short variants (<3 letters) match too much ordinary Hindi
    var2en: dict[str, set[str]] = {}
    for r in gl:
        for v in r["hi_variants"]:
            if len(hi_letters(v)) >= args.min_letters:
                var2en.setdefault(clean_hi(v), set()).add(r["en"])
    variants = sorted(var2en, key=len, reverse=True)
    items = _load_items(Path(args.scored), [Path(p) for p in args.exclude_file])

    per_item, hit_counter = {}, Counter()
    for it in items:
        q, _, opts = it["text"].partition("\n")
        hq, ho = find_terms(q, variants), find_terms(opts, variants)
        per_item[it["id"]] = (hq, ho)
        hit_counter.update(set(hq) | set(ho))
    n = len(items)
    any_hit = sum(1 for hq, ho in per_item.values() if hq or ho)
    opt_hit = sum(1 for _, ho in per_item.values() if ho)

    lines = [
        "# CSTT glossary coverage of the MILU medical items",
        "",
        f"Glossary: {len(gl)} entries, {len(variants)} distinct Hindi variants with ≥{args.min_letters} letters. "
        f"Items: {n} (after exclusions). Match = whole word, optionally with a plural/oblique ending.",
        "",
        f"- Items with ≥1 glossary term anywhere: {any_hit}/{n} ({any_hit / n:.1%})",
        f"- Items with ≥1 glossary term in the options: {opt_hit}/{n} ({opt_hit / n:.1%})",
        f"- Distinct glossary variants that occur in MILU: {len(hit_counter)}",
        "",
        "Matching counts ordinary words too (e.g. रोग, शरीर), so these numbers are an upper bound on",
        "*useful* coverage; see the flip-item check below for the terms that matter.",
        "",
        "## Most frequent matched variants",
        "",
        "| Hindi | English (CSTT) | items |",
        "|---|---|---|",
    ]
    for v, c in hit_counter.most_common(args.top):
        lines.append(f"| {v} | {'; '.join(sorted(var2en[v]))[:60]} | {c} |")

    if args.flips:
        with open(args.flips, newline="", encoding="utf-8") as f:
            flips = [r for r in csv.DictReader(f) if r["direction"] == "en_only_correct"]
        lines += ["", "## Phase A flip items (HiMed right only in English)", "",
                  "Glossary matches per item; `terminology` items are the ones the term training targets.", "",
                  "| category | items | items with ≥1 glossary term |", "|---|---|---|"]
        by_cat = Counter(r["category"] for r in flips)
        hit_cat = Counter(r["category"] for r in flips if any(per_item.get(r["item_id"], ([], []))))
        for cat, c in by_cat.most_common():
            lines.append(f"| {cat} | {c} | {hit_cat[cat]} |")
        lines += ["", "### terminology items", "", "| item | rater note | glossary terms found |", "|---|---|---|"]
        for r in flips:
            if r["category"] == "terminology":
                hq, ho = per_item.get(r["item_id"], ([], []))
                found = ", ".join(f"{v} ({'/'.join(sorted(var2en[v]))[:30]})" for v in dict.fromkeys(hq + ho))
                lines.append(f"| {r['item_id']} | {r['note'][:90]} | {found or '—'} |")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "cstt_milu_coverage.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(REPORT_DIR / "cstt_milu_item_matches.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "question_terms", "option_terms"])
        for iid, (hq, ho) in per_item.items():
            w.writerow([iid, " | ".join(hq), " | ".join(ho)])
    print("\n".join(lines[:12]))
    print(f"wrote {out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--first", type=int, default=1)
    e.add_argument("--last", type=int, default=None)
    e.add_argument("--workers", type=int, default=6)
    e.add_argument("--tessdata", default=None, help="dir with hin.traineddata (if not in the default tessdata)")
    sub.add_parser("build")
    c = sub.add_parser("coverage")
    c.add_argument("--scored", required=True)
    c.add_argument("--exclude-file", action="append", default=[])
    c.add_argument("--flips", default=None)
    c.add_argument("--min-letters", type=int, default=3)
    c.add_argument("--top", type=int, default=40)
    args = ap.parse_args(argv)
    {"extract": cmd_extract, "build": cmd_build, "coverage": cmd_coverage}[args.cmd](args)


if __name__ == "__main__":
    main()
