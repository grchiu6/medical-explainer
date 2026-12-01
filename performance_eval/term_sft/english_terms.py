"""Phase B1: English medical term list from English NCERT science/biology and MedMCQA (train split).

MILU is never an input here; the `report` subcommand only describes coverage after the list is frozen.

  GEMINI_BUDGET_USD=8.22 python -m performance_eval.term_sft.english_terms ncert
  GEMINI_BUDGET_USD=8.22 python -m performance_eval.term_sft.english_terms medmcqa
  python -m performance_eval.term_sft.english_terms build
  python -m performance_eval.term_sft.english_terms report
"""

import argparse
import csv
import json
import random
import re
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

from performance_eval.term_sft.gemini_json import StageBudget, normalize_en, run_batches

DATA = Path("performance_eval/data/phase_b")
RAW = DATA / "raw"
PDF_CACHE = Path(tempfile.gettempdir()) / "ncert_en_pdfs"  # downloaded PDFs stay out of the repo
STAGE_CAP = 1.20  # B1 total (ncert + medmcqa), measured from the start of the ncert stage
NCERT_CAP = 0.70
PER_SOURCE = 1500  # top-N NCERT terms + top-N MedMCQA-only terms, both ranked by MedMCQA document frequency
# generic words Gemini sometimes returns as "terms" (MedMCQA question boilerplate)
GENERIC = {"all", "case", "who", "term", "mass", "type", "cause", "sign", "test", "level", "patient", "factor",
           "effect", "change", "use", "increase", "decrease", "normal", "common", "following", "true", "false",
           "most", "least", "except", "none", "both", "also", "condition", "feature", "finding", "management",
           "treatment of choice", "investigation of choice", "age", "year", "male", "female", "man", "woman"}
SEED = 42

# class -> chapter prefix. Classes 6-8 ("Curiosity": fecu1/gecu1/hecu1) were dropped on 2026-11-30 because the
# full set was estimated at $0.86 > the $0.70 NCERT cap (plan: drop 6-8 first); 5 class-6 chunks extracted
# before the cap check remain in the raw file and are used.
NCERT_PREFIXES = {"9": "iesc1", "10": "jesc1", "11bio": "kebo1", "12bio": "lebo1"}

EXTRACT_PROMPT = """List the medical, biological, anatomical, disease, nutrition and health terms (and physics-of-light/radiation
terms used in medicine) in the text below. Single concepts only (1-4 words), no people, places, numbers or
generic words (e.g. 'body' or 'cell' is fine, 'process' is not). Return a JSON list of strings.

Text:
{text}"""

_WORD = re.compile(r"[a-z0-9][a-z0-9'/-]*")


def _ngrams(text: str, max_n: int = 4) -> set[str]:
    words = _WORD.findall(text.lower())
    out = set()
    for n in range(1, max_n + 1):
        for i in range(len(words) - n + 1):
            g = " ".join(words[i:i + n])
            out.add(g)
            out.add(normalize_en(g))
    return out


def doc_freq(terms: list[str], docs) -> dict[str, int]:
    """Number of docs containing each term as whole words (case-insensitive, plural folded)."""
    want = {t: normalize_en(t) for t in terms}
    norm_set = set(want.values())
    counts = Counter()
    for d in docs:
        counts.update(norm_set & _ngrams(d))
    return {t: counts[n] for t, n in want.items() if counts[n] > 0}


def _medmcqa_text(r: dict) -> str:
    return " ".join([r["question"] or "", r["opa"] or "", r["opb"] or "", r["opc"] or "", r["opd"] or ""])


# ---------- NCERT ----------

def _fetch(url: str, path: Path) -> bool:
    if path.exists():
        return True
    # curl, not urllib: ncert.nic.in fails Python's TLS/UA handshake (2026-11-30)
    # 404 = no such chapter (stop the prefix); anything else is retried with backoff
    tmp = path.with_suffix(".part")
    for wait in (0, 5, 15, 45):
        time.sleep(wait)
        r = subprocess.run(["curl", "-s", "-L", "-m", "180", "-o", str(tmp), "-w", "%{http_code}", url],
                           capture_output=True, text=True)
        code = r.stdout.strip()
        if code == "404":
            tmp.unlink(missing_ok=True)
            return False
        if code == "200" and tmp.exists():
            head = tmp.read_bytes()[:64]
            if head[:4] == b"%PDF":
                tmp.rename(path)
                return True
            if b"<!DO" in head or b"<html" in head.lower():  # NCERT serves an HTML page for missing chapters
                tmp.unlink(missing_ok=True)
                return False
        print(f"  fetch {url}: http {code or r.returncode}; retrying")
    raise RuntimeError(f"could not download {url}")


def _pdf_text(path: Path) -> str:
    return subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True).stdout


def _chunks(text: str, words_per_chunk: int = 4000) -> list[str]:
    w = text.split()
    return [" ".join(w[i:i + words_per_chunk]) for i in range(0, len(w), words_per_chunk)]


def cmd_ncert(args) -> None:
    from models import gemini_flash as gf

    PDF_CACHE.mkdir(parents=True, exist_ok=True)
    rows, batches = [], []
    for cls, prefix in NCERT_PREFIXES.items():
        misses = 0
        for n in range(1, 26):
            name = f"{prefix}{n:02d}.pdf"
            url = f"https://ncert.nic.in/textbook/pdf/{name}"
            if not _fetch(url, PDF_CACHE / name):
                misses += 1
                if misses == 3:  # numbering can have gaps; 3 misses in a row = end of book
                    break
                continue
            misses = 0
            text = _pdf_text(PDF_CACHE / name)
            first = next((l.strip() for l in text.splitlines() if len(l.strip()) > 8), "")[:80]
            chunks = _chunks(text)
            rows.append({"class": cls, "url": url, "first_line": first, "words": len(text.split()),
                         "chunks": len(chunks)})
            batches += [(f"{name}#{i}", EXTRACT_PROMPT.format(text=c)) for i, c in enumerate(chunks)]
        print(f"class {cls}: {sum(1 for r in rows if r['class'] == cls)} chapters")
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "ncert_en_chapters.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    in_tok = sum(len(p) for _, p in batches) / 4
    est = in_tok * gf.PRICE_IN_PER_M / 1e6 + len(batches) * 800 * gf.PRICE_OUT_PER_M / 1e6
    print(f"{len(batches)} chunks, ~{in_tok / 1e6:.2f}M input tokens, estimated ${est:.2f} (NCERT cap ${NCERT_CAP})")
    if est > NCERT_CAP:
        raise SystemExit("estimate over the NCERT cap: drop classes 6-8 first (edit NCERT_PREFIXES) and re-run")
    budget = StageBudget(NCERT_CAP)
    (RAW / "b1_stage_start.json").parent.mkdir(parents=True, exist_ok=True)
    if not (RAW / "b1_stage_start.json").exists():
        (RAW / "b1_stage_start.json").write_text(json.dumps({"total_at_start": budget.start}))
    run_batches(batches, gf.get_answer, RAW / "ncert_terms_raw.jsonl", budget)
    print(f"NCERT stage spend ${budget.spent():.4f}")


def cmd_medmcqa(args) -> None:
    from datasets import load_dataset

    from models import gemini_flash as gf

    start = json.loads((RAW / "b1_stage_start.json").read_text())["total_at_start"]
    budget = StageBudget(STAGE_CAP)
    budget.start = start  # the B1 cap covers both sources
    ds = load_dataset("openlifescienceai/medmcqa", split="train")
    idx = sorted(random.Random(SEED).sample(range(len(ds)), args.sample))
    texts = [_medmcqa_text(ds[i]) for i in idx]
    batches = [(f"medmcqa#{b}", EXTRACT_PROMPT.format(text="\n".join(f"- {t}" for t in texts[b:b + 50])))
               for b in range(0, len(texts), 50)]
    run_batches(batches, gf.get_answer, RAW / "medmcqa_terms_raw.jsonl", budget)
    print(f"B1 stage spend so far ${budget.spent():.4f}")


# ---------- build ----------

def _raw_terms(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        data = json.loads(line)["data"]
        if isinstance(data, list):
            out += [t for t in data if isinstance(t, str)]
    return out


def _clean(terms: list[str]) -> set[str]:
    out = set()
    for t in terms:
        n = normalize_en(t)
        if 3 <= len(n) <= 60 and len(n.split()) <= 4 and re.search(r"[a-z]", n) and not re.search(r"\d{2,}", n):
            out.add(n)
    return out


def repair_rt(term: str, vocab: set[str]) -> str:
    """MedMCQA text has 'rt' deleted inside words (aery = artery, hea = heart, hypeension = hypertension).
    A word not in vocab is replaced by the unique vocab word that inserting 'rt' produces."""
    out = []
    for w in term.split(" "):
        if w not in vocab:
            fixes = {w[:i] + "rt" + w[i:] for i in range(len(w) + 1)} & vocab
            if len(fixes) == 1:
                w = fixes.pop()
        out.append(w)
    return " ".join(out)


def select_terms(ncert: set[str], med: set[str], df: dict[str, int], per_source: int = PER_SOURCE) -> set[str]:
    """Top per_source NCERT terms and top per_source MedMCQA-only terms by MedMCQA document frequency
    (df >= 1; generic words excluded), so both sources are represented."""
    rank = lambda pool: sorted((t for t in pool if df.get(t, 0) >= 1 and t not in GENERIC), key=lambda t: (-df[t], t))
    return set(rank(ncert)[:per_source]) | set(rank(med - ncert)[:per_source])


def _ncert_vocab() -> set[str]:
    vocab = set()
    for pdf in sorted(PDF_CACHE.glob("*.pdf")):
        vocab |= set(_WORD.findall(_pdf_text(pdf).lower()))
    return vocab


def cmd_build(args) -> None:
    from datasets import load_dataset

    ncert = _clean(_raw_terms(RAW / "ncert_terms_raw.jsonl"))
    vocab = _ncert_vocab()
    med_raw = _clean(_raw_terms(RAW / "medmcqa_terms_raw.jsonl"))
    fixed = {t: repair_rt(t, vocab) for t in med_raw}
    med = set(fixed.values())
    corrupt = {}  # repaired term -> the corrupted spellings MedMCQA actually uses
    for raw, good in fixed.items():
        if raw != good:
            corrupt.setdefault(good, []).append(raw)
    print(f"rt-repaired MedMCQA terms: {sum(len(v) for v in corrupt.values())}")
    ds = load_dataset("openlifescienceai/medmcqa", split="train")
    # df counts the corrupted spelling too, since MedMCQA text has the same 'rt' deletion
    docs = [_medmcqa_text(r) for r in ds]
    pool = sorted(ncert | med)
    df = doc_freq(pool, docs)
    df_bad = doc_freq(sorted({b for bs in corrupt.values() for b in bs}), docs)
    df = {t: df.get(t, 0) + sum(df_bad.get(b, 0) for b in corrupt.get(t, [])) for t in pool}
    keep = select_terms(ncert, med, df)
    rows = []
    for t in sorted(keep):
        src = [s for s, pool in (("ncert_en", ncert), ("medmcqa", med)) if t in pool]
        rows.append({"en": t, "sources": "|".join(src), "medmcqa_df": df.get(t, 0)})
    with open(DATA / "english_terms.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["en", "sources", "medmcqa_df"])
        w.writeheader()
        w.writerows(rows)
    print(f"ncert {len(ncert)}, medmcqa {len(med)} candidates; kept {len(rows)} "
          f"(ncert {sum('ncert_en' in r['sources'] for r in rows)}, medmcqa-only {sum(r['sources'] == 'medmcqa' for r in rows)})")


def load_english_terms(path: Path = DATA / "english_terms.csv") -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{**r, "medmcqa_df": int(r["medmcqa_df"])} for r in csv.DictReader(f)]


# ---------- report (descriptive, after the list is frozen) ----------

def cmd_report(args) -> None:
    from models import gemini_flash as gf

    terms = load_english_terms()
    tr = {}
    for line in Path("performance_eval/data/milu_en/translations_gemini.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        tr[r["item_id"]] = " ".join([r.get("question", "")] + list((r.get("options") or {}).values()))
    flips = "performance_eval/analysis_outputs/phase_a/flips_himed_google.csv"
    term_items = {r["item_id"] for r in csv.DictReader(open(flips, encoding="utf-8")) if r["category"] == "terminology"}
    excluded = set()
    for p in ("performance_eval/data/excluded_items.csv", "performance_eval/data/bad_translation_items.csv"):
        excluded |= {r["item_id"] for r in csv.DictReader(open(p, encoding="utf-8"))}
    items = {k: v for k, v in tr.items() if k not in excluded}
    norm = {normalize_en(t["en"]) for t in terms}
    hit = {k for k, v in items.items() if norm & _ngrams(v)}
    n_src = Counter(t["sources"] for t in terms)
    lines = [
        "# B1 English term list", "",
        f"Terms: {len(terms)} ({dict(n_src)}). Built from NCERT English science 6-10 + biology 11-12 and a seeded",
        "2,000-question sample of MedMCQA train (Gemini extraction), MedMCQA terms ranked by document frequency over",
        f"the full train split; top {PER_SOURCE} NCERT + top {PER_SOURCE} MedMCQA-only terms (df >= 1, generic words",
        "excluded; MedMCQA 'rt'-deletion artifacts such as aery -> artery repaired). MILU was not an input.", "",
        "## Coverage (descriptive; computed after the list was frozen, no filtering)", "",
        f"- Of the {len(items)} test items (English Gemini translation): {len(hit)} contain at least one listed term.",
        f"- Of the {len(term_items & items.keys())} Phase A terminology items: {len(hit & term_items)} contain a listed term.",
        "", f"Gemini running total after B1: ${gf.total_cost():.2f}",
    ]
    out = Path("performance_eval/analysis_outputs/phase_b/b1_term_list.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ncert")
    m = sub.add_parser("medmcqa")
    m.add_argument("--sample", type=int, default=2000)
    sub.add_parser("build")
    sub.add_parser("report")
    args = ap.parse_args(argv)
    {"ncert": cmd_ncert, "medmcqa": cmd_medmcqa, "build": cmd_build, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
