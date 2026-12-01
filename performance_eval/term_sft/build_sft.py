"""Phase B4: term SFT data = A (term pairs) + B (usage sentences, Gemini) + HiMed's own SFT data as replay.

  GEMINI_BUDGET_USD=8.22 python -m performance_eval.term_sft.build_sft sentences   # Gemini, resumable
  python -m performance_eval.term_sft.build_sft build                              # no Gemini
Outputs under performance_eval/data/phase_b/: sft_train.jsonl (95% of terms), sft_val.jsonl (5% held-out terms),
sft_train_full.jsonl (100% of terms, for the scored model); data card in analysis_outputs/phase_b/.
No MCQ-format examples; every example sharing an 8-word span with one of the 388 test items is dropped.
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from performance_eval.cstt_glossary import clean_hi
from performance_eval.term_sft.english_terms import DATA, RAW
from performance_eval.term_sft.gemini_json import StageBudget, normalize_en, run_batches

SEED = 42
STAGE_CAP = 2.80
SENT_BATCH = 20
REPLAY_MAX_TOKENS = 1792  # = train_lora max_len; open-ended HiMed replay is long (median ~1.7-2.2k tokens)
REPLAY_SHARE = 0.20
HIMED_CORPUS = ("FreedomIntelligence/HiMed", "data/HiMed-West_Corpus.json")

HI2EN = ["‘{hi}’ का अंग्रेज़ी चिकित्सा शब्द क्या है?",
         "चिकित्सा शब्द ‘{hi}’ को अंग्रेज़ी में क्या कहते हैं?",
         "‘{hi}’ का अंग्रेज़ी पर्याय बताइए।"]
EN2HI = ["‘{en}’ के लिए हिंदी पारिभाषिक शब्द क्या है?",
         "अंग्रेज़ी चिकित्सा शब्द ‘{en}’ को हिंदी में क्या कहते हैं?",
         "‘{en}’ का मानक हिंदी शब्द बताइए।"]

SENT_PROMPT = """For each Hindi medical term below (English in brackets), write exactly 2 short, factually correct Hindi
sentences explaining what it is. Sentence 1 uses the Hindi term exactly as given, followed by the English term
in parentheses, like: अस्थिसुषिरता (osteoporosis) ... . Sentence 2 uses the Hindi term exactly as given, without
English. Return JSON: {{"<English term>": ["sentence 1", "sentence 2"], ...}}

Terms:
{terms}

Return only the JSON object."""

_LATIN_PAREN = re.compile(r"\((?=[^()]*[A-Za-z])[^()]*\)")


def _answer(thinking: str, response: str) -> str:
    return f"## Thinking\n\n{thinking}\n\n## Response\n\n{response}"


def pair_examples(entry: dict, rng: random.Random) -> list[dict]:
    """hi->en for every Hindi variant, plus one en->hi listing all variants."""
    en, his = entry["en"], [v["hi"] for v in entry["variants"]]
    base = {"en": en, "split": entry["split"], "term_kind": entry["kind"]}
    out = []
    for i, hi in enumerate(his):
        out.append({**base, "id": f"p:{en}:{i}", "kind": "pair_hi2en",
                    "user": rng.choice(HI2EN).format(hi=hi),
                    "assistant": _answer(f"‘{hi}’ एक औपचारिक हिंदी चिकित्सा शब्द है; अंग्रेज़ी में इसे {en} कहते हैं।", en)})
    listed = ", ".join(his)
    out.append({**base, "id": f"p:{en}:en2hi", "kind": "pair_en2hi",
                "user": rng.choice(EN2HI).format(en=en),
                "assistant": _answer(f"‘{en}’ के लिए हिंदी पाठ्यपुस्तकों में औपचारिक शब्द {his[0]} है"
                                     + (f"; अन्य प्रचलित रूप भी हैं।" if len(his) > 1 else "।"), listed)})
    return out


def usage_examples(entry: dict, sentences) -> list[dict]:
    """One usage example from Gemini's 2 sentences; [] unless s1 has the term + English parenthetical and s2 the term."""
    if not isinstance(sentences, list) or len(sentences) != 2 or not all(isinstance(s, str) for s in sentences):
        return []
    hi, en = entry["variants"][0]["hi"], entry["en"]
    s1, s2 = (clean_hi(s) for s in sentences)
    if hi not in s1 or hi not in s2 or not _LATIN_PAREN.search(s1):
        return []
    return [{"id": f"u:{en}", "kind": "usage", "en": en, "split": entry["split"], "term_kind": entry["kind"],
             "user": f"{hi} क्या है?",
             "assistant": _answer(f"‘{hi}’ ({en}) एक चिकित्सा शब्द है; इसका अर्थ संक्षेप में बताता हूँ।", f"{s1} {s2}")}]


def replay_example(rec: dict, i: int) -> dict:
    return {"id": f"r:{i}", "kind": "replay", "en": None, "split": "train", "term_kind": None,
            "user": rec["prompt"].strip(), "assistant": _answer(rec["Complex_CoT"].strip(), rec["ground_truth"].strip()),
            "source": rec.get("source")}


_MCQ = re.compile(r"(^|\n|\s)\(?[A-Ea-e][.)]\s|विकल्प|options?:", re.I)


def is_mcq(text: str) -> bool:
    return bool(_MCQ.search(text))


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[\s।?!,;:()\"'‘’“”.]+", clean_hi(text).lower()) if t]


def test_ngrams(items: list[dict], n: int = 8) -> set[tuple]:
    grams = set()
    for it in items:
        for text in [it["question"], *it["options"].values()]:
            w = _tokens(text)
            grams |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return grams


test_ngrams.__test__ = False  # not a pytest test


def ngram_overlap(text: str, grams: set, n: int = 8) -> bool:
    w = _tokens(text)
    return any(tuple(w[i:i + n]) in grams for i in range(len(w) - n + 1))


def _in_mix(e: dict) -> bool:
    return e["kind"] in ("pair_hi2en", "usage") or (e["kind"] == "pair_en2hi" and e["term_kind"] == "b1")


def mix(term_examples: list, replay_pool: list, rng: random.Random) -> list:
    """Every hi->en pair (B1 and CSTT sample), en->hi pairs of B1 terms only, every usage example;
    replay = 20% of the total. Shuffled."""
    terms = [e for e in term_examples if _in_mix(e)]
    n_replay = round(len(terms) * REPLAY_SHARE / (1 - REPLAY_SHARE))
    if n_replay > len(replay_pool):
        raise ValueError(f"replay pool {len(replay_pool)} < needed {n_replay}")
    out = terms + replay_pool[:n_replay]
    rng.shuffle(out)
    return out


# ---------- Gemini usage sentences ----------

def _term_list() -> list[dict]:
    return [json.loads(l) for l in (DATA / "term_list.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def _sentence_order(terms: list[dict]) -> list[dict]:
    """b1 terms, most useful first (NCERT, then MedMCQA document frequency), so a budget stop keeps the best."""
    b1 = [t for t in terms if t["kind"] == "b1"]
    return sorted(b1, key=lambda t: ("ncert_en" not in t["sources_en"], -t["medmcqa_df"], t["en"]))


def cmd_sentences(args) -> None:
    from models import gemini_flash as gf

    start_file = RAW / "b4_stage_start.json"
    budget = StageBudget(STAGE_CAP)
    if start_file.exists():
        budget.start = json.loads(start_file.read_text())["total_at_start"]
    else:
        start_file.write_text(json.dumps({"total_at_start": budget.start}))
    order = _sentence_order(_term_list())
    batches = []
    for i in range(0, len(order), SENT_BATCH):
        chunk = order[i:i + SENT_BATCH]
        lines = "\n".join(f"{t['variants'][0]['hi']} ({t['en']})" for t in chunk)
        batches.append((f"s{i // SENT_BATCH}", SENT_PROMPT.format(terms=lines)))
    try:
        run_batches(batches, gf.get_answer, RAW / "usage_sentences.jsonl", budget, workers=8)
    except gf.BudgetExceeded as e:
        print(f"stopped at the B4 cap: {e}")
    print(f"B4 stage spend ${budget.spent():.3f}; Gemini running total ${gf.total_cost():.2f}")


def _load_sentences(path: Path) -> dict[str, list]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        data = json.loads(line)["data"]
        if isinstance(data, dict):
            for k, v in data.items():
                out[normalize_en(k)] = v
    return out


# ---------- build ----------

def _replay_pool(test_grams: set, n_max: int, rng: random.Random) -> tuple[list[dict], Counter]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    path = hf_hub_download(HIMED_CORPUS[0], HIMED_CORPUS[1], repo_type="dataset")
    recs = json.loads(Path(path).read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained("FreedomIntelligence/HiMed-8B")
    idx = list(range(len(recs)))
    rng.shuffle(idx)
    pool, why = [], Counter()
    for i in idx:
        r = recs[i]
        if not all(isinstance(r.get(k), str) and r[k].strip() for k in ("prompt", "Complex_CoT", "ground_truth")):
            why["missing_field"] += 1
            continue
        ex = replay_example(r, i)
        if is_mcq(ex["user"]):
            why["mcq_format"] += 1
            continue
        if len(tok(ex["user"] + ex["assistant"])["input_ids"]) + 64 > REPLAY_MAX_TOKENS:
            why["too_long"] += 1
            continue
        if ngram_overlap(ex["user"] + " " + ex["assistant"], test_grams):
            why["decontam"] += 1
            continue
        pool.append(ex)
        if len(pool) >= n_max:
            break
    return pool, why


def cmd_build(args) -> None:
    from performance_eval.gloss_items import _test_items

    rng = random.Random(SEED)
    terms = _term_list()
    sents = _load_sentences(RAW / "usage_sentences.jsonl")
    items = _test_items([Path("performance_eval/data/excluded_items.csv"),
                         Path("performance_eval/data/bad_translation_items.csv")], None)
    grams = test_ngrams(items)
    examples, dropped = [], Counter()
    n_usage_bad = 0
    for t in terms:
        cand = pair_examples(t, rng)
        if t["kind"] == "b1" and normalize_en(t["en"]) in sents:
            u = usage_examples(t, sents[normalize_en(t["en"])])
            n_usage_bad += not u
            cand += u
        for ex in cand:
            if is_mcq(ex["user"] + "\n" + ex["assistant"]):
                dropped["mcq_format"] += 1
            elif ngram_overlap(ex["user"] + " " + ex["assistant"], grams):
                dropped[f"decontam_{ex['kind']}"] += 1
            else:
                examples.append(ex)
    val = [e for e in examples if e["split"] == "val"]
    train_terms = [e for e in examples if e["split"] == "train"]
    full_terms = examples

    # size the replay pool for the larger (100%) mix
    need = round(sum(map(_in_mix, full_terms)) * REPLAY_SHARE / (1 - REPLAY_SHARE)) + 50
    pool, why = _replay_pool(grams, need, random.Random(SEED))
    train = mix(train_terms, pool, random.Random(SEED))
    full = mix(full_terms, pool, random.Random(SEED))
    for name, rows in (("sft_train", train), ("sft_val", val), ("sft_train_full", full)):
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    from models import gemini_flash as gf

    def kinds(rows):
        c = Counter(e["kind"] for e in rows)
        n = len(rows)
        return ", ".join(f"{k} {c[k]} ({c[k] / n:.0%})" for k in ("pair_hi2en", "pair_en2hi", "usage", "replay") if c[k])

    b1 = [t for t in terms if t["kind"] == "b1"]
    lines = [
        "# B4 term SFT data card", "",
        f"- Term list: {len(b1)} B1 terms ({sum(t['split'] == 'val' for t in b1)} val) + "
        f"{len(terms) - len(b1)} random CSTT entries (pairs only).",
        f"- Usage sentences (Gemini, 2 per term, first variant): {len(sents)} terms returned; "
        f"{n_usage_bad} rejected by the format check (term missing or no English in sentence 1).",
        f"- Dropped before mixing: {dict(dropped) or 'none'} (8-word-span decontamination vs the 388 items; MCQ-format filter).",
        f"- Replay: HiMed-West_Corpus (HiMed's own SFT data, Apache-2.0), ≤ {REPLAY_MAX_TOKENS} tokens, no MCQ layouts, "
        f"decontaminated; skipped while sampling: {dict(why)}.",
        f"- Mix rule: every hi→en pair (B1 + CSTT sample), en→hi pairs of B1 terms only, every usage example; "
        f"replay = {REPLAY_SHARE:.0%} of examples.", "",
        f"| file | examples | mix |", "|---|---:|---|",
        f"| sft_train.jsonl (95% terms) | {len(train)} | {kinds(train)} |",
        f"| sft_val.jsonl (5% held-out terms) | {len(val)} | {kinds(val)} |",
        f"| sft_train_full.jsonl (100% terms) | {len(full)} | {kinds(full)} |", "",
        f"Answers use HiMed's `## Thinking` / `## Response` shape. Gemini running total ${gf.total_cost():.2f}.",
        "Single LLM source for sentences; no human Hindi review.",
    ]
    Path("performance_eval/analysis_outputs/phase_b/b4_sft_data_card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sentences")
    sub.add_parser("build")
    args = ap.parse_args(argv)
    {"sentences": cmd_sentences, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
