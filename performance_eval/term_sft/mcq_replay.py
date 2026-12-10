"""Phase B attempt 3: replay data = base HiMed-8B's own greedy answers to MCQs
(design performance_eval/docs/2026-12-10-phase-b-attempt3-mcq-replay-design.md).

  python -m performance_eval.term_sft.mcq_replay prompts                                  # laptop, no GPU
  python -m performance_eval.term_sft.mcq_replay generate --lang hi --out <jsonl> [--shard K --num-shards N]  # GPU
  python -m performance_eval.term_sft.mcq_replay build --gens <jsonl> [<jsonl> ...]       # no GPU

`prompts`: Hindi = OpenAI MMMLU Hindi, every subject except the five format-check dev subjects; English = 3,000
MedMCQA train questions (seed 42). A prompt is dropped if its question or an option shares an 8-word span with the 388
test items (Hindi or Google English translation) or a dev item, or its normalized question equals one of theirs
(questions under 8 words have no 8-gram). Rendered with format_check._item (build_prompt, the run.py builder).
`generate`: base HiMed answers them as at inference (greedy, 1,024 new tokens, default system prompt).
`build`: well-formed / correct pools -> sft_train{,_full}_{mcqall,mcqcorrect}.jsonl, sft_replayonly_full_mcqcorrect.jsonl.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from performance_eval.term_sft.build_sft import SEED, _tokens, ngram_overlap, test_ngrams
from performance_eval.term_sft.english_terms import DATA, RAW
from performance_eval.term_sft.format_check import DEV, HI_SUBJECTS, MMMLU, _item

PROMPTS_FILE = DATA / "mcq_replay_prompts.jsonl"
CARD = Path("performance_eval/analysis_outputs/phase_b/b9_mcq_replay_data_card.md")
BASE_SUMMARY = Path("performance_eval/outputs/phase_b/format_check/base_summary.json")  # attempt-2 base dev run
TRANSLATIONS = Path("performance_eval/data/milu_en/translations_google.jsonl")
N_EN = 3000
HI_SHARE = 0.75


def parse_qwo(qwo: str, n_options: int) -> tuple[str, dict[str, str]]:
    """Inverse of data_milu._format_qwo: the last n_options lines are 'X. text'."""
    lines = qwo.split("\n")
    q, opt_lines = "\n".join(lines[:-n_options]), lines[-n_options:]
    return q, {l[0]: l[3:] for l in opt_lines}


def norm_question(text: str) -> str:
    return " ".join(_tokens(text))


def is_contaminated(question: str, options: dict, grams: set, exact: set) -> bool:
    """Question and options only (never the rendered prompt: its instruction text is shared by every item)."""
    if norm_question(question) in exact:
        return True
    return any(ngram_overlap(t, grams) for t in [question, *options.values()])


def contamination() -> tuple[set, set]:
    """(8-grams, normalized questions) of the 388 Hindi items, their Google English translations, both dev sets."""
    from performance_eval.gloss_items import _test_items

    items = [{"question": it["question"], "options": it["options"]} for it in
             _test_items([Path("performance_eval/data/excluded_items.csv"),
                          Path("performance_eval/data/bad_translation_items.csv")], None)]
    items += [{"question": r["question"], "options": r["options"]} for r in _read(TRANSLATIONS)]
    for path in DEV.values():
        for r in _read(path):
            q, opts = parse_qwo(r["question_with_options"], r["n_options"])
            items.append({"question": q, "options": opts})
    return test_ngrams(items), {norm_question(it["question"]) for it in items}


def hi_prompts(rows: list[dict], grams: set, exact: set, rng: random.Random) -> tuple[list[dict], Counter]:
    """MMMLU Hindi rows (columns '', Question, A-D, Answer, Subject) outside HI_SUBJECTS; seeded order."""
    from performance_eval.data_milu import _clean

    out, why = [], Counter()
    for r in rows:
        if r.get("Subject") in HI_SUBJECTS:
            why["dev_subject"] += 1
            continue
        if r.get("Answer") not in ("A", "B", "C", "D") or not all(
                isinstance(r.get(k), str) and r[k].strip() for k in ("Question", "A", "B", "C", "D")):
            why["bad_row"] += 1
            continue
        q, opts = _clean(r["Question"]), {l: _clean(r[l]) for l in "ABCD"}
        if is_contaminated(q, opts, grams, exact):
            why["decontam"] += 1
            continue
        out.append(_item(f"mmmlu_hi:{r['Subject']}:{r['']}", q, opts, r["Answer"], "hi"))
    rng.shuffle(out)
    return out, why


def en_prompts(rows: list[dict], grams: set, exact: set, n: int, rng: random.Random) -> tuple[list[dict], Counter]:
    """First n usable MedMCQA rows in a seeded shuffle: 4 options, valid key, not contaminated, no repeated question."""
    from performance_eval.data_milu import _clean

    idx = list(range(len(rows)))
    rng.shuffle(idx)
    out, why, seen = [], Counter(), set()
    for i in idx:
        r = rows[i]
        if r.get("cop") not in (0, 1, 2, 3) or not all(
                isinstance(r.get(k), str) and r[k].strip() for k in ("question", "opa", "opb", "opc", "opd")):
            why["bad_row"] += 1
            continue
        q, opts = _clean(r["question"]), {l: _clean(r[f"op{l.lower()}"]) for l in "ABCD"}
        key = norm_question(q)
        if is_contaminated(q, opts, grams, exact):
            why["decontam"] += 1
        elif key in seen:
            why["duplicate"] += 1
        else:
            seen.add(key)
            out.append(_item(f"mmcqa_en:{r['id']}", q, opts, "ABCD"[r["cop"]], "en"))
            if len(out) >= n:
                break
    return out, why


def shard(records: list, k: int, n: int) -> list:
    return records[k::n]


# ---------- build ----------

def parsed_letter(rec: dict) -> str | None:
    """first_letter scorer with the item's own option count (a letter beyond it -> None)."""
    from performance_eval.score import score_rows

    return score_rows([{"item_id": rec["id"], "reference_answer": rec["answer_letter"], "n_options": rec["n_options"],
                        "model_answer": rec["text"]}], "first_letter")[0]["parsed_letter"]


def classify(rec: dict, grams: set) -> tuple[str | None, bool]:
    """(drop reason or None, correct). Well-formed = selfreplay.reject_reason passes and a letter is found;
    the generated text must also share no 8-word span with the 388 items."""
    from performance_eval.term_sft.selfreplay import reject_reason

    reason = reject_reason(rec)
    if reason:
        return reason, False
    letter = parsed_letter(rec)
    if letter is None:
        return "no_letter", False
    if ngram_overlap(rec["text"], grams):
        return "decontam", False
    return None, letter == rec["answer_letter"]


def mcq_example(rec: dict, correct: bool) -> dict:
    from performance_eval.term_sft.selfreplay import self_replay_example

    return {**self_replay_example(rec), "kind": "replay_mcq", "language": rec["language"], "correct": correct,
            "answer_letter": rec["answer_letter"]}


def mix_lang(terms: list, pools: dict[str, list], rng_seed: int = SEED) -> list:
    """Term rows in the mix (build_sft._in_mix) + replay = 20% of the total, HI_SHARE of it Hindi; replay rows are
    sampled with the seed from each language pool, then everything is shuffled with the seed."""
    from performance_eval.term_sft.build_sft import REPLAY_SHARE, _in_mix

    terms = [e for e in terms if _in_mix(e)]
    n_replay = round(len(terms) * REPLAY_SHARE / (1 - REPLAY_SHARE))
    need = {"hi": round(n_replay * HI_SHARE)}
    need["en"] = n_replay - need["hi"]
    for lang, k in need.items():
        if len(pools[lang]) < k:
            raise ValueError(f"{lang} pool {len(pools[lang])} < needed {k}")
    out = terms + [e for lang, k in need.items() for e in random.Random(rng_seed).sample(pools[lang], k)]
    random.Random(rng_seed).shuffle(out)
    return out


def _grams388() -> set:
    from performance_eval.term_sft.selfreplay import _grams

    return _grams()


def _q(xs: list[int], f: float):
    return sorted(xs)[int(len(xs) * f)] if xs else "n/a"


def cmd_build(args) -> None:
    prompts = _read(args.prompts)  # pool order = prompt order (seeded), not generation order
    gens = {}
    for path in args.gens:
        for g in _read(path):
            if g["id"] in gens and gens[g["id"]]["text"] != g["text"]:
                raise SystemExit(f"{g['id']} generated twice with different text ({path})")
            gens[g["id"]] = g
    grams = _grams388()
    pools = {(l, v): [] for l in ("hi", "en") for v in ("mcqall", "mcqcorrect")}
    stats = {l: Counter() for l in ("hi", "en")}
    lens = {l: [] for l in ("hi", "en")}
    for p in prompts:
        lang, st = p["language"], stats[p["language"]]
        st["prompts"] += 1
        g = gens.get(p["id"])
        if g is None:
            st["not_generated"] += 1
            continue
        reason, correct = classify(g, grams)
        if reason:
            st[reason] += 1
            continue
        st["well_formed"] += 1
        st["correct"] += correct
        lens[lang].append(len(g["text"]))
        pools[(lang, "mcqall")].append(mcq_example(g, correct))
        if correct:
            pools[(lang, "mcqcorrect")].append(mcq_example(g, correct))

    base = json.loads(BASE_SUMMARY.read_text()) if BASE_SUMMARY.exists() else None
    lines = ["# B9 MCQ replay data card (Phase B attempt 3)", "",
             "Design: `performance_eval/docs/2026-12-10-phase-b-attempt3-mcq-replay-design.md`.",
             "Targets: base HiMed-8B's own greedy answers (default system prompt, 1,024 new tokens), batched, left padding.",
             "Well-formed = `## Thinking` and `## Response`, not cut off, no loop, `first_letter` finds a letter, and no "
             "8-word span shared with the 388 items. Correct = well-formed and the letter matches the key.", "",
             "| language | prompts | well-formed | correct | median chars | p90 chars | base dev median chars | dropped |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for l in ("hi", "en"):
        st = stats[l]
        drops = {k: v for k, v in st.items() if k not in ("prompts", "well_formed", "correct")}
        bm = f"{base[l]['median_chars']:.0f}" if base else "n/a"
        lines.append(f"| {l} | {st['prompts']} | {st['well_formed']} | {st['correct']} | {_q(lens[l], 0.5)} | "
                     f"{_q(lens[l], 0.9)} | {bm} | {drops or 'none'} |")

    n_missing = sum(stats[l]["not_generated"] for l in stats)
    if n_missing and not args.allow_missing:
        lines += ["", f"**STOP: {n_missing} prompts were never generated (a shard missing from --gens?). "
                      "No file written; pass every gens file, or --allow-missing on purpose.**"]
        print("\n".join(lines))
        raise SystemExit(1)
    out, err = {}, None
    try:
        for tag, src in (("", "sft_train.jsonl"), ("_full", "sft_train_full.jsonl")):
            terms = [e for e in _read(DATA / src) if e["kind"] != "replay"]
            for v in ("mcqall", "mcqcorrect"):
                out[f"sft_train{tag}_{v}"] = mix_lang(terms, {l: pools[(l, v)] for l in ("hi", "en")})
    except ValueError as e:
        err = e
    if err:
        lines += ["", f"**STOP: {err}. No attempt-3 training file written; report to the user.**"]
        print("\n".join(lines))
        raise SystemExit(1)
    out["sft_replayonly_full_mcqcorrect"] = [e for e in out["sft_train_full_mcqcorrect"] if e["kind"] == "replay_mcq"]
    for name, rows in out.items():
        _write(DATA / f"{name}.jsonl", rows)

    lines += ["", "| file | rows | hi replay | en replay | replay rows correct |", "|---|---:|---:|---:|---:|"]
    for name, rows in out.items():
        rep = [e for e in rows if e["kind"] == "replay_mcq"]
        lines.append(f"| {name}.jsonl | {len(rows)} | {sum(e['language'] == 'hi' for e in rep)} | "
                     f"{sum(e['language'] == 'en' for e in rep)} | {sum(e['correct'] for e in rep) / len(rep):.1%} |")
    lines += ["", "Replay share 20% of examples (75% Hindi / 25% English), sampled with seed 42 from each pool. "
              "Targets are model output, not human-verified; `mcqall` keeps wrong answers on purpose.",
              "`sft_replayonly_full_mcqcorrect.jsonl` = the replay rows of the 100% `mcqcorrect` mix (control model; "
              "only trained if `mcqcorrect` is chosen)."]
    CARD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for e in rows:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def cmd_prompts(args) -> None:
    import csv

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    grams, exact = contamination()
    path = hf_hub_download(MMMLU[0], MMMLU[1], repo_type="dataset", revision=MMMLU[2])
    with open(path, encoding="utf-8", newline="") as f:
        hi, why_hi = hi_prompts(list(csv.DictReader(f)), grams, exact, random.Random(SEED))
    en, why_en = en_prompts(list(load_dataset("openlifescienceai/medmcqa", split="train")), grams, exact, N_EN,
                            random.Random(SEED))
    if len(en) < N_EN:
        raise SystemExit(f"only {len(en)} English prompts < {N_EN}")
    _write(args.out, hi + en)
    print(f"hi: {len(hi)} kept, dropped {dict(why_hi)}\nen: {len(en)} kept, skipped while sampling {dict(why_en)}"
          f"\n-> {args.out}")


def cmd_generate(args) -> None:
    from performance_eval.term_sft import gen

    recs = [r for r in _read(args.prompts) if r["language"] == args.lang]
    recs = shard(recs, args.shard, args.num_shards)[: args.limit]
    print(f"{args.lang} shard {args.shard}/{args.num_shards}: {len(recs)} prompts", flush=True)
    model, tok = gen.load(None)  # BASE HiMed: replay = the base model's own answers
    gen.generate_resumable(recs, args.out, model, tok, args.batch_size)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--out", type=Path, default=PROMPTS_FILE)
    g = sub.add_parser("generate")
    g.add_argument("--lang", required=True, choices=["hi", "en"])
    g.add_argument("--prompts", type=Path, default=PROMPTS_FILE)
    g.add_argument("--out", type=Path, required=True, help="JSONL; re-run the same command to resume")
    g.add_argument("--shard", type=int, default=0)
    g.add_argument("--num-shards", type=int, default=1)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--limit", type=int, default=None, help="smoke test: first N prompts of the shard")
    b = sub.add_parser("build")
    b.add_argument("--prompts", type=Path, default=PROMPTS_FILE)
    b.add_argument("--gens", type=Path, nargs="+", required=True, help="every generation file (all shards)")
    b.add_argument("--allow-missing", action="store_true", help="build even if some prompts were never generated")
    args = ap.parse_args(argv)
    if args.cmd == "generate" and not 0 <= args.shard < args.num_shards:
        ap.error("need 0 <= --shard < --num-shards")
    {"prompts": cmd_prompts, "generate": cmd_generate, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
