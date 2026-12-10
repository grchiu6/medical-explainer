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
    args = ap.parse_args(argv)
    if args.cmd == "generate" and not 0 <= args.shard < args.num_shards:
        ap.error("need 0 <= --shard < --num-shards")
    {"prompts": cmd_prompts, "generate": cmd_generate}[args.cmd](args)


if __name__ == "__main__":
    main()
