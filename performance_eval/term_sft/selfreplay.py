"""Phase B attempt 2: replay data = base HiMed-8B's own greedy answers (plan 2026-12-08-phase-b-revision-replay-plan.md).

  python -m performance_eval.term_sft.selfreplay prompts                  # laptop/login node, no GPU, no Gemini
  python -m performance_eval.term_sft.selfreplay generate --out <jsonl>   # GPU (scripts/phase_b_selfreplay_gen.sh)
  python -m performance_eval.term_sft.selfreplay build --gens <jsonl>     # no GPU

`prompts`: HiMed-West_Corpus prompts that are not MCQs and share no 8-gram with the 388 test items (seed 42 order).
`generate`: base HiMed answers them exactly as at inference (greedy, 1,024 new tokens, default system prompt).
`build`: keep answers with `## Thinking` and `## Response`, not cut off, no repeated loop, no 8-gram with the 388;
mix with the existing term examples (build_sft.mix, replay = 20%) -> sft_train_selfreplay.jsonl,
sft_train_full_selfreplay.jsonl; also the replay-free sft_train_noreplay.jsonl / sft_train_full_noreplay.jsonl.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from performance_eval.term_sft.build_sft import (
    HIMED_CORPUS, REPLAY_SHARE, SEED, _in_mix, _tokens, is_mcq, mix, ngram_overlap, test_ngrams)
from performance_eval.term_sft.english_terms import DATA, RAW

N_PROMPTS = 5200
PROMPTS_FILE = DATA / "selfreplay_prompts.jsonl"
GENS_FILE = RAW / "selfreplay_gens.jsonl"
CARD = Path("performance_eval/analysis_outputs/phase_b/b8_selfreplay_data_card.md")
LOOP_N, LOOP_K = 8, 4  # an 8-word span repeated >= 4 times = a loop


def has_loop(text: str, n: int = LOOP_N, k: int = LOOP_K) -> bool:
    w = _tokens(text)
    counts = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return any(c >= k for c in counts.values())


def reject_reason(rec: dict) -> str | None:
    """Why a generated answer is not usable as a training target; None = keep."""
    text = rec["text"]
    if rec["hit_limit"]:
        return "hit_token_limit"
    if "## Thinking" not in text:
        return "no_thinking"
    head, sep, response = text.partition("## Response")
    if not sep or not response.strip():
        return "no_response"
    if has_loop(text):
        return "loop"
    return None


def select_prompts(recs: list[dict], grams: set, n: int, rng: random.Random) -> tuple[list[dict], Counter]:
    """First n usable prompts in a seeded shuffle: all three text fields present, not an MCQ, no 8-gram shared with
    the test items, no duplicate prompt. (build_sft._replay_pool's rules minus its length filter.)"""
    idx = list(range(len(recs)))
    rng.shuffle(idx)
    out, why, seen = [], Counter(), set()
    for i in idx:
        r = recs[i]
        if not all(isinstance(r.get(k), str) and r[k].strip() for k in ("prompt", "Complex_CoT", "ground_truth")):
            why["missing_field"] += 1
            continue
        user = r["prompt"].strip()
        if is_mcq(user):
            why["mcq_format"] += 1
        elif ngram_overlap(user, grams):
            why["decontam"] += 1
        elif user in seen:
            why["duplicate"] += 1
        else:
            seen.add(user)
            out.append({"id": f"rs:{i}", "user": user, "source": r.get("source")})
            if len(out) >= n:
                break
    return out, why


def self_replay_example(rec: dict) -> dict:
    """Same fields as build_sft.replay_example; the assistant text is the model's own output, verbatim."""
    return {"id": rec["id"], "kind": "replay_self", "en": None, "split": "train", "term_kind": None,
            "user": rec["user"], "assistant": rec["text"], "source": rec.get("source")}


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for e in rows:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def _grams() -> set:
    from performance_eval.gloss_items import _test_items

    return test_ngrams(_test_items([Path("performance_eval/data/excluded_items.csv"),
                                    Path("performance_eval/data/bad_translation_items.csv")], None))


def cmd_prompts(args) -> None:
    from huggingface_hub import hf_hub_download

    recs = json.loads(Path(hf_hub_download(HIMED_CORPUS[0], HIMED_CORPUS[1], repo_type="dataset")).read_text(encoding="utf-8"))
    pool, why = select_prompts(recs, _grams(), args.n, random.Random(SEED))
    _write(args.out, pool)
    print(f"{len(pool)} prompts -> {args.out}; skipped while sampling: {dict(why)}")


def cmd_generate(args) -> None:
    from performance_eval.term_sft import gen

    recs = _read(args.prompts)[: args.limit]
    model, tok = gen.load(None)  # base HiMed: replay targets are the BASE model's own answers
    gen.generate_resumable(recs, args.out, model, tok, args.batch_size)


def cmd_build(args) -> None:
    prompts = _read(args.prompts)  # pool order = prompt order (seeded shuffle), not generation order
    gens = {r["id"]: r for r in _read(args.gens)}
    grams = _grams()
    why, pool = Counter(), []
    for p in prompts:
        g = gens.get(p["id"])
        if g is None:
            why["not_generated"] += 1
            continue
        reason = reject_reason(g) or ("decontam" if ngram_overlap(g["user"] + " " + g["text"], grams) else None)
        if reason:
            why[reason] += 1
        else:
            pool.append(self_replay_example(g))
    lens = sorted(len(e["assistant"]) for e in pool)

    out, short = {}, []
    for tag, src in (("", "sft_train.jsonl"), ("_full", "sft_train_full.jsonl")):
        terms = [e for e in _read(DATA / src) if e["kind"] != "replay"]
        assert all(_in_mix(e) for e in terms), "term rows must already be the mixed term set"
        try:
            out[f"sft_train{tag}_selfreplay"] = mix(terms, pool, random.Random(SEED))
        except ValueError as err:  # pool too small for the 20% share: no-replay files are still written
            short.append(f"sft_train{tag}_selfreplay: not written ({err})")
        noreplay = list(terms)
        random.Random(SEED).shuffle(noreplay)
        out[f"sft_train{tag}_noreplay"] = noreplay
    for name, rows in out.items():
        _write(DATA / f"{name}.jsonl", rows)

    n_rep = {k: sum(e["kind"] == "replay_self" for e in v) for k, v in out.items()}
    lines = [
        "# B8 self-generated replay data card (Phase B attempt 2)", "",
        "Plan: `performance_eval/docs/2026-12-08-phase-b-revision-replay-plan.md`.", "",
        f"- Prompts: {len(prompts)} HiMed-West_Corpus prompts (not MCQ-format, no 8-word span shared with the 388 items).",
        f"- Targets: base HiMed-8B's own greedy answers (default system prompt, 1,024 new tokens, repetition_penalty 1.0, "
        f"batched with left padding); generated for {len(gens)} prompts.",
        f"- Kept {len(pool)}; dropped {dict(why) or 'none'} "
        f"(rules: `## Thinking` and `## Response` present, not cut off at the token limit, no {LOOP_N}-word span repeated "
        f"≥ {LOOP_K} times, no 8-word span shared with the 388 items).",
        f"- Kept answer length (characters): median {lens[len(lens) // 2] if lens else 'n/a'}, "
        f"p90 {lens[int(len(lens) * 0.9)] if lens else 'n/a'}. Attempt-1 replay targets: median reasoning 2,077.",
        f"- Replay share {REPLAY_SHARE:.0%} via `build_sft.mix`.", "",
        "| file | examples | self-replay examples |", "|---|---:|---:|",
        *(f"| {k}.jsonl | {len(v)} | {n_rep[k]} |" for k, v in out.items()), "",
        *(f"- {s}" for s in short), *([""] if short else []),
        "Targets are model output, not human-verified; they carry whatever errors base HiMed makes.",
    ]
    CARD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--n", type=int, default=N_PROMPTS)
    p.add_argument("--out", type=Path, default=PROMPTS_FILE)
    g = sub.add_parser("generate")
    g.add_argument("--prompts", type=Path, default=PROMPTS_FILE)
    g.add_argument("--out", type=Path, required=True, help="JSONL; re-run the same command to resume")
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--limit", type=int, default=None, help="smoke test: first N prompts only")
    b = sub.add_parser("build")
    b.add_argument("--prompts", type=Path, default=PROMPTS_FILE)
    b.add_argument("--gens", type=Path, default=GENS_FILE)
    args = ap.parse_args(argv)
    {"prompts": cmd_prompts, "generate": cmd_generate, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
