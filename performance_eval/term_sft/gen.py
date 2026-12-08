"""Batched greedy generation for HiMed-8B (optionally + a LoRA adapter), used by selfreplay.py and format_check.py.

Decoding and prompt formatting match the scored runs (performance_eval/run.py `build_gen_kwargs(False, max_new_tokens=1024)`
through models/himed.py): greedy, repetition_penalty 1.0, HiMed's default Hindi system prompt, and the prompt tokenized
with tokenizer(formatted) exactly as himed.get_answer does. Differences from one-by-one generation: left padding in a
batch (bf16 numerics can change a rare token).

torch / transformers are imported inside functions so the pure helpers can be tested without them.
"""

import json
from pathlib import Path

from performance_eval.term_sft.train_lora import SYSTEM_PROMPT

MODEL = "FreedomIntelligence/HiMed-8B"
MAX_NEW_TOKENS = 1024  # same as the attempt-1 scored runs; do not raise


def gen_kwargs(max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    from performance_eval.run import build_gen_kwargs

    return build_gen_kwargs(False, max_new_tokens=max_new_tokens)


def count_new_tokens(ids: list[int], eos_ids: set[int], max_new_tokens: int) -> tuple[int, bool]:
    """(number of generated tokens up to and including the first EOS, hit_limit).
    hit_limit = no EOS within max_new_tokens tokens (the answer was cut off)."""
    for i, t in enumerate(ids[:max_new_tokens]):
        if t in eos_ids:
            return i + 1, False
    return min(len(ids), max_new_tokens), True


def load(adapter: str | None):
    """(model, tokenizer) with left padding; adapter = LoRA checkpoint dir or None for base HiMed."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": 0})
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def format_user(tok, user: str) -> str:
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                                   add_generation_prompt=True, tokenize=False)


def generate_batch(model, tok, users: list[str], max_new_tokens: int = MAX_NEW_TOKENS) -> list[dict]:
    """One dict per user prompt: text (decoded, special tokens skipped, stripped), n_new_tokens, hit_limit."""
    import torch

    enc = tok([format_user(tok, u) for u in users], return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, **gen_kwargs(max_new_tokens), pad_token_id=tok.pad_token_id)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    rows = []
    for g in out[:, enc["input_ids"].shape[1]:]:
        ids = g.tolist()
        n, hit = count_new_tokens(ids, eos_ids, max_new_tokens)
        rows.append({"text": tok.decode(ids[:n], skip_special_tokens=True).strip(), "n_new_tokens": n, "hit_limit": hit})
    return rows


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def generate_resumable(records: list[dict], out_path: Path, model, tok, batch_size: int,
                       max_new_tokens: int = MAX_NEW_TOKENS) -> None:
    """Generate for records [{"id", "user", ...}] and append one JSONL row per record (the record plus text,
    n_new_tokens, hit_limit). Records whose id is already in out_path are skipped, so a killed job resumes by re-running.
    Batches are formed from prompts sorted by length (less padding)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = sorted((r for r in records if r["id"] not in done), key=lambda r: len(r["user"]))
    print(f"{len(done)} done, {len(todo)} remaining", flush=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch_size):
            chunk = todo[i:i + batch_size]
            for rec, res in zip(chunk, generate_batch(model, tok, [r["user"] for r in chunk], max_new_tokens)):
                f.write(json.dumps({**rec, **res}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {min(i + batch_size, len(todo))}/{len(todo)}", flush=True)
