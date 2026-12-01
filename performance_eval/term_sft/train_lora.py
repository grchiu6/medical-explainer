"""Phase B6: LoRA SFT of HiMed-8B on the term data, then validation term recall per checkpoint (PACE GPU job).

  python -m performance_eval.term_sft.train_lora --train performance_eval/data/phase_b/sft_train.jsonl \\
      --val performance_eval/data/phase_b/sft_val.jsonl --out $SCRATCH/.../term_sft_95
  python -m performance_eval.term_sft.train_lora --train performance_eval/data/phase_b/sft_train_full.jsonl \\
      --out $SCRATCH/.../term_sft_100

Both runs use the same settings and save a checkpoint every half epoch. The 95% run (with --val) logs val loss and
writes recall.csv + selection.json (val term recall of the base model and every checkpoint: greedy, the B0.1 probe
question on the first Hindi variant of each held-out term, scored on the Response part). The scored model is the
100% run's checkpoint at the half-epoch step selection.json names (see the B1-B6 plan, Task 6).
Settings: LoRA r=16, alpha=32, dropout 0.05, all attention+MLP projections; lr 2e-4 cosine, warmup 3%,
2 epochs, effective batch 16 (2 x 8), max_len 1792, bf16, gradient checkpointing, seed 42; loss on assistant tokens only.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path

MODEL = "FreedomIntelligence/HiMed-8B"
# models/himed.py _DEFAULT_SYSTEM_PROMPT (copied so this module imports without torch)
SYSTEM_PROMPT = "आप एक सहायक चिकित्सा शिक्षक हैं। दिए गए निर्देशों का पालन करते हुए हिंदी में उत्तर दें।"
EOT = "<|eot_id|>"
CFG = {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 2e-4, "epochs": 2, "per_device_bs": 2, "grad_accum": 8,
       "max_len": 1792, "warmup_ratio": 0.03, "seed": 42, "recall_max_new_tokens": 512, "recall_batch": 16}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode_example(ex: dict, tokenizer, max_len: int) -> dict | None:
    """input_ids/labels with loss only on the assistant answer + <|eot_id|>. The prompt is tokenized exactly as
    models/himed.get_answer does at inference. None if the whole example does not fit in max_len."""
    formatted = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": ex["user"]}],
        add_generation_prompt=True, tokenize=False)
    p = tokenizer(formatted)["input_ids"]
    a = tokenizer(ex["assistant"] + EOT, add_special_tokens=False)["input_ids"]
    if len(p) + len(a) > max_len:
        return None
    return {"input_ids": p + a, "labels": [-100] * len(p) + a}


def recall_gen_kwargs() -> dict:
    """Same decoding as the B0.1 term probe (greedy, 512 new tokens, HiMed's sampling defaults neutralized)."""
    from performance_eval.run import build_gen_kwargs

    return build_gen_kwargs(False, max_new_tokens=CFG["recall_max_new_tokens"])


def warmup_steps(total_steps: int) -> int:
    """warmup_ratio as explicit steps (TrainingArguments.warmup_ratio is deprecated in transformers 5.x)."""
    return max(1, math.ceil(CFG["warmup_ratio"] * total_steps))


def half_epoch_steps(n_examples: int, effective_batch: int) -> int:
    return max(1, math.ceil(n_examples / effective_batch) // 2)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _encode_all(rows, tok, max_len):
    out, skipped = [], 0
    for r in rows:
        e = encode_example(r, tok, max_len)
        if e is None:
            skipped += 1
        else:
            out.append(e)
    return out, skipped


def _collate(pad_id):
    import torch

    def f(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            lab[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return f


def _val_terms(term_list: Path, limit: int | None) -> list[dict]:
    """Held-out B1 terms whose probed Hindi word (first variant) is not a variant of any training term,
    so recall measures transfer, not memorized near-duplicates (b cell / b-cell, ज्वर under pyrexia)."""
    from performance_eval.cstt_glossary import hi_letters

    rows = _read_jsonl(term_list)
    seen = {hi_letters(v["hi"]) for r in rows if r["split"] == "train" for v in r["variants"]}
    out = [r for r in rows if r["kind"] == "b1" and r["split"] == "val" and hi_letters(r["variants"][0]["hi"]) not in seen]
    return out[:limit] if limit else out


def _recall(model, tok, terms: list[dict]) -> tuple[float, list[dict]]:
    import torch

    from performance_eval.term_probe import build_probe_prompt, score_response

    tok.padding_side = "left"
    out = []
    for i in range(0, len(terms), CFG["recall_batch"]):
        chunk = terms[i:i + CFG["recall_batch"]]
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                            {"role": "user", "content": build_probe_prompt(t["variants"][0]["hi"])}],
                                           add_generation_prompt=True, tokenize=False) for t in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, **recall_gen_kwargs(), pad_token_id=tok.pad_token_id)
        for t, g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
            ans = tok.decode(g, skip_special_tokens=True).strip()
            ok = score_response(ans, [t["en"], *t.get("en_synonyms", [])])
            out.append({"en": t["en"], "hi": t["variants"][0]["hi"], "correct": ok, "answer": ans})
    tok.padding_side = "right"
    return sum(r["correct"] for r in out) / max(len(out), 1), out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None, help="held-out-term examples: val loss + recall selection")
    ap.add_argument("--terms", type=Path, default=Path("performance_eval/data/phase_b/term_list.jsonl"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="40 examples, 4 steps, recall on 5 terms")
    args = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(CFG["seed"])
    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token
    train_rows = _read_jsonl(args.train)
    val_rows = _read_jsonl(args.val) if args.val else []
    if args.smoke:
        train_rows, val_rows = train_rows[:40], val_rows[:8]
    train, skip_t = _encode_all(train_rows, tok, CFG["max_len"])
    val, skip_v = _encode_all(val_rows, tok, CFG["max_len"])
    eff = CFG["per_device_bs"] * CFG["grad_accum"]
    import transformers

    step = 2 if args.smoke else half_epoch_steps(len(train), eff)
    total = 4 if args.smoke else CFG["epochs"] * math.ceil(len(train) / eff)
    info = {"train_file": str(args.train), "val_file": str(args.val) if args.val else None, "n_train": len(train),
            "n_val": len(val), "skipped_too_long": {"train": skip_t, "val": skip_v}, "half_epoch_steps": step,
            "cfg": CFG, "targets": TARGETS, "smoke": args.smoke, "warmup_steps": warmup_steps(total),
            "transformers": transformers.__version__}
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))

    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=CFG["r"], lora_alpha=CFG["alpha"], lora_dropout=CFG["dropout"],
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    targs = TrainingArguments(
        output_dir=str(args.out), num_train_epochs=CFG["epochs"], max_steps=4 if args.smoke else -1,
        per_device_train_batch_size=CFG["per_device_bs"], per_device_eval_batch_size=CFG["per_device_bs"],
        gradient_accumulation_steps=CFG["grad_accum"], learning_rate=CFG["lr"], lr_scheduler_type="cosine",
        warmup_steps=warmup_steps(total), bf16=True, logging_steps=10, save_strategy="steps", save_steps=step,
        eval_strategy="steps" if val else "no", eval_steps=step if val else None, save_only_model=True,
        seed=CFG["seed"], data_seed=CFG["seed"], report_to=[], remove_unused_columns=False,
        dataloader_num_workers=2)
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val or None,
                      data_collator=_collate(tok.pad_token_id))
    trainer.train()
    (args.out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    if not args.val:
        print("no --val: checkpoints saved, recall/selection skipped (100% run)")
        return

    # validation term recall: base model, then each checkpoint
    terms = _val_terms(args.terms, 5 if args.smoke else None)
    base = model.unload() if hasattr(model, "unload") else model.get_base_model()
    base.eval()
    base.config.use_cache = True
    ckpts = sorted(args.out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    eval_loss = {h["step"]: h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h}
    total_steps = trainer.state.max_steps
    rows = []
    rec, answers = _recall(base, tok, terms)
    rows.append({"checkpoint": "base", "step": 0, "epoch_fraction": 0.0, "val_loss": "", "recall": rec})
    for c in ckpts:
        s = int(c.name.split("-")[1])
        m = PeftModel.from_pretrained(base, str(c))
        m.eval()
        rec, ans = _recall(m, tok, terms)
        (c / "recall_answers.json").write_text(json.dumps(ans, ensure_ascii=False, indent=1))
        rows.append({"checkpoint": c.name, "step": s, "epoch_fraction": round(CFG["epochs"] * s / total_steps, 3),
                     "val_loss": eval_loss.get(s, ""), "recall": rec})
        base = m.unload()
        print(rows[-1])
    (args.out / "base_recall_answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=1))
    with open(args.out / "recall.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cand = [r for r in rows if r["checkpoint"] != "base"]
    best = max(cand, key=lambda r: (r["recall"], -(r["val_loss"] if r["val_loss"] != "" else math.inf)))
    sel = {"best": best, "n_val_terms": len(terms), "base_recall": rows[0]["recall"],
           "rule": "highest val term recall; tie -> lower val loss. Scored model = the 100% run's checkpoint at the "
                   "same epoch_fraction."}
    (args.out / "selection.json").write_text(json.dumps(sel, indent=2))
    print(json.dumps(sel, indent=2))


if __name__ == "__main__":
    main()
