import os

import pytest

from performance_eval.term_sft.train_lora import encode_example, half_epoch_steps


def _tok():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("FreedomIntelligence/HiMed-8B")
    except Exception:
        pytest.skip("HiMed tokenizer not cached")


EX = {"user": "‘अस्थिसुषिरता’ का अंग्रेज़ी चिकित्सा शब्द क्या है?",
      "assistant": "## Thinking\n\nयह शब्द है।\n\n## Response\n\nosteoporosis"}


def test_labels_cover_exactly_assistant():
    tok = _tok()
    enc = encode_example(EX, tok, 1024)
    lab = [t for t in enc["labels"] if t != -100]
    assert tok.decode(lab) == EX["assistant"] + "<|eot_id|>"
    assert len(enc["labels"]) == len(enc["input_ids"])
    n_prompt = enc["labels"].index(lab[0])
    assert tok.decode(enc["input_ids"][:n_prompt]).endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_prompt_matches_inference_tokenization():
    tok = _tok()
    from performance_eval.term_sft.train_lora import SYSTEM_PROMPT
    formatted = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": EX["user"]}],
                                        add_generation_prompt=True, tokenize=False)
    enc = encode_example(EX, tok, 1024)
    n_prompt = sum(1 for t in enc["labels"] if t == -100)
    assert enc["input_ids"][:n_prompt] == tok(formatted)["input_ids"]


def test_too_long_returns_none():
    tok = _tok()
    assert encode_example({**EX, "assistant": EX["assistant"] + " शब्द" * 2000}, tok, 1024) is None


def test_half_epoch_steps():
    assert half_epoch_steps(n_examples=1000, effective_batch=16) == 31  # ceil(1000/16)=63 -> 31
    assert half_epoch_steps(n_examples=10, effective_batch=16) == 1


def test_himed_lora_requires_adapter_env(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.delenv("HIMED_ADAPTER", raising=False)
    from models import himed_lora
    with pytest.raises(RuntimeError, match="HIMED_ADAPTER"):
        himed_lora.get_answer("x")


def test_recall_decoding_matches_b0_probe():
    from performance_eval.run import build_gen_kwargs
    from performance_eval.term_sft.train_lora import recall_gen_kwargs
    assert recall_gen_kwargs() == build_gen_kwargs(False, max_new_tokens=512)


def test_recall_terms_exclude_hindi_seen_in_training(tmp_path):
    import json
    from performance_eval.term_sft.train_lora import _val_terms
    rows = [
        {"en": "b cell", "kind": "b1", "split": "val", "variants": [{"hi": "बी कोशिका"}]},
        {"en": "b-cell", "kind": "b1", "split": "train", "variants": [{"hi": "बी कोशिका"}]},
        {"en": "osteoporosis", "kind": "b1", "split": "val", "variants": [{"hi": "अस्थिसुषिरता"}]},
        {"en": "x", "kind": "cstt_sample", "split": "train", "variants": [{"hi": "अस्थि"}]},
    ]
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    assert [t["en"] for t in _val_terms(p, None)] == ["osteoporosis"]


def test_warmup_steps():
    from performance_eval.term_sft.train_lora import warmup_steps
    assert warmup_steps(2538) == 77  # ceil(0.03 * 2538)
    assert warmup_steps(4) == 1
