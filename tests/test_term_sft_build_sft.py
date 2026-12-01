import random
import re

from performance_eval.term_sft.build_sft import (
    mix, ngram_overlap, pair_examples, replay_example, test_ngrams, usage_examples)

SHAPE = re.compile(r"^## Thinking\n\n.+\n\n## Response\n\n.+", re.S)
ENTRY = {"en": "osteoporosis", "en_synonyms": [], "kind": "b1", "split": "train",
         "variants": [{"hi": "अस्थिसुषिरता", "sources": ["gemini"]}, {"hi": "अस्थिछिद्रता", "sources": ["gemini"]}]}


def test_pair_both_directions_and_shape():
    ex = pair_examples(ENTRY, random.Random(0))
    hi2en = [e for e in ex if e["kind"] == "pair_hi2en"]
    en2hi = [e for e in ex if e["kind"] == "pair_en2hi"]
    assert len(hi2en) == 2 and len(en2hi) == 1
    assert all("osteoporosis" in e["assistant"].split("## Response")[1] for e in hi2en)
    assert "अस्थिसुषिरता" in en2hi[0]["assistant"] and "अस्थिछिद्रता" in en2hi[0]["assistant"]
    assert all(SHAPE.match(e["assistant"]) for e in ex)


def test_usage_example_has_paren_then_bare():
    s = ["अस्थिसुषिरता (osteoporosis) हड्डियों का रोग है।", "अस्थिसुषिरता में हड्डियाँ कमज़ोर होती हैं।"]
    [ex] = usage_examples(ENTRY, s)
    resp = ex["assistant"].split("## Response\n\n")[1]
    assert "अस्थिसुषिरता (osteoporosis)" in resp and resp.endswith(s[1])
    assert SHAPE.match(ex["assistant"]) and ex["user"] == "अस्थिसुषिरता क्या है?"


def test_usage_rejects_sentences_without_term():
    assert usage_examples(ENTRY, ["कुछ और।", "अस्थिसुषिरता रोग।"]) == []
    assert usage_examples(ENTRY, ["अस्थिसुषिरता रोग है।", "अस्थिसुषिरता रोग।"]) == []  # no English in s1


def test_no_mcq_format():
    ex = pair_examples(ENTRY, random.Random(0))
    for e in ex:
        assert not re.search(r"(^|\n)\s*\(?[A-D][.)]", e["user"] + "\n" + e["assistant"])
        assert "विकल्प" not in e["user"] + e["assistant"]


def test_replay_shape():
    ex = replay_example({"prompt": "प्रश्न?", "Complex_CoT": "सोच", "ground_truth": "उत्तर ", "source": "Medreason"}, 7)
    assert ex["assistant"] == "## Thinking\n\nसोच\n\n## Response\n\nउत्तर" and ex["kind"] == "replay"


def test_decontam_drops_8gram():
    items = [{"question": "एक दो तीन चार पाँच छह सात आठ नौ", "options": {"A": "x"}}]
    grams = test_ngrams(items)
    assert ngram_overlap("शुरू एक दो तीन चार पाँच छह सात आठ अंत", grams)
    assert not ngram_overlap("एक दो तीन चार पाँच छह सात", grams)


def test_mixture():
    hi2en = [{"kind": "pair_hi2en", "term_kind": tk, "id": f"h{i}"} for i, tk in enumerate(["b1"] * 300 + ["cstt_sample"] * 100)]
    en2hi = [{"kind": "pair_en2hi", "term_kind": tk, "id": f"e{i}"} for i, tk in enumerate(["b1"] * 150 + ["cstt_sample"] * 80)]
    usage = [{"kind": "usage", "term_kind": "b1", "id": f"u{i}"} for i in range(150)]
    replay = [{"kind": "replay", "term_kind": None, "id": f"r{i}"} for i in range(5000)]
    out = mix(hi2en + en2hi + usage, replay, random.Random(0))
    k = lambda kind, tk=None: sum(e["kind"] == kind and (tk is None or e["term_kind"] == tk) for e in out)
    assert k("pair_hi2en") == 400  # every hi->en pair
    assert k("pair_en2hi", "b1") == 150 and k("pair_en2hi", "cstt_sample") == 0
    assert k("usage") == 150
    assert abs(k("replay") / len(out) - 0.20) < 0.01


def test_val_terms_absent_from_train():
    import json
    from pathlib import Path
    d = Path("performance_eval/data/phase_b")
    if not (d / "sft_val.jsonl").exists():
        import pytest
        pytest.skip("built data not present")
    read = lambda f: [json.loads(l) for l in (d / f).read_text(encoding="utf-8").splitlines()]
    val_en = {e["en"] for e in read("sft_val.jsonl")}
    assert val_en and not val_en & {e["en"] for e in read("sft_train.jsonl") if e["en"]}
    assert val_en <= {e["en"] for e in read("sft_train_full.jsonl") if e["en"]}
