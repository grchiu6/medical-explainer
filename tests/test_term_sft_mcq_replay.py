import random

from performance_eval.data_milu import _format_qwo
from performance_eval.prompts import build_prompt
from performance_eval.term_sft.build_sft import test_ngrams
from performance_eval.term_sft.format_check import HI_SUBJECTS
from performance_eval.term_sft.mcq_replay import (
    en_prompts, hi_prompts, is_contaminated, norm_question, parse_qwo, shard)

Q = "निम्नलिखित में से कौन सा अंग शरीर में रक्त को पंप करने का कार्य करता है?"
OPTS = {"A": "हृदय", "B": "यकृत", "C": "फेफड़े", "D": "गुर्दे"}


def test_parse_qwo_roundtrip():
    assert parse_qwo(_format_qwo(Q, OPTS), 4) == (Q, OPTS)
    q2 = "पहली पंक्ति\nदूसरी पंक्ति"
    assert parse_qwo(_format_qwo(q2, OPTS), 4) == (q2, OPTS)


def test_is_contaminated_ignores_template():
    grams = test_ngrams([{"question": Q, "options": OPTS}])
    other_q = "विटामिन सी की कमी से कौन सा रोग होता है?"
    other = {"A": "स्कर्वी", "B": "रिकेट्स", "C": "बेरीबेरी", "D": "पेलाग्रा"}
    # the rendered prompt shares all of build_prompt's instruction text with any test item's prompt
    assert len(build_prompt(_format_qwo(other_q, other), 4)) > 100
    assert not is_contaminated(other_q, other, grams, set())
    leak = {**other, "C": "यह कथन: " + Q}
    assert is_contaminated(other_q, leak, grams, set())


def test_is_contaminated_exact_short_question():
    exact = {norm_question("Drug of choice for X")}
    assert is_contaminated("Drug of choice for X", {"A": "a"}, set(), exact)
    assert is_contaminated("  drug of CHOICE   for x. ", {"A": "a"}, set(), exact)
    assert not is_contaminated("Drug of choice for Y", {"A": "a"}, set(), exact)


def _mrow(i, subject="philosophy", answer="B", q=None, a="विकल्प एक"):
    return {"": str(i), "Question": q or f"प्रश्न संख्या {i} के बारे में कौन सा कथन सही है?", "A": a,
            "B": "विकल्प दो", "C": "विकल्प तीन", "D": "विकल्प चार", "Answer": answer, "Subject": subject}


def test_hi_prompts_excludes_dev_subjects_and_bad_rows():
    grams = test_ngrams([{"question": Q, "options": {}}])
    rows = [_mrow(0), _mrow(1, subject=HI_SUBJECTS[0]), _mrow(2, answer="E"), _mrow(3, a=" "),
            _mrow(4, q="अतिरिक्त " + Q), _mrow(5, subject="world_religions")]
    out, why = hi_prompts(rows, grams, set(), random.Random(42))
    assert sorted(o["id"] for o in out) == ["mmmlu_hi:philosophy:0", "mmmlu_hi:world_religions:5"]
    assert why == {"dev_subject": 1, "bad_row": 2, "decontam": 1}
    assert all(o["language"] == "hi" and o["answer_letter"] == "B" and o["n_options"] == 4 for o in out)
    assert "प्रश्न संख्या 0" in out[[o["id"] for o in out].index("mmmlu_hi:philosophy:0")]["user"]
    assert hi_prompts(rows, grams, set(), random.Random(42))[0] == out


def _erow(i, q=None, cop=1):
    return {"id": f"e{i}", "question": q or f"Which enzyme number {i} is rate limiting here?", "opa": "a", "opb": "b",
            "opc": "c", "opd": "d", "cop": cop}


def test_en_prompts_samples_n_and_dedups():
    rows = [_erow(i) for i in range(8)] + [_erow(8, q="Same question?"), _erow(9, q="same  QUESTION?"),
                                            _erow(10, cop=7)]
    out, why = en_prompts(rows, set(), set(), 20, random.Random(42))  # more than available: every row is seen
    assert len(out) == 9 and why["duplicate"] == 1 and why["bad_row"] == 1
    assert all(o["id"].startswith("mmcqa_en:") and o["language"] == "en" for o in out)
    assert {o["answer_letter"] for o in out} == {"B"}
    out5, _ = en_prompts(rows, set(), set(), 5, random.Random(42))
    assert len(out5) == 5 and out5 == en_prompts(rows, set(), set(), 5, random.Random(42))[0]
    assert len({norm_question(parse_qwo(o["question_with_options"], 4)[0]) for o in out}) == 9


def test_shard_disjoint_and_complete():
    r = list(range(11))
    for n in (1, 2, 3):
        parts = [shard(r, k, n) for k in range(n)]
        assert sorted(x for p in parts for x in p) == r
        assert sum(map(len, parts)) == len(r)


# ---------- Task 2: build ----------

import json  # noqa: E402

import pytest  # noqa: E402

from performance_eval.term_sft import mcq_replay  # noqa: E402
from performance_eval.term_sft.mcq_replay import classify, mcq_example, mix_lang, parsed_letter  # noqa: E402


def _ans(letter, n_options=4, key="B", hit=False, lang="hi", i=0, text=None):
    text = text or f"## Thinking\n\nछोटा विचार।\n\n## Response\n\n{letter}. उत्तर"
    return {"id": f"x:{lang}:{i}", "language": lang, "user": "प्रश्न", "answer_letter": key, "n_options": n_options,
            "question_with_options": "q", "raw_prompt": None, "text": text, "hit_limit": hit, "n_new_tokens": 40}


def test_classify_reasons_and_correct():
    assert parsed_letter(_ans("B")) == "B"
    assert classify(_ans("B"), set()) == (None, True)
    assert classify(_ans("C"), set()) == (None, False)
    assert classify(_ans("B", hit=True), set()) == ("hit_token_limit", False)
    assert classify(_ans("", text="## Thinking\n\nx\n\n## Response\n\nपता नहीं"), set()) == ("no_letter", False)
    assert classify(_ans("D", n_options=3, key="C"), set()) == ("no_letter", False)
    grams = test_ngrams([{"question": Q, "options": {}}])
    leak = _ans("B", text=f"## Thinking\n\n{Q}\n\n## Response\n\nB. उत्तर")
    assert classify(leak, grams) == ("decontam", False)


def test_mcq_example_fields():
    ex = mcq_example(_ans("C"), False)
    assert ex["kind"] == "replay_mcq" and ex["language"] == "hi" and ex["correct"] is False
    assert ex["answer_letter"] == "B" and ex["assistant"] == _ans("C")["text"] and ex["split"] == "train"


def _terms(n):
    return [{"id": f"t{i}", "kind": "pair_hi2en", "term_kind": "b1"} for i in range(n)]


def _pool(lang, n):
    return [{"id": f"{lang}{i}", "kind": "replay_mcq", "language": lang} for i in range(n)]


def test_mix_lang_counts():
    pools = {"hi": _pool("hi", 5000), "en": _pool("en", 2000)}
    out = mix_lang(_terms(15615), pools)
    rep = [e for e in out if e["kind"] == "replay_mcq"]
    assert len(rep) == 3904 and sum(e["language"] == "hi" for e in rep) == 2928
    full = [e for e in mix_lang(_terms(16232), pools) if e["kind"] == "replay_mcq"]
    assert sum(e["language"] == "hi" for e in full) == 3044 and sum(e["language"] == "en" for e in full) == 1014
    assert mix_lang(_terms(15615), pools) == out


def test_mix_lang_short_pool_names_language():
    with pytest.raises(ValueError, match="en pool 500"):
        mix_lang(_terms(15615), {"hi": _pool("hi", 5000), "en": _pool("en", 500)})


def _setup_build(tmp_path, monkeypatch, n_hi, n_en, n_terms=40):
    monkeypatch.setattr(mcq_replay, "DATA", tmp_path)
    monkeypatch.setattr(mcq_replay, "CARD", tmp_path / "card.md")
    monkeypatch.setattr(mcq_replay, "BASE_SUMMARY", tmp_path / "none.json")
    terms = [{"id": f"t{i}", "kind": "pair_hi2en", "term_kind": "b1", "user": "u", "assistant": "a"}
             for i in range(n_terms)]
    old_replay = [{"id": "r:0", "kind": "replay", "user": "u", "assistant": "a"}]
    for name in ("sft_train.jsonl", "sft_train_full.jsonl"):
        (tmp_path / name).write_text("".join(json.dumps(e) + "\n" for e in terms + old_replay))
    gens = [_ans("B" if i % 2 else "C", lang="hi", i=i) for i in range(n_hi)]
    gens += [_ans("B" if i % 2 else "C", lang="en", i=i) for i in range(n_en)]
    prompts = [{k: v for k, v in g.items() if k not in ("text", "hit_limit", "n_new_tokens")} for g in gens]
    prompts.append({**prompts[0], "id": "x:hi:never"})  # never generated
    (tmp_path / "p.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in prompts))
    (tmp_path / "g.jsonl").write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in gens))
    monkeypatch.setattr(mcq_replay, "_grams388", lambda: set())
    return ["build", "--prompts", str(tmp_path / "p.jsonl"), "--gens", str(tmp_path / "g.jsonl")]


def test_build_writes_nothing_when_short(tmp_path, monkeypatch):
    argv = _setup_build(tmp_path, monkeypatch, n_hi=10, n_en=4)  # 40 terms -> 10 replay: 8 hi + 2 en; correct hi = 5
    with pytest.raises(SystemExit):
        mcq_replay.main(argv)
    assert not list(tmp_path.glob("sft_*mcq*.jsonl"))


def test_replayonly_equals_full_correct_replay_rows(tmp_path, monkeypatch):
    mcq_replay.main(_setup_build(tmp_path, monkeypatch, n_hi=40, n_en=12) + ["--allow-missing"])
    read = lambda n: [json.loads(l) for l in (tmp_path / n).read_text().splitlines()]  # noqa: E731
    full_c = read("sft_train_full_mcqcorrect.jsonl")
    ctrl = read("sft_replayonly_full_mcqcorrect.jsonl")
    assert ctrl == [e for e in full_c if e["kind"] == "replay_mcq"] and len(ctrl) == 10
    assert all(e["correct"] is True for e in ctrl)
    assert any(e.get("correct") is False for e in read("sft_train_full_mcqall.jsonl"))
    assert not any(e["kind"] == "replay" for e in read("sft_train_mcqall.jsonl"))
    card = (tmp_path / "card.md").read_text()
    assert "not_generated" in card and "sft_replayonly_full_mcqcorrect.jsonl" in card


def test_build_stops_when_prompts_were_not_generated(tmp_path, monkeypatch):
    argv = _setup_build(tmp_path, monkeypatch, n_hi=40, n_en=12)  # one prompt never generated
    with pytest.raises(SystemExit):
        mcq_replay.main(argv)
    assert not list(tmp_path.glob("sft_*mcq*.jsonl"))
    mcq_replay.main(argv + ["--allow-missing"])
    assert (tmp_path / "sft_train_mcqall.jsonl").exists()
