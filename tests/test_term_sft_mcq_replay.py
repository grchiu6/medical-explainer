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
