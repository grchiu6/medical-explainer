import json
import random

from performance_eval.term_sft.build_sft import test_ngrams
from performance_eval.term_sft.format_check import (
    build_hi, check, choose, hi_comparable, resolve_adapter, summarize)
from performance_eval.term_sft.pick_checkpoint import pick


def _mmmlu(i, subject="anatomy", q="निम्नलिखित में से कौन सा एनाफाइलैक्सिस का लक्षण नहीं है?", ans="B"):
    return {"": str(i), "Question": q, "A": "स्ट्रिडोर।", "B": "मंदनाड़ी।", "C": "गंभीर घरघराहट।", "D": "खरोंच।",
            "Answer": ans, "Subject": subject}


def test_build_hi_filters_subject_key_and_overlap():
    leak = "एक दो तीन चार पाँच छह सात आठ नौ"
    grams = test_ngrams([{"question": leak, "options": {}}])
    rows = [_mmmlu(0), _mmmlu(1, subject="professional_medicine"), _mmmlu(2, ans=""), _mmmlu(3, q=leak + " दस"),
            _mmmlu(4, subject="virology")]
    out = build_hi(rows, grams, 10, random.Random(42))
    assert sorted(o["id"] for o in out) == ["mmmlu_hi:anatomy:0", "mmmlu_hi:virology:4"]
    o = out[0]
    assert o["answer_letter"] == "B" and o["n_options"] == 4 and o["language"] == "hi"
    assert o["question_with_options"].endswith("D. खरोंच।") and "in Hindi" in o["user"]
    assert build_hi(rows, grams, 1, random.Random(42)) == build_hi(rows, grams, 1, random.Random(42))


def test_hi_comparable_gate():
    assert hi_comparable({"hi": {"accuracy": 0.534}}) and hi_comparable({"hi": {"accuracy": 0.734}})
    assert not hi_comparable({"hi": {"accuracy": 0.52}}) and not hi_comparable({"hi": {"accuracy": None}})


def _rows(texts, key="A"):
    return [{"id": str(i), "text": t, "hit_limit": t is None, "answer_letter": key, "n_options": 4}
            for i, t in enumerate(texts)]


def test_summarize_counts():
    think = "## Thinking\n\nx\n\n## Response\n\nB. ठीक"
    rows = _rows(["A", think, "## Thinking\n\nलंबा विचार"])
    rows[2]["hit_limit"] = True
    s = summarize(rows, has_key=True)
    assert s["n"] == 3 and s["unparseable"] == 1 / 3  # third: thinking never reaches a response
    assert s["response_share"] == 1 / 3 and s["thinking_share"] == 2 / 3 and s["hit_limit_share"] == 1 / 3
    assert s["accuracy"] == 1 / 3  # only "A" is right
    assert summarize(rows, has_key=False)["accuracy"] is None


def _sum(unp=0.015, think=0.997, chars=315, acc=0.8):
    return {"unparseable": unp, "thinking_share": think, "median_chars": chars, "accuracy": acc}


def test_check_pass_and_each_fail():
    base = {"hi": _sum(), "en": _sum()}
    assert all(ok for ok, _ in check(base, base).values())
    cases = {"hi unparseable rise <= 2 pp": {"hi": _sum(unp=0.05), "en": _sum()},
             "en unparseable rise <= 2 pp": {"hi": _sum(), "en": _sum(unp=0.05)},
             "hi thinking-share drop <= 5 pp": {"hi": _sum(think=0.9), "en": _sum()},
             "en median length 0.5x-2x of base": {"hi": _sum(), "en": _sum(chars=1500)},
             "hi median length 0.5x-2x of base": {"hi": _sum(chars=100), "en": _sum()},
             "en dev accuracy drop <= 3 pp": {"hi": _sum(), "en": _sum(acc=0.7)}}
    for rule, cand in cases.items():
        res = check(base, cand)
        assert not res[rule][0], rule
        assert sum(not ok for ok, _ in res.values()) == 1, rule


def test_check_boundaries_are_inclusive():
    base = {"hi": _sum(unp=0.0, acc=None), "en": _sum(unp=0.0, acc=0.80)}
    cand = {"hi": _sum(unp=0.02, chars=630, acc=None), "en": _sum(unp=0.02, chars=157.5, acc=0.77)}
    assert all(ok for ok, _ in check(base, cand).values())


def test_choose_prefers_selfreplay_then_noreplay():
    ok, bad = {"r": (True, 0)}, {"r": (False, 0)}
    assert choose({"selfreplay": ok, "noreplay": ok}) == "selfreplay"
    assert choose({"selfreplay": bad, "noreplay": ok}) == "noreplay"
    assert choose({"selfreplay": bad, "noreplay": bad}) is None


def test_resolve_adapter_uses_selection(tmp_path):
    (tmp_path / "selection.json").write_text(json.dumps({"best": {"checkpoint": "checkpoint-607"}}))
    assert resolve_adapter(tmp_path) == tmp_path / "checkpoint-607"


def test_pick_checkpoint_nearest_fraction():
    # 95% run picked epoch 0.5; the 100% run has 631/1262/1893/2524 (+ final 2526)
    assert pick([631, 1262, 1893, 2524, 2526], 0.5) == 631
    assert pick([631, 1262, 1893, 2524, 2526], 1.0) == 1262
    assert pick([631, 1262, 1893, 2524, 2526], 2.0) in (2524, 2526)  # same point


# ---------- attempt 3 ----------

def test_choose_by_accuracy():
    from performance_eval.term_sft.format_check import choose_by_accuracy

    ok, bad = {"r": (True, 0)}, {"r": (False, 0)}
    cands = lambda a, c: {"mcqall": {"hi": {"accuracy": a}}, "mcqcorrect": {"hi": {"accuracy": c}}}  # noqa: E731
    assert choose_by_accuracy({"mcqall": bad, "mcqcorrect": bad}, cands(0.5, 0.6)) is None
    assert choose_by_accuracy({"mcqall": bad, "mcqcorrect": ok}, cands(0.6, 0.5)) == "mcqcorrect"
    assert choose_by_accuracy({"mcqall": ok, "mcqcorrect": bad}, cands(0.4, 0.6)) == "mcqall"
    both = {"mcqall": ok, "mcqcorrect": ok}
    assert choose_by_accuracy(both, cands(150 / 300, 158 / 300)) == "mcqall"  # 2.7 pp: tie -> mcqall
    assert choose_by_accuracy(both, cands(150 / 300, 159 / 300)) == "mcqcorrect"  # exactly 3 pp: not < 3
    assert choose_by_accuracy(both, cands(0.6, 0.5)) == "mcqall"


def _full_summary(acc_hi=0.46, unp=0.01, chars=380):
    s = {"n": 300, "unparseable": unp, "response_share": 0.99, "thinking_share": 0.99, "hit_limit_share": 0.0,
         "median_chars": chars}
    return {"hi": {**s, "accuracy": acc_hi}, "en": {**s, "accuracy": 0.56}}


def test_compare_attempt3_writes_b9(tmp_path):
    from performance_eval.term_sft.format_check import main

    for label, s in {"base": _full_summary(), "mcqall": _full_summary(0.48), "mcqcorrect": _full_summary(0.50),
                     "noreplay": _full_summary(chars=100)}.items():
        (tmp_path / f"{label}_summary.json").write_text(json.dumps(s))
    main(["compare", "--attempt", "3", "--dir", str(tmp_path), "--report", str(tmp_path / "r.md")])
    r = (tmp_path / "r.md").read_text()
    assert "attempt 3" in r and "**mcqall**: PASS" in r and "**mcqcorrect**: PASS" in r and "noreplay" not in r
    assert "Chosen variant: mcqall" in r and "gap < 3 pp" in r
    main(["compare", "--dir", str(tmp_path), "--report", str(tmp_path / "r2.md")])
    r2 = (tmp_path / "r2.md").read_text()
    assert "**noreplay**: FAIL" in r2 and "mcqall" not in r2


def test_compare_attempt3_stops_if_a_variant_summary_is_missing(tmp_path):
    import pytest

    from performance_eval.term_sft.format_check import main

    for label, s in {"base": _full_summary(), "mcqcorrect": _full_summary(0.50)}.items():
        (tmp_path / f"{label}_summary.json").write_text(json.dumps(s))
    with pytest.raises(SystemExit, match="mcqall_summary.json"):
        main(["compare", "--attempt", "3", "--dir", str(tmp_path), "--report", str(tmp_path / "r.md")])
    assert not (tmp_path / "r.md").exists()
