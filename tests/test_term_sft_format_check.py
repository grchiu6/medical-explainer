import json

from performance_eval.term_sft.format_check import (
    check, choose, parse_corpus_mcq, resolve_adapter, summarize)
from performance_eval.term_sft.pick_checkpoint import pick


def test_parse_corpus_mcq_clean_layout():
    p = parse_corpus_mcq("विटामिन B12 की कमी से कौन सा रोग होता है? A. रक्ताल्पता B. रतौंधी C. स्कर्वी D. बेरीबेरी")
    assert p["options"] == {"A": "रक्ताल्पता", "B": "रतौंधी", "C": "स्कर्वी", "D": "बेरीबेरी"}
    assert p["question"].endswith("होता है?")


def test_parse_corpus_mcq_rejects_mangled_or_missing_options():
    assert parse_corpus_mcq("100 बच्चों का औसत वजन 12 किलोग्राम था - A. 25% बी 35% C. 45% D. 55%") is None
    assert parse_corpus_mcq("ताप के कारण और उपचार के बारे में विस्तार से समझाइए") is None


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
