import csv
import json

from performance_eval.b0_report import build_report, glossary_verdict, probe_reading

NO = "no support: stop and discuss before building the term list"


def test_glossary_verdict_strong_at_70_percent():
    assert glossary_verdict(0.07, 0.001, 0.70) == "strong support"


def test_glossary_verdict_support_below_70():
    assert glossary_verdict(0.03, 0.01, 0.66) == "support"


def test_glossary_verdict_p_equal_alpha_is_no_support():
    assert glossary_verdict(0.05, 0.05, 0.72) == NO


def test_glossary_verdict_negative_delta_is_no_support():
    assert glossary_verdict(-0.02, 0.001, 0.61) == NO


def test_probe_reading_strong_support():
    assert probe_reading(0.30, 0.80, 0.001) == "strong support for term training"


def test_probe_reading_known_in_isolation():
    assert probe_reading(0.75, 0.85, 0.5).startswith("known in isolation, not used in context")


def test_probe_reading_inconclusive_when_not_significant():
    assert probe_reading(0.40, 0.75, 0.08) == "inconclusive (n = 24 per group)"


def _raw(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "question_with_options", "reference_answer", "model_answer"])
        w.writeheader()
        w.writerows(rows)


def test_report_excludes_gloss_failures(tmp_path):
    from tests.test_term_probe import _write_terms

    terms = tmp_path / "terms.csv"
    _write_terms(terms)
    probe = tmp_path / "probe.csv"
    with open(terms, encoding="utf-8") as f, open(probe, "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fieldnames=["group", "term_hi", "item_id", "prompt", "model_answer"])
        w.writeheader()
        for r in csv.DictReader(f):
            ans = "cyst" if r["group"] == "comparison" else "nope"
            w.writerow({"group": r["group"], "term_hi": r["term_hi"], "item_id": r["item_id"], "prompt": "p",
                        "model_answer": f"## Thinking\nx\n## Response\n{ans}"})
    ids = [f"m{i}" for i in range(4)]
    base, gl = tmp_path / "base.csv", tmp_path / "gl.csv"
    _raw(base, [{"item_id": i, "question_with_options": "q\nA. a\nB. b", "reference_answer": "A",
                 "model_answer": "B"} for i in ids])
    _raw(gl, [{"item_id": i, "question_with_options": "q\nA. a\nB. b", "reference_answer": "A",
               "model_answer": "A"} for i in ids])
    items = tmp_path / "gl.jsonl"
    items.write_text("".join(json.dumps({"item_id": i, "question": "q", "options": {"A": "a", "B": "b"},
                                         "gloss_ok": i != "m3", "n_glosses": 1, "attempts": 1}) + "\n"
                             for i in ids), encoding="utf-8")
    md, summary = build_report(terms, probe, base, gl, items, tmp_path)
    assert summary["n_paired"] == 3 and summary["gloss_failed"] == 1
    assert summary["probe"]["error"]["correct"] == 0 and summary["probe"]["comparison"]["correct"] == 24
    assert "Terms come from the test items" in md
    assert "single LLM rater" in md
