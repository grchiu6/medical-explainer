import csv

import pytest

from performance_eval.term_probe import build_probe_prompt, load_terms, score_response


def test_score_uses_response_part_only():
    raw = "## Thinking\nशायद osteoporosis…\n## Response\nosteomalacia"
    assert score_response(raw, ["osteoporosis"]) is False


def test_score_accepts_synonym_case_and_devanagari():
    assert score_response("## Thinking\nx\n## Response\nCystic sac.", ["cyst", "cystic sac"]) is True
    assert score_response("## Thinking\nx\n## Response\nऑस्टियोपोरोसिस", ["osteoporosis", "ऑस्टियोपोरोसिस"]) is True


def test_score_rejects_match_inside_longer_word():
    assert score_response("## Thinking\nx\n## Response\ncystitis", ["cyst"]) is False
    assert score_response("## Thinking\nx\n## Response\nविषाणुजनित", ["विषाणु"]) is False


def test_score_truncated_thinking_is_incorrect():
    assert score_response("## Thinking\nosteoporosis की ओर…", ["osteoporosis"]) is False


def test_score_hyphen_and_space_equivalent():
    assert score_response("## Thinking\nx\n## Response\nfoot-and-mouth disease", ["foot and mouth disease"]) is True


def test_build_probe_prompt():
    assert build_probe_prompt("अस्थिसुषिरता") == "‘अस्थिसुषिरता’ का अंग्रेज़ी चिकित्सा शब्द क्या है?"


def _write_terms(path, n_error=24, n_comparison=24, dup=False, accepted="cyst|cystic sac"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "term_hi", "item_id", "accepted"])
        for g, n in (("error", n_error), ("comparison", n_comparison)):
            for i in range(n):
                term = "शब्द0" if dup else f"शब्द{g}{i}"
                w.writerow([g, term, f"milu_hi_{g}{i}", accepted])


def test_load_terms_requires_24_per_group(tmp_path):
    p = tmp_path / "t.csv"
    _write_terms(p, n_error=23)
    with pytest.raises(ValueError, match="24"):
        load_terms(p)


def test_load_terms_rejects_duplicate_term(tmp_path):
    p = tmp_path / "t.csv"
    _write_terms(p, dup=True)
    with pytest.raises(ValueError, match="duplicate"):
        load_terms(p)


def test_load_terms_rejects_empty_accepted(tmp_path):
    p = tmp_path / "t.csv"
    _write_terms(p, accepted=" ")
    with pytest.raises(ValueError, match="accepted"):
        load_terms(p)


def test_load_terms_splits_accepted(tmp_path):
    p = tmp_path / "t.csv"
    _write_terms(p)
    rows = load_terms(p)
    assert len(rows) == 48
    assert rows[0]["accepted"] == ["cyst", "cystic sac"]
    assert rows[0]["group"] == "error"
