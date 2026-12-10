import pytest

from performance_eval.term_sft.attempt3_report import ALPHA, guards, main, summarize, verdict


def _s(acc_hi=0.634, acc_en=0.835, unp=0.015, think=0.99):
    return {"acc_hi": acc_hi, "acc_en": acc_en, "unparseable_hi": unp, "thinking_hi": think}


def test_guards_boundaries():
    base = _s()
    edge = _s(acc_en=0.835 - 0.03, unp=0.015 + 0.02, think=0.99 - 0.05)
    assert all(ok for ok, _ in guards(base, edge).values())
    for cand, rule in ((_s(acc_en=0.804), "English drop <= 3 pp"), (_s(unp=0.036), "Hindi unparseable rise <= 2 pp"),
                       (_s(think=0.939), "Hindi thinking drop <= 5 pp")):
        res = guards(base, cand)
        assert not res[rule][0] and sum(not ok for ok, _ in res.values()) == 1


def test_verdict():
    good = guards(_s(), _s())
    bad = guards(_s(), _s(acc_en=0.5))
    assert ALPHA == 0.025
    assert verdict(bad, {"mcnemar_p": 0.001, "accuracy_delta": 0.1}).startswith("does not count")
    assert verdict(good, {"mcnemar_p": 0.024, "accuracy_delta": 0.05}) == "success"
    assert verdict(good, {"mcnemar_p": 0.03, "accuracy_delta": 0.05}) == "no significant gain"
    assert verdict(good, {"mcnemar_p": 0.001, "accuracy_delta": -0.05}) == "no significant gain"


def test_summarize_from_scored_rows():
    rows = [{"item_id": "a", "is_correct": True, "parsed_letter": "A", "model_answer": "## Thinking\n\nx\n\n## Response\n\nA"},
            {"item_id": "b", "is_correct": False, "parsed_letter": None, "model_answer": "कुछ"}]
    s = summarize(rows)
    assert s == {"n": 2, "acc": 0.5, "unparseable": 0.5, "thinking": 0.5}


def test_cli_requires_control_for_mcqcorrect(tmp_path):
    f = str(tmp_path / "x.csv")
    with pytest.raises(SystemExit):
        main(["--base-hi", f, "--base-en", f, "--cand-hi", f, "--cand-en", f, "--chosen", "mcqcorrect",
              "--out", str(tmp_path / "r.md")])


def _csv(path, answers):
    import csv

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "question_with_options", "reference_answer", "model_answer"])
        for i, a in answers.items():
            w.writerow([i, "प्रश्न\nA. एक\nB. दो", "A", f"## Thinking\n\nx\n\n## Response\n\n{a}"])
    return str(path)


def test_base_rows_of_excluded_items_are_dropped(tmp_path):
    # stored base runs predate the exclusions (489 rows); attempt-3 runs have only the kept items
    ex = tmp_path / "ex.csv"
    ex.write_text("item_id,reason\nz,bad translation\n")
    base = _csv(tmp_path / "b.csv", {"x": "A", "y": "B", "z": "A"})
    cand = _csv(tmp_path / "c.csv", {"x": "A", "y": "A"})
    out = tmp_path / "r.md"
    main(["--base-hi", base, "--base-en", base, "--cand-hi", cand, "--cand-en", cand, "--chosen", "mcqall",
          "--exclude-file", str(ex), "--out", str(out)])
    r = out.read_text()
    assert "| base | 50.0% |" in r and "| chosen | 100.0% |" in r and "| 2 |" in r
