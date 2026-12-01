import json

from performance_eval.gloss_items import build_gloss_prompt, gloss_all, strip_glosses, validate_gloss

ITEM = {"question": "अस्थिसुषिरता किसकी कमी से होता है?", "options": {"A": "कैल्शियम", "B": "विटामिन (Vitamin) C"}}


def test_strip_glosses_removes_latin_parentheticals_only():
    assert strip_glosses("अस्थिसुषिरता (osteoporosis) रोग") == "अस्थिसुषिरता रोग"
    assert strip_glosses("थायरॉयड (अवटु) ग्रंथि") == "थायरॉयड (अवटु) ग्रंथि"


def test_validate_accepts_added_gloss():
    g = {"question": "अस्थिसुषिरता (osteoporosis) किसकी कमी से होता है?", "options": ITEM["options"]}
    assert validate_gloss(ITEM, g) == (True, 1)


def test_validate_keeps_original_latin_parenthetical():
    assert validate_gloss(ITEM, ITEM) == (True, 0)


def test_validate_rejects_changed_hindi():
    g = {"question": "अस्थिसुशिरता (osteoporosis) किसकी कमी से होता है?", "options": ITEM["options"]}
    assert validate_gloss(ITEM, g)[0] is False


def test_validate_rejects_option_key_change():
    assert validate_gloss(ITEM, {"question": ITEM["question"], "options": {"A": "कैल्शियम"}})[0] is False


def test_validate_rejects_dropped_original_parenthetical():
    g = {"question": ITEM["question"], "options": {"A": "कैल्शियम", "B": "विटामिन C"}}
    assert validate_gloss(ITEM, g)[0] is False


def test_build_gloss_prompt_embeds_item_json():
    p = build_gloss_prompt({"id": "x", **ITEM})
    assert p.rstrip().endswith(json.dumps({"question": ITEM["question"], "options": ITEM["options"]}, ensure_ascii=False))
    assert "Change NOTHING else" in p


def _items(n=2):
    return [{"id": f"milu_hi_{i}", **ITEM} for i in range(n)]


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_gloss_all_writes_valid_gloss(tmp_path):
    good = json.dumps({"question": "अस्थिसुषिरता (osteoporosis) किसकी कमी से होता है?", "options": ITEM["options"]},
                      ensure_ascii=False)
    out = tmp_path / "g.jsonl"
    gloss_all(_items(1), lambda prompt: "```json\n" + good + "\n```", out)
    rec = _read(out)[0]
    assert rec["item_id"] == "milu_hi_0" and rec["gloss_ok"] is True and rec["n_glosses"] == 1
    assert rec["attempts"] == 1 and "(osteoporosis)" in rec["question"]


def test_gloss_all_falls_back_to_original_after_3_failures(tmp_path):
    bad = json.dumps({"question": "बदला हुआ प्रश्न (changed)", "options": ITEM["options"]}, ensure_ascii=False)
    calls = []
    out = tmp_path / "g.jsonl"
    gloss_all(_items(1), lambda prompt: calls.append(1) or bad, out)
    rec = _read(out)[0]
    assert len(calls) == 3
    assert rec["gloss_ok"] is False and rec["attempts"] == 3
    assert rec["question"] == ITEM["question"] and rec["options"] == ITEM["options"]


def test_gloss_all_counts_unparseable_json_as_failed_attempt(tmp_path):
    out = tmp_path / "g.jsonl"
    gloss_all(_items(1), lambda prompt: "not json", out)
    assert _read(out)[0]["gloss_ok"] is False


def test_gloss_all_resumes(tmp_path):
    out = tmp_path / "g.jsonl"
    out.write_text(json.dumps({"item_id": "milu_hi_0", "question": "q", "options": {}, "gloss_ok": True,
                               "n_glosses": 0, "attempts": 1}, ensure_ascii=False) + "\n", encoding="utf-8")
    calls = []
    gloss_all(_items(2), lambda prompt: calls.append(1) or json.dumps({"question": ITEM["question"],
                                                                         "options": ITEM["options"]}, ensure_ascii=False), out)
    assert len(calls) == 1
    assert [r["item_id"] for r in _read(out)] == ["milu_hi_0", "milu_hi_1"]
