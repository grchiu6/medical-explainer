from performance_eval.term_sft.merge_terms import keep_variant, merge


def _cstt(en, hi, tess=True, syn=()):
    return {"en": en, "en_synonyms": list(syn), "hi_variants": list(hi), "tess_agree": tess}


B1 = [{"en": "osteoporosis", "sources": "medmcqa", "medmcqa_df": 9},
      {"en": "platelet", "sources": "ncert_en|medmcqa", "medmcqa_df": 50}]


def test_keep_variant():
    assert not keep_variant("रूप")
    assert not keep_variant("के लिए")
    assert not keep_variant("अम")
    assert keep_variant("अस्थिसुषिरता")
    assert keep_variant("रक्त")


def test_filters_apply_to_gemini_too():
    out = merge(B1, {"osteoporosis": ["अस्थिसुषिरता", "रूप"], "platelet": ["पट्टिकाणु"]}, [], seed=42)
    hi = {v["hi"] for e in out if e["en"] == "osteoporosis" for v in e["variants"]}
    assert hi == {"अस्थिसुषिरता"}


def test_cstt_ocr_flag_dropped_unless_gemini_agrees():
    cstt = [_cstt("osteoporosis", ["अस्थिसुषिरता", "अस्थिछिद्रता"], tess=False)]
    out = merge(B1, {"osteoporosis": ["अस्थिसुषिरता"], "platelet": ["पट्टिकाणु"]}, cstt, seed=42)
    e = next(e for e in out if e["en"] == "osteoporosis")
    assert [(v["hi"], sorted(v["sources"])) for v in e["variants"]] == [("अस्थिसुषिरता", ["cstt", "gemini"])]


def test_merge_joins_by_synonym():
    cstt = [_cstt("thrombocyte", ["बिम्बाणु"], syn=["platelet"])]
    out = merge(B1, {"osteoporosis": ["अस्थिसुषिरता"], "platelet": ["पट्टिकाणु"]}, cstt, seed=42)
    e = next(e for e in out if e["en"] == "platelet")
    assert {v["hi"] for v in e["variants"]} == {"पट्टिकाणु", "बिम्बाणु"}
    assert "thrombocyte" in e["en_synonyms"]
    assert e["medmcqa_df"] == 50 and e["kind"] == "b1"


def test_cstt_sample_size_and_kind():
    cstt = [_cstt(f"term{i}", ["अस्थिसुषिरता" + str(i)]) for i in range(20)]
    a = merge(B1, {"osteoporosis": ["अस्थिसुषिरता"], "platelet": ["पट्टिकाणु"]}, cstt, seed=42)
    b = merge(B1, {"osteoporosis": ["अस्थिसुषिरता"], "platelet": ["पट्टिकाणु"]}, cstt, seed=42)
    sample = [e for e in a if e["kind"] == "cstt_sample"]
    assert len(sample) == 2 and a == b
    assert all(e["split"] == "train" for e in sample)


def test_val_split_by_term():
    b1 = [{"en": f"t{i}", "sources": "medmcqa", "medmcqa_df": 1} for i in range(200)]
    out = merge(b1, {f"t{i}": ["अस्थिसुषिरता"] for i in range(200)}, [], seed=42)
    assert sum(e["split"] == "val" for e in out) == 10
