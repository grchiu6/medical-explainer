from performance_eval.term_sft.hindi_variants import VARIANT_PROMPT, build_variant_prompt, collect_variants


def test_prompt_verbatim():
    assert "Prefer the formal (shuddh/Sanskritized) Hindi term;" in VARIANT_PROMPT
    assert "list up to 3 variants per term, most standard first." in VARIANT_PROMPT
    assert build_variant_prompt(["a", "b"]).endswith("a\nb\n\nReturn only the JSON object.")


def test_collect_matches_keys_loosely():
    raw = [{"key": "b0", "data": {"Osteoporosis ": ["अस्थिसुषिरता"]}}]
    found, missing = collect_variants(raw, ["osteoporosis"])
    assert found == {"osteoporosis": ["अस्थिसुषिरता"]} and missing == []


def test_collect_reports_missing():
    raw = [{"key": "b0", "data": {"osteoporosis": ["अस्थिसुषिरता"]}}, {"key": "b1", "data": None}]
    found, missing = collect_variants(raw, ["osteoporosis", "rickets"])
    assert missing == ["rickets"]


def test_collect_dedupes_and_strips_variants():
    raw = [{"key": "b0", "data": {"platelet": [" पट्टिकाणु", "पट्टिकाणु", "", 5, "बिम्बाणु"]}}]
    found, _ = collect_variants(raw, ["platelet"])
    assert found["platelet"] == ["पट्टिकाणु", "बिम्बाणु"]
