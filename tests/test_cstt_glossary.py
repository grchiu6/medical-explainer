from performance_eval.cstt_glossary import (
    build_entry,
    find_terms,
    hi_letters,
    split_en,
    split_variants,
)


def test_hi_letters_drops_spaces_punct_zwnj_and_dashes():
    assert hi_letters("छाछ, मट्‌ठा") == hi_letters("छाछ मट्ठा")
    assert hi_letters("पार्ष्णिका नौकाभ–") == hi_letters("पार्ष्णिकानौकाभ")
    assert hi_letters("1. अश्मरी") == hi_letters("अश्मरी")


def test_split_variants_handles_commas_numbered_senses_and_trailing_dash():
    assert split_variants("1. अश्मरी, पथरी 2. कलन") == ["अश्मरी", "पथरी", "कलन"]
    assert split_variants("पुटी, सिस्ट") == ["पुटी", "सिस्ट"]
    assert split_variants("पार्ष्णिकाघनास्थि–") == ["पार्ष्णिकाघनास्थि"]
    assert split_variants("मूत्राशय–आन्त्रहर्निया") == ["मूत्राशय-आन्त्रहर्निया"]


def test_split_en_separates_parenthetical_synonyms():
    assert split_en("caecoptosis (=typhloptosis)") == ("caecoptosis", ["typhloptosis"])
    assert split_en("cyclopia (synopsia, synophthalmia)") == ("cyclopia", ["synopsia", "synophthalmia"])
    assert split_en("calf") == ("calf", [])


def test_build_entry_flags_disagreement_with_tesseract():
    tess = "बेलनार्बुद, सिलिंड्रोमा\nश्यावशीर्षी"
    ok = build_entry({"en_raw": "cylindroma", "hi_raw": "बेलनार्बुद, सिलिंड्रोमा"}, tess, 100, 61)
    bad = build_entry({"en_raw": "cynocephalous", "hi_raw": "श्वावशीर्षी"}, tess, 100, 61)
    assert ok["tess_agree"] is True and bad["tess_agree"] is False
    assert ok["en"] == "cylindroma" and ok["hi_variants"] == ["बेलनार्बुद", "सिलिंड्रोमा"]
    assert ok["pdf_page"] == 100 and ok["printed_page"] == 61


def test_find_terms_matches_whole_words_and_common_inflections():
    text = "विषाणुओं से होने वाला रोग कौन सा है? A. अस्थिसुषिरता"
    assert find_terms(text, ["विषाणु", "अस्थिसुषिरता", "रोग"]) == ["विषाणु", "अस्थिसुषिरता", "रोग"]
    # must not match inside a longer word
    assert find_terms("प्रतिजैविकों", ["जैविक"]) == []
