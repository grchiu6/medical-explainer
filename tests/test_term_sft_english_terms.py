from performance_eval.term_sft.english_terms import doc_freq
from performance_eval.term_sft.gemini_json import normalize_en


def test_normalize_en():
    assert normalize_en("Platelets") == "platelet"
    assert normalize_en("diabetes") == "diabetes"
    assert normalize_en("virus") == "virus"
    assert normalize_en("arteries") == "artery"
    assert normalize_en(" 'Osteoporosis' ") == "osteoporosis"


def test_medmcqa_doc_freq_whole_word():
    assert doc_freq(["cyst"], ["a cyst here", "cystic", "Cyst."]) == {"cyst": 2}


def test_repair_rt_artifacts():
    from performance_eval.term_sft.english_terms import repair_rt
    vocab = {"artery", "heart", "hypertension", "cyst"}
    assert repair_rt("aery", vocab) == "artery"
    assert repair_rt("hypeension", vocab) == "hypertension"
    assert repair_rt("coronary aery", vocab) == "coronary artery"
    assert repair_rt("cyst", vocab) == "cyst"
    assert repair_rt("glaucoma", vocab) == "glaucoma"  # unknown word, no rt-fix -> unchanged


def test_select_balanced():
    from performance_eval.term_sft.english_terms import select_terms
    ncert = {f"n{i}" for i in range(10)} | {"shared"}
    med = {f"m{i}" for i in range(10)} | {"shared", "all"}
    df = {**{f"n{i}": i for i in range(10)}, **{f"m{i}": 100 + i for i in range(10)}, "shared": 50, "all": 999}
    out = select_terms(ncert, med, df, per_source=3)
    assert out == {"shared", "n9", "n8", "m9", "m8", "m7"}  # 'all' is a generic stopword; n0 has df 0
