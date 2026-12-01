from performance_eval.gloss_items import validate_gloss
from performance_eval.term_sft.gloss_from_list import build_index, gloss_item, gloss_text

IDX = build_index([
    {"en": "osteoporosis", "kind": "b1", "medmcqa_df": 9, "variants": [{"hi": "अस्थिसुषिरता"}]},
    {"en": "mental aberration", "kind": "b1", "medmcqa_df": 1, "variants": [{"hi": "मानसिक विपथन"}]},
    {"en": "aberration", "kind": "b1", "medmcqa_df": 3, "variants": [{"hi": "विपथन"}]},
    {"en": "heart", "kind": "b1", "medmcqa_df": 99, "variants": [{"hi": "हृदय"}]},
    {"en": "virus", "kind": "b1", "medmcqa_df": 40, "variants": [{"hi": "विषाणु"}]},
    {"en": "noise", "kind": "cstt_sample", "medmcqa_df": 0, "variants": [{"hi": "कैल्शियम"}]},
])


def test_gloss_inserts_after_suffix():
    assert gloss_text("अस्थिसुषिरता से", IDX) == ("अस्थिसुषिरता (osteoporosis) से", 1)
    assert gloss_text("विषाणुओं का", IDX) == ("विषाणुओं (virus) का", 1)


def test_longest_match_wins():
    assert gloss_text("यह मानसिक विपथन है", IDX) == ("यह मानसिक विपथन (mental aberration) है", 1)


def test_existing_gloss_not_doubled():
    assert gloss_text("हृदय (heart) रोग", IDX) == ("हृदय (heart) रोग", 0)


def test_no_match_inside_longer_word():
    assert gloss_text("प्रविषाणु", IDX) == ("प्रविषाणु", 0)


def test_cstt_sample_entries_not_used():
    assert gloss_text("कैल्शियम", IDX) == ("कैल्शियम", 0)


def test_every_output_validates():
    items = [
        {"id": "a", "question": "अस्थिसुषिरता किसकी कमी से होता है?", "options": {"A": "कैल्शियम", "B": "विषाणु"}},
        {"id": "b", "question": "हृदय (heart) कहाँ है?", "options": {"A": "मानसिक विपथन", "B": "विपथन, हृदय"}},
        {"id": "c", "question": "कोई शब्द नहीं", "options": {"A": "x", "B": "y"}},
    ]
    for it in items:
        rec = gloss_item(it, IDX)
        assert rec["gloss_ok"] is True
        assert validate_gloss(it, rec) == (True, rec["n_glosses"])


def test_shared_variant_goes_to_entry_where_it_is_first():
    idx = build_index([
        {"en": "head", "kind": "b1", "medmcqa_df": 900, "variants": [{"hi": "सिर"}, {"hi": "मस्तिष्क"}]},
        {"en": "brain", "kind": "b1", "medmcqa_df": 500, "variants": [{"hi": "मस्तिष्क"}]},
    ])
    assert gloss_text("मस्तिष्क", idx) == ("मस्तिष्क (brain)", 1)
