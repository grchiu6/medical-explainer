import random

from performance_eval.term_sft.build_sft import REPLAY_SHARE, mix, test_ngrams
from performance_eval.term_sft.gen import count_new_tokens, gen_kwargs
from performance_eval.term_sft.selfreplay import has_loop, reject_reason, select_prompts, self_replay_example

GOOD = "## Thinking\n\nयह एक छोटा विचार है।\n\n## Response\n\nउत्तर यह है।"


def _g(text=GOOD, hit=False):
    return {"id": "rs:1", "user": "प्रश्न", "text": text, "hit_limit": hit, "n_new_tokens": 50, "source": "Medreason"}


def test_keeps_well_formed_answer():
    assert reject_reason(_g()) is None


def test_rejects_each_failure():
    assert reject_reason(_g(hit=True)) == "hit_token_limit"
    assert reject_reason(_g("## Response\n\nउत्तर")) == "no_thinking"
    assert reject_reason(_g("## Thinking\n\nसोच रहा हूँ")) == "no_response"
    assert reject_reason(_g("## Thinking\n\nx\n\n## Response\n\n   ")) == "no_response"
    loop = "## Thinking\n\n" + "यह हृदय (heart) की धड़कन के साथ कुछ हो सकता है। " * 6 + "\n\n## Response\n\nउत्तर"
    assert reject_reason(_g(loop)) == "loop"


def test_has_loop_threshold():
    s = "a b c d e f g h "
    assert has_loop(s * 4) and not has_loop(s * 3)


def test_self_replay_example_is_verbatim_and_replay_shaped():
    ex = self_replay_example(_g())
    assert ex["assistant"] == GOOD and ex["kind"] == "replay_self" and ex["split"] == "train"
    assert ex["en"] is None and ex["term_kind"] is None and ex["user"] == "प्रश्न"


def test_select_prompts_filters_and_is_seeded():
    ok = "ताप के कारण और उपचार के बारे में विस्तार से समझाइए कृपया"
    recs = [{"prompt": ok, "Complex_CoT": "c", "ground_truth": "g", "source": "Medreason"},
            {"prompt": ok, "Complex_CoT": "c", "ground_truth": "g"},  # duplicate prompt
            {"prompt": "कौन सा सही है? A. एक B. दो", "Complex_CoT": "c", "ground_truth": "g"},  # MCQ layout
            {"prompt": "x", "Complex_CoT": "", "ground_truth": "g"},  # missing field
            {"prompt": "एक दो तीन चार पाँच छह सात आठ नौ दस", "Complex_CoT": "c", "ground_truth": "g"}]  # 8-gram hit
    grams = test_ngrams([{"question": "एक दो तीन चार पाँच छह सात आठ नौ", "options": {}}])
    out, why = select_prompts(recs, grams, 10, random.Random(42))
    assert [o["user"] for o in out] == [ok] and why["duplicate"] == 1 and why["mcq_format"] == 1
    assert why["missing_field"] == 1 and why["decontam"] == 1
    assert select_prompts(recs, grams, 10, random.Random(42))[0] == out


def test_mix_with_self_replay_pool_gives_20_percent():
    terms = [{"id": f"t{i}", "kind": "pair_hi2en", "term_kind": "b1"} for i in range(80)]
    pool = [{"id": f"r{i}", "kind": "replay_self"} for i in range(50)]
    out = mix(terms, pool, random.Random(42))
    assert sum(e["kind"] == "replay_self" for e in out) == round(80 * REPLAY_SHARE / (1 - REPLAY_SHARE)) == 20


def test_count_new_tokens():
    assert count_new_tokens([5, 6, 99, 0, 0], {99}, 10) == (3, False)
    assert count_new_tokens([5, 6, 7], {99}, 3) == (3, True)
    assert count_new_tokens([5, 6, 7, 99], {99}, 3) == (3, True)  # EOS beyond the limit does not count


def test_gen_kwargs_match_scored_runs():
    assert gen_kwargs() == {"do_sample": False, "temperature": None, "top_p": None, "repetition_penalty": 1.0,
                            "max_new_tokens": 1024}
