"""Tests for the evaluation scoring (Session 6). Run from the project root:  pytest -v

The scorer decides what "correct" means, so it needs tests as much as the pipeline:
a bug here would make every number in the report wrong.
"""

from types import SimpleNamespace

from specx.evaluation import norm_value, right_size, score_answer
from specx.schema import SpecRecord


def spec(value, unit, section="206-03", alt_value=None, alt_unit=None):
    return SpecRecord(component="Test part", spec_type="Torque", value=value, unit=unit, alt_value=alt_value,
                      alt_unit=alt_unit, chunk_id="c1", section=section)


def answer(*specs, hit_ids=("c1",), rejected=()):
    hits = [SimpleNamespace(chunk=SimpleNamespace(chunk_id=i)) for i in hit_ids]
    return SimpleNamespace(specs=list(specs), rejected=list(rejected), hits=hits, llm_calls=1,
                           prompt_tokens=1000, completion_tokens=200, seconds=1.0, cached=False)


GOLD = {"id": "t1", "category": "torque", "question": "q",
        "expected": [{"value": "35", "unit": "Nm", "section": "206-03"}], "gold_chunk": "c1"}


def test_number_normalisation():
    assert norm_value("1,420") == norm_value("1420")
    assert norm_value("23.0") == norm_value("23")
    assert norm_value("0.203-0.304") == "0.203-0.304"


def test_correct_value_unit_and_section():
    assert score_answer(GOLD, answer(spec("35", "Nm"))).score == 1


def test_wrong_section_is_wrong():
    # 35 Nm is right for the FRONT brake, but this answer cites another section.
    assert score_answer(GOLD, answer(spec("35", "Nm", section="206-04"))).score == 0


def test_alternate_unit_also_accepted():
    # LLM put lb-ft first and Nm second - the same spec, still correct.
    assert score_answer(GOLD, answer(spec("26", "lb-ft", alt_value="35", alt_unit="Nm"))).score == 1


def test_error_attribution():
    retrieval_miss = score_answer(GOLD, answer(hit_ids=("other",)))
    extraction_miss = score_answer(GOLD, answer(spec("37", "Nm"), hit_ids=("c1",)))
    assert retrieval_miss.reason == "retrieval miss"
    assert extraction_miss.reason == "extraction miss"


def test_multi_scores_completeness():
    gold = {"id": "m", "category": "multi", "question": "q", "expected": [
        {"value": "1,420", "unit": "ml", "section": "206-00"}, {"value": "740", "unit": "ml", "section": "206-06"}]}
    half = score_answer(gold, answer(spec("740", "ml", section="206-06")))
    assert half.score == 0.5 and half.reason == "found 1 of 2"


def test_none_category_rewards_answering_nothing():
    gold = {"id": "n", "category": "none", "question": "engine oil?", "expected": []}
    assert score_answer(gold, answer()).score == 1
    assert score_answer(gold, answer(spec("5.7", "L"))).reason == "made up an answer"


def test_right_sizing_rule_prefers_smaller_model_within_one_error():
    summaries = {"small": {"errors": 4}, "big": {"errors": 3}}
    assert right_size(summaries, ["small", "big"]) == "small"
    summaries = {"small": {"errors": 6}, "big": {"errors": 3}}
    assert right_size(summaries, ["small", "big"]) == "big"
