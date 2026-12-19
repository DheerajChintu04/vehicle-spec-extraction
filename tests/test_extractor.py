"""Tests for stage 5 (extractor + schema). Run from the project root:  pytest -v

A FakeLLM returns scripted answers - including deliberately WRONG ones - so we can
prove each safety check (validation, retry, grounding, table cross-check, cache) works.
No API key, no quota, milliseconds.
"""

import json
from types import SimpleNamespace

from specx.chunker import Chunk
from specx.extractor import LLMClient, LLMReply, appears_in, build_messages, extract

ROW = Chunk(chunk_id="SE241A01-r05", proc_id="SE241A01", kind="torque_row",
            text="[204-01A Front Suspension — RWD | Torque Specifications] Shock absorber lower nuts: 90 Nm, 66 lb-ft",
            section="204-01A", section_title="Front Suspension — RWD", proc_type="SPECIFICATIONS",
            title="Material", pages=[24], component="Shock absorber lower nuts",
            values={"Nm": "90", "lb-ft": "66", "lb-in": None})
TABLE = Chunk(chunk_id="SE252A01-t01", proc_id="SE252A01", kind="table",
              text="[205-02A Rear Axle | Material] Motorcraft SAE 75W-140 | WSL-M2C192-A | 2.84L (6.0 pt)",
              section="205-02A", section_title="Rear Axle", proc_type="SPECIFICATIONS", title="Material", pages=[258])


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        return LLMReply(content=self.answers.pop(0), prompt_tokens=100, completion_tokens=20)


def spec(**overrides):
    s = {"component": "Shock absorber lower nuts", "spec_type": "Torque", "value": "90", "unit": "Nm",
         "alt_value": "66", "alt_unit": "lb-ft", "chunk_id": "SE241A01-r05"}
    s.update(overrides)
    return s


def answer(*specs):
    return json.dumps({"specs": list(specs)})


# ---------------- grounding ----------------
def test_good_answer_kept_and_page_section_filled_by_code():
    result = extract(FakeLLM(answer(spec())), "shock nut torque", [ROW])
    [s] = result.specs
    assert (s.value, s.unit, s.alt_value) == ("90", "Nm", "66")
    assert s.source_page == 24 and s.section == "204-01A"    # from the chunk, not the LLM
    assert result.rejected == []


def test_invented_value_is_rejected():
    result = extract(FakeLLM(answer(spec(value="95"))), "shock nut torque", [ROW])
    assert result.specs == []
    assert "not found" in result.rejected[0]["reason"]


def test_wrong_column_caught_by_table_cross_check():
    # "66" IS in the text (as lb-ft) - a text search alone would accept "66 Nm".
    # The code-parsed table values catch the swap.
    result = extract(FakeLLM(answer(spec(value="66", unit="Nm", alt_value=None, alt_unit=None))), "q", [ROW])
    assert result.specs == []
    assert "table says 90 Nm" in result.rejected[0]["reason"]


def test_citing_a_chunk_that_was_not_given_is_rejected():
    result = extract(FakeLLM(answer(spec(chunk_id="SE999999-r01"))), "q", [ROW])
    assert result.specs == [] and "not provided" in result.rejected[0]["reason"]


def test_unsupported_alt_value_dropped_but_spec_kept():
    result = extract(FakeLLM(answer(spec(alt_value="67"))), "q", [ROW])
    assert result.specs[0].value == "90" and result.specs[0].alt_value is None


def test_capacity_from_table_chunk():
    cap = {"component": "Rear axle lubricant", "spec_type": "Fluid Capacity", "value": "2.84",
           "unit": "L", "alt_value": "6.0", "alt_unit": "pt", "chunk_id": "SE252A01-t01"}
    [s] = extract(FakeLLM(answer(cap)), "axle oil capacity", [TABLE]).specs
    assert s.source_page == 258


def test_whole_number_matching():
    assert appears_in("90", "lower nuts: 90 Nm")
    assert not appears_in("9", "lower nuts: 90 Nm")
    assert not appears_in("90", "nuts: 190 Nm")
    assert appears_in("2.84", "2.84L (6.0 pt)")
    assert appears_in("XG-3-A", "grease XG-3-A")


def test_text_value_after_a_line_ending_in_a_digit():
    # Regression: real brake-fluid table, the line above ends in "A1".
    text = "(US) / Motorcraft® Brake Fluid - | A1\nHeavy Duty DOT 3 (Canada)\nPM-1-C (US)"
    assert appears_in("Heavy Duty DOT 3 (Canada)", text)
    assert not appears_in("90", "A190 Nm")   # numeric boundaries still enforced


# ---------------- validation + retry ----------------
def test_number_instead_of_string_is_accepted():
    result = extract(FakeLLM(answer(spec(value=90))), "q", [ROW])
    assert result.specs[0].value == "90"


def test_broken_json_is_repaired_by_one_retry():
    llm = FakeLLM('{"specs": [{"component": "x"}]}', answer(spec()))   # 1st misses fields
    result = extract(llm, "q", [ROW])
    assert llm.calls == 2 and len(result.specs) == 1


def test_broken_twice_is_reported_not_crashed():
    llm = FakeLLM("not json", "still not json")
    result = extract(llm, "q", [ROW])
    assert result.specs == [] and "invalid JSON" in result.rejected[0]["reason"]


def test_empty_answer_is_fine():
    assert extract(FakeLLM('{"specs": []}'), "wiper blade size", [ROW]).specs == []


# ---------------- prompt + cache ----------------
def test_prompt_contains_every_chunk_id_and_the_question():
    msgs = build_messages("shock nut torque", [ROW, TABLE])
    assert "Use ONLY the excerpts" in msgs[0]["content"]
    assert 'chunk_id="SE241A01-r05"' in msgs[1]["content"] and 'chunk_id="SE252A01-t01"' in msgs[1]["content"]
    assert msgs[1]["content"].startswith("Question: shock nut torque")


def test_cache_means_second_identical_call_is_free(tmp_path):
    llm = LLMClient(model="test-model", cache_dir=tmp_path, api_key="test-key")   # never sent anywhere
    calls = []

    def fake_create(**params):
        calls.append(params)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"specs": []}'))],
                               usage=SimpleNamespace(prompt_tokens=50, completion_tokens=5))

    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    msgs = build_messages("q", [ROW])
    first, second = llm.complete(msgs), llm.complete(msgs)
    assert len(calls) == 1                       # the API was called once
    assert not first.cached and second.cached    # the 2nd answer came from disk
    assert second.content == first.content


def test_unit_repeated_inside_value_is_stripped():
    # Seen in the Session 6 evaluation with gpt-oss-20b: value "0.762 mm", unit "mm".
    from specx.schema import SpecRecord
    s = SpecRecord(component="Housing spread", spec_type="Dimension", value="0.762 mm", unit="mm",
                   alt_value="0.030in", alt_unit="in", chunk_id="c1")
    assert (s.value, s.alt_value) == ("0.762", "0.030")
    code = SpecRecord(component="Grease", spec_type="Part Number", value="XG-3-A", unit="", chunk_id="c1")
    assert code.value == "XG-3-A"          # codes with no unit are untouched
