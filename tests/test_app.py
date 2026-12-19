"""Tests for the Streamlit UI (Session 7). Run from the project root:  pytest -v

Streamlit's AppTest runs app.py headless - no browser. The pipeline is replaced by a
fake, so the test checks the UI's wiring (buttons, table, downloads, messages) without
needing the index, the embedding model or an API key.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from specx.pipeline import Answer, SpecPipeline  # noqa: E402
from specx.retriever import HybridRetriever  # noqa: E402
from specx.schema import SpecRecord  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class FakePipeline:
    def ask(self, question):
        chunk = SimpleNamespace(chunk_id="SE241A01-r05", kind="torque_row", pages=[24],
                                text="[204-01A Front Suspension] Shock absorber lower nuts: 90 Nm, 66 lb-ft")
        hit = SimpleNamespace(chunk=chunk, dense_rank=1, bm25_rank=2)
        if "engine oil" in question:
            return Answer(query=question, specs=[], rejected=[], hits=[hit])
        spec = SpecRecord(component="Shock absorber lower nuts", spec_type="Torque", value="90", unit="Nm",
                          alt_value="66", alt_unit="lb-ft", chunk_id="SE241A01-r05", source_page=24,
                          section="204-01A", section_title="Front Suspension")
        return Answer(query=question, specs=[spec], rejected=[], hits=[hit], prompt_tokens=900,
                      completion_tokens=100, seconds=0.8)


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(HybridRetriever, "load", classmethod(lambda cls, **kw: None))
    monkeypatch.setattr(SpecPipeline, "load", classmethod(lambda cls, **kw: FakePipeline()))
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at


def test_app_starts_without_errors(app):
    assert not app.exception
    assert app.title[0].value.startswith("🔧 Vehicle Specification Extractor")


def test_question_gives_table_and_cited_source(app):
    app.text_input(key="question").input("shock nut torque")
    app.button[len(app.button) - 2].click()   # the form's submit (first tab); batch "Run" is last
    app.run()
    assert not app.exception
    table = app.dataframe[0].value
    assert table.iloc[0]["Value"] == "90" and table.iloc[0]["Page"] == 24
    assert any("✅ cited" in e.label for e in app.expander)


def test_no_answer_shows_a_clear_message(app):
    app.text_input(key="question").input("What is the engine oil capacity?")
    app.button[len(app.button) - 2].click()
    app.run()
    assert any("answers nothing rather than guess" in i.value for i in app.info)
