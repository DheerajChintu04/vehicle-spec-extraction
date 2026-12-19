"""Session 7 - Web UI for the specification extractor.

Run from the project root (after scripts/build_index.py):
    streamlit run app.py

The UI holds NO extraction logic: it calls the same SpecPipeline as the command line
and the evaluation, so all three always behave identically.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from specx.config import LLM_DEV_MODEL, LLM_MODEL, OUTPUT_DIR
from specx.pipeline import SpecPipeline, answers_to_csv, answers_to_json, answers_to_rows
from specx.retriever import HybridRetriever

EXAMPLES = [
    "Torque for brake caliper bolts",
    "How tight are the lower shock absorber nuts on the RWD front suspension?",
    "How much brake fluid does the system take?",
    "What is the lubricant fill capacity of the 9.75-inch rear axle?",
    "Front brake disc minimum thickness",
    "What is the engine oil capacity?",          # not in this manual -> should answer nothing
]
TABLE_COLUMNS = {"component": "Component", "spec_type": "Type", "value": "Value", "unit": "Unit",
                 "alt_value": "Alt value", "alt_unit": "Alt unit", "source_page": "Page",
                 "section": "Section", "section_title": "Section title", "chunk_id": "Source chunk"}

st.set_page_config(page_title="specx - Vehicle Spec Extractor", page_icon="🔧", layout="wide")


# ---------------------------------------------------------------------------
# Loading (cached: the embedding model and index load once per server, not per click)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the search index and embedding model...")
def get_retriever() -> HybridRetriever:
    return HybridRetriever.load()


@st.cache_resource(show_spinner=False)
def get_pipeline(model: str) -> SpecPipeline:
    return SpecPipeline.load(model=model, retriever=get_retriever())


def pipeline_or_stop(model: str) -> SpecPipeline:
    """Turn setup problems into clear instructions instead of a stack trace."""
    try:
        return get_pipeline(model)
    except FileNotFoundError:
        st.error("The search index hasn't been built yet. Run:  `python scripts/build_index.py`")
    except ValueError as err:                      # e.g. missing API key, stale index
        st.error(f"Setup problem: {err}")
    st.stop()


def specs_table(answers) -> pd.DataFrame:
    rows = answers_to_rows(answers)
    columns = (["query"] if len(answers) > 1 else []) + list(TABLE_COLUMNS)
    return pd.DataFrame(rows, columns=["query", *TABLE_COLUMNS])[columns].rename(
        columns={**TABLE_COLUMNS, "query": "Question"})


def download_buttons(answers, key: str) -> None:
    left, right, _ = st.columns([1, 1, 4])
    left.download_button("⬇ JSON", answers_to_json(answers), "specs.json", "application/json", key=f"{key}-json")
    right.download_button("⬇ CSV", answers_to_csv(answers).encode("utf-8-sig"), "specs.csv", "text/csv",
                          key=f"{key}-csv")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    model = st.radio("Model", [LLM_MODEL, LLM_DEV_MODEL],
                     captions=["Default: best in the evaluation", "Smaller, faster, cheaper"])
    show_context = st.checkbox("Show the source text given to the model", value=True)

    st.header("How it works")
    st.markdown(
        "1. **Search** the 1,345 manual chunks: keywords (BM25) + meaning (embeddings).\n"
        "2. The **LLM** reads only the top 5 chunks and returns JSON.\n"
        "3. **Code checks** every value appears in the chunk it cites, then adds page and section.")

    report = OUTPUT_DIR / "eval_report.md"
    if report.exists():
        with st.expander("Evaluation results (44 held-out questions)"):
            st.markdown(report.read_text(encoding="utf-8"))

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("🔧 Vehicle Specification Extractor")
st.caption("2014 Ford F-150 Workshop Manual: suspension, driveline and brakes. "
           "Every answer is copied from the manual and cited with its page.")

ask_tab, batch_tab = st.tabs(["Ask a question", "Batch"])

with ask_tab:
    if "question" not in st.session_state:
        st.session_state.question = ""

    st.write("Try an example:")
    cols = st.columns(3)
    for i, example in enumerate(EXAMPLES):
        cols[i % 3].button(example, key=f"ex{i}", width="stretch",
                           on_click=lambda e=example: st.session_state.update(question=e))

    with st.form("ask"):
        question = st.text_input("Your question", key="question",
                                 placeholder="e.g. torque for the rear brake caliper guide pin bolts")
        submitted = st.form_submit_button("Extract specifications", type="primary")

    if submitted and question.strip():
        pipeline = pipeline_or_stop(model)
        with st.spinner("Searching the manual and extracting..."):
            st.session_state.last = pipeline.ask(question.strip())

    answer = st.session_state.get("last")
    if answer:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Specifications found", len(answer.specs))
        m2.metric("Rejected by checks", len(answer.rejected))
        m3.metric("Tokens", f"{answer.prompt_tokens + answer.completion_tokens:,}")
        m4.metric("Time", "from cache" if answer.cached else f"{answer.seconds:.1f} s")

        if answer.specs:
            st.dataframe(specs_table([answer]), hide_index=True, width="stretch")
            download_buttons([answer], key="single")
        else:
            st.info("No specification found in the retrieved text. This manual covers suspension, "
                    "driveline and brakes; the system answers nothing rather than guess.")

        for r in answer.rejected:
            st.warning(f"Rejected: {r['reason']}  \n`{str(r['spec'])[:200]}`")

        if show_context:
            cited = {s.chunk_id for s in answer.specs}
            st.subheader("Source text given to the model")
            for n, hit in enumerate(answer.hits, start=1):
                c = hit.chunk
                mark = "✅ cited · " if c.chunk_id in cited else ""
                title = (f"{mark}#{n} {c.chunk_id} · {c.kind} · page {', '.join(map(str, c.pages))} · "
                         f"meaning rank {hit.dense_rank or '–'} · keyword rank {hit.bm25_rank or '–'}")
                with st.expander(title, expanded=c.chunk_id in cited):
                    st.text(c.text)

with batch_tab:
    st.write("One question per line. Results are combined into one table you can download.")
    text = st.text_area("Questions", height=180, placeholder="\n".join(EXAMPLES[:3]))
    questions = [q.strip() for q in text.splitlines() if q.strip()]
    st.caption(f"{len(questions)} question(s). Each new question uses about 1,500 tokens of your "
               "daily quota; repeated questions come from the cache for free.")
    if st.button("Run batch", type="primary", disabled=not questions):
        pipeline = pipeline_or_stop(model)
        progress = st.progress(0.0)
        answers = []
        for i, q in enumerate(questions, start=1):
            progress.progress(i / len(questions), text=f"{i}/{len(questions)}: {q[:60]}")
            answers.append(pipeline.ask(q))
        st.session_state.batch = answers

    answers = st.session_state.get("batch")
    if answers:
        found = sum(len(a.specs) for a in answers)
        st.success(f"{found} specifications from {len(answers)} questions "
                   f"({sum(1 for a in answers if not a.specs)} with no answer in the manual).")
        st.dataframe(specs_table(answers), hide_index=True, width="stretch")
        download_buttons(answers, key="batch")
