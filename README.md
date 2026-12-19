# specx: Vehicle Specification Extraction with Retrieval + LLMs

Extracts structured vehicle specifications (torque values, fluid capacities, part and
spec numbers, clearances) from the **2014 Ford F-150 Workshop Manual** (852 pages:
suspension, driveline, brakes), answering questions like *"Torque for brake caliper bolts"*
with JSON/CSV records that cite their **source page and section**.

```json
{ "component": "Brake caliper anchor plate bolts", "spec_type": "Torque", "value": "250", "unit": "Nm",
  "alt_value": "184", "alt_unit": "lb-ft", "source_page": 636, "section": "206-03" }
```

**Results on 44 held-out questions** (details in [Evaluation](#evaluation)):

| | gpt-oss-20b | **gpt-oss-120b (default)** |
|---|---|---|
| Correct value + unit + section (37 single-answer questions) | 34 / 37 | **36 / 37** |
| Found *every* value when the answer differs by section | 83% | **100%** |
| Answered nothing when the manual has no answer (4 trick questions) | 4 / 4 | 4 / 4 |
| Made-up values / broken JSON | 0 / 0 | 0 / 0 |
| Tokens and time per question | 1,434 · 0.8 s | 1,455 · 1.0 s |

The single error is a **typo in the manual itself**, which the evaluation surfaced (see [Limitations](#limitations)).

---

## Contents
[Quick start](#quick-start) · [How it works](#how-it-works) · [Tools used](#tools-used) ·
[Design decisions](#design-decisions-and-the-evidence-behind-them) · [Evaluation](#evaluation) ·
[Limitations](#limitations) · [Ideas for improvement](#ideas-for-improvement) ·
[Evaluation criteria](#how-this-addresses-the-evaluation-criteria) · [Repository layout](#repository-layout)

---

## Quick start

Requires Python 3.10+ (tested on 3.14, Windows) and a free [Groq](https://console.groq.com/keys) API key.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                       # installs the specx package (editable)
copy .env.example .env                 # then put your key in LLM_API_KEY
```

Put the manual at `data/raw/service_manual.pdf`, then:

```powershell
python scripts/check_llm.py            # which models your key can use; 2 test calls
python scripts/build_index.py          # PDF -> procedures -> chunks -> index (once, ~2 min)

python scripts/query.py "Torque for brake caliper bolts"
python scripts/query.py --file eval/demo_queries.txt    # -> outputs/results.json + .csv
streamlit run app.py                   # web UI at http://localhost:8501

pytest -v                              # 56 tests, no API key or download needed
python scripts/evaluate.py             # full evaluation, both models (~20 min on the free tier)
```

Sample outputs from a real run are in [`docs/results/`](docs/results/).

---

## How it works

```
 OFFLINE (once)
 PDF ──► 1. Loader ──────────► 2. Chunker ─────────────► 3. Indexer
 852 pp   coordinates → rows    torque rows parsed by       bge-small-en-v1.5 → FAISS
          strip headers/footer   code; wrapped tables       BM25 (keywords) in memory
          stitch pages into      rebuilt; steps grouped
          176 procedures         with context prefix        1,345 chunks

 PER QUESTION
 question ──► 4. Hybrid retrieval ──► 5. LLM extraction ──► 6. Validation ──► JSON / CSV
              keyword + meaning,       gpt-oss-120b (Groq)    Pydantic schema
              weighted rank fusion,    JSON mode, temp 0,     grounding: value must be in
              top 5 chunks             cached                 the cited chunk; page and
                                                              section filled by code
```

### 1. Loading and cleaning (`pdf_loader.py`)
Exploring the PDF first (`scripts/explore_pdf.py`) showed three things that shaped the design:
- **Text order is not reading order.** PyMuPDF returns text in the order it was drawn; headers
  appeared mid-page. Lines are rebuilt from their **coordinates**: pieces at the same height form
  one row, ordered left to right. As a bonus, table cells re-join into rows
  (`Shock absorber lower nuts | 90 | 66 | —`).
- **852 pages are really 177 HTML procedures** printed to PDF, and 145 of them span several pages.
  Pages are stitched back into procedures using the `Page X sur Y` footer, so a step split by a
  page break stays whole. Every line keeps its page number for citations.
- **Noise is removed by pattern, not by frequency.** Headers, footers, print dates and a
  `repair4less` watermark are removed with targeted regexes. Step numbers like `1.` also appear on
  250+ pages, but they are structure, so "delete frequent lines" would have been wrong.
- One procedure is printed twice in the PDF; exact duplicates (same section, title and text) are removed.

### 2. Chunking (`chunker.py`)
The manual holds four kinds of text, so there are four kinds of chunk:

| Kind | Count | Handling |
|---|---|---|
| `torque_row` | 138 | Parsed **by code** into `{"Nm": "90", "lb-ft": "66", "lb-in": null}`. Read right-to-left so merged cells (`350 258`) and numbers in names (`Tool 205-135 nut`) work. All 138 pass a unit-conversion check (Nm/lb-ft ≈ 1.356). |
| `table` | 26 | Material / General Specifications tables. Their cells wrap over several lines and the columns interleave, so each item is **rebuilt from coordinates** (line gaps measured across all 126 such tables) into one labelled line: `Item: … DOT 3 Brake Fluid … \| Specification: WSS-M6C62-A or WSS-M6C65-A1 \| Fill Capacity: 1,420 ml (3.0 pt)` |
| `steps` | 697 | Numbered steps grouped up to ~900 characters with 250 characters of overlap, so `Tighten to 90 Nm` stays near the step that names the part |
| `text` | 484 | Descriptions and diagnosis text |

Every chunk starts with a context prefix, e.g. `[204-01A Front Suspension — RWD | Lower Arm | Installation]`,
because the same part names appear in several sections with **different** values.

### 3–4. Retrieval (`indexer.py`, `retriever.py`)
- **Meaning:** `BAAI/bge-small-en-v1.5` embeddings in FAISS (exact cosine search; 1,345 vectors
  need no approximate index). Finds "brake bleeder" → "bleed screw".
- **Keywords:** BM25 with a tokenizer that keeps codes whole (`xg-3-a`, `wss-m6c62-a`). Finds exact
  part and spec codes, where embeddings are weak.
- **Fusion:** weighted Reciprocal Rank Fusion (it combines ranks, not scores, so the two scales
  don't fight). Questions containing a code get more keyword weight. The top 5 chunks go to the LLM.

### 5–6. Extraction and validation (`extractor.py`, `schema.py`, `pipeline.py`)
- The prompt gives rules (use only the excerpts, copy values exactly, never convert units,
  return `{"specs": []}` if nothing answers, one record per section when values differ) and the
  5 chunks, each tagged with its `chunk_id`.
- **Pydantic** validates the JSON; invalid output gets **one** repair retry with the error message.
- **Grounding** (done by code, not the LLM): each value must appear as a whole number in the chunk
  it cites; for table rows it must equal the code-parsed value for that unit (this catches "66 Nm"
  when 66 is the lb-ft column). Page and section come from the chunk.
- Responses are **cached** on disk by prompt hash, so reruns cost no quota and are reproducible.
- `90 Nm (66 lb-ft)` becomes **one** record (`value`/`unit` + `alt_value`/`alt_unit`), matching the
  assignment's format without double counting.

The command line, the evaluation and the UI all call the same `SpecPipeline.ask()`.

---

## Tools used

| Stage | Tool | Why |
|---|---|---|
| PDF parsing | **PyMuPDF** | Fast; exposes line coordinates, which this design depends on |
| Embeddings | **Sentence-Transformers**, `BAAI/bge-small-en-v1.5` | Small (384-dim), runs on CPU, no API cost or quota |
| Vector store | **FAISS** (`IndexFlatIP`) | Exact search; simple files on disk |
| Keyword search | **rank-bm25** | Exact part/spec codes |
| LLM | **`openai/gpt-oss-120b` on Groq** | See note below |
| LLM client | **`openai` SDK** with configurable `base_url` | Any OpenAI-compatible provider (Groq, Cerebras, Ollama, OpenAI) via `.env`, no code change |
| Validation | **Pydantic v2** | Typed output contract |
| UI | **Streamlit** | Bonus criterion; same pipeline as the command line |
| Tests | **pytest** (+ Streamlit `AppTest`) | 56 tests with a fake encoder and LLM: no key, no download |

**About the LLM choice.** The brief suggests Llama-3. Groq shut down its Llama chat models on its
free/developer tiers on 16 Aug 2026 and recommends `gpt-oss-120b` as the replacement, so that is the
default. Because the client is provider-agnostic, a listed model (e.g. Llama 3.3 70B on another
host, or Mistral) is a `.env` change. LangChain (optional in the brief) was not used: plain modules
keep every step visible and testable.

---

## Design decisions and the evidence behind them

Each choice was measured, not assumed. Full record: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

| Decision | Evidence |
|---|---|
| Hybrid retrieval with BM25 weight 0.5, plus code routing | Average MRR over 20 everyday + 8 code questions: dense 0.75, BM25 0.73, equal-weight hybrid 0.84, **weighted + code routing 0.85**. Dense alone ranked the right chunk first for only 5 of 8 code questions; BM25 for all 8. The decision rule was written **before** seeing results. |
| Keep hyphen splitting, reject plural stripping in BM25 | Splitting `tie-rod` helped (75% → 80% top-5); stripping plurals hurt (→ 60%), so it was rejected |
| 5 chunks per question, not 10 | Top-5 and top-10 hit rates were identical: 5 more chunks would only cost tokens |
| gpt-oss-120b over 20b | Rule fixed in advance: the smallest model with at most 1 more error than the best. 20b had 3 errors vs 1 and missed half of a multi-section answer; 120b costs only +1.5% tokens and +0.24 s |
| No reranker | Retrieval put the answer chunk in the top 5 for 36 of 37 questions |
| Rebuild wrapped tables from coordinates | Found on the first real run: the LLM read interleaved columns literally (a truncated `WSS-M6C65-`, an invented `Brake Fluid - A1`) |

---

## Evaluation

`scripts/make_gold.py` builds **44 held-out questions** from the data, with answers taken from
code-parsed values. Every answer used while tuning retrieval is excluded (two close relatives are
kept and disclosed in the architecture doc).

| Category | Count | Correct if |
|---|---|---|
| Torque | 24 (spread over all 16 sections) | Right value, unit **and section** |
| General specs (runout, backlash, preload, thickness) | 10 | Same |
| Fluid capacities | 3 | Same |
| Multi-section (e.g. brake fluid: 1,420 ml *and* 740 ml) | 3 | Share of all expected values found |
| No answer in this manual (engine oil, spark plugs, …) | 4 | The system returns **nothing** |

`scripts/evaluate.py` also attributes each error to **retrieval** (answer chunk not in the top 5)
or **extraction** (chunk was there, value wrong). Full table: [`docs/results/eval_report.md`](docs/results/eval_report.md).

**How to read the numbers:** 37 single-answer questions is a small sample, and one question moves
accuracy by 2.7 points. "36 of 37 held-out questions" is the honest claim, not "97% accurate".

---

## Limitations

1. **The manual contradicts itself, and the system quotes it.** ELD side gear backlash is
   `0.100-1.000 mm (0.004-0.040 in)` in the spec table (p. 341) but `0.001-1.000 mm (0.004-0.040 in)`
   in the procedure (pp. 367-368). 0.004 in = 0.10 mm, so the procedure has a typo. This was the one
   evaluation error for both models.
2. **Correct but incomplete across sections.** When a value differs by section (brake fluid:
   1,420 ml in three sections, 740 ml in two), only 5 chunks reach the LLM and some sections can be
   missed. The demo output in `docs/results/` shows exactly this (740 ml only).
3. **Definition questions about codes.** "What is Motorcraft XG-3-A?" fails: procedure steps that
   *use* XG-3-A outrank the Material table that *defines* it. Left unfixed on purpose rather than
   over-tuning on a small test set.
4. **Illustrations are ignored** (per the brief). Some steps only say "Tighten to 175 Nm" while the
   part is shown in a picture; those specs are labelled by procedure, phase and step.
5. **`source_page` is the chunk's first page,** so a chunk of steps spanning pages 32–34 can be off by 1–2 pages.
6. **The answer key shares a source with the system.** Gold answers come from the same table
   parser, so a parser bug would bias both. Torque rows are protected by the unit-conversion check;
   other items were spot-checked.
7. **Built for this manual's layout.** Thresholds such as the 12.5 pt line gap were measured on this
   PDF and may need re-measuring for other manuals.

---

## Ideas for improvement

In priority order (impact for effort):

1. **Unit-consistency check.** Flag any record whose `value` and `alt_value` disagree after
   conversion (mm↔in, Nm↔lb-ft). Cheap, and it would have flagged the manual's typo automatically.
2. **Section-diverse retrieval.** Keep the best chunk *per section* (or use MMR) so multi-section
   answers are complete, and tell the user when a part appears in sections that weren't retrieved.
3. **Precomputed spec catalogue.** Tables are already parsed by code; extract every table spec
   offline into a database and answer table questions by lookup, keeping RAG for prose and
   procedures. Faster, cheaper and fully deterministic for most questions.
4. **Exact code lookup.** An index from part/spec codes to their defining Material-table row,
   checked before retrieval, would fix definition questions like XG-3-A.
5. **Line-level page tracking** inside chunks, for exact page citations.
6. **A larger, human-verified answer key**, with confidence intervals, before trusting small differences.
7. **OCR of illustration callouts** (the brief's bonus idea) to recover part names that exist only in pictures.
8. **Generalising to other manuals:** learn layout thresholds per document instead of fixing them.

---

## How this addresses the evaluation criteria

| Criterion | Where to look |
|---|---|
| **Concept understanding** (LLM + retrieval fundamentals) | Hybrid retrieval with rank fusion; grounding against source text; prompt rules for abstaining; held-out evaluation separating retrieval errors from extraction errors |
| **Code clarity** (readable, modular, documented) | One module per stage in `src/specx/`; every module explains *why* in its docstring; config in one place; 56 tests |
| **Pipeline design** (cleaning, chunking, retrieval) | Coordinate-based reading order; procedure stitching; four chunk types; table reconstruction; measured retrieval choices ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)) |
| **Output quality** | 36 of 37 held-out questions correct, 0 made-up values, every record cites page and section |
| **Bonus** | Streamlit UI (`streamlit run app.py`) with sources, downloads and batch mode |

---

## Repository layout

```
src/specx/
  config.py        paths and settings (.env)
  pdf_loader.py    PDF → clean procedures (coordinates, noise removal, page stitching)
  chunker.py       procedures → chunks (torque rows, rebuilt tables, step groups)
  indexer.py       embeddings + FAISS; BM25 tokenizer
  retriever.py     hybrid search, weighted rank fusion, code routing
  schema.py        output contract (Pydantic)
  extractor.py     prompt, LLM client + cache, repair retry, grounding
  pipeline.py      question → validated records; JSON/CSV export
  evaluation.py    scoring rules for the evaluation
scripts/           explore_pdf, check_llm, build_index, search, query, eval_retrieval,
                   make_gold, evaluate, run_loader, run_chunker
eval/              retrieval tuning questions, held-out answer key (gold.jsonl), demo questions
tests/             56 tests (loader, chunker, retriever, extractor, evaluation, UI)
app.py             Streamlit UI
docs/              ARCHITECTURE.md (every decision and its evidence), results/
```
