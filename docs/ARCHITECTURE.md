# specx — Architecture

Retrieval-augmented extraction of vehicle specifications (torque, capacities, part numbers)
from the 2014 F-150 Workshop Manual (852 pages, text layer present, no OCR needed).

---

## 1. The big picture

Two phases. The expensive work (parsing, embedding) happens **once**; each query only
retrieves a handful of chunks and makes **one** LLM call.

```
 OFFLINE  (run once:  python scripts/build_index.py)
 ┌────────────┐   ┌──────────────────┐   ┌──────────────────┐   ┌───────────────────┐
 │ PDF manual │ → │ 1. Loader         │ → │ 2. Chunker        │ → │ 3. Indexer         │
 │ 852 pages  │   │ clean + stitch    │   │ table rows +      │   │ bge-small → FAISS  │
 └────────────┘   │ → 176 procedures  │   │ step groups       │   │ tokens    → BM25   │
                  └──────────────────┘   └──────────────────┘   └─────────┬─────────┘
                                                                           │ data/index/
 PER QUERY  (python scripts/query.py "torque for brake caliper bolts")     ▼
 ┌────────────┐   ┌──────────────────┐   ┌──────────────────┐   ┌───────────────────┐
 │ Query      │ → │ 4. Retriever      │ → │ 5. Extractor      │ → │ 6. Validator       │ → JSON / CSV
 │ (text)     │   │ BM25 + dense,     │   │ gpt-oss-120b      │   │ Pydantic schema +  │
 └────────────┘   │ fused → top-k     │   │ via Groq, temp 0, │   │ grounding check    │
                  └──────────────────┘   │ JSON mode, cached │   └───────────────────┘
                                         └──────────────────┘
 OFFLINE QA  (python scripts/evaluate.py)  →  7. Evaluation: 44 held-out questions → accuracy, completeness, abstention
```

---

## 2. Components

| # | Module (`src/specx/`) | Input → Output | Key technique | Session |
|---|---|---|---|---|
| 1 | `pdf_loader.py` | PDF → `data/processed/procedures.jsonl` | PyMuPDF line coordinates → visual rows (restores reading order, re-joins table cells); regex removal of header/footer/watermark; stitch pages via `Page X sur Y`; drop the one reprinted procedure; keeps each line's `y` and cell `x` positions | 2 ✅ |
| 2 | `chunker.py` | procedures → `data/processed/chunks.jsonl` | 4 kinds: `torque_row` (parsed by code into Nm/lb-ft/lb-in values), `table` (Material / General Specs blocks for the LLM), `steps`, `text`; wrapped `Item \| Specification \| …` tables rebuilt from coordinates into one labelled line per item (622 items); ≤900-char bodies with 250-char overlap; context prefix `[section \| title \| phase]` | 3 ✅ |
| 3 | `indexer.py` | chunks → `data/index/` | `BAAI/bge-small-en-v1.5` (384-dim, normalised, query instruction prefix) in FAISS `IndexFlatIP` (exact cosine); BM25 rebuilt in memory at load; stale-index check | 4 ✅ |
| 4 | `retriever.py` | query → top-k chunks | Hybrid: BM25 (exact terms like "caliper") + dense (paraphrases like "brake clamp bolts"); each proposes 50 candidates, fused with **weighted** Reciprocal Rank Fusion (k=60, BM25 weight 0.5); every hit reports both ranks | 4 ✅ |
| 5 | `extractor.py` | query + chunks → raw JSON | Prompted `openai/gpt-oss-120b` via an OpenAI-compatible API (Groq); temperature 0; JSON mode; `reasoning_effort=low`; on-disk response cache; one repair retry on invalid JSON | 5 ✅ |
| 6 | `schema.py` | raw JSON → `list[SpecRecord]` | Pydantic validation (numbers coerced to strings); grounding: value must appear as a whole number in the cited chunk; torque rows cross-checked against code-parsed values; page/section filled by code | 5 ✅ |
| 7 | `evaluation.py` + `scripts/evaluate.py` | `eval/gold.jsonl` (44 held-out questions, built by `make_gold.py` from code-parsed data) → metrics | Accuracy (value + unit + section), completeness on multi-section questions, abstention when no answer exists, retrieval-vs-extraction error attribution, invalid-JSON rate, tokens, latency; 20b vs 120b with the right-sizing rule | 6 ✅ |
| — | `app.py` (Streamlit) | UI over the same `SpecPipeline` | Example questions, results table with page + section, JSON/CSV download, the 5 source chunks with "✅ cited" and both search ranks, rejected values shown, batch tab, model switch; embedding model loaded once (`st.cache_resource`) | 7 ✅ |
| — | `config.py` | `.env` → settings | Single source of truth for paths and model names | 1 ✅ |

---

## 3. Data contracts (what flows between stages)

Every stage writes plain JSONL so you can open the file and inspect it. Debugging a RAG
pipeline is mostly *looking at the intermediate data*.

**Procedure** (one per HTML procedure: 177 in the PDF, 176 after removing one reprint)
```json
{
  "proc_id": "SE241A01",
  "section": "204-01A",
  "section_title": "Front Suspension — Rear Wheel Drive (RWD)",
  "proc_type": "SPECIFICATIONS",
  "title": "Torque Specifications",
  "lines": [{"text": "Shock absorber lower nuts | 90 | 66 | —", "page": 24}, "..."]
}
```

**Chunk** (the unit that gets embedded and retrieved)
```json
{
  "chunk_id": "SE241A01-r05",
  "proc_id": "SE241A01",
  "kind": "torque_row",           // "torque_row" | "table" | "steps" | "text"
  "text": "[204-01A Front Suspension — Rear Wheel Drive (RWD) | Torque Specifications] Shock absorber lower nuts: 90 Nm, 66 lb-ft",
  "pages": [24],
  "component": "Shock absorber lower nuts",
  "values": {"Nm": "90", "lb-ft": "66", "lb-in": null}   // torque_row only
}
```
The bracketed context prefix is deliberate: a row that just says "Shock absorber lower
nuts: 90 Nm" doesn't say *which* suspension, and that would make it ambiguous.

**SpecRecord** (final output; the first 4 fields are exactly the assignment's format)
```json
{
  "component": "Shock Absorber Lower Nut",
  "spec_type": "Torque",          // Torque | Fluid Capacity | Part Number | Clearance | Pressure | Other
  "value": "90",
  "unit": "Nm",
  "alt_value": "66",              // the second printed unit, if any (one record, not two)
  "alt_unit": "lb-ft",
  "source_page": 24,              // filled by code from the chunk, never by the LLM
  "section": "204-01A",
  "chunk_id": "SE241A01-r05"
}
```

---

## 4. Design decisions

### Locked
| Decision | Reason (evidence) |
|---|---|
| Unit of processing = **procedure**, not page | 177 procedures start with `Page 1 sur N`; 145 of them span 2–58 pages, so page-level processing would split steps from their torque values |
| Rebuild lines from text **coordinates**, not raw extraction order | PyMuPDF returns drawing order (headers appear mid-page); grouping lines by height restores reading order and re-joins table cells into rows |
| Targeted regex noise removal, not "delete frequent lines" | `1.`, `2.` repeat on 250+ pages but are real step numbers |
| Two chunk kinds: table rows + step groups | 19 table pages, but ~169 pages mention Nm/lb-ft; inline specs ("Tighten to 90 Nm (66 lb-ft)") name the part in an earlier step, or only in an illustration |
| Chunks: ≤900-char bodies, 250-char overlap, split at phase headings; oversized units broken into lines | Result: 1,345 chunks, median 919 chars, max 1,354 (embedding limit ≈2,000); all 123 inline `Tighten to` lines kept |
| Torque tables parsed by code, read right-to-left; validated by unit conversion (Nm/lb-ft ≈ 1.356, lb-in/Nm ≈ 8.85) | 138 rows, 0 failures; merged cells (`350 258`) handled. These rows double as the evaluation gold set |
| Rebuild wrapped `Item \| Specification \| Fill Capacity` tables from **coordinates**: same item if the line gap ≤ 12.5 pt, new item at 13–19 pt, table ends at ≥ 20 pt; column = nearest header position | Measured over all 126 tables (gaps cluster at 10–12, 15–18, 23+). The first real run showed the LLM reading interleaved columns literally (`WSS-M6C65-` truncated, an invented `Brake Fluid - A1`). Rebuilt: `Item: … Brake Fluid … \| Specification: WSS-M6C62-A or WSS-M6C65-A1 \| Fill Capacity: 1,420 ml (3.0 pt)` |
| Do the deterministic work in code (row rebuilding, cleaning, context prefixes), not in the LLM | Easier input lets a smaller model reach the same accuracy |
| Hybrid retrieval, fused by **rank** (RRF, k=60) with BM25 weight **0.5** | Fusing scores would let one scale dominate. Measured with the real model (avg MRR over 20 paraphrased + 8 code queries): dense 0.71, bm25 0.74, hybrid w=1.0 0.81, **w=0.5 0.84**, w=0.25 0.81. Dense alone: paraphrased MRR 0.84 but codes only 0.58 (50% hit@1); BM25: codes 1.00. Rule fixed *before* seeing results |
| Query routing: BM25 weight 2.0 when the question contains a part/spec/tool code (`CODE_RE`, excludes `F-150`, `8.8-inch`) | Same pre-registered rule, rerun after the table rebuild: dense 0.75, bm25 0.73, w=1.0 0.84, w=0.5 0.84, w=0.25 0.79, **w=0.5 +codes 0.85**. Marginal (+0.01 = one query). `XG-3-A` still ranks 6th (steps that *use* XG-3-A outrank the table that *defines* it): documented limitation, not tuned further to avoid overfitting 28 queries |
| Send **k = 5** chunks to the LLM | hit@5 = hit@10 for dense and hybrid: 5 more chunks would only cost tokens |
| Test set includes **code** queries (`XG-3-A`, `WSS-M6C62-A`, tool `205-135`) | Without them, the paraphrased set alone would have chosen dense-only and broken code lookups |
| BM25 tokenizer: codes kept whole (`xg-3-a`, `2.84l`), hyphenated words also split (`tie-rod` → `tie`, `rod`), `torque`/`spec` as stopwords, **no** plural stripping | Measured: hyphen split raised paraphrased hit@5 75% → 80%; plural stripping *lowered* it to 60% (made "nuts" match hundreds of steps), so it was rejected |
| FAISS `IndexFlatIP` (exact search) | 1,341 vectors: an exact scan is < 1 ms; approximate indexes (IVF/HNSW) would add tuning for no gain |
| Encoder passed in as a parameter (dependency injection) | Tests use a fake hashing encoder: no 130 MB download, milliseconds, same retrieval logic |
| Model: **`openai/gpt-oss-120b`** (open-weight) served by **Groq** | Groq shut down all Llama models on free/developer tiers (Llama 3.3 70B on 2026-08-16); gpt-oss-120b is Groq's recommended replacement. Predii's list is "suggested", not required |
| Dev model `openai/gpt-oss-20b`; client is the OpenAI SDK with a configurable `base_url` | Free-tier quotas are tight; switching model *or provider* (Groq → Cerebras/Ollama/OpenAI) is a `.env` change, no code change |
| Temperature 0 + JSON mode + Pydantic; `reasoning_effort=low`, `include_reasoning=false` | Repeatable, guaranteed structure; fewer hidden reasoning tokens. Groq suggests 0.5–0.7 for reasoning models to avoid repetition, so the invalid-JSON rate is monitored (Session 6) |
| `90 Nm (66 lb-ft)` → **one** record: `value/unit` = first printed unit, `alt_value/alt_unit` = second | Matches the assignment's 4-field format without double-counting |
| Table cross-check in grounding | `66` appears in the row text (as lb-ft), so a text search would accept "66 Nm"; the code-parsed values catch the swap |
| **Grounding check**: `value` must appear in the cited chunk text | Cheap guard against hallucinated numbers |
| On-disk LLM cache keyed by prompt hash | Re-runs cost zero quota; results are reproducible |
| Every record carries `source_page` + `chunk_id` | A spec you can't trace to a page can't be trusted |

### Results of the held-out evaluation (44 questions, 2026-12-18)
| Metric | gpt-oss-20b | **gpt-oss-120b** |
|---|---|---|
| Accuracy, single-answer (37) | 91.9% (3 errors) | **97.3% (1 error)** |
| torque / spec / capacity | 100% / 70% / 100% | 100% / 90% / 100% |
| Completeness, multi-section | 83.3% | **100%** |
| Correctly answered nothing (4) | 100% | 100% |
| Retrieval hit@5 | 97.3% | 97.3% |
| Made-up answers / invalid JSON | 0 / 0 | 0 / 0 |
| Avg tokens, median seconds | 1,434, 0.77 s | 1,455, 1.01 s |

**Model decision: `gpt-oss-120b`.** The pre-registered right-sizing rule picked it (20b had 3 errors vs 1). Two of 20b's errors were formatting (`value: "0.762 mm"` plus `unit: "mm"`), now fixed in the schema *after* the run; with that fix 20b would tie on single answers, but it still found only 1 of 2 brake-fluid capacities. Rather than re-decide on the same 44 questions after changing the code, the original decision stands, and the cost difference is small (+1.5% tokens, +0.24 s).

**No reranker.** Retrieval hit@5 is 97.3%; the single miss is a typo in the manual itself (below), not a ranking problem.

**Read with care:** 37 single-answer questions is a small sample. 36/37 means "very good on this set", not "97.3% in general": one question moves the score by 2.7 points.

---

## 5. Known risks and mitigations

| Risk | Mitigation |
|---|---|
| Table columns lost in extraction (`90 / 66 / —`) | Mostly solved at load time by coordinate-based rows; Session 3 splits merged cells like `350 258` using the `Nm lb-ft lb-in` header and the `—` empty-cell marker |
| Part shown only in an illustration (`Tighten to 175 Nm` with no part name in the text) | Prefix inline chunks with procedure title + phase + step number; treat spec tables as the authoritative source of part names |
| Same procedure printed twice (SE241B12) | `remove_duplicates()` keyed on section + title + text |
| Same part, different specs (RWD vs 4WD, 8.8" vs 9.75" axle) | Section context prefix in every chunk; the record carries `section` |
| LLM invents a value | Prompt says "only from context, else return []" + grounding check |
| Grounding too strict (false rejections) | Bug found on the first real run: whitespace removal glued `…A1` + `Heavy Duty DOT 3`, and the digit boundary rejected a text value. Boundaries now apply only where the value starts/ends with a digit; regression test added |
| Same fluid, different capacities by section (brake fluid: 1,420 ml in 206-00/03/04, 740 ml in 206-06/09) | Records carry `section`; but with k = 5 only one of the five Material tables may be retrieved, so an answer can be correct yet incomplete. Measured in Session 6 |
| **The manual contradicts itself** | Found by the evaluation: ELD side gear backlash is `0.100-1.000 mm (0.004-0.040 in)` in the spec table (p. 341) but `0.001-1.000 mm (0.004-0.040 in)` in the procedure (pp. 367-368). 0.004 in = 0.10 mm, so the procedure has a typo, and the system faithfully quoted it. Future work: flag records whose value and alt_value disagree under unit conversion |
| UI and command line drifting apart | `app.py` contains no extraction logic: CLI, evaluation and UI all call `SpecPipeline.ask()`. UI tested headless with Streamlit `AppTest` and a fake pipeline |
| Model formatting slips (`value: "0.762 mm"`) | Schema validator strips a unit repeated inside the value; test added |
| Groq quota / 429 errors | Cache, 20B for development, backoff retry, model switchable in `.env` |
| "Works on my 3 queries" | 44-question held-out answer key generated from code-parsed values; every answer used during retrieval tuning excluded (small overlap: torque-06 and torque-12 are close cousins of tuned questions, kept and disclosed) |
| Tuning on the test set (overfitting) | Retrieval tuned on 28 questions only; end-to-end measured on a separate 44. Retrieval tuning stopped after 4 rounds on purpose |

---

## 6. Repository layout (target)

```
preddi/
├── src/specx/
│   ├── config.py        ✅ paths + settings
│   ├── pdf_loader.py    ✅ Session 2
│   ├── chunker.py       ✅ Session 3
│   ├── indexer.py       ✅ Session 4
│   ├── retriever.py     ✅ Session 4
│   ├── schema.py        ✅ Session 5  output contract (Pydantic)
│   ├── extractor.py     ✅ Session 5  prompt, LLM client + cache, retry, grounding
│   ├── pipeline.py      ✅ Session 5  query → records, JSON/CSV export (used by CLI + UI)
│   └── evaluation.py    ✅ Session 6  scoring rules (tested)
├── scripts/
│   ├── explore_pdf.py   ✅
│   ├── check_llm.py     ✅
│   ├── run_loader.py    ✅ stage 1 + sanity checks
│   ├── run_chunker.py   ✅ stage 2 + checks
│   ├── build_index.py   ✅ runs stages 1–3 in one command
│   ├── search.py        ✅ see what retrieval returns
│   ├── eval_retrieval.py ✅ BM25 vs dense vs hybrid, hit@k + MRR
│   ├── query.py         ✅ CLI: questions → outputs/results.json + .csv
│   ├── make_gold.py     ✅ Session 6  builds eval/gold.jsonl from data
│   └── evaluate.py      ✅ Session 6  end-to-end metrics per model
├── eval/retrieval_queries.jsonl ✅ 20 paraphrased questions
├── eval/retrieval_queries_codes.jsonl ✅ 8 code questions
├── eval/demo_queries.txt  ✅ 8 demo questions
├── eval/gold.jsonl      ✅ 44 held-out questions: 24 torque, 10 spec, 3 capacity, 3 multi-section, 4 no-answer
├── tests/                  unit tests per stage (loader, chunker, retriever, extractor, evaluation, UI ✅ 56 tests)
├── app.py               ✅ Session 7  streamlit run app.py
├── docs/ARCHITECTURE.md    this file
└── README.md               Session 8
```
