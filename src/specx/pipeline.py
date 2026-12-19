"""The full query-time pipeline: question -> retrieve -> extract -> grounded specs.

Used by the command line (scripts/query.py), the evaluation (Session 6) and the UI
(Session 7) - one implementation, three front ends.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

from specx.config import LLM_MODEL
from specx.extractor import Extraction, LLMClient, extract
from specx.retriever import Hit, HybridRetriever
from specx.schema import EXPORT_FIELDS, SpecRecord

TOP_K = 5   # measured in Session 4: hit@5 == hit@10, so 5 more chunks would only cost tokens


@dataclass
class Answer:
    query: str
    specs: list[SpecRecord]
    rejected: list[dict]
    hits: list[Hit] = field(repr=False)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    cached: bool = False
    seconds: float = 0.0


class SpecPipeline:
    def __init__(self, retriever: HybridRetriever, llm):
        self.retriever = retriever
        self.llm = llm

    @classmethod
    def load(cls, model: str = LLM_MODEL, retriever: HybridRetriever | None = None) -> "SpecPipeline":
        """retriever: pass one in to share it (the UI loads the embedding model only once)."""
        return cls(retriever or HybridRetriever.load(), LLMClient(model=model))

    def ask(self, query: str, k: int = TOP_K) -> Answer:
        hits = self.retriever.search(query, k=k)
        result: Extraction = extract(self.llm, query, [h.chunk for h in hits])
        return Answer(
            query=query, specs=result.specs, rejected=result.rejected, hits=hits,
            prompt_tokens=sum(r.prompt_tokens for r in result.replies),
            completion_tokens=sum(r.completion_tokens for r in result.replies),
            llm_calls=len(result.replies),
            cached=all(r.cached for r in result.replies),
            seconds=round(sum(r.seconds for r in result.replies), 2),
        )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def answers_to_rows(answers: list[Answer]) -> list[dict]:
    return [{"query": a.query, **{f: getattr(s, f) for f in EXPORT_FIELDS}}
            for a in answers for s in a.specs]


def answers_to_json(answers: list[Answer]) -> str:
    data = [{"query": a.query,
             "specs": [s.model_dump(include=set(EXPORT_FIELDS)) for s in a.specs],
             "rejected": a.rejected} for a in answers]
    return json.dumps(data, indent=2, ensure_ascii=False)


def answers_to_csv(answers: list[Answer]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["query", *EXPORT_FIELDS])
    writer.writeheader()
    writer.writerows(answers_to_rows(answers))
    return buffer.getvalue()


def save_json(answers: list[Answer], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(answers_to_json(answers), encoding="utf-8")


def save_csv(answers: list[Answer], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: Excel shows "—" and "®" correctly. newline="": the csv module already writes
    # "\r\n"; without this, Windows would turn it into "\r\r\n" (blank rows in Excel).
    path.write_text(answers_to_csv(answers), encoding="utf-8-sig", newline="")
