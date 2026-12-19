"""Scoring for the end-to-end evaluation (Session 6). Pure functions -> easy to test.

What counts as correct:
    torque / spec / capacity   some returned spec has the expected value AND unit AND
                               section. Either the primary (value, unit) or the
                               alternate (alt_value, alt_unit) may match.
    multi                      share of the expected values that were found
                               ("completeness": did it find ALL the sections?)
    none                       the system returned NOTHING (it didn't make up a value)

When a single-answer question fails, we also say WHY:
    retrieval miss    the chunk holding the answer wasn't in the top 5 -> the LLM never saw it
    extraction miss   the chunk WAS there, but the LLM missed or mangled the value
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

UNIT_ALIASES = {"l": "l", "liter": "l", "litre": "l", "liters": "l", "ml": "ml",
                "nm": "nm", "n·m": "nm", "n-m": "nm", "lb-ft": "lb-ft", "lbft": "lb-ft",
                "lb-in": "lb-in", "mm": "mm", "in": "in", "pt": "pt"}


def norm_value(v: str | None) -> str:
    """'1,420' == '1420', '23.0' == '23', ' 32 ' == '32'. Ranges like '0.203-0.304' kept."""
    v = (v or "").replace(",", "").replace(" ", "").lower()
    if re.fullmatch(r"\d+(\.\d+)?", v):
        v = f"{float(v):g}"
    return v


def norm_unit(u: str | None) -> str:
    u = (u or "").strip().lower()
    return UNIT_ALIASES.get(u, u)


def spec_matches(spec, expected: dict) -> bool:
    candidates = [(spec.value, spec.unit), (spec.alt_value, spec.alt_unit)]
    value_ok = any(norm_value(v) == norm_value(expected["value"]) and norm_unit(u) == norm_unit(expected["unit"])
                   for v, u in candidates if v)
    section_ok = not expected.get("section") or spec.section == expected["section"]
    return value_ok and section_ok


@dataclass
class QuestionResult:
    id: str
    category: str
    question: str
    score: float                    # 1.0 / 0.0, or a fraction for "multi"
    n_specs: int
    retrieved: bool | None = None   # was the gold chunk in the top k? (None = not applicable)
    reason: str = ""                # "", "retrieval miss", "extraction miss", "made up an answer", ...
    llm_calls: int = 1
    invalid_json: bool = False
    tokens: int = 0
    seconds: float = 0.0
    cached: bool = False
    rejected: int = 0
    answers: list[str] = field(default_factory=list)


def score_answer(gold: dict, answer) -> QuestionResult:
    """Compare one pipeline Answer with one gold entry."""
    specs, cat = answer.specs, gold["category"]
    res = QuestionResult(
        id=gold["id"], category=cat, question=gold["question"], score=0.0, n_specs=len(specs),
        llm_calls=answer.llm_calls, tokens=answer.prompt_tokens + answer.completion_tokens,
        seconds=answer.seconds, cached=answer.cached, rejected=len(answer.rejected),
        invalid_json=any("invalid JSON" in r["reason"] for r in answer.rejected),
        answers=[f"{s.value} {s.unit} [{s.section}]" for s in specs])

    if cat == "none":
        res.score = 1.0 if not specs else 0.0
        res.reason = "" if not specs else "made up an answer"
    elif cat == "multi":
        found = sum(any(spec_matches(s, e) for s in specs) for e in gold["expected"])
        res.score = found / len(gold["expected"])
        res.reason = "" if res.score == 1 else f"found {found} of {len(gold['expected'])}"
    else:
        res.score = 1.0 if any(spec_matches(s, gold["expected"][0]) for s in specs) else 0.0
        res.retrieved = gold.get("gold_chunk") in {h.chunk.chunk_id for h in answer.hits}
        if res.score == 0:
            res.reason = "extraction miss" if res.retrieved else "retrieval miss"
    return res


def summarize(results: list[QuestionResult]) -> dict:
    single = [r for r in results if r.category in ("torque", "spec", "capacity")]
    retrieved = [r for r in single if r.retrieved]
    uncached = [r.seconds for r in results if not r.cached and r.seconds]
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None
    return {
        "accuracy_%": pct([r.score for r in single]),                         # main number
        "by_category_%": {c: pct([r.score for r in results if r.category == c])
                          for c in ("torque", "spec", "capacity", "multi", "none")},
        "retrieval_hit@5_%": pct([1.0 if r.retrieved else 0.0 for r in single]),
        "extraction_given_retrieved_%": pct([r.score for r in retrieved]),
        "errors": sum(1 for r in single if r.score == 0),
        "retrieval_misses": sum(1 for r in single if r.reason == "retrieval miss"),
        "extraction_misses": sum(1 for r in single if r.reason == "extraction miss"),
        "made_up_answers": sum(1 for r in results if r.reason == "made up an answer"),
        "invalid_json_answers": sum(r.invalid_json for r in results),
        "repair_retries": sum(r.llm_calls - 1 for r in results),
        "grounding_rejections": sum(r.rejected for r in results),
        "avg_tokens_per_question": round(statistics.mean(r.tokens for r in results)) if results else 0,
        "median_seconds_uncached": round(statistics.median(uncached), 2) if uncached else None,
    }


def right_size(summaries: dict[str, dict], model_order: list[str]) -> str:
    """Rule fixed in Session 1/6: the smallest model with at most 1 more error than the best.

    model_order lists models from smallest to largest.
    """
    best = min(s["errors"] for s in summaries.values())
    return next(m for m in model_order if summaries[m]["errors"] <= best + 1)
