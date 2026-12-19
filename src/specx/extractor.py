"""Stage 5 - The LLM step: question + retrieved chunks -> validated, grounded specs.

Flow for one question:
    1. build_messages()  Put the rules in a system prompt and the chunks, each with
                         its id, in the user message.
    2. LLMClient         Call the model (or return the cached answer for this exact prompt).
    3. parse             Pydantic validation. If the JSON is broken, tell the model what
                         was wrong and retry ONCE.
    4. ground()          Code checks every value really appears in the chunk it cites,
                         and fills page/section from the chunk - never from the LLM.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from specx.chunker import Chunk
from specx.config import (CACHE_DIR, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL,
                          LLM_REASONING_EFFORT, LLM_TEMPERATURE)
from specx.schema import ExtractionResult, SpecRecord

SYSTEM_PROMPT = """You extract vehicle specifications from excerpts of a 2014 Ford F-150 service manual.

Return ONLY a JSON object: {"specs": [ ... ]}. Each spec has:
- "component": the part or system, named as in the excerpt (e.g. "Shock absorber lower nuts").
  If the excerpt names no part (a step that only says "Tighten to 175 Nm"), use the procedure
  title, phase and step number from the excerpt, e.g. "Lower Arm - Installation step 3".
- "spec_type": one of "Torque", "Fluid Capacity", "Fluid Type", "Part Number", "Clearance",
  "Dimension", "Pressure", "Other".
- "value": the number or code EXACTLY as printed (e.g. "90", "0.204-0.305", "XG-3-A").
- "unit": the unit exactly as printed (Nm, lb-ft, lb-in, mm, in, L, ml, pt), or "" for codes.
- "alt_value" / "alt_unit": the same spec in the second printed unit (e.g. "66" / "lb-ft"), else null.
- "chunk_id": the id of the excerpt the value comes from.

Rules:
1. Use ONLY the excerpts. No outside knowledge. Never convert units yourself.
2. Return only specs that answer the question. If no excerpt answers it, return {"specs": []}.
3. If the same part has different values in different sections (e.g. RWD vs 4WD, 8.8-inch vs
   9.75-inch axle), return one spec per section, each with its own chunk_id.
4. "—" means the table cell is empty: never use it as a value."""


def build_messages(query: str, chunks: list[Chunk]) -> list[dict]:
    excerpts = "\n\n".join(
        f'<excerpt chunk_id="{c.chunk_id}" section="{c.section}" pages="{c.pages}">\n{c.text}\n</excerpt>'
        for c in chunks)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {query}\n\nExcerpts:\n\n{excerpts}"},
    ]


# ---------------------------------------------------------------------------
# LLM client with an on-disk cache
# ---------------------------------------------------------------------------
@dataclass
class LLMReply:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    seconds: float = 0.0


class LLMClient:
    """Thin wrapper: OpenAI-compatible API + cache. Tests replace it with a fake."""

    def __init__(self, model: str = LLM_MODEL, cache_dir: Path = CACHE_DIR, api_key: str = LLM_API_KEY):
        from openai import OpenAI
        if not api_key or api_key == "your_key_here":
            raise ValueError("LLM_API_KEY is missing - put your key in .env (see .env.example)")
        self.model = model
        self.cache_dir = cache_dir
        self.client = OpenAI(base_url=LLM_BASE_URL, api_key=api_key, max_retries=3)  # retries 429s with backoff

    def _params(self, messages: list[dict]) -> dict:
        params = {"model": self.model, "messages": messages, "temperature": LLM_TEMPERATURE,
                  "response_format": {"type": "json_object"}, "max_completion_tokens": 4000}
        extra = {}
        if LLM_REASONING_EFFORT and "gpt-oss" in self.model:
            extra["reasoning_effort"] = LLM_REASONING_EFFORT        # fewer hidden thinking tokens
        if "groq.com" in LLM_BASE_URL:
            extra["include_reasoning"] = False                      # don't send the thinking back
        if extra:
            params["extra_body"] = extra
        return params

    def complete(self, messages: list[dict]) -> LLMReply:
        params = self._params(messages)
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:24]
        path = self.cache_dir / f"{key}.json"
        if path.exists():                                           # same prompt -> same answer, 0 quota
            return LLMReply(**json.loads(path.read_text(encoding="utf-8")), cached=True)

        started = time.time()
        response = self.client.chat.completions.create(**params)
        reply = LLMReply(
            content=response.choices[0].message.content or "",
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            seconds=round(time.time() - started, 2),
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({k: v for k, v in reply.__dict__.items() if k != "cached"}),
                        encoding="utf-8")
        return reply


# ---------------------------------------------------------------------------
# Parse + validate (with one repair retry)
# ---------------------------------------------------------------------------
@dataclass
class Extraction:
    specs: list[SpecRecord] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)   # {"spec": ..., "reason": ...} - kept visible
    replies: list[LLMReply] = field(default_factory=list)


def call_and_parse(llm, messages: list[dict]) -> Extraction:
    out = Extraction()
    reply = llm.complete(messages)
    out.replies.append(reply)
    try:
        out.specs = ExtractionResult.model_validate_json(reply.content).specs
        return out
    except ValidationError as err:
        problem = str(err)[:1500]

    # One repair attempt: show the model its own answer and exactly what was wrong.
    retry = messages + [
        {"role": "assistant", "content": reply.content},
        {"role": "user", "content": f"That JSON did not match the required format:\n{problem}\n"
                                    "Return the corrected JSON object only."},
    ]
    reply = llm.complete(retry)
    out.replies.append(reply)
    try:
        out.specs = ExtractionResult.model_validate_json(reply.content).specs
    except ValidationError as err:
        out.rejected.append({"spec": reply.content[:500], "reason": f"invalid JSON after retry: {str(err)[:300]}"})
    return out


# ---------------------------------------------------------------------------
# Grounding: code checks the LLM's claims against the source text
# ---------------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def appears_in(value: str, text: str) -> bool:
    """Whole-number match: "90" is in "90 Nm" but NOT in "190 Nm" or "9.0 mm".

    The digit boundaries apply only where the VALUE itself starts/ends with a digit.
    (Bug found on real data: _norm() glues lines together, so "...A1" + "Heavy Duty DOT 3"
    became "a1heavyduty..." and the text value was wrongly rejected for a preceding "1".)
    """
    v = _norm(value)
    if not v:
        return False
    before = r"(?<![0-9.])" if v[0].isdigit() else ""
    after = r"(?![0-9])" if v[-1].isdigit() else ""
    return re.search(before + re.escape(v) + after, _norm(text)) is not None


def ground(specs: list[SpecRecord], chunks: list[Chunk]) -> tuple[list[SpecRecord], list[dict]]:
    """Keep only specs whose value is really in the chunk they cite; fill page/section.

    For torque_row chunks we know the true values (parsed by code in Session 3),
    so the check is exact: the value must equal the row's value for that unit.
    """
    by_id = {c.chunk_id: c for c in chunks}
    kept, rejected = [], []
    for spec in specs:
        chunk = by_id.get(spec.chunk_id)
        if chunk is None:
            rejected.append({"spec": spec.model_dump(), "reason": "cites a chunk that was not provided"})
            continue
        if not appears_in(spec.value, chunk.text):
            rejected.append({"spec": spec.model_dump(), "reason": "value not found in the cited chunk"})
            continue
        if chunk.kind == "torque_row" and spec.unit in (chunk.values or {}) \
                and chunk.values[spec.unit] != spec.value:
            rejected.append({"spec": spec.model_dump(),
                             "reason": f"table says {chunk.values[spec.unit]} {spec.unit}"})
            continue
        if spec.alt_value and not appears_in(spec.alt_value, chunk.text):
            spec.alt_value, spec.alt_unit = None, None     # drop only the unsupported part
        spec.source_page = chunk.pages[0] if chunk.pages else None
        spec.section, spec.section_title = chunk.section, chunk.section_title
        kept.append(spec)
    return kept, rejected


def extract(llm, query: str, chunks: list[Chunk]) -> Extraction:
    result = call_and_parse(llm, build_messages(query, chunks))
    result.specs, rejected = ground(result.specs, chunks)
    result.rejected.extend(rejected)
    return result
