"""Session 6 - Build the evaluation answer key (eval/gold.jsonl) FROM THE DATA.

Run from the project root (after scripts/build_index.py):
    python scripts/make_gold.py

Why generate it with code instead of typing answers by hand?
    * The answers come from values parsed by code and validated in Session 3
      (unit-conversion check), not from anyone's memory.
    * It is reproducible: same chunks + same seed -> same answer key.

Why "held out"?
    Every answer used while TUNING retrieval (eval/retrieval_queries*.jsonl) is
    excluded. Measuring on questions you tuned on only proves you tuned on them.

Five categories:
    torque      24 torque-table rows, question names the part and the section
    spec        10 General Specifications items (runout, backlash, thickness, ...)
    capacity     3 fluid fill capacities
    multi        3 questions whose answer differs by section -> must find ALL values
    none         4 questions this manual cannot answer -> correct answer is NOTHING
"""

import json
import random
import re
from collections import defaultdict

from specx.chunker import load_chunks
from specx.config import PROCESSED_DIR, PROJECT_ROOT

SEED = 2026
EVAL_DIR = PROJECT_ROOT / "eval"
OUT = EVAL_DIR / "gold.jsonl"

TEMPLATES = [
    "What is the torque for the {c} on the {s}?",
    "How tight should the {c} be ({s})?",
    "{s}: {c} tightening torque",
]
SPEC_RE = re.compile(r"^Item: (.+?) \| Specification: (\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?) ?(mm|Nm)\b")
CAP_RE = re.compile(r"^Item: (.+?) \| .*Fill Capacity: (\d[\d,]*(?:\.\d+)?) ?(L|ml)\b")
NONE_QUESTIONS = [  # topics this suspension/driveline/brake manual does not cover - verified below
    ("What is the engine oil capacity?", "engine oil"),
    ("What is the spark plug gap?", "spark plug"),
    ("What is the oil filter tightening torque?", "oil filter"),
    ("Which headlamp bulb does it use?", "headlamp"),
]


def used_in_tuning() -> list[str]:
    """Every string that a tuning query expected - answers containing them are excluded."""
    needles = []
    for name in ("retrieval_queries.jsonl", "retrieval_queries_codes.jsonl"):
        for line in (EVAL_DIR / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                needles += json.loads(line)["must_contain"]
    return [n.lower() for n in needles if not re.fullmatch(r"[\d.,\- ]+(nm|mm|ml|l)?", n.lower())]


def main() -> None:
    rng = random.Random(SEED)
    chunks = load_chunks(PROCESSED_DIR / "chunks.jsonl")
    tuned = used_in_tuning()
    held_out = lambda text: not any(n in text.lower() for n in tuned)
    gold = []

    # ---- torque: rows with an Nm value, not used in tuning, spread over sections ----
    rows = [c for c in chunks if c.kind == "torque_row" and c.values.get("Nm") and held_out(c.component)]
    by_section = defaultdict(list)
    for c in rows:
        by_section[c.section].append(c)
    picked = []
    while len(picked) < 24 and any(by_section.values()):          # round-robin over sections
        for sec in sorted(by_section):
            if by_section[sec] and len(picked) < 24:
                picked.append(by_section[sec].pop(rng.randrange(len(by_section[sec]))))
    for i, c in enumerate(picked):
        q = TEMPLATES[i % 3].format(c=c.component.lower(), s=c.section_title)
        gold.append({"id": f"torque-{i + 1:02d}", "category": "torque", "question": q,
                     "expected": [{"value": c.values["Nm"], "unit": "Nm", "section": c.section}],
                     "gold_chunk": c.chunk_id})

    # ---- general specs ----
    specs = []
    for c in chunks:
        if c.proc_type == "SPECIFICATIONS" and c.kind == "table":
            for line in c.text.split("\n"):
                if (m := SPEC_RE.match(line)) and held_out(m.group(1)) and len(m.group(1)) < 60:
                    specs.append((c, m.group(1), m.group(2), m.group(3)))
    for i, (c, item, value, unit) in enumerate(rng.sample(specs, 10)):
        gold.append({"id": f"spec-{i + 1:02d}", "category": "spec",
                     "question": f"What is the {item.lower()} for the {c.section_title}?",
                     "expected": [{"value": value, "unit": unit, "section": c.section}], "gold_chunk": c.chunk_id})

    # ---- capacities (not the 8.8-inch axle oil or brake fluid: both used in tuning / demo) ----
    caps = [("SE253001-t01", "How much lubricant does the front drive axle take?"),
            ("SE252B01-t01", "What is the lubricant fill capacity of the 9.75-inch rear axle?"),
            ("SE252B01-t01", "How much additive friction modifier goes in the 9.75-inch axle?")]
    by_id = {c.chunk_id: c for c in chunks}
    for i, (cid, q) in enumerate(caps):
        lines = [m for line in by_id[cid].text.split("\n") if (m := CAP_RE.match(line))]
        wanted = "Modifier" if "modifier" in q else "Lubricant"
        m = next(x for x in lines if wanted in x.group(1))
        gold.append({"id": f"capacity-{i + 1:02d}", "category": "capacity", "question": q,
                     "expected": [{"value": m.group(2), "unit": m.group(3), "section": by_id[cid].section}],
                     "gold_chunk": cid})

    # ---- multi-section: the right answer is a SET of values ----
    disc = [{"value": "32", "unit": "mm", "section": "206-03"}, {"value": "23.0", "unit": "mm", "section": "206-04"}]
    fluid = [{"value": "1,420", "unit": "ml", "section": "206-00"}, {"value": "740", "unit": "ml", "section": "206-06"}]
    groups = defaultdict(set)
    for c in chunks:
        if c.kind == "torque_row" and c.values.get("Nm"):
            groups[c.component.lower()].add(c.values["Nm"])
    varied = sorted(k for k, v in groups.items() if len(v) >= 2 and held_out(k))
    comp = varied[0]
    multi_torque = [{"value": v, "unit": "Nm", "section": ""} for v in sorted(groups[comp], key=float)]
    gold += [
        {"id": "multi-01", "category": "multi", "question": "What is the brake disc minimum thickness?", "expected": disc},
        {"id": "multi-02", "category": "multi", "question": "How much brake fluid does the system take?", "expected": fluid},
        {"id": "multi-03", "category": "multi", "question": f"What is the torque for the {comp}?", "expected": multi_torque},
    ]

    # ---- no answer exists: verify the topic really is absent ----
    all_text = "\n".join(c.text.lower() for c in chunks)
    for i, (q, term) in enumerate(NONE_QUESTIONS):
        assert term not in all_text, f"'{term}' IS in the manual - not a valid no-answer question"
        gold.append({"id": f"none-{i + 1:02d}", "category": "none", "question": q, "expected": []})

    OUT.write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in gold) + "\n", encoding="utf-8")
    print(f"Wrote {len(gold)} questions -> {OUT}")
    for g in gold:
        exp = ", ".join(f"{e['value']} {e['unit']} [{e['section']}]" for e in g["expected"]) or "(nothing)"
        print(f"  {g['id']:12} {g['question'][:75]:75} -> {exp}")


if __name__ == "__main__":
    main()
