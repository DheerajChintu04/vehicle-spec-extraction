"""Session 4 - Measure retrieval and choose the configuration by a FIXED rule.

Run from the project root (after scripts/build_index.py):
    python scripts/eval_retrieval.py

Three test sets:
    PARAPHRASED  eval/retrieval_queries.jsonl - 20 questions in everyday words
                 ("rear diff cover bolts"). Favours dense search.
    CODES        eval/retrieval_queries_codes.jsonl - 8 questions by part/spec/tool
                 code ("XG-3-A", "WSS-M6C62-A", "205-135"). Technicians search like
                 this; favours BM25. Added because a test set without codes would
                 bias the decision towards dense-only.
    EXACT        "<part name> torque <section title>" for all 138 torque rows.
                 A sanity floor (both methods should be near 100%).

DECISION RULE - written BEFORE looking at the results, so we can't bend it:
    Pick the configuration with the highest AVERAGE MRR over PARAPHRASED and CODES.
    If dense-only is within 0.02 of the winner, pick dense-only (simplest).
    With 20 + 8 queries, one query moves hit@k by 5-12 points: small gaps are noise.

Metrics:
    hit@k  share of queries with a correct chunk in the top k
    MRR    mean of 1/rank of the first correct chunk (1.0 = always first)
"""

import json

from specx.config import PROJECT_ROOT
from specx.retriever import HybridRetriever

KS = (1, 3, 5, 10)
EVAL_DIR = PROJECT_ROOT / "eval"

# (label, mode, bm25_weight, code_boost)
CONFIGS = [
    ("dense", "dense", None, False),
    ("bm25", "bm25", None, False),
    ("hybrid w=1.0", "hybrid", 1.0, False),
    ("hybrid w=0.5", "hybrid", 0.5, False),
    ("hybrid w=0.25", "hybrid", 0.25, False),
    ("w=0.5 +codes", "hybrid", 0.5, True),     # query routing: BM25 weight 2.0 when a code is in the query
]


def load_queries(name: str) -> list[dict]:
    text = (EVAL_DIR / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def rank_of_first_correct(retriever, query, is_correct, mode, weight, boost) -> int | None:
    hits = retriever.search(query, k=max(KS), mode=mode, bm25_weight=weight, code_boost=boost)
    return next((r for r, h in enumerate(hits, start=1) if is_correct(h.chunk)), None)


def evaluate(retriever, cases) -> dict[str, list]:
    """cases: list of (query, is_correct). Returns {config label: [rank or None, ...]}."""
    return {label: [rank_of_first_correct(retriever, q, ok, mode, w, boost) for q, ok in cases]
            for label, mode, w, boost in CONFIGS}


def mrr(ranks) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks)


def report(name, ranks_by_config):
    n = len(next(iter(ranks_by_config.values())))
    print(f"\n{name}  ({n} queries)")
    print(f"  {'config':<15}" + "".join(f"{'hit@' + str(k):>8}" for k in KS) + f"{'MRR':>7}")
    for label, ranks in ranks_by_config.items():
        cells = "".join(f"{sum(1 for r in ranks if r and r <= k) / n:>8.0%}" for k in KS)
        print(f"  {label:<15}{cells}{mrr(ranks):>7.2f}")


def must_contain_cases(queries):
    return [(q["query"], lambda c, need=q["must_contain"]: all(s in c.text for s in need)) for q in queries]


def main() -> None:
    retriever = HybridRetriever.load()

    para_q = load_queries("retrieval_queries.jsonl")
    code_q = load_queries("retrieval_queries_codes.jsonl")
    para = evaluate(retriever, must_contain_cases(para_q))
    codes = evaluate(retriever, must_contain_cases(code_q))
    report("PARAPHRASED", para)
    report("CODES", codes)

    rows = [c for c in retriever.chunks if c.kind == "torque_row"]
    exact_cases = [(f"{row.component} torque {row.section_title}",
                    lambda c, row=row: c.kind == "torque_row"
                    and c.component.lower() == row.component.lower() and c.values == row.values)
                   for row in rows]
    report("EXACT PART NAME + SECTION", evaluate(retriever, exact_cases))

    # ---- apply the decision rule ----
    score = {label: (mrr(para[label]) + mrr(codes[label])) / 2 for label, *_ in CONFIGS}
    best = max(score, key=score.get)
    choice = "dense" if score["dense"] >= score[best] - 0.02 else best
    print("\nAverage MRR (paraphrased + codes): "
          + ", ".join(f"{label} {s:.2f}" for label, s in score.items()))
    print(f"DECISION: {choice}")

    misses = [(q["query"], r) for q, r in zip(para_q + code_q, para[choice] + codes[choice]) if not r or r > 5]
    if misses:
        print(f"\n'{choice}' misses outside the top 5 (read these - they show what to fix next):")
        for query, r in misses:
            print(f"  rank {r or '>10'}: {query}")


if __name__ == "__main__":
    main()
