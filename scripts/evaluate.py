"""Session 6 - End-to-end evaluation on the held-out answer key, for each model.

Run from the project root (after scripts/make_gold.py):
    python scripts/evaluate.py                    # both models (~44 questions each)
    python scripts/evaluate.py --models dev       # only gpt-oss-20b
    python scripts/evaluate.py --limit 5          # quick smoke test

Pacing: Groq's free tier allows ~8,000 tokens/minute for gpt-oss models and each
question uses ~1,500, so uncached calls are spaced out (--pace seconds). Cached
answers are instant and cost nothing, so a rerun after a crash resumes for free.

Writes outputs/eval_report.json (everything) and outputs/eval_report.md (for the README).
"""

import argparse
import json
import time

from specx.config import LLM_DEV_MODEL, LLM_MODEL, OUTPUT_DIR, PROJECT_ROOT
from specx.evaluation import right_size, score_answer, summarize
from specx.extractor import LLMClient
from specx.pipeline import SpecPipeline
from specx.retriever import HybridRetriever

GOLD = PROJECT_ROOT / "eval" / "gold.jsonl"
ROWS = [  # (label, key, format)
    ("Accuracy, single-answer questions", "accuracy_%", "{}%"),
    ("  torque / spec / capacity", None, None),
    ("Completeness, multi-section", ("by_category_%", "multi"), "{}%"),
    ("Correctly answered nothing (no answer exists)", ("by_category_%", "none"), "{}%"),
    ("Retrieval hit@5 (answer chunk sent to LLM)", "retrieval_hit@5_%", "{}%"),
    ("Extraction accuracy when chunk was sent", "extraction_given_retrieved_%", "{}%"),
    ("Errors: retrieval / extraction", None, None),
    ("Made-up answers", "made_up_answers", "{}"),
    ("Invalid JSON after retry / repair retries", None, None),
    ("Grounding rejections", "grounding_rejections", "{}"),
    ("Avg tokens per question", "avg_tokens_per_question", "{}"),
    ("Median seconds (uncached)", "median_seconds_uncached", "{}"),
]


def cell(summary: dict, label: str, key, fmt) -> str:
    if label.startswith("  torque"):
        c = summary["by_category_%"]
        return f"{c['torque']}% / {c['spec']}% / {c['capacity']}%"
    if label.startswith("Errors"):
        return f"{summary['retrieval_misses']} / {summary['extraction_misses']}"
    if label.startswith("Invalid JSON"):
        return f"{summary['invalid_json_answers']} / {summary['repair_retries']}"
    value = summary[key[0]][key[1]] if isinstance(key, tuple) else summary[key]
    return fmt.format(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", choices=["both", "dev", "main"], default="both")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--pace", type=float, default=12.0, help="seconds between UNCACHED calls")
    args = parser.parse_args()

    gold = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        gold = gold[: args.limit]
    models = {"both": [LLM_DEV_MODEL, LLM_MODEL], "dev": [LLM_DEV_MODEL], "main": [LLM_MODEL]}[args.models]

    retriever = HybridRetriever.load()   # load the embedding model once, share it
    report = {"questions": len(gold), "models": {}}
    for model in models:
        pipeline = SpecPipeline(retriever, LLMClient(model=model))
        results = []
        print(f"\n=== {model} ===")
        for n, g in enumerate(gold, start=1):
            answer = pipeline.ask(g["question"])
            r = score_answer(g, answer)
            results.append(r)
            mark = "✔" if r.score == 1 else ("~" if r.score > 0 else "✘")
            print(f"  {n:2d}/{len(gold)} {mark} {g['id']:12} {r.reason:18} got: {', '.join(r.answers)[:70]}")
            if not answer.cached:
                time.sleep(args.pace)
        report["models"][model] = {"summary": summarize(results), "results": [r.__dict__ for r in results]}

    # ---- the table ----
    summaries = {m: report["models"][m]["summary"] for m in models}
    lines = [f"| Metric ({len(gold)} questions) | " + " | ".join(models) + " |",
             "|---|" + "---|" * len(models)]
    for label, key, fmt in ROWS:
        lines.append(f"| {label} | " + " | ".join(cell(summaries[m], label, key, fmt) for m in models) + " |")
    if len(models) == 2:
        choice = right_size(summaries, models)   # models listed smallest first
        report["right_sized_model"] = choice
        lines.append(f"\n**Right-sizing rule** (smallest model with at most 1 more error than the best): **{choice}**")
    table = "\n".join(lines)
    short = [m.split("/")[-1] for m in models]
    print(f"\n{'Metric (' + str(len(gold)) + ' questions)':46}" + "".join(f"{m:>22}" for m in short))
    for label, key, fmt in ROWS:
        print(f"{label:46}" + "".join(f"{cell(summaries[m], label, key, fmt):>22}" for m in models))
    if "right_sized_model" in report:
        print(f"\nRight-sizing rule (smallest model with <= 1 more error than the best): {report['right_sized_model']}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUTPUT_DIR / "eval_report.md").write_text(table + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUTPUT_DIR / 'eval_report.json'} and eval_report.md")


if __name__ == "__main__":
    main()
