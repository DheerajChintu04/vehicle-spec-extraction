"""Ask the pipeline questions from the command line; save results as JSON + CSV.

Run from the project root:
    python scripts/query.py "torque for the lower ball joint nut"
    python scripts/query.py "brake fluid capacity" "rear diff cover bolt torque" --dev
    python scripts/query.py --file eval/demo_queries.txt

--dev uses the small model (gpt-oss-20b) to save quota while you experiment.
Results go to outputs/results.json and outputs/results.csv.
"""

import argparse
from pathlib import Path

from specx.config import LLM_DEV_MODEL, LLM_MODEL, OUTPUT_DIR
from specx.pipeline import SpecPipeline, save_csv, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("queries", nargs="*", help="one or more questions")
    parser.add_argument("--file", type=Path, help="text file with one question per line")
    parser.add_argument("--dev", action="store_true", help=f"use {LLM_DEV_MODEL} instead of {LLM_MODEL}")
    parser.add_argument("--show-context", action="store_true", help="print the chunks given to the LLM")
    args = parser.parse_args()

    queries = list(args.queries)
    if args.file:
        queries += [q.strip() for q in args.file.read_text(encoding="utf-8").splitlines() if q.strip()]
    if not queries:
        parser.error("give a question, or --file")

    model = LLM_DEV_MODEL if args.dev else LLM_MODEL
    pipeline = SpecPipeline.load(model=model)
    print(f"Model: {model}\n")

    answers = []
    for q in queries:
        a = pipeline.ask(q)
        answers.append(a)
        source = "cache" if a.cached else f"{a.seconds}s"
        print(f"Q: {q}   [{a.llm_calls} call(s), {a.prompt_tokens}+{a.completion_tokens} tokens, {source}]")
        if args.show_context:
            for h in a.hits:
                print(f"     context {h.chunk.chunk_id}: {h.chunk.text[:110]!r}")
        for s in a.specs:
            alt = f"  ({s.alt_value} {s.alt_unit})" if s.alt_value else ""
            print(f"   ✔ {s.component} | {s.spec_type} | {s.value} {s.unit}{alt} | p.{s.source_page} {s.section}")
        if not a.specs:
            print("   (no specification found in the retrieved text)")
        for r in a.rejected:
            print(f"   ✘ rejected: {r['reason']}")
        print()

    save_json(answers, OUTPUT_DIR / "results.json")
    save_csv(answers, OUTPUT_DIR / "results.csv")
    print(f"Saved {sum(len(a.specs) for a in answers)} specs -> {OUTPUT_DIR / 'results.json'} and .csv")


if __name__ == "__main__":
    main()
