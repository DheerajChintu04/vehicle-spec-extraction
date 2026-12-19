"""Search the index from the command line - see exactly what the LLM will be given.

Run from the project root:
    python scripts/search.py "how tight are the lower shock nuts"
    python scripts/search.py "brake fluid capacity" --k 3 --mode bm25
"""

import argparse

from specx.retriever import MODES, HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=5, help="how many chunks to return")
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    args = parser.parse_args()

    retriever = HybridRetriever.load()
    for n, hit in enumerate(retriever.search(args.query, k=args.k, mode=args.mode), start=1):
        c = hit.chunk
        print(f"\n#{n}  {c.chunk_id}  [{c.kind}]  pages {c.pages}  "
              f"score={hit.score}  dense_rank={hit.dense_rank}  bm25_rank={hit.bm25_rank}")
        print("    " + c.text[:350].replace("\n", "\n    "))


if __name__ == "__main__":
    main()
