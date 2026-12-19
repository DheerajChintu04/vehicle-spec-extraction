"""Build everything offline, in one command: PDF -> procedures -> chunks -> index.

Run from the project root:
    python scripts/build_index.py

First run downloads the embedding model (~130 MB) and takes a few minutes on a CPU.
"""

import time

from specx.chunker import chunk_all, save_chunks
from specx.config import EMBED_MODEL, INDEX_DIR, MANUAL_PDF, PROCESSED_DIR, ensure_dirs
from specx.indexer import SentenceTransformerEncoder, build_index
from specx.pdf_loader import load_procedures, remove_duplicates, save_jsonl


def step(label: str, started: float) -> float:
    now = time.time()
    print(f"  {label:<38} {now - started:6.1f}s")
    return now


def main() -> None:
    ensure_dirs()
    t = time.time()
    print("Building the offline pipeline:")

    procedures, removed = remove_duplicates(load_procedures(MANUAL_PDF))
    save_jsonl(procedures, PROCESSED_DIR / "procedures.jsonl")
    t = step(f"1. load PDF -> {len(procedures)} procedures", t)

    chunks = chunk_all(procedures)
    save_chunks(chunks, PROCESSED_DIR / "chunks.jsonl")
    t = step(f"2. chunk -> {len(chunks):,} chunks", t)

    encoder = SentenceTransformerEncoder(EMBED_MODEL)
    t = step(f"3a. load model {EMBED_MODEL}", t)

    index = build_index(chunks, encoder, INDEX_DIR)
    step(f"3b. embed + index -> {index.ntotal:,} vectors (dim {index.d})", t)

    print(f"\nDone. Index saved in {INDEX_DIR}")
    print('Try:  python scripts/search.py "how tight are the lower shock nuts"')


if __name__ == "__main__":
    main()
