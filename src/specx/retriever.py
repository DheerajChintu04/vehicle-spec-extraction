"""Stage 4 - Hybrid retrieval: BM25 (words) + dense (meaning), fused by rank.

Why fuse RANKS, not scores?
    BM25 scores are unbounded (3.2, 17.9, ...) while cosine scores live in [-1, 1].
    Adding them would let whichever scale is bigger dominate. Reciprocal Rank
    Fusion (RRF) ignores the scales and only uses positions:

        score(chunk) = sum over methods of  1 / (k + rank_in_that_method)

    A chunk ranked #1 by BM25 and #3 by dense gets 1/61 + 1/63. A chunk that only
    one method found still scores, just lower. k = 60 is the value from the
    original RRF paper; it stops rank 1 from overwhelming ranks 2-5.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from specx.chunker import Chunk, load_chunks
from specx.config import INDEX_DIR, PROCESSED_DIR
from specx.indexer import Encoder, SentenceTransformerEncoder, load_index, tokenize

RRF_K = 60
CANDIDATES = 50     # each method proposes its top 50; fusion picks the final top k
# Weighted RRF: BM25's vote counts w/(k+rank). Chosen by scripts/eval_retrieval.py with a
# rule fixed in advance (best avg MRR over paraphrased + code queries), 2026-12-18:
#   dense 0.71 | bm25 0.74 | hybrid w=1.0 0.81 | w=0.5 0.84 (chosen) | w=0.25 0.81
BM25_WEIGHT = 0.5

# Query routing: a question that contains a part/spec/tool CODE ("XG-3-A", "WSS-M6C62-A",
# tool "205-135") is a keyword lookup, where BM25 is strong and dense is weak (dense hit@1 on
# code queries: 50-62%). For those queries only, BM25's weight is raised.
# Adopted by the same pre-registered rule, 2026-12-18 (avg MRR paraphrased + codes):
#   dense 0.75 | bm25 0.73 | w=1.0 0.84 | w=0.5 0.84 | w=0.25 0.79 | w=0.5 +codes 0.85 (chosen)
# Honest note: +0.01 is one query moving up the ranking - a marginal, not a big, win.
CODE_RE = re.compile(
    r"(?<![\w.])(?!F-150\b)(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z0-9]+(?:-[A-Z0-9]+)+\b"   # letters+digits+hyphens: XG-3-A
    r"|\b\d{3}-\d{3}\b",                                              # tool numbers: 205-135
    re.IGNORECASE)
CODE_BM25_WEIGHT = 2.0
CODE_BOOST = True

MODES = ("hybrid", "dense", "bm25")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None    # where each method ranked this chunk (None = not in its top 50)
    bm25_rank: int | None     # kept so we can SEE why a chunk was retrieved


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], index, encoder: Encoder):
        if index.ntotal != len(chunks):
            raise ValueError(f"Index has {index.ntotal} vectors but there are {len(chunks)} chunks - "
                             "the index is stale. Run: python scripts/build_index.py")
        self.chunks = chunks
        self.index = index
        self.encoder = encoder
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR, chunks_path: Path = PROCESSED_DIR / "chunks.jsonl",
             encoder: Encoder | None = None) -> "HybridRetriever":
        index, meta = load_index(index_dir)
        encoder = encoder or SentenceTransformerEncoder(meta["model"])
        if encoder.name != meta["model"]:
            raise ValueError(f"Index built with {meta['model']}, but encoder is {encoder.name}")
        return cls(load_chunks(chunks_path), index, encoder)

    # ---- the two methods -------------------------------------------------
    def dense_search(self, query: str, n: int = CANDIDATES) -> list[int]:
        """Chunk positions, best first, by cosine similarity of embeddings."""
        q = self.encoder.encode([query], is_query=True)
        _, ids = self.index.search(q, min(n, len(self.chunks)))
        return [int(i) for i in ids[0] if i != -1]

    def bm25_search(self, query: str, n: int = CANDIDATES) -> list[int]:
        """Chunk positions, best first, by BM25 word overlap (only chunks sharing a word)."""
        scores = self.bm25.get_scores(tokenize(query))
        best = np.argsort(-scores)[:n]
        return [int(i) for i in best if scores[i] > 0]

    # ---- fusion ----------------------------------------------------------
    def search(self, query: str, k: int = 5, mode: str = "hybrid",
               bm25_weight: float | None = None, code_boost: bool | None = None) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        w = BM25_WEIGHT if bm25_weight is None else bm25_weight
        if (CODE_BOOST if code_boost is None else code_boost) and CODE_RE.search(query):
            w = CODE_BM25_WEIGHT
        dense = self.dense_search(query) if mode in ("hybrid", "dense") else []
        sparse = self.bm25_search(query) if mode in ("hybrid", "bm25") else []
        dense_rank = {idx: r for r, idx in enumerate(dense, start=1)}
        bm25_rank = {idx: r for r, idx in enumerate(sparse, start=1)}

        fused: dict[int, float] = {}
        for ranks, weight in ((dense_rank, 1.0), (bm25_rank, w if mode == "hybrid" else 1.0)):
            for idx, r in ranks.items():
                fused[idx] = fused.get(idx, 0.0) + weight / (RRF_K + r)

        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(self.chunks[i], round(fused[i], 5), dense_rank.get(i), bm25_rank.get(i))
                for i in best]
