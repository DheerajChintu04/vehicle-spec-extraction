"""Stage 3 - Turn chunks into searchable indexes.

Two indexes, because there are two ways a query can match a chunk:

    DENSE (meaning)   Each chunk -> a 384-number vector from an embedding model.
                      Texts with similar MEANING get vectors pointing in similar
                      directions, so "how tight is the brake bleeder" can find
                      "Brake caliper bleed screw: 10 Nm" with no shared words except "brake".
                      Stored in FAISS.

    SPARSE (words)    BM25 scores chunks by shared WORDS, weighting rare words higher
                      ("caliper" matters more than "the"). Unbeatable for exact part
                      names and codes like "XG-3-A" that embeddings blur together.
                      Rebuilt in memory at load time (1,341 chunks take milliseconds).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from specx.chunker import Chunk
from specx.config import EMBED_MODEL

# bge models were trained to expect this instruction in front of short search
# queries (NOT in front of the documents). It measurably helps retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

INDEX_FILE = "faiss.index"
META_FILE = "meta.json"


class Encoder(Protocol):
    """Anything with this method can be used - the real model, or a fake one in tests."""
    name: str

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """The real embedding model. Downloads ~130 MB on first use, then runs offline."""

    def __init__(self, model_name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer  # imported here: slow to load
        self.name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and "bge" in self.name.lower():
            texts = [BGE_QUERY_PREFIX + t for t in texts]
        vectors = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,     # length 1 -> inner product == cosine similarity
            show_progress_bar=not is_query and len(texts) > 100,
            convert_to_numpy=True,
        )
        return vectors.astype("float32")   # FAISS wants float32


# ---------------------------------------------------------------------------
# Sparse side: tokenizer for BM25
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "go",
    "how", "i", "in", "is", "it", "of", "on", "or", "should", "the", "to", "what", "which",
    "with", "much", "spec", "specification", "torque",
}
# Keeps codes and numbers whole: "lb-ft", "xg-3-a", "205-135", "2.84l", "1,420"
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,\-/][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase word/code tokens without stopwords.

    * 'torque' and 'spec' are stopwords on purpose: almost every query says "torque",
      and 138 rows would match it equally - it adds noise, not signal.
    * Hyphenated words are kept whole AND split into their word parts, because the
      manual writes "Tie-rod" while people type "tie rod".
      Measured (scripts/eval_retrieval.py, BM25): paraphrased hit@5 75% -> 80%.
    * NO plural stripping: tried it, it made "nuts"/"bolts" match hundreds of steps
      and dropped paraphrased hit@5 from 75% to 60%. Measured, then rejected.
    """
    tokens = []
    for tok in TOKEN_RE.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        if "-" in tok or "/" in tok:
            tokens.extend(p for p in re.split(r"[-/]", tok)
                          if p.isalpha() and len(p) > 1 and p not in STOPWORDS)
    return tokens


# ---------------------------------------------------------------------------
# Build + save
# ---------------------------------------------------------------------------
def build_index(chunks: list[Chunk], encoder: Encoder, index_dir: Path) -> faiss.Index:
    """Embed every chunk, store the vectors in FAISS, save to index_dir."""
    started = time.time()
    vectors = encoder.encode([c.text for c in chunks])

    # IndexFlatIP = exact search by inner product. With 1,341 vectors an exact scan
    # takes < 1 ms, so approximate indexes (IVF, HNSW) would add complexity for nothing.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / INDEX_FILE))
    meta = {
        "model": encoder.name,
        "n_chunks": len(chunks),
        "dim": int(vectors.shape[1]),
        "first_chunk_id": chunks[0].chunk_id,
        "last_chunk_id": chunks[-1].chunk_id,
        "build_seconds": round(time.time() - started, 1),
    }
    (index_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return index


def load_index(index_dir: Path) -> tuple[faiss.Index, dict]:
    if not (index_dir / INDEX_FILE).exists():
        raise FileNotFoundError(f"No index in {index_dir}. Run: python scripts/build_index.py")
    index = faiss.read_index(str(index_dir / INDEX_FILE))
    meta = json.loads((index_dir / META_FILE).read_text(encoding="utf-8"))
    return index, meta
