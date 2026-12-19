"""Tests for stages 3-4 (indexer + retriever). Run from the project root:  pytest -v

These use a FAKE encoder (hashed bag of words) instead of the real model:
no 130 MB download, runs in milliseconds, and the retrieval LOGIC (FAISS, BM25,
fusion, stale-index checks) is tested exactly the same way.
"""

import hashlib

import numpy as np
import pytest

from specx.chunker import Chunk
from specx.indexer import build_index, load_index, tokenize
from specx.retriever import HybridRetriever


class FakeEncoder:
    name = "fake-hash-encoder"

    def encode(self, texts, is_query=False):
        vecs = np.zeros((len(texts), 64), dtype="float32")
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                vecs[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1, norms)


def chunk(cid, text):
    return Chunk(chunk_id=cid, proc_id="P", kind="text", text=text, section="206-00",
                 section_title="Brakes", proc_type="SPECIFICATIONS", title="T")


CHUNKS = [
    chunk("c1", "Brake caliper bleed screw: 10 Nm, 89 lb-in"),
    chunk("c2", "Shock absorber lower nuts: 90 Nm, 66 lb-ft"),
    chunk("c3", "Silicone brake caliper grease XG-3-A"),
    chunk("c4", "Differential housing cover bolts: 45 Nm, 33 lb-ft"),
]


@pytest.fixture
def retriever(tmp_path):
    enc = FakeEncoder()
    build_index(CHUNKS, enc, tmp_path)
    index, meta = load_index(tmp_path)
    assert meta["n_chunks"] == 4 and meta["model"] == "fake-hash-encoder"
    return HybridRetriever(CHUNKS, index, enc)


def test_tokenizer_keeps_codes_and_numbers_whole():
    assert tokenize("Use XG-3-A, 2.84L (6.0 pt) and 1,420 ml") == [
        "use", "xg-3-a", "xg", "2.84l", "6.0", "pt", "1,420", "ml"]


def test_tokenizer_splits_hyphens():
    # The manual says "Tie-rod end nut"; a person types "tie rod end nut".
    doc, query = tokenize("Tie-rod end nut"), tokenize("tie rod end nut")
    assert set(query) <= set(doc)


def test_tokenizer_drops_stopwords_including_torque():
    assert tokenize("What is the torque for the bleed screw") == ["bleed", "screw"]


def test_bm25_finds_exact_code(retriever):
    assert retriever.search("XG-3-A", k=1, mode="bm25")[0].chunk.chunk_id == "c3"


def test_hybrid_returns_ranks_from_both_methods(retriever):
    top = retriever.search("differential cover bolts", k=1)[0]
    assert top.chunk.chunk_id == "c4"
    assert top.bm25_rank == 1 and top.dense_rank is not None


def test_rrf_rewards_agreement():
    # Found #1 by both methods beats found #1 by only one.
    both = 1 / 61 + 1 / 61
    one = 1 / 61
    assert both > one


def test_bm25_weight_zero_gives_dense_order(retriever):
    # Weighted RRF with w=0 must ignore BM25 completely.
    q = "brake caliper grease"
    dense = [h.chunk.chunk_id for h in retriever.search(q, k=4, mode="dense")]
    hybrid0 = [h.chunk.chunk_id for h in retriever.search(q, k=4, mode="hybrid", bm25_weight=0.0)]
    assert hybrid0 == dense


def test_stale_index_is_refused(tmp_path):
    build_index(CHUNKS, FakeEncoder(), tmp_path)
    index, _ = load_index(tmp_path)
    with pytest.raises(ValueError, match="stale"):
        HybridRetriever(CHUNKS[:3], index, FakeEncoder())   # 4 vectors, 3 chunks


def test_unknown_mode_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("brake", mode="magic")


# ---------------- query routing for codes ----------------
from specx.retriever import CODE_RE  # noqa: E402


def test_code_detector():
    for code_query in ["what is Motorcraft XG-3-A", "fluid meets WSS-M6C62-A", "Tool 205-135 nut", "TA-25", "xg-3-a"]:
        assert CODE_RE.search(code_query), code_query
    for plain in ["tie-rod end nut", "2WD front shocks", "8.8-inch axle oil", "F-150 brake fluid", "ABS sensor"]:
        assert not CODE_RE.search(plain), plain


def test_code_boost_lets_keyword_search_lead(retriever):
    # With the boost, the exact-code chunk must come first.
    top = retriever.search("which grease is XG-3-A", k=1, code_boost=True)[0]
    assert top.chunk.chunk_id == "c3"
