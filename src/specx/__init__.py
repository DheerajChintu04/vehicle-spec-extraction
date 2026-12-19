"""specx - vehicle SPECification eXtraction from service manual PDFs.

Pipeline (one module per stage, built over the sessions):
    pdf_loader  -> read pages + clean noise          (Session 2)
    chunker     -> split into logical chunks          (Session 3)
    indexer     -> embeddings + FAISS + BM25          (Session 4)
    extractor   -> LLM turns chunks into JSON specs   (Session 5)
"""

__version__ = "0.1.0"
