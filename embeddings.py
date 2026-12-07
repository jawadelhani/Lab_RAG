"""LangChain embeddings (Ollama) and the persistent Chroma store."""
from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

MODEL = "qwen3-embedding:0.6b"
CHROMA_DIR = Path("chroma")


def open_store(collection: str) -> Chroma:
    """Open (or create) a persistent vector collection."""
    return Chroma(
        collection_name=collection,
        persist_directory=str(CHROMA_DIR),
        embedding_function=OllamaEmbeddings(model=MODEL),
        collection_metadata={"hnsw:space": "cosine"},
    )


def add_passages(store: Chroma, rows, batch: int = 32) -> int:
    """Embed and store (filename, page, passage) rows.

    Each Document keeps the text, filename, physical PDF page and a numeric
    passage ID (1..N within this build). Chroma calls the embedding model.
    """
    for start in range(0, len(rows), batch):
        docs, ids = [], []
        for offset, (filename, page, passage) in enumerate(rows[start:start + batch], start):
            passage_id = offset + 1
            docs.append(Document(
                page_content=passage,
                metadata={"filename": filename, "page": page, "passage_id": passage_id},
            ))
            ids.append(str(passage_id))
        store.add_documents(docs, ids=ids)
    return len(rows)


def get_vectors(store: Chroma, passage_ids: list[int]) -> dict[int, list[float]]:
    """Fetch stored vectors (no new embedding calls) for the given passage IDs."""
    res = store.get(ids=[str(i) for i in passage_ids], include=["embeddings"])
    vectors = res.get("embeddings")
    if vectors is None:
        vectors = []
    return {int(i): [float(x) for x in v] for i, v in zip(res["ids"], vectors)}
