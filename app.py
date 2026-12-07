"""FastAPI backend: indexing, retrieval (dense / hybrid / MMR) and generation.

Run from the lab2 folder:
    python -m uvicorn app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

import embeddings as emb
from ingest import extract_rows

DB_PATH = "index.db"
CHAT_MODEL = "qwen3.5:2b"
MAX_BYTES = 25 * 1024 * 1024
MAX_PASSAGES = 3000
POOL = 20        # candidates kept for hybrid / MMR
RRF_C = 60       # reciprocal-rank-fusion constant
ABSTAIN = "The provided excerpts do not contain enough information to answer this question."

app = FastAPI(title="RAG Lab")


# --------------------------------------------------------------------- SQLite
def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")
    try:
        con.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5("
            "text, collection UNINDEXED, passage_id UNINDEXED, "
            "filename UNINDEXED, page UNINDEXED)"
        )
    except sqlite3.OperationalError:
        raise HTTPException(500, "This Python's SQLite lacks FTS5. Use a Python build with FTS5 support.")
    return con


def set_meta(con: sqlite3.Connection, **items: str) -> None:
    for key, value in items.items():
        con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, str(value)))
    con.commit()


def get_meta(con: sqlite3.Connection) -> dict[str, str]:
    return dict(con.execute("SELECT key, value FROM meta").fetchall())


def active() -> tuple[str, dict[str, str]]:
    with closing(db()) as con:
        meta = get_meta(con)
    if "collection" not in meta:
        raise HTTPException(503, "No index yet. Index a PDF first.")
    if meta.get("embed_model") != emb.MODEL:
        raise HTTPException(409, "The embedding model changed since indexing. Rebuild the index.")
    return meta["collection"], meta


# ---------------------------------------------------------------------- models
class Query(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: Literal["dense", "hybrid"] = "dense"
    k: int = Field(default=4, ge=1, le=10)
    mmr: bool = False
    weight: float = Field(default=0.7, ge=0.0, le=1.0)


# -------------------------------------------------------------------- indexing
@app.get("/status")
def status():
    with closing(db()) as con:
        meta = get_meta(con)
    return {
        "indexed": "collection" in meta,
        "filename": meta.get("filename"),
        "passages": int(meta["passages"]) if "passages" in meta else 0,
        "embed_model": meta.get("embed_model"),
        "chat_model": CHAT_MODEL,
    }


@app.post("/index")
async def index_pdf(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "PDF larger than 25 MiB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(422, "That file is not a PDF.")
    filename = Path(file.filename or "upload.pdf").name
    try:
        rows = extract_rows(data, filename)
    except ValueError as exc:
        raise HTTPException(413, str(exc))
    except Exception as exc:  # corrupt / encrypted PDF
        raise HTTPException(422, f"Could not read the PDF: {exc}")
    if not rows:
        raise HTTPException(422, "No selectable text found. Scanned PDFs need OCR first.")
    if len(rows) > MAX_PASSAGES:
        raise HTTPException(413, f"{len(rows)} passages exceeds the {MAX_PASSAGES} limit. Split the document.")

    collection = "c_" + hashlib.sha256(data).hexdigest()[:16]
    try:
        store = emb.open_store(collection)
        if store._collection.count() != len(rows):      # missing or partial build
            if store._collection.count() > 0:
                store.delete_collection()
                store = emb.open_store(collection)
            emb.add_passages(store, rows)
    except Exception as exc:
        raise HTTPException(503, f"Embedding failed. Is Ollama running and the model pulled? ({exc})")

    with closing(db()) as con:
        con.execute("DELETE FROM fts WHERE collection = ?", (collection,))
        con.executemany(
            "INSERT INTO fts(text, collection, passage_id, filename, page) VALUES (?,?,?,?,?)",
            [(text, collection, i + 1, fn, pg) for i, (fn, pg, text) in enumerate(rows)],
        )
        set_meta(con, collection=collection, filename=filename,
                 passages=len(rows), embed_model=emb.MODEL)
    return {"filename": filename, "passages": len(rows), "collection": collection}


# ------------------------------------------------------------------- retrieval
STOP = {"the", "a", "an", "of", "to", "and", "or", "in", "is", "are", "does", "do", "did",
        "what", "why", "how", "which", "for", "on", "it", "its", "that", "this", "with",
        "as", "be", "by", "from", "at", "was", "were", "also", "each", "i", "my"}


def keyword_search(collection: str, question: str, limit: int = POOL):
    tokens = [t for t in re.findall(r"[a-z0-9]+", question.lower()) if t not in STOP]
    if not tokens:
        return []
    match = " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens))
    with closing(db()) as con:
        return con.execute(
            "SELECT passage_id, filename, page, text FROM fts "
            "WHERE fts MATCH ? AND collection = ? ORDER BY bm25(fts) LIMIT ?",
            (match, collection, limit),
        ).fetchall()


def diversify(scores: list[float], vectors: list[list[float]], k: int, weight: float) -> list[int]:
    """Greedy maximal marginal relevance over a hybrid-ranked pool.

    scores/vectors are in hybrid order (index 0 = best). Returns selected
    indices in selection order.
    relevance  = fusion score / highest fusion score in the pool
    redundancy = largest cosine similarity to any already-selected passage (floored at 0)
    """
    unit = []
    for v in vectors:
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        unit.append([x / norm for x in v])
    pool = list(range(len(scores)))
    remaining = list(pool)
    selected: list[int] = []
    penalty = [0.0] * len(scores)
    top = scores[pool[0]] or 1.0
    while remaining and len(selected) < k:
        def objective(i):
            return weight * scores[i] / top - (1 - weight) * penalty[i]
        best = max(remaining, key=objective)          # ties keep original order
        selected.append(best)
        remaining.remove(best)
        if len(selected) < k:
            for i in remaining:
                cosine = sum(a * b for a, b in zip(unit[i], unit[best], strict=True))
                penalty[i] = max(penalty[i], cosine)
    return selected


def select(req: Query) -> dict:
    collection, _ = active()
    try:
        store = emb.open_store(collection)
        dense = store.similarity_search_with_score(req.question, k=POOL)
    except Exception as exc:
        raise HTTPException(503, f"Retrieval failed. Is Ollama running? ({exc})")

    info: dict[int, dict] = {}
    dense_ids: list[int] = []
    for doc, dist in dense:
        pid = int(doc.metadata["passage_id"])
        dense_ids.append(pid)
        info[pid] = {"source_id": pid, "filename": doc.metadata["filename"],
                     "page": int(doc.metadata["page"]), "excerpt": doc.page_content}

    if req.mode == "dense":
        pool_ids = dense_ids
        scores = [1.0 - float(d) for _, d in dense]        # cosine similarity
        use_mmr = False
    else:
        fusion: dict[int, float] = {}
        for rank, pid in enumerate(dense_ids, 1):
            fusion[pid] = fusion.get(pid, 0.0) + 1.0 / (RRF_C + rank)
        for rank, (pid, fn, pg, text) in enumerate(keyword_search(collection, req.question), 1):
            pid = int(pid)
            fusion[pid] = fusion.get(pid, 0.0) + 1.0 / (RRF_C + rank)
            info.setdefault(pid, {"source_id": pid, "filename": fn, "page": int(pg), "excerpt": text})
        ranked = sorted(fusion, key=lambda p: -fusion[p])[:POOL]   # stable sort keeps dense order on ties
        pool_ids = ranked
        scores = [fusion[p] for p in ranked]
        use_mmr = req.mmr

    if not pool_ids:
        return {"results": [], "run": {"mode": req.mode, "mmr": use_mmr, "weight": req.weight,
                                       "k": req.k, "candidate_ids": []}}

    if use_mmr:
        vecs = emb.get_vectors(store, pool_ids)
        order = diversify(scores, [vecs[p] for p in pool_ids], req.k, req.weight)
    else:
        order = list(range(min(req.k, len(pool_ids))))

    results = []
    for idx in order:
        pid = pool_ids[idx]
        results.append({**info[pid], "base_rank": idx + 1, "score": round(scores[idx], 6)})
    return {"results": results,
            "run": {"mode": req.mode, "mmr": use_mmr, "weight": req.weight,
                    "k": req.k, "candidate_ids": pool_ids}}


@app.post("/retrieve")
def retrieve(req: Query):
    return select(req)


# ------------------------------------------------------------------ generation
PROMPT = """You answer questions using ONLY the numbered excerpts below.
Rules:
- Cite the excerpt ID in square brackets after every claim, e.g. [12].
- Use only IDs that appear in the excerpts.
- If the excerpts do not support an answer, reply exactly: {abstain}
- Do not use outside knowledge.

Excerpts:
{context}

Question: {question}
Answer:"""


def call_llm(prompt: str) -> str:
    from langchain_ollama import ChatOllama
    last = None
    for kwargs in ({"reasoning": False}, {}):       # older packages/models may not accept reasoning
        try:
            llm = ChatOllama(model=CHAT_MODEL, temperature=0, num_predict=700,
                             client_kwargs={"timeout": 300}, **kwargs)
            return str(llm.invoke(prompt).content)
        except Exception as exc:
            last = exc
    raise HTTPException(503, f"Chat model failed. Is Ollama running and {CHAT_MODEL} pulled? ({last})")


@app.post("/ask")
def ask(req: Query):
    picked = select(req)
    results = picked["results"]
    if not results:
        return {**picked, "answer": ABSTAIN, "status": "abstained", "citations": []}
    context = "\n\n".join(f"[{r['source_id']}] ({r['filename']}, page {r['page']}) {r['excerpt']}"
                          for r in results)
    raw = call_llm(PROMPT.format(abstain=ABSTAIN, context=context, question=req.question))
    answer = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()

    allowed = {r["source_id"] for r in results}
    cited = [int(c) for c in re.findall(r"\[(\d+)\]", answer)]
    if "do not contain enough information" in answer.lower():
        status, reason = "abstained", None
    elif not cited:
        status, reason = "rejected", "answer has no citation"
    elif any(c not in allowed for c in cited):
        status, reason = "rejected", "answer cites an ID that was not retrieved"
    else:
        status, reason = "answered", None
    return {**picked, "answer": answer, "status": status, "reason": reason,
            "citations": sorted(set(cited))}
