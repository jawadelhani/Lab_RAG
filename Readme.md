# Lab 2 - Local RAG App with Ollama and LangChain - JAWAD EL HANI

A small question-answering app that answers questions about a PDF using only local models, and shows the PDF page and excerpt behind every answer.

## How it works

1. **Ingest** (`ingest.py`): the PDF is split into 160-word passages with a 32-word overlap, restarted on each page, so every passage keeps its physical page number (counted from 1).
2. **Index** (`embeddings.py`, `app.py`): passages are embedded with `qwen3-embedding:0.6b` (Ollama) and stored in a persistent Chroma collection (cosine distance). A SQLite FTS5 table (`index.db`) is kept for keyword search.
3. **Retrieve** (`app.py`): dense vector search by default. Optional bonus modes: hybrid search (dense + BM25 merged with reciprocal rank fusion) and MMR re-ranking to remove near-duplicate passages.
4. **Answer** (`app.py`): `qwen3.5:2b` answers only from the retrieved passages and cites them by ID. The answer status is `answered`, `abstained` (not in the document) or `rejected` (missing or invalid citation).
5. **Show evidence** (`ui_streamlit.py`): the UI lists each passage with file, page, excerpt and rank.

## Files

| File | Purpose |
| --- | --- |
| `ingest.py` | Page-aware PDF text extraction and chunking |
| `embeddings.py` | Ollama embeddings and Chroma store helpers |
| `app.py` | FastAPI backend: `/status`, `/index`, `/retrieve`, `/ask` |
| `ui_streamlit.py` | Streamlit interface |
| `requirements.txt` | Python dependencies |
| `trials.csv` | Bonus worksheet: hybrid and MMR trials |
| `attention.pdf` | Sample document (Attention Is All You Need) |

## Setup

Requirements: Python 3.12 or 3.13 (newer versions may fail to install `chromadb`) and [Ollama](https://ollama.com).

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
python -m pip install -r requirements.txt

ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:2b
```

## Run

Use two terminals, both in this folder with the virtual environment active.

```
# terminal 1 - API
python -m uvicorn app:app --host 127.0.0.1 --port 8000

# terminal 2 - UI
python -m streamlit run ui_streamlit.py
```

Open http://localhost:8501. API docs are at http://127.0.0.1:8000/docs.

## Usage

1. In the sidebar choose `attention.pdf` and click **Index PDF**.
2. Type a question, choose **Passages only** or **Answer with sources**, and click **Run**.
3. Open the evidence boxes to check the page and excerpt behind the answer.

Bonus controls (sidebar): switch between dense and hybrid retrieval, and enable MMR with a relevance weight between 0 and 1.

## Example questions (attention.pdf)

| Question | Expected |
| --- | --- |
| Why does the Transformer decoder mask future positions? | Answered, evidence on page 3 |
| Why does the Transformer need positional encodings? | Answered, evidence on page 6 |
| How long did training take on my laptop yesterday? | Abstained (not in the paper) |

## Limits and errors

Maximum 25 MiB, 500 pages and 3000 passages per PDF.

| Code | Meaning |
| --- | --- |
| 503 | No index yet, or Ollama is not running |
| 409 | Embedding model changed since indexing; re-index |
| 413 | PDF too large |
| 422 | Not a PDF, or no selectable text |

## Troubleshooting

- `No module named ...`: the virtual environment is not active or the install failed. Re-run `python -m pip install -r requirements.txt`.
- `onnxruntime` or `pydantic_core` errors: you are on a Python version that is too new. Recreate `.venv` with Python 3.12.
- 503 errors: start Ollama and confirm both models appear in `ollama list`.
- Delete the `chroma` folder and `index.db` to reset the index.

## Notes

The `.gitignore` should contain `.venv/`, `__pycache__/`, `chroma/` and `index.db`.