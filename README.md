# enterprise-rag-platform

**Enterprise Multi-Document RAG Platform** — upload multiple enterprise documents and ask natural-language questions, with answers grounded in retrieved passages and source citations.

## Features
- Multi-document ingestion with overlapping **chunking** for context preservation
- Hybrid retrieval: **TF-IDF** keyword matching + **vector (dense embedding)** search
- Retrieval-Augmented Generation answers with **citations** to source chunks
- Document management (upload, list, delete) with per-document chunk indexing
- Containerised deployment for enterprise environments

## Tech Stack
- **Next.js** — frontend chat/document UI
- **FastAPI (Python)** — RAG API backend
- **Qdrant** — vector database for embeddings
- **OpenAI** — embeddings and answer generation (API key via environment variable only)
- **Docker** — containerised services

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/documents` | Upload/ingest a document (chunk + index) |
| GET | `/api/documents` | List ingested documents |
| POST | `/api/query` | Ask a question, get answer + citations |
| DELETE | `/api/documents/{id}` | Delete a document and its chunks |

## Run Instructions
```bash
pip install fastapi uvicorn pydantic
uvicorn main:app --reload --port 8000
# Open http://localhost:8000/docs
```
Full setup: run Qdrant (Docker), set `OPENAI_API_KEY` in your environment (never commit it), and start the Next.js frontend.

## Notes
`main.py` is a small runnable FastAPI version with in-memory chunking and TF-IDF retrieval returning cited chunks. No API keys or personal data are included.

## Wired Frontend + Real Backend

The `index.html` frontend (vanilla JS) is wired to the real FastAPI backend in `backend/` (SQLite storage). When the backend is reachable the UI shows a **LIVE BACKEND** badge; otherwise it falls back to simulated/demo data.

### Tech Stack (wired version)
- FastAPI + Uvicorn (Python) backend in `backend/`
- SQLite database (`backend/database.py`)
- Vanilla JS frontend (`index.html`)
- Tests: `backend/test_api.py`

### Run Instructions
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --port 8002
```
Then open `index.html` in your browser. The **LIVE BACKEND** badge confirms the frontend is talking to the backend on port 8002.

### Main Endpoints
- `POST /api/documents` — upload/ingest a document
- `POST /api/query` — ask a question, get a RAG answer with citations
- `DELETE /api/documents/{id}` — delete a document
