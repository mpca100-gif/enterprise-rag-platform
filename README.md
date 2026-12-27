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
