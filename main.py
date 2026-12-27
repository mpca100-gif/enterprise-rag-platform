"""Enterprise Multi-Document RAG Platform (demo backend).

Full stack: Next.js + FastAPI + Qdrant + OpenAI + Docker.
This runnable version chunks documents in memory and retrieves with
TF-IDF (production also uses dense vectors in Qdrant + OpenAI generation).
Run: pip install fastapi uvicorn pydantic && uvicorn main:app --reload
Set OPENAI_API_KEY via environment in production - never commit secrets.
"""
import math
import re
from collections import Counter
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Enterprise Multi-Document RAG Platform")

documents: List[dict] = []   # {id, title, chunks: [str]}
_next_id = 1


class DocumentIn(BaseModel):
    title: str
    content: str


class QueryIn(BaseModel):
    question: str
    top_k: int = 3


def chunk_text(text: str, size: int = 500, overlap: int = 80) -> List[str]:
    """Overlapping character chunking to preserve context."""
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += max(1, size - overlap)
    return chunks or [""]


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def tfidf_rank(question: str, chunks: List[dict]) -> List[dict]:
    q_tokens = tokenize(question)
    doc_freq = Counter()
    tokenised = []
    for c in chunks:
        toks = tokenize(c["text"])
        tokenised.append(toks)
        doc_freq.update(set(toks))
    n = max(1, len(chunks))
    scored = []
    for chunk, toks in zip(chunks, tokenised):
        tf = Counter(toks)
        score = sum((tf[t] / max(1, len(toks))) * math.log(1 + n / (1 + doc_freq[t]))
                    for t in set(q_tokens) if t in tf)
        scored.append({**chunk, "score": round(score, 4)})
    return sorted(scored, key=lambda c: c["score"], reverse=True)


@app.post("/api/documents", status_code=201)
def add_document(doc: DocumentIn):
    global _next_id
    chunks = chunk_text(doc.content)
    record = {"id": _next_id, "title": doc.title, "chunks": chunks}
    _next_id += 1
    documents.append(record)
    # Production: embed chunks (OpenAI) and upsert vectors into Qdrant.
    return {"id": record["id"], "title": doc.title, "chunk_count": len(chunks)}


@app.get("/api/documents")
def list_documents():
    return [{"id": d["id"], "title": d["title"], "chunk_count": len(d["chunks"])} for d in documents]


@app.post("/api/query")
def query(q: QueryIn):
    all_chunks = [{"document_id": d["id"], "title": d["title"], "chunk_index": i, "text": text}
                  for d in documents for i, text in enumerate(d["chunks"])]
    if not all_chunks:
        raise HTTPException(400, "no documents ingested yet")
    top = [c for c in tfidf_rank(q.question, all_chunks) if c["score"] > 0][:q.top_k]
    citations = [{"document_id": c["document_id"], "title": c["title"],
                  "chunk_index": c["chunk_index"], "score": c["score"]} for c in top]
    # Production: pass top chunks to the LLM and return a grounded answer.
    answer = " ".join(c["text"].strip() for c in top) or "No relevant passage found."
    return {"question": q.question, "answer": answer, "citations": citations}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int):
    for i, d in enumerate(documents):
        if d["id"] == doc_id:
            del documents[i]
            return {"deleted": doc_id}
    raise HTTPException(404, "document not found")
