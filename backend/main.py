"""Enterprise RAG backend (FastAPI).

How it works, in simple words:
1. You upload a document (title + text). We cut the text into
   small overlapping chunks and store them in SQLite.
2. You ask a question. We score every chunk against the question
   using TF-IDF + cosine similarity, written in pure Python.
3. The answer is composed from the best matching chunk, and the
   top chunks are returned as sources (citations).

Run: uvicorn main:app --reload --port 8002
Then open http://127.0.0.1:8002/docs
"""

import math
import re
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

import database


@asynccontextmanager
async def lifespan(app):
    """Run once at startup: create tables and seed sample documents."""
    database.init_db()
    yield


app = FastAPI(title="Enterprise RAG API", lifespan=lifespan)

# Allow the frontend (any origin) to call this API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request / response models (Pydantic) ----------

class DocumentCreate(BaseModel):
    """Body for POST /api/documents."""

    title: str = Field(..., min_length=1, examples=["HR Policy"])
    text: str = Field(..., min_length=1, examples=["Employees get 24 paid leaves per year."])

    @field_validator("title", "text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


class DocumentOut(BaseModel):
    """A document as returned by the API."""

    id: int
    title: str
    text: str
    chunk_count: int
    created_at: str


class ChunkOut(BaseModel):
    """One chunk of a document."""

    id: int
    document_id: int
    chunk_index: int
    text: str


class QueryRequest(BaseModel):
    """Body for POST /api/query."""

    question: str = Field(..., min_length=1, examples=["How many paid leaves do employees get?"])
    top_k: int = Field(default=3, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


class SourceOut(BaseModel):
    """One retrieved chunk, shown as a citation for the answer."""

    document_title: str
    chunk_id: int
    score: float
    text: str


class QueryResponse(BaseModel):
    """Answer plus the sources it was composed from."""

    question: str
    answer: str
    sources: list[SourceOut]


# ---------- TF-IDF retrieval (pure Python) ----------

# Very common words carry no meaning for search, so we drop them.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did",
    "how", "what", "when", "where", "why", "who", "which", "many",
    "much", "of", "to", "in", "on", "for", "and", "or", "with",
    "per", "i", "we", "you", "it", "this", "that", "can", "get",
}


def tokenize(text):
    """Lowercase the text and split it into words (letters/numbers)."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in STOPWORDS]


def tfidf_vector(counter, idf):
    """Turn word counts into a TF-IDF vector (dict word -> weight).

    TF  = how often the word appears in this text (log-scaled).
    IDF = rare words across all chunks get a higher weight.
    """
    return {
        word: (1 + math.log(count)) * idf.get(word, 0.0)
        for word, count in counter.items()
    }


def cosine_similarity(vec_a, vec_b):
    """Cosine similarity between two sparse vectors (0 = unrelated)."""
    dot = sum(weight * vec_b.get(word, 0.0) for word, weight in vec_a.items())
    norm_a = math.sqrt(sum(w * w for w in vec_a.values()))
    norm_b = math.sqrt(sum(w * w for w in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve(question, top_k):
    """Score every stored chunk against the question, return the best."""
    chunks = database.get_all_chunks()
    if not chunks:
        return []

    chunk_counters = [Counter(tokenize(c["text"])) for c in chunks]

    # Document frequency: in how many chunks does each word appear?
    doc_freq = Counter()
    for counter in chunk_counters:
        for word in counter:
            doc_freq[word] += 1

    total = len(chunks)
    idf = {
        word: math.log((total + 1) / (freq + 1)) + 1
        for word, freq in doc_freq.items()
    }

    question_vec = tfidf_vector(Counter(tokenize(question)), idf)

    scored = []
    for chunk, counter in zip(chunks, chunk_counters):
        score = cosine_similarity(question_vec, tfidf_vector(counter, idf))
        if score > 0:
            scored.append({
                "document_title": chunk["document_title"],
                "chunk_id": chunk["chunk_id"],
                "score": round(score, 4),
                "text": chunk["text"],
            })

    scored.sort(key=lambda s: s["score"], reverse=True)
    return scored[:top_k]


# ---------- Endpoints ----------

@app.get("/health")
def health():
    """Simple health check."""
    return {"status": "ok", "service": "enterprise-rag"}


@app.post("/api/documents", response_model=DocumentOut, status_code=201)
def create_document(payload: DocumentCreate):
    """Add a document. It is chunked and stored in SQLite."""
    return database.create_document(payload.title, payload.text)


@app.get("/api/documents", response_model=list[DocumentOut])
def list_documents():
    """List all documents with their chunk counts."""
    return database.list_documents()


@app.get("/api/documents/{document_id}/chunks", response_model=list[ChunkOut])
def get_chunks(document_id: int):
    """List the chunks of one document (404 if it does not exist)."""
    if database.get_document(document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return database.list_chunks(document_id)


@app.post("/api/query", response_model=QueryResponse)
def query(payload: QueryRequest):
    """Ask a question. Returns an answer composed from the top chunk."""
    sources = retrieve(payload.question, payload.top_k)
    if sources:
        best = sources[0]
        answer = f"Based on '{best['document_title']}': {best['text']}"
    else:
        answer = "I could not find relevant information in the documents."
    return {"question": payload.question, "answer": answer, "sources": sources}


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: int):
    """Delete a document and all its chunks (404 if missing)."""
    if not database.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted", "id": document_id}
