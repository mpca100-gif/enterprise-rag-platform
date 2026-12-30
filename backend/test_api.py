"""Tests for the Enterprise RAG API.

Run from this backend folder:  python -m pytest test_api.py -q
A temporary database file is used, so tests never touch app.db.
"""

import os
import tempfile

# Point the app at a temp DB *before* importing main, so the real
# app.db is not used and seeding runs on a clean database.
_tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp.close()
os.environ["APP_DB_PATH"] = _tmp.name

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "enterprise-rag"}


def test_seeded_documents_exist():
    with TestClient(app) as client:
        response = client.get("/api/documents")
    assert response.status_code == 200
    documents = response.json()
    titles = [d["title"] for d in documents]
    assert "HR Policy" in titles
    assert "Engineering Guide" in titles
    assert "Product FAQ" in titles
    assert all(d["chunk_count"] >= 1 for d in documents)


def test_create_document_and_list_its_chunks():
    long_text = " ".join(
        f"Sentence number {i} explains the refund policy in detail."
        for i in range(40)
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/documents",
            json={"title": "Refund Policy", "text": long_text},
        )
        assert created.status_code == 201
        document = created.json()
        assert document["title"] == "Refund Policy"
        # Long text must be split into more than one chunk.
        assert document["chunk_count"] > 1

        chunks = client.get(f"/api/documents/{document['id']}/chunks")
        assert chunks.status_code == 200
        chunk_list = chunks.json()
        assert len(chunk_list) == document["chunk_count"]
        assert chunk_list[0]["chunk_index"] == 0
        assert "refund policy" in chunk_list[0]["text"]


def test_query_returns_relevant_source():
    with TestClient(app) as client:
        response = client.post(
            "/api/query",
            json={"question": "How many paid leaves do employees get?"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["question"] == "How many paid leaves do employees get?"
    assert data["sources"], "expected at least one source"
    assert data["sources"][0]["document_title"] == "HR Policy"
    assert "24 paid leaves" in data["sources"][0]["text"]
    assert data["sources"][0]["score"] > 0
    assert "24 paid leaves" in data["answer"]


def test_query_top_k_and_deployment_question():
    with TestClient(app) as client:
        response = client.post(
            "/api/query",
            json={
                "question": "How do deployments work with Docker and Kubernetes on AWS?",
                "top_k": 2,
            },
        )
    assert response.status_code == 200
    data = response.json()
    assert 1 <= len(data["sources"]) <= 2
    assert data["sources"][0]["document_title"] == "Engineering Guide"


def test_query_with_no_match():
    with TestClient(app) as client:
        response = client.post(
            "/api/query",
            json={"question": "zzqqxxyy nonexistenttopic"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["sources"] == []
    assert "could not find" in data["answer"]


def test_delete_document():
    with TestClient(app) as client:
        created = client.post(
            "/api/documents",
            json={"title": "Temporary Doc", "text": "This document will be deleted."},
        )
        document_id = created.json()["id"]

        deleted = client.delete(f"/api/documents/{document_id}")
        assert deleted.status_code == 200
        assert deleted.json() == {"status": "deleted", "id": document_id}

        # Chunks of a deleted document must be gone (404).
        assert client.get(f"/api/documents/{document_id}/chunks").status_code == 404
        # Deleting again must also be 404.
        assert client.delete(f"/api/documents/{document_id}").status_code == 404


def test_missing_document_returns_404():
    with TestClient(app) as client:
        assert client.get("/api/documents/999999/chunks").status_code == 404
        assert client.delete("/api/documents/999999").status_code == 404


def test_validation_rejects_empty_input():
    with TestClient(app) as client:
        assert client.post(
            "/api/documents", json={"title": "", "text": "hello"}
        ).status_code == 422
        assert client.post(
            "/api/documents", json={"title": "T", "text": "   "}
        ).status_code == 422
        assert client.post(
            "/api/query", json={"question": ""}
        ).status_code == 422
