"""SQLite database layer for the Enterprise RAG backend.

Only the Python standard library is used here (sqlite3, os).
The database file path comes from the APP_DB_PATH environment
variable, or defaults to app.db inside this backend folder.
"""

import os
import sqlite3

# Default DB file lives next to this file, so the app works
# no matter which folder you start uvicorn from.
_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))


def get_db_path():
    """Return the database file path (env var wins over default)."""
    return os.environ.get("APP_DB_PATH", os.path.join(_BACKEND_DIR, "app.db"))


def get_connection():
    """Open a new SQLite connection that returns rows as dict-like objects."""
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def chunk_text(text, size=500, overlap=80):
    """Split text into chunks of about `size` characters.

    Words are packed into a chunk until it reaches the size limit.
    The next chunk repeats the last ~`overlap` characters worth of
    words, so a sentence cut in the middle still keeps its context
    in at least one chunk. This overlap is standard in RAG systems.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        # Grow the chunk word by word until it is about `size` chars.
        end = start
        length = 0
        while end < len(words) and length + len(words[end]) + 1 <= size:
            length += len(words[end]) + 1
            end += 1
        if end == start:  # one very long word: take it alone
            end = start + 1
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        # Move back a few words so the next chunk overlaps this one.
        back = end
        overlap_len = 0
        while back > start + 1 and overlap_len < overlap:
            back -= 1
            overlap_len += len(words[back]) + 1
        start = back
    return chunks


# Three sample enterprise documents, seeded on first startup so the
# query endpoint works immediately without uploading anything.
SEED_DOCUMENTS = [
    (
        "HR Policy",
        "Employees get 24 paid leaves per year, plus 10 public holidays. "
        "Work from home is allowed 2 days per week for confirmed employees, "
        "and fully remote work needs manager approval. The notice period is "
        "60 days for confirmed employees and 30 days during probation. "
        "Sick leave needs a medical certificate if it is longer than 3 days. "
        "Maternity leave is 26 weeks and paternity leave is 2 weeks. "
        "Performance reviews happen twice a year, in April and October, and "
        "salary revisions are linked to the April review cycle. Employees "
        "can claim a learning budget of 30000 rupees per year for courses, "
        "books and conference tickets after manager approval.",
    ),
    (
        "Engineering Guide",
        "Deployments happen through Docker and Kubernetes on AWS. Every "
        "service exposes a FastAPI REST API with health check endpoints, and "
        "all services write structured JSON logs. Code review needs two "
        "approvals before merge, and the CI pipeline must pass unit tests, "
        "linting and a security scan. Secrets are stored in AWS Secrets "
        "Manager and are never committed to git. Database migrations run "
        "automatically during deployment, and every release can be rolled "
        "back with one command. On-call engineers rotate weekly and must "
        "acknowledge a production alert within 15 minutes.",
    ),
    (
        "Product FAQ",
        "The platform supports document upload, vector search and chat "
        "answers with citations, so every answer shows which document it "
        "came from. Pricing starts at 4999 rupees per month for the starter "
        "plan, which includes 10000 documents and 5 team members. The "
        "enterprise plan adds single sign-on, audit logs and a dedicated "
        "support manager. Supported file formats are PDF, DOCX, TXT and "
        "Markdown. Data is encrypted in transit and at rest, and customers "
        "can delete all their documents at any time from the settings page.",
    ),
]


def init_db():
    """Create tables if needed, and seed sample documents once."""
    conn = get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL
                    REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        conn.commit()

        count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        if count == 0:
            for title, text in SEED_DOCUMENTS:
                _insert_document(conn, title, text)
            conn.commit()
    finally:
        conn.close()


def _insert_document(conn, title, text):
    """Insert one document plus its chunks. Returns the document id."""
    cursor = conn.execute(
        "INSERT INTO documents (title, text) VALUES (?, ?)", (title, text)
    )
    document_id = cursor.lastrowid
    for index, chunk in enumerate(chunk_text(text)):
        conn.execute(
            "INSERT INTO chunks (document_id, chunk_index, text) VALUES (?, ?, ?)",
            (document_id, index, chunk),
        )
    return document_id


def create_document(title, text):
    """Store a new document (chunked) and return it as a dict."""
    conn = get_connection()
    try:
        document_id = _insert_document(conn, title, text)
        conn.commit()
        return get_document(document_id, conn=conn)
    finally:
        conn.close()


def get_document(document_id, conn=None):
    """Return one document with its chunk count, or None if missing."""
    own_conn = conn is None
    conn = conn or get_connection()
    try:
        row = conn.execute(
            """
            SELECT d.id, d.title, d.text, d.created_at,
                   COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            WHERE d.id = ?
            GROUP BY d.id
            """,
            (document_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        if own_conn:
            conn.close()


def list_documents():
    """Return all documents, each with its chunk count."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT d.id, d.title, d.text, d.created_at,
                   COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.id
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def list_chunks(document_id):
    """Return the chunks of one document, in order."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, document_id, chunk_index, text
            FROM chunks
            WHERE document_id = ?
            ORDER BY chunk_index
            """,
            (document_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_all_chunks():
    """Return every chunk with its document title (used for search)."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT c.id AS chunk_id, c.text, d.title AS document_title
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.id
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def delete_document(document_id):
    """Delete a document and its chunks. True if it existed."""
    conn = get_connection()
    try:
        # Delete chunks first so it works even without cascade.
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        cursor = conn.execute(
            "DELETE FROM documents WHERE id = ?", (document_id,)
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()
