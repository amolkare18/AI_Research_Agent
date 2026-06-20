"""
db.py
Handles all database interaction with Postgres (Supabase).
Only two tables are persisted: sessions and reports.
Sub-questions / evidence / critic flags are NOT stored here —
they live only in LangGraph's in-memory state during a run.
"""

import os
from dotenv import load_dotenv
from psycopg import connect
from psycopg.rows import dict_row

load_dotenv(override=True)

DATABASE_URL = os.getenv("DATABASE_URL")  # Supabase connection string


def get_connection():
    """Create a new DB connection. Call close() on it when done."""
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL not set. Add it to your .env or deployment secrets.")
    return connect(DATABASE_URL, row_factory=dict_row)


def init_db():
    """Create tables if they don't exist. Safe to call every app startup."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id SERIAL PRIMARY KEY,
            topic TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'in_progress',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            id SERIAL PRIMARY KEY,
            session_id INTEGER NOT NULL REFERENCES sessions(id),
            final_markdown TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    cur.close()
    conn.close()


# ---------- Session helpers ----------

def create_session(topic: str) -> int:
    """Insert a new session row, return its id."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO sessions (topic, status) VALUES (%s, %s) RETURNING id;",
        (topic, "in_progress"),
    )
    session_id = cur.fetchone()["id"]
    conn.commit()
    cur.close()
    conn.close()
    return session_id


def update_session_status(session_id: int, status: str):
    """status: 'in_progress' | 'completed' | 'failed'"""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE sessions SET status = %s WHERE id = %s;", (status, session_id))
    conn.commit()
    cur.close()
    conn.close()


def get_all_sessions():
    """Used by the Streamlit 'history' view."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM sessions ORDER BY created_at DESC;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows


# ---------- Report helpers ----------

def save_report(session_id: int, final_markdown: str) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO reports (session_id, final_markdown) VALUES (%s, %s) RETURNING id;",
        (session_id, final_markdown),
    )
    report_id = cur.fetchone()["id"]
    conn.commit()
    cur.close()
    conn.close()
    return report_id


def get_report_by_session(session_id: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM reports WHERE session_id = %s ORDER BY created_at DESC LIMIT 1;", (session_id,))
    row = cur.fetchone()
    cur.close()
    conn.close()
    return row
