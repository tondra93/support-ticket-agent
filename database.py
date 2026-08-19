"""
SQLite persistence for support ticket agent results.

This module stores every ticket, classification, draft, and final decision
in a local SQLite database. It uses only the Python standard library, so
it works with zero configuration and no external credentials.
"""

import os
import sqlite3
import json
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

logger = logging.getLogger("ticket_agent.database")

DB_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(DB_DIR, exist_ok=True)
DB_PATH = os.path.join(DB_DIR, "agent.db")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    customer_email TEXT NOT NULL,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS classifications (
    ticket_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    priority TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    confidence REAL NOT NULL,
    summary TEXT NOT NULL,
    FOREIGN KEY (ticket_id) REFERENCES tickets(ticket_id)
);

CREATE TABLE IF NOT EXISTS drafts (
    ticket_id TEXT PRIMARY KEY,
    subject TEXT,
    body TEXT,
    confidence REAL,
    citations_json TEXT,
    FOREIGN KEY (ticket_id) REFERENCES tickets(ticket_id)
);

CREATE TABLE IF NOT EXISTS decisions (
    ticket_id TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    reason TEXT NOT NULL,
    processing_time_ms REAL NOT NULL,
    mode TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (ticket_id) REFERENCES tickets(ticket_id)
);
"""


def init_db():
    """Initialize the SQLite schema. Safe to call multiple times."""
    with _connect() as conn:
        conn.executescript(SCHEMA)
    logger.info(f"database initialized at {DB_PATH}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_result(result: Dict):
    """
    Persist one ticket result to the database.

    `result` is the dict returned by `agent.run_ticket`.
    """
    ticket_id = result["ticket_id"]
    classification = result["classification"]
    draft = result["draft"]
    decision = result["decision"]

    # Reconstruct ticket fields from the result shape; callers that need
    # the original subject/body should pass them inside the result dict.
    customer_email = result.get("customer_email", "")
    subject = result.get("subject", "")
    body = result.get("body", "")

    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO tickets VALUES (?, ?, ?, ?, ?)",
            (ticket_id, customer_email, subject, body, _now()),
        )
        conn.execute(
            "INSERT OR REPLACE INTO classifications VALUES (?, ?, ?, ?, ?, ?)",
            (
                ticket_id,
                classification.category.value,
                classification.priority.value,
                classification.sentiment.value,
                classification.confidence,
                classification.summary,
            ),
        )
        conn.execute(
            "INSERT OR REPLACE INTO drafts VALUES (?, ?, ?, ?, ?)",
            (
                ticket_id,
                draft.subject if draft else None,
                draft.body if draft else None,
                draft.confidence if draft else None,
                json.dumps(draft.citations) if draft else "[]",
            ),
        )
        conn.execute(
            "INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?, ?, ?)",
            (
                ticket_id,
                decision.action,
                decision.reason,
                result["processing_time_ms"],
                result["mode"],
                _now(),
            ),
        )
    logger.info(f"database saved result for {ticket_id}")


def get_summary_stats() -> Dict:
    """Return aggregate stats for all processed tickets."""
    with _connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
        escalated = conn.execute(
            "SELECT COUNT(*) FROM decisions WHERE action = ?", ("escalate",)
        ).fetchone()[0]
        auto_resolved = total - escalated
        avg_conf = conn.execute(
            "SELECT AVG(confidence) FROM classifications"
        ).fetchone()[0]
        avg_time = conn.execute(
            "SELECT AVG(processing_time_ms) FROM decisions"
        ).fetchone()[0]
    return {
        "total": total,
        "auto_resolved": auto_resolved,
        "escalated": escalated,
        "avg_classification_confidence": avg_conf or 0.0,
        "avg_processing_time_ms": avg_time or 0.0,
    }


def get_results(limit: int = 100, offset: int = 0) -> List[Dict]:
    """Return a page of joined ticket results."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT
                t.ticket_id,
                t.customer_email,
                t.subject,
                t.body,
                c.category,
                c.priority,
                c.sentiment,
                c.confidence,
                c.summary,
                d.subject AS draft_subject,
                d.body AS draft_body,
                d.confidence AS draft_confidence,
                d.citations_json,
                dc.action,
                dc.reason,
                dc.processing_time_ms,
                dc.mode
            FROM decisions dc
            JOIN tickets t ON dc.ticket_id = t.ticket_id
            JOIN classifications c ON dc.ticket_id = c.ticket_id
            LEFT JOIN drafts d ON dc.ticket_id = d.ticket_id
            ORDER BY dc.created_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
    return [dict(row) for row in rows]


def reset_db():
    """Drop and recreate the database. Useful for tests."""
    with _connect() as conn:
        conn.executescript("""
            DROP TABLE IF EXISTS decisions;
            DROP TABLE IF EXISTS drafts;
            DROP TABLE IF EXISTS classifications;
            DROP TABLE IF EXISTS tickets;
        """)
    init_db()
