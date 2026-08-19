import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient
import database
from api import app


def test_health_returns_ok_and_mode():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["mode"] in ("anthropic", "gemini", "fallback")


def test_process_ticket_returns_valid_result():
    database.reset_db()
    payload = {
        "ticket_id": "T-API-1",
        "customer_email": "test@example.com",
        "subject": "App crashes when I open it",
        "body": "The app crashes as soon as I open it after the latest update.",
    }
    with TestClient(app) as client:
        response = client.post("/process-ticket", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["ticket_id"] == "T-API-1"
    assert data["classification"]["category"] in (
        "billing", "technical", "account", "refund",
        "feature_request", "spam", "other",
    )
    assert data["decision"]["action"] in ("auto_respond", "escalate")
    assert data["processing_time_ms"] > 0
    assert data["mode"] in ("anthropic", "gemini", "fallback")


def test_stats_reflects_processed_ticket():
    database.reset_db()
    payload = {
        "ticket_id": "T-API-2",
        "customer_email": "test@example.com",
        "subject": "Billing question",
        "body": "When do you charge my card each month?",
    }
    with TestClient(app) as client:
        client.post("/process-ticket", json=payload)
        response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 1
    assert data["avg_processing_time_ms"] > 0
