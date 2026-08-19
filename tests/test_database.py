import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import database
from schemas import TicketClassification, DraftResponse, AgentDecision, Category, Priority, Sentiment


def _sample_result(ticket_id: str = "T-DB-1"):
    return {
        "ticket_id": ticket_id,
        "customer_email": "test@example.com",
        "subject": "Test subject",
        "body": "Test body",
        "classification": TicketClassification(
            category=Category.TECHNICAL,
            priority=Priority.HIGH,
            sentiment=Sentiment.NEUTRAL,
            confidence=0.85,
            summary="test summary",
        ),
        "draft": DraftResponse(
            subject="Re: test",
            body="please restart",
            confidence=0.8,
            citations=["KB-201"],
        ),
        "decision": AgentDecision(action="auto_respond", reason="high confidence"),
        "processing_time_ms": 12.34,
        "mode": "fallback",
    }


def test_database_init_and_save():
    database.reset_db()
    result = _sample_result()
    database.save_result(result)

    stats = database.get_summary_stats()
    assert stats["total"] == 1
    assert stats["auto_resolved"] == 1
    assert stats["escalated"] == 0
    assert stats["avg_classification_confidence"] == 0.85


def test_database_paginates_results():
    database.reset_db()
    database.save_result(_sample_result("T-DB-1"))
    database.save_result(_sample_result("T-DB-2"))

    results = database.get_results(limit=10, offset=0)
    assert len(results) == 2
    assert all(r["ticket_id"].startswith("T-DB-") for r in results)
