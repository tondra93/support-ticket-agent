import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from pydantic import ValidationError

from schemas import TicketClassification, DraftResponse, Category, Priority, Sentiment
from llm_client import _fallback_classify, _fallback_draft
from agent import build_graph, run_ticket, route


# --- Schema validation ---------------------------------------------------

def test_classification_schema_accepts_valid_data():
    c = TicketClassification(
        category=Category.BILLING, priority=Priority.HIGH,
        sentiment=Sentiment.NEUTRAL, confidence=0.9, summary="test"
    )
    assert c.category == Category.BILLING


def test_classification_schema_rejects_out_of_range_confidence():
    with pytest.raises(ValidationError):
        TicketClassification(
            category=Category.BILLING, priority=Priority.HIGH,
            sentiment=Sentiment.NEUTRAL, confidence=1.5, summary="test"
        )


def test_classification_schema_rejects_invalid_category():
    with pytest.raises(ValidationError):
        TicketClassification(
            category="not_a_real_category", priority=Priority.HIGH,
            sentiment=Sentiment.NEUTRAL, confidence=0.5, summary="test"
        )


# --- Fallback heuristics ---------------------------------------------------

def test_fallback_classify_detects_billing():
    result = _fallback_classify("Double charge", "I was charged twice on my invoice")
    assert result.category == Category.BILLING


def test_fallback_classify_detects_angry_sentiment():
    result = _fallback_classify("UNACCEPTABLE", "This is ridiculous and unacceptable, I want a lawsuit")
    assert result.sentiment == Sentiment.ANGRY
    assert result.priority == Priority.HIGH


def test_fallback_classify_detects_spam():
    result = _fallback_classify("WIN A PRIZE", "click here to win http://bit.ly/scam")
    assert result.category == Category.SPAM
    assert result.priority == Priority.LOW


def test_fallback_draft_cites_kb_articles_when_context_present():
    classification = _fallback_classify("billing issue", "I was charged twice")
    context = [{"id": "KB-101", "title": "Billing cycles", "text": "info"}]
    draft = _fallback_draft(classification, context)
    assert "KB-101" in draft.citations


# --- Routing logic ---------------------------------------------------

def _state(category, sentiment, priority, draft_confidence):
    return {
        "classification": TicketClassification(
            category=category, priority=priority, sentiment=sentiment,
            confidence=0.8, summary="test"
        ),
        "draft": DraftResponse(subject="s", body="b", confidence=draft_confidence),
    }


def test_route_escalates_refund_category_always():
    state = _state(Category.REFUND, Sentiment.NEUTRAL, Priority.LOW, draft_confidence=0.95)
    assert route(state) == "escalate"


def test_route_escalates_angry_sentiment():
    state = _state(Category.TECHNICAL, Sentiment.ANGRY, Priority.LOW, draft_confidence=0.95)
    assert route(state) == "escalate"


def test_route_escalates_low_confidence_draft():
    state = _state(Category.TECHNICAL, Sentiment.NEUTRAL, Priority.LOW, draft_confidence=0.3)
    assert route(state) == "escalate"


def test_route_auto_responds_when_safe():
    state = _state(Category.TECHNICAL, Sentiment.NEUTRAL, Priority.MEDIUM, draft_confidence=0.9)
    assert route(state) == "respond"


# --- End-to-end graph run (fallback mode, no API key) ---------------------

def test_full_graph_run_produces_valid_result():
    graph = build_graph()
    ticket = {
        "ticket_id": "T-TEST",
        "customer_email": "test@example.com",
        "subject": "App crashes",
        "body": "The app crashes every time I open it",
    }
    result = run_ticket(ticket, graph)
    assert result["ticket_id"] == "T-TEST"
    assert result["classification"] is not None
    assert result["decision"].action in ("auto_respond", "escalate")
    assert result["processing_time_ms"] > 0


# --- LLM resilience ------------------------------------------------------

def test_agent_falls_back_to_heuristics_when_llm_raises(monkeypatch):
    import llm_client

    # Simulate a provider-side failure on every call.
    monkeypatch.setattr(llm_client, "USE_LLM", True)
    monkeypatch.setattr(llm_client, "_classifier", type("FailingClassifier", (), {
        "invoke": staticmethod(lambda _prompt: (_ for _ in ()).throw(RuntimeError("LLM API error")))
    })())

    graph = build_graph()
    ticket = {
        "ticket_id": "T-LLM-FAIL",
        "customer_email": "test@example.com",
        "subject": "App crashes",
        "body": "The app crashes every time I open it",
    }
    result = run_ticket(ticket, graph)
    assert result["ticket_id"] == "T-LLM-FAIL"
    assert result["classification"] is not None
    assert result["decision"].action in ("auto_respond", "escalate")


# --- Evaluation benchmark --------------------------------------------------

def test_eval_benchmark_routing_accuracy():
    import json
    import os
    import database

    eval_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "eval")
    with open(os.path.join(eval_dir, "labeled_tickets.json")) as f:
        tickets = json.load(f)

    graph = build_graph()
    database.reset_db()

    correct = 0
    for ticket in tickets:
        result = run_ticket(ticket, graph)
        database.save_result(result)
        if result["decision"].action == ticket["expected_action"]:
            correct += 1

    accuracy = correct / len(tickets)
    assert accuracy >= 0.70, f"routing accuracy {accuracy:.2%} below 70% threshold"
