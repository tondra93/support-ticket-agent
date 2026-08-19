import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tools import search_knowledge_base, lookup_customer, send_email, assign_to_human


def test_search_knowledge_base_returns_articles_for_known_category():
    results = search_knowledge_base("billing")
    assert len(results) > 0
    assert all("id" in a and "title" in a and "text" in a for a in results)


def test_search_knowledge_base_empty_for_unknown_category():
    results = search_knowledge_base("not_a_real_category")
    assert results == []


def test_search_knowledge_base_respects_top_k():
    results = search_knowledge_base("billing", top_k=1)
    assert len(results) == 1


def test_search_knowledge_base_ranks_by_query_relevance():
    # A crash-related query should surface KB-201 (crash article) before KB-202 (sync).
    results = search_knowledge_base(
        "technical",
        query="the app crashes when I try to log in",
        top_k=2,
    )
    assert len(results) == 2
    assert results[0]["id"] == "KB-201"


def test_lookup_customer_known_email():
    record = lookup_customer("vip@example.com")
    assert record["tier"] == "enterprise"


def test_lookup_customer_unknown_email_defaults_to_standard():
    record = lookup_customer("nobody@nowhere.com")
    assert record["tier"] == "standard"


def test_send_email_returns_sent_status():
    result = send_email("a@b.com", "Subject", "Body")
    assert result["status"] == "sent"
    assert result["to"] == "a@b.com"


def test_send_email_uses_mock_provider_without_sendgrid_config():
    result = send_email("a@b.com", "Subject", "Body")
    assert result["provider"] == "mock"


def test_assign_to_human_returns_escalated_status():
    result = assign_to_human("T-1", "test reason")
    assert result["status"] == "escalated"
    assert result["ticket_id"] == "T-1"
