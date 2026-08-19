"""
Mock "business system" tools the agent calls during a run.

In a real deployment these would hit an actual knowledge base API, CRM,
and email/ticketing system (Zendesk, Intercom, Salesforce, etc). They're
mocked here with small in-memory datasets so the whole project runs with
zero external dependencies or credentials -- but the function signatures
and return shapes are what you'd keep if you swapped in real APIs.

Email can be sent via SendGrid when SENDGRID_API_KEY and
SENDGRID_FROM_EMAIL are set; otherwise it falls back to a safe mock.
"""

import os
import logging
import time
import random
from typing import List, Dict

import vector_kb

logger = logging.getLogger("ticket_agent.tools")

SENDGRID_API_KEY = os.environ.get("SENDGRID_API_KEY")
SENDGRID_FROM_EMAIL = os.environ.get("SENDGRID_FROM_EMAIL")

# --- Mock CRM ------------------------------------------------------------

_CRM = {
    "vip@example.com": {"tier": "enterprise", "customer_since": "2021-03-01"},
    "angry.customer@example.com": {"tier": "pro", "customer_since": "2023-08-15"},
}


def search_knowledge_base(category: str, query: str = "", top_k: int = 2) -> List[Dict]:
    """
    Return the top-k KB articles for a category, ranked by TF-IDF similarity
    to the query when available. Falls back to the flat category listing if
    vector search is unavailable.
    """
    time.sleep(random.uniform(0.02, 0.08))  # simulate network latency
    try:
        articles = vector_kb.search(query=query, category=category, top_k=top_k)
    except Exception:
        logger.exception("Vector KB search failed; falling back to flat lookup")
        articles = vector_kb.get_articles(category)[:top_k]
    logger.info(f"tool=search_knowledge_base category={category} results={len(articles)}")
    return articles


def lookup_customer(email: str) -> Dict:
    """Look up a customer's CRM record. Returns a default record if unknown."""
    time.sleep(random.uniform(0.02, 0.06))
    record = _CRM.get(email, {"tier": "standard", "customer_since": "unknown"})
    logger.info(f"tool=lookup_customer email={email} tier={record['tier']}")
    return record


def _send_email_mock(to: str, subject: str, body: str) -> Dict:
    """Simulate sending the drafted reply to the customer."""
    time.sleep(random.uniform(0.02, 0.05))
    logger.info(f"tool=send_email to={to} subject={subject!r}")
    return {"status": "sent", "provider": "mock", "to": to, "subject": subject}


def _send_email_sendgrid(to: str, subject: str, body: str) -> Dict:
    """Send the drafted reply via SendGrid."""
    from sendgrid import SendGridAPIClient
    from sendgrid.helpers.mail import Mail

    message = Mail(
        from_email=SENDGRID_FROM_EMAIL,
        to_emails=to,
        subject=subject,
        plain_text_content=body,
    )
    sg = SendGridAPIClient(SENDGRID_API_KEY)
    response = sg.send(message)
    logger.info(
        f"tool=send_email provider=sendgrid to={to} subject={subject!r} "
        f"status_code={response.status_code}"
    )
    return {
        "status": "sent",
        "provider": "sendgrid",
        "to": to,
        "subject": subject,
        "sendgrid_status_code": response.status_code,
    }


def send_email(to: str, subject: str, body: str) -> Dict:
    """
    Send the drafted reply to the customer.

    Uses SendGrid if SENDGRID_API_KEY and SENDGRID_FROM_EMAIL are configured;
    otherwise falls back to a local mock so the agent can still run and test
    without external credentials.
    """
    if SENDGRID_API_KEY and SENDGRID_FROM_EMAIL:
        try:
            return _send_email_sendgrid(to, subject, body)
        except Exception:
            logger.exception("SendGrid send failed; falling back to mock")
            return _send_email_mock(to, subject, body)
    return _send_email_mock(to, subject, body)


def assign_to_human(ticket_id: str, reason: str) -> Dict:
    """Simulate escalating a ticket to a human agent queue."""
    time.sleep(random.uniform(0.02, 0.05))
    logger.info(f"tool=assign_to_human ticket_id={ticket_id} reason={reason!r}")
    return {"status": "escalated", "ticket_id": ticket_id, "reason": reason}
