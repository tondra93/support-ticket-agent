"""
LLM client for the ticket agent.

Design note: this class picks a provider at import time, in priority order,
and everything downstream (agent.py, tests) is written against the same
three functions (classify / draft / mode) regardless of which provider is
active. This is the point of going through LangChain's chat model interface
instead of calling each vendor's SDK directly -- swapping providers is a
config change, not a rewrite.

Provider priority:
1. "anthropic" -- if ANTHROPIC_API_KEY is set, uses Claude via langchain-anthropic.
2. "gemini"    -- else if GOOGLE_API_KEY is set, uses Gemini via langchain-google-genai
                  (Gemini has a genuinely free tier, useful for running this
                  project at zero cost).
3. "fallback"  -- else, simple keyword heuristics produce the same schema
                  shapes, deliberately marked with lower confidence than
                  either LLM path.

This means the project is runnable and demoable with zero setup, while the
real code paths (the ones you'd actually ship) are fully implemented and
used whenever a key is available. This graceful-degradation pattern is also
just good practice for production automations: the agent should never
hard-crash just because one upstream provider is unavailable.
"""

import os
import logging
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from schemas import TicketClassification, DraftResponse, Category, Priority, Sentiment

logger = logging.getLogger("ticket_agent.llm")

if os.environ.get("ANTHROPIC_API_KEY"):
    PROVIDER = "anthropic"
elif os.environ.get("GOOGLE_API_KEY"):
    PROVIDER = "gemini"
else:
    PROVIDER = "fallback"

USE_LLM = PROVIDER != "fallback"

# Circuit-breaker flag: flipped to False after repeated LLM failures so the
# agent automatically falls back to heuristics for the rest of the session.
_llm_available = True

# Always defined so tests can monkeypatch them even in fallback mode.
_classifier = None
_drafter = None

if PROVIDER == "anthropic":
    from langchain_anthropic import ChatAnthropic

    _model = ChatAnthropic(model="claude-sonnet-4-5", temperature=0)
    _classifier = _model.with_structured_output(TicketClassification)
    _drafter = _model.with_structured_output(DraftResponse)

elif PROVIDER == "gemini":
    from langchain_google_genai import ChatGoogleGenerativeAI

    _model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    _classifier = _model.with_structured_output(TicketClassification)
    _drafter = _model.with_structured_output(DraftResponse)


# --- Fallback heuristics ---------------------------------------------------

_CATEGORY_KEYWORDS = {
    # More specific categories are checked first so broad billing keywords
    # (e.g., "charge") do not shadow refund requests.
    Category.REFUND: ["refund", "money back", "reimburse"],
    Category.BILLING: ["charge", "invoice", "billing", "payment", "subscription"],
    Category.TECHNICAL: ["crash", "bug", "error", "not working", "broken", "sync"],
    Category.ACCOUNT: ["password", "login", "account", "locked out", "delete my account"],
    Category.FEATURE_REQUEST: ["feature", "would be great if", "suggestion", "please add"],
    Category.SPAM: ["unsubscribe me now!!!", "http://bit.ly", "click here to win"],
}

_ANGRY_WORDS = ["unacceptable", "furious", "ridiculous", "lawsuit", "worst", "scam", "disgusted"]
_URGENT_WORDS = ["urgent", "immediately", "asap", "right now", "emergency"]


def _fallback_classify(subject: str, body: str) -> TicketClassification:
    text = f"{subject} {body}".lower()

    category = Category.OTHER
    for cat, keywords in _CATEGORY_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            category = cat
            break

    sentiment = Sentiment.NEUTRAL
    if any(w in text for w in _ANGRY_WORDS):
        sentiment = Sentiment.ANGRY
    elif any(w in text for w in ["thank", "great", "appreciate", "love"]):
        sentiment = Sentiment.POSITIVE

    priority = Priority.MEDIUM
    if any(w in text for w in _URGENT_WORDS):
        priority = Priority.URGENT
    elif sentiment == Sentiment.ANGRY:
        priority = Priority.HIGH
    if category == Category.SPAM:
        priority = Priority.LOW

    return TicketClassification(
        category=category,
        priority=priority,
        sentiment=sentiment,
        confidence=0.62,  # heuristics are deliberately marked lower-confidence than the LLM path
        summary=f"{category.value} ticket, sentiment={sentiment.value}",
    )


def _fallback_draft(classification: TicketClassification, context: list) -> DraftResponse:
    if context:
        body = (
            f"Thanks for reaching out. Based on our documentation ({context[0]['title']}), "
            f"here's what I'd suggest: {context[0]['text']} "
            "Let us know if this resolves the issue or if you'd like a human agent to follow up."
        )
        citations = [a["id"] for a in context]
        # A relevant KB article was found -- the heuristic path is reasonably
        # confident it can ground a real answer, so it's eligible for auto-response.
        confidence = 0.78
    else:
        body = (
            "Thanks for reaching out. We've logged your request and a team member "
            "will follow up shortly with more details."
        )
        citations = []
        # No grounding material found -- don't let a heuristic guess go out
        # to the customer unsupervised, route to a human instead.
        confidence = 0.45

    return DraftResponse(
        subject=f"Re: your {classification.category.value} request",
        body=body,
        confidence=confidence,
        citations=citations,
    )


# --- Retry-wrapped LLM invocations ---------------------------------------

# Retry on any exception (provider-specific errors, network timeouts,
# validation errors from malformed structured output) and fall back to
# heuristics if all retries are exhausted.
_retry_config = {
    "stop": stop_after_attempt(3),
    "wait": wait_exponential(multiplier=1, min=1, max=10),
    "retry": retry_if_exception_type(Exception),
    "before_sleep": before_sleep_log(logger, logging.WARNING),
}


@retry(**_retry_config)
def _classifier_invoke(prompt: str) -> TicketClassification:
    return _classifier.invoke(prompt)


@retry(**_retry_config)
def _drafter_invoke(prompt: str) -> DraftResponse:
    return _drafter.invoke(prompt)


# --- Public interface --------------------------------------------------


def classify(subject: str, body: str) -> TicketClassification:
    global _llm_available
    if USE_LLM and _llm_available:
        prompt = (
            "Classify this customer support ticket.\n\n"
            f"Subject: {subject}\nBody: {body}"
        )
        try:
            result = _classifier_invoke(prompt)
            logger.info(f"llm classify -> category={result.category} confidence={result.confidence}")
            return result
        except Exception as exc:
            logger.error(f"LLM classifier failed after retries; falling back to heuristics: {exc}")
            _llm_available = False
            return _fallback_classify(subject, body)
    return _fallback_classify(subject, body)


def draft(subject: str, body: str, classification: TicketClassification, context: list) -> DraftResponse:
    global _llm_available
    if USE_LLM and _llm_available:
        context_text = "\n".join(f"- [{a['id']}] {a['title']}: {a['text']}" for a in context) or "No KB articles found."
        prompt = (
            "Draft a helpful, concise reply to this customer support ticket.\n\n"
            f"Subject: {subject}\nBody: {body}\n\n"
            f"Classification: category={classification.category}, priority={classification.priority}, "
            f"sentiment={classification.sentiment}\n\n"
            f"Relevant knowledge base articles:\n{context_text}\n\n"
            "Ground your reply in the KB articles where relevant and cite their IDs."
        )
        try:
            result = _drafter_invoke(prompt)
            logger.info(f"llm draft -> confidence={result.confidence} citations={result.citations}")
            return result
        except Exception as exc:
            logger.error(f"LLM drafter failed after retries; falling back to heuristics: {exc}")
            _llm_available = False
            return _fallback_draft(classification, context)
    return _fallback_draft(classification, context)


def mode() -> str:
    return PROVIDER
