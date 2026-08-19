"""
Structured output schemas for the support ticket agent.

Using Pydantic models here does two things:
1. Forces the LLM to return structured, validated JSON instead of free text
   (via LangChain's `with_structured_output`).
2. Gives us a typed contract between agent nodes, so downstream code never
   has to guess at dict keys or handle malformed LLM output.
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class Category(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    REFUND = "refund"
    FEATURE_REQUEST = "feature_request"
    SPAM = "spam"
    OTHER = "other"


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    ANGRY = "angry"


class TicketClassification(BaseModel):
    """Output of the classification node."""
    category: Category = Field(description="Primary category of the ticket")
    priority: Priority = Field(description="Urgency level")
    sentiment: Sentiment = Field(description="Customer's emotional tone")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Model's confidence in this classification (0-1)"
    )
    summary: str = Field(description="One-sentence summary of the issue")


class DraftResponse(BaseModel):
    """Output of the drafting node."""
    subject: str = Field(description="Reply email subject line")
    body: str = Field(description="Drafted reply to the customer")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Model's confidence that this response resolves the issue"
    )
    citations: List[str] = Field(
        default_factory=list,
        description="Knowledge base article IDs used to ground the response"
    )


class AgentDecision(BaseModel):
    """Final routing decision for a processed ticket."""
    action: str = Field(description="'auto_respond' or 'escalate'")
    reason: str = Field(description="Why this routing decision was made")


class TicketResult(BaseModel):
    """Final record written to the results log for one ticket."""
    ticket_id: str
    classification: TicketClassification
    draft: Optional[DraftResponse] = None
    decision: AgentDecision
    processing_time_ms: float
    mode: str  # "llm" or "fallback"
