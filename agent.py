"""
LangGraph workflow for support ticket triage.

Graph shape:

    classify -> gather_context -> draft_response -> route --+-- escalate --> END
                                                              +-- respond ---> END

Each node is a pure function over the shared `AgentState`, which makes the
graph easy to unit test node-by-node without needing to run the whole thing
end-to-end (see tests/test_agent.py).
"""

import time
import logging
from typing import TypedDict, List, Optional, Dict, Any

from langgraph.graph import StateGraph, END

import llm_client
import tools
from schemas import TicketClassification, DraftResponse, AgentDecision

logger = logging.getLogger("ticket_agent.graph")

# Tickets with these categories always go to a human, regardless of confidence.
ALWAYS_ESCALATE_CATEGORIES = {"refund"}

# Below this confidence, the agent doesn't trust its own draft enough to auto-send.
CONFIDENCE_ESCALATION_THRESHOLD = 0.6


class AgentState(TypedDict):
    ticket_id: str
    subject: str
    body: str
    customer_email: str
    classification: Optional[TicketClassification]
    context: List[Dict[str, Any]]
    draft: Optional[DraftResponse]
    decision: Optional[AgentDecision]
    customer_record: Optional[Dict]


def classify_ticket(state: AgentState) -> AgentState:
    classification = llm_client.classify(state["subject"], state["body"])
    return {**state, "classification": classification}


def gather_context(state: AgentState) -> AgentState:
    classification = state["classification"]
    query = f"{state['subject']} {state['body']}"
    articles = tools.search_knowledge_base(classification.category.value, query=query)
    customer_record = tools.lookup_customer(state["customer_email"])
    return {**state, "context": articles, "customer_record": customer_record}


def draft_response_node(state: AgentState) -> AgentState:
    draft = llm_client.draft(
        state["subject"], state["body"], state["classification"], state["context"]
    )
    return {**state, "draft": draft}


def route(state: AgentState) -> str:
    """Conditional edge: decide whether to auto-respond or escalate to a human."""
    classification = state["classification"]
    draft = state["draft"]

    if classification.category.value in ALWAYS_ESCALATE_CATEGORIES:
        return "escalate"
    if classification.sentiment.value == "angry":
        return "escalate"
    if classification.priority.value == "urgent":
        return "escalate"
    if draft.confidence < CONFIDENCE_ESCALATION_THRESHOLD:
        return "escalate"
    return "respond"


def escalate_node(state: AgentState) -> AgentState:
    classification = state["classification"]
    draft = state["draft"]
    reasons = []
    if classification.category.value in ALWAYS_ESCALATE_CATEGORIES:
        reasons.append(f"category={classification.category.value} always escalates")
    if classification.sentiment.value == "angry":
        reasons.append("angry sentiment detected")
    if classification.priority.value == "urgent":
        reasons.append("urgent priority")
    if draft.confidence < CONFIDENCE_ESCALATION_THRESHOLD:
        reasons.append(f"low draft confidence ({draft.confidence:.2f})")

    reason = "; ".join(reasons) if reasons else "escalation policy triggered"
    tools.assign_to_human(state["ticket_id"], reason)
    decision = AgentDecision(action="escalate", reason=reason)
    return {**state, "decision": decision}


def respond_node(state: AgentState) -> AgentState:
    draft = state["draft"]
    tools.send_email(state["customer_email"], draft.subject, draft.body)
    decision = AgentDecision(action="auto_respond", reason="high-confidence, low-risk ticket")
    return {**state, "decision": decision}


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify", classify_ticket)
    graph.add_node("gather_context", gather_context)
    graph.add_node("draft_response", draft_response_node)
    graph.add_node("escalate", escalate_node)
    graph.add_node("respond", respond_node)

    graph.set_entry_point("classify")
    graph.add_edge("classify", "gather_context")
    graph.add_edge("gather_context", "draft_response")
    graph.add_conditional_edges(
        "draft_response", route, {"escalate": "escalate", "respond": "respond"}
    )
    graph.add_edge("escalate", END)
    graph.add_edge("respond", END)

    return graph.compile()


def run_ticket(ticket: Dict, compiled_graph) -> Dict:
    """Run one ticket through the graph and return a result dict + timing."""
    start = time.perf_counter()
    initial_state: AgentState = {
        "ticket_id": ticket["ticket_id"],
        "subject": ticket["subject"],
        "body": ticket["body"],
        "customer_email": ticket["customer_email"],
        "classification": None,
        "context": [],
        "draft": None,
        "decision": None,
        "customer_record": None,
    }
    final_state = compiled_graph.invoke(initial_state)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return {
        "ticket_id": ticket["ticket_id"],
        "customer_email": ticket["customer_email"],
        "subject": ticket["subject"],
        "body": ticket["body"],
        "classification": final_state["classification"],
        "draft": final_state["draft"],
        "decision": final_state["decision"],
        "processing_time_ms": round(elapsed_ms, 2),
        "mode": llm_client.mode(),
    }
