"""
FastAPI service for the support ticket triage agent.

Exposes the agent as a production-friendly HTTP API:
- GET  /health        - service status and active LLM mode
- GET  /stats         - aggregate stats from SQLite
- POST /process-ticket - run one ticket through the agent graph

Usage:
    python api.py
    uvicorn api:app --reload
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from logging_config import setup_logging
from agent import build_graph, run_ticket
import llm_client
import database

logger = logging.getLogger("ticket_agent.api")

# Shared compiled graph, built once at startup.
_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _graph
    setup_logging()
    database.init_db()
    _graph = build_graph()
    logger.info(
        f"API startup complete (mode={llm_client.mode()}, graph loaded)"
    )
    yield
    logger.info("API shutdown")


app = FastAPI(
    title="Support Ticket Triage API",
    description="LangGraph-powered support ticket classification, drafting, and routing",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request/response schemas -------------------------------------------------

class TicketRequest(BaseModel):
    ticket_id: str = Field(description="Unique ticket identifier")
    customer_email: str = Field(description="Customer email address")
    subject: str = Field(description="Ticket subject line")
    body: str = Field(description="Ticket body text")


class ClassificationResponse(BaseModel):
    category: str
    priority: str
    sentiment: str
    confidence: float
    summary: str


class DraftResponseOut(BaseModel):
    subject: str
    body: str
    confidence: float
    citations: list[str]


class DecisionResponse(BaseModel):
    action: str
    reason: str


class TicketResultResponse(BaseModel):
    ticket_id: str
    classification: ClassificationResponse
    draft: Optional[DraftResponseOut]
    decision: DecisionResponse
    processing_time_ms: float
    mode: str


class HealthResponse(BaseModel):
    status: str
    mode: str


class StatsResponse(BaseModel):
    total: int
    auto_resolved: int
    escalated: int
    avg_classification_confidence: float
    avg_processing_time_ms: float


# --- Endpoints ----------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", mode=llm_client.mode())


@app.get("/stats", response_model=StatsResponse)
def stats():
    return StatsResponse(**database.get_summary_stats())


@app.post("/process-ticket", response_model=TicketResultResponse)
def process_ticket(payload: TicketRequest):
    ticket = payload.model_dump()
    try:
        result = run_ticket(ticket, _graph)
        database.save_result(result)
    except Exception as exc:
        logger.exception("Failed to process ticket")
        raise HTTPException(status_code=500, detail=str(exc))

    return TicketResultResponse(
        ticket_id=result["ticket_id"],
        classification=ClassificationResponse(
            **result["classification"].model_dump()
        ),
        draft=DraftResponseOut(**result["draft"].model_dump())
        if result["draft"]
        else None,
        decision=DecisionResponse(**result["decision"].model_dump()),
        processing_time_ms=result["processing_time_ms"],
        mode=result["mode"],
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
