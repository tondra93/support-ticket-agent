# Support Ticket Triage Agent

An agentic workflow, built with **LangGraph**, exposed over a **FastAPI**
service, that reads incoming customer support tickets, classifies them,
retrieves relevant knowledge-base articles, drafts a grounded reply, and
decides whether to send the reply or escalate the ticket to a human — with
structured outputs, tool-calling, vector-based retrieval, SQLite persistence,
real email delivery via SendGrid, and full logging at every step.

Includes a sample **n8n** workflow so the agent can be wired into a no-code
automation platform.

## Business problem

Support teams spend a large share of their time on tickets that are
repetitive and low-risk (password resets, known bugs, simple billing
questions) instead of the tickets that actually need a human — angry
customers, refund edge cases, and anything the system isn't confident
about. This agent automates the first category and routes the second to
a human, instead of trying to automate everything indiscriminately.

## Architecture

```
 ticket ──> classify ──> gather_context ──> draft_response ──> route ──┬──> escalate ──> END
                              │                                        │
                 vector KB search + CRM lookup                         └──> respond ───> END
                       (tool calls)                                    (send_email tool call)
```

- **classify** — LLM call constrained to a Pydantic schema (`TicketClassification`):
  category, priority, sentiment, confidence.
- **gather_context** — calls two tools: `search_knowledge_base()` and
  `lookup_customer()`. The KB search uses a local TF-IDF vector retriever
  to rank articles by relevance to the ticket text, so the draft is grounded
  in the most applicable documentation.
- **draft_response** — LLM call constrained to `DraftResponse`: subject,
  body, confidence, and citations back to the specific KB articles used.
- **route** — a conditional edge, not a model call. Escalates on:
  refund-category tickets, angry sentiment, urgent priority, or low draft
  confidence (< 0.6). Everything else auto-responds. This keeps the
  "when do we trust the AI" decision explicit and auditable rather than
  buried inside a prompt.
- **escalate / respond** — call `assign_to_human()` or `send_email()`
  respectively and record the decision and reason. Email delivery can use
  SendGrid when configured; otherwise it falls back to a safe mock.
- **persist** — every ticket, classification, draft, and decision is saved
  to a local SQLite database (`output/agent.db`) for auditability and
  downstream analytics.
- **serve** — a FastAPI app (`api.py`) exposes `/health`, `/stats`, and
  `/process-ticket` endpoints, plus CORS for integration with n8n, Make, or
  Zapier.

Every node operates on a shared, typed `AgentState`, so nodes can be unit
tested independently of the full graph (see `tests/test_agent.py`).

## Why structured outputs matter here

Both LLM calls use LangChain's `with_structured_output()` against Pydantic
models, so the model's response is tool-called into a validated schema
rather than parsed out of free text. Downstream code never has to guess
at a JSON shape or handle a malformed field — Pydantic rejects it before
it reaches the routing logic.

## Three run modes (no setup required to try it)

This project runs immediately with **zero credentials**, and picks a
provider automatically based on which API key is present:

| Priority | Mode | Trigger | Notes |
|---|---|---|---|
| 1 | `anthropic` | `ANTHROPIC_API_KEY` set | Claude via `langchain-anthropic`. Paid, small free trial credit on signup. |
| 2 | `gemini` | `GOOGLE_API_KEY` set (and no Anthropic key) | Gemini via `langchain-google-genai`. Has a genuinely free tier, no card required. |
| 3 | `fallback` | neither key set | Keyword heuristics in `llm_client.py`, deliberately marked with lower confidence than either LLM path. |

The graph, tools, routing logic, logging, and tests are identical across
all three — only the classify/draft step changes. Swapping providers is a
config change (which env var is set), not a code change, because every
provider goes through LangChain's `with_structured_output()` against the
same Pydantic schemas.

The LLM calls also include **3 retries with exponential backoff** and a
**circuit breaker**: if the LLM fails repeatedly, the agent flips to
heuristic fallback for the rest of the session instead of crashing. This
mirrors a real production concern: an automation should degrade gracefully
when an upstream AI provider is unavailable.

## Setup

```bash
pip install -r requirements.txt

# Optional: run with a real LLM instead of the fallback heuristics.
cp .env.example .env
# edit .env and add ONE of: ANTHROPIC_API_KEY or GOOGLE_API_KEY
export $(cat .env | xargs)
```

Get a free Gemini key (no credit card) at https://aistudio.google.com/apikey

## Usage

### CLI

```bash
python main.py
python main.py --tickets path/to/other_tickets.json
```

### API server

```bash
python api.py
# or with uvicorn directly:
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health` — service status and active LLM mode.
- `GET /stats` — aggregate stats from SQLite.
- `POST /process-ticket` — run a single ticket through the agent.

Example:

```bash
curl -X POST http://localhost:8000/process-ticket \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "T-12345",
    "customer_email": "customer@example.com",
    "subject": "How do I reset my password?",
    "body": "I forgot my password and the reset email never arrived."
  }'
```

### Real email delivery with SendGrid

To send actual emails instead of mocking them, set `SENDGRID_API_KEY` and
`SENDGRID_FROM_EMAIL` in your `.env`:

```bash
SENDGRID_API_KEY=SG.xxx
SENDGRID_FROM_EMAIL=support@yourdomain.com
```

The agent will use SendGrid for `send_email` calls and fall back to the mock
if SendGrid is unavailable.

### n8n automation

Import `n8n/support_ticket_workflow.json` into n8n. It receives tickets via
webhook, calls the FastAPI `/process-ticket` endpoint, and routes the result
to Slack based on `decision.action`. See `n8n/README.md` for full setup
instructions.

## Sample results (fallback mode, 8 sample tickets)

```
RUN SUMMARY
============================================================
Mode:                fallback
Total tickets:       8
Auto-resolved:       2 (25%)
Escalated to human:  6 (75%)
Avg classification confidence: 0.62
Avg processing time: 227.7 ms/ticket
```

Escalated correctly: both refund requests (policy: refunds always go to a
human), the angry/threatening-lawsuit ticket, the urgent crash report that
uses the word "immediately," the spam/scam ticket, and the feature request
that has no matching KB article. Auto-resolved: the password-reset ticket
and the sync ticket, both with clear, well-matched KB articles.

Per-ticket results (classification, draft, decision, timing) are written
to `output/results.jsonl`; full execution logs are written to
`logs/agent.log`; and a structured record of every run is persisted to
`output/agent.db` (SQLite).

## Testing

```bash
pytest tests/ -v
```

28 tests covering: schema validation (including rejecting invalid
enum values and out-of-range confidence scores), mock tool behavior,
vector KB ranking, fallback classification heuristics, routing logic for
every escalation condition, LLM failure fallback, database persistence,
FastAPI endpoints, SendGrid fallback, a labeled evaluation benchmark, and
one full end-to-end graph run. Tests run entirely in fallback mode — no API
key or network access required.

## Evaluation

Run the labeled benchmark to measure category and routing accuracy:

```bash
python eval/evaluate.py
```

This writes metrics to `eval/eval_results.json`, including category
accuracy, routing accuracy, average processing time, and a confusion
matrix.

## What I'd add for a real production deployment

- Swap `tools.py`'s local vector KB and CRM mocks for real Pinecone/Weaviate
  + Salesforce/Zendesk APIs.
- Containerize the FastAPI app with Docker and deploy behind HTTPS.
- Add API authentication (API keys or OAuth2) to `/process-ticket`.
- Add a human-feedback loop: when an escalated ticket's human-written
  reply differs significantly from the agent's draft, feed that back
  into few-shot examples or fine-tuning data.
- Add monitoring dashboards over escalation rate, auto-resolve accuracy,
  and average processing time using the SQLite persistence layer.
- Add a richer evaluation harness with per-category precision/recall and
  a held-out test set.

## Stack

Python · LangGraph · LangChain (Anthropic + Google Gemini) · Pydantic · FastAPI · Uvicorn · scikit-learn · SQLite · tenacity · SendGrid · pytest · n8n
