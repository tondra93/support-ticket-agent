# n8n Workflow: Support Ticket Triage

This folder contains a ready-to-import n8n workflow that wires the support ticket triage agent into a no-code automation.

## What the workflow does

1. **Webhook trigger** — receives a JSON ticket payload at `POST /webhook/ticket`.
2. **HTTP Request** — forwards the ticket to the local FastAPI `/process-ticket` endpoint.
3. **IF node** — branches based on the returned `decision.action`:
   - `escalate` → log the escalation (replace with Slack/email/CRM action).
   - `auto_respond` → log the auto-response (replace with email/SMS confirmation).

## Import into n8n

1. Open your n8n instance.
2. Go to **Workflows → Import from File**.
3. Select `support_ticket_workflow.json`.
4. Configure the nodes:
   - **Webhook**: set the path to `/ticket` and the method to `POST`.
   - **Call AI Agent (HTTP Request)**: set the URL to `http://host.docker.internal:8000/process-ticket` if n8n runs in Docker, or `http://localhost:8000/process-ticket` if n8n is local.
5. Activate the workflow.

## Test the webhook

Start the FastAPI server:

```bash
python api.py
```

Then send a test ticket to n8n:

```bash
curl -X POST https://<your-n8n-domain>/webhook/ticket \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "T-12345",
    "customer_email": "customer@example.com",
    "subject": "How do I reset my password?",
    "body": "I forgot my password and the reset email never arrived."
  }'
```

## Notes

- The workflow assumes the FastAPI server is already running.
- For production, host the FastAPI app behind HTTPS and update the HTTP Request URL accordingly.
- You can replace the Slack nodes with any other service n8n supports (email, Teams, CRM, etc.).
