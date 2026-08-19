"""
Entry point: run every ticket in sample_data/tickets.json through the agent,
write a structured result log to output/results.jsonl, and print a summary.

Usage:
    python main.py
    python main.py --tickets path/to/other_tickets.json
"""

import argparse
import json
import os
import statistics

from logging_config import setup_logging
from agent import build_graph, run_ticket
import llm_client
import database

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(OUTPUT_DIR, "results.jsonl")


def serialize_result(result: dict) -> dict:
    return {
        "ticket_id": result["ticket_id"],
        "classification": result["classification"].model_dump(),
        "draft": result["draft"].model_dump() if result["draft"] else None,
        "decision": result["decision"].model_dump(),
        "processing_time_ms": result["processing_time_ms"],
        "mode": result["mode"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tickets",
        default=os.path.join(os.path.dirname(__file__), "sample_data", "tickets.json"),
        help="Path to a JSON file of tickets to process",
    )
    args = parser.parse_args()

    database.init_db()
    logger = setup_logging()
    _mode_notes = {
        "anthropic": "ANTHROPIC_API_KEY found -- using Claude",
        "gemini": "GOOGLE_API_KEY found -- using Gemini",
        "fallback": "no API key found -- using rule-based fallback",
    }
    logger.info(f"Running in '{llm_client.mode()}' mode ({_mode_notes[llm_client.mode()]})")

    with open(args.tickets) as f:
        tickets = json.load(f)

    graph = build_graph()
    results = []

    with open(RESULTS_FILE, "w") as out:
        for ticket in tickets:
            logger.info(f"Processing {ticket['ticket_id']}: {ticket['subject']!r}")
            result = run_ticket(ticket, graph)
            results.append(result)
            out.write(json.dumps(serialize_result(result)) + "\n")
            database.save_result(result)
            logger.info(
                f"  -> category={result['classification'].category.value} "
                f"decision={result['decision'].action} "
                f"({result['processing_time_ms']:.1f}ms)"
            )

    # --- Summary ---
    # Use the in-memory results for this run's printed summary; the DB keeps
    # an audit trail across runs.
    total = len(results)
    escalated = sum(1 for r in results if r["decision"].action == "escalate")
    auto_resolved = total - escalated
    avg_conf = statistics.mean(r["classification"].confidence for r in results)
    avg_time = statistics.mean(r["processing_time_ms"] for r in results)

    print("\n" + "=" * 60)
    print("RUN SUMMARY")
    print("=" * 60)
    print(f"Mode:                {llm_client.mode()}")
    print(f"Total tickets:       {total}")
    print(f"Auto-resolved:       {auto_resolved} ({auto_resolved/total:.0%})")
    print(f"Escalated to human:  {escalated} ({escalated/total:.0%})")
    print(f"Avg classification confidence: {avg_conf:.2f}")
    print(f"Avg processing time: {avg_time:.1f} ms/ticket")
    print(f"\nFull results written to: {RESULTS_FILE}")
    print(f"Database written to:      {database.DB_PATH}")
    print(f"Logs written to:          logs/agent.log")


if __name__ == "__main__":
    main()
