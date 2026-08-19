"""
Benchmark the support ticket agent against a labeled evaluation dataset.

Computes classification accuracy, routing/action accuracy, average
processing time, and a simple confusion matrix. Writes the metrics to
`eval/eval_results.json`.

Usage:
    python eval/evaluate.py
"""

import json
import os
import sys
import statistics
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from agent import build_graph, run_ticket
import database

EVAL_DIR = os.path.dirname(__file__)
LABELED_TICKETS_PATH = os.path.join(EVAL_DIR, "labeled_tickets.json")
RESULTS_PATH = os.path.join(EVAL_DIR, "eval_results.json")


def load_labeled_tickets():
    with open(LABELED_TICKETS_PATH) as f:
        return json.load(f)


def evaluate():
    tickets = load_labeled_tickets()
    graph = build_graph()
    database.reset_db()

    predictions = []
    processing_times = []

    for ticket in tickets:
        result = run_ticket(ticket, graph)
        database.save_result(result)
        predictions.append({
            "ticket_id": ticket["ticket_id"],
            "predicted_category": result["classification"].category.value,
            "predicted_action": result["decision"].action,
            "expected_category": ticket["expected_category"],
            "expected_action": ticket["expected_action"],
            "processing_time_ms": result["processing_time_ms"],
        })
        processing_times.append(result["processing_time_ms"])

    category_correct = sum(
        1 for p in predictions if p["predicted_category"] == p["expected_category"]
    )
    action_correct = sum(
        1 for p in predictions if p["predicted_action"] == p["expected_action"]
    )
    total = len(predictions)

    confusion = Counter(
        (p["expected_action"], p["predicted_action"]) for p in predictions
    )

    metrics = {
        "total": total,
        "category_accuracy": round(category_correct / total, 4) if total else 0.0,
        "routing_accuracy": round(action_correct / total, 4) if total else 0.0,
        "avg_processing_time_ms": round(statistics.mean(processing_times), 2) if processing_times else 0.0,
        "confusion_matrix": {
            f"{expected}->{predicted}": count
            for (expected, predicted), count in confusion.items()
        },
        "per_ticket": predictions,
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total tickets:            {metrics['total']}")
    print(f"Category accuracy:        {metrics['category_accuracy']:.2%}")
    print(f"Routing accuracy:         {metrics['routing_accuracy']:.2%}")
    print(f"Avg processing time:      {metrics['avg_processing_time_ms']:.1f} ms/ticket")
    print("Confusion matrix (expected -> predicted):")
    for label, count in metrics["confusion_matrix"].items():
        print(f"  {label}: {count}")
    print(f"\nDetailed report written to: {RESULTS_PATH}")

    return metrics


if __name__ == "__main__":
    evaluate()
