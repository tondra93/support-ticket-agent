"""
Structured logging setup.

Writes human-readable logs to console (for local dev) and to logs/agent.log
(for anything that would need to be reviewed/monitored later -- this is the
"monitored, testable, documented, maintainable" delivery bar from the job
spec in miniature: even a demo project should leave an audit trail of what
the agent did and why).
"""

import logging
import os

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "agent.log")


def setup_logging(level=logging.INFO):
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger("ticket_agent")
    root.setLevel(level)
    root.handlers.clear()

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = logging.FileHandler(LOG_FILE)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    return root
