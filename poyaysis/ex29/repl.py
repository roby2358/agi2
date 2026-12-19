#!/usr/bin/env python3
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run
from updates import resolve

if __name__ == "__main__":
    rules = json.loads(Path(__file__).with_name("rules.json").read_text())
    history = []

    def remember(text):
        if not text:
            raise ValueError("Supply a question.")
        history.append(text)
        return f"Recorded {len(history)} question(s)."

    def follow(text):
        return (
            "\n".join(resolve(history, text, rules))
            or "No reading from the current history."
        )

    run(
        __file__,
        "Resolve follow-up questions against recent context",
        artifacts={"/rules": "rules.json"},
        commands={
            "/remember": ("add a question to the session", remember),
            "/follow": ("expand a follow-up question", follow),
        },
    )
