#!/usr/bin/env python3
"""Interactive or piped next-verb predictions from the ex55 table."""

import gzip
import json
import sys
from run import artifact
from ex54.predict import predict

HELP = """Enter one independent story per line using subject verb [object].
Use base verbs (see, be, cry). Use ! for negation, e.g. !know.
| starts another sentence and + joins events within a sentence.
bob see lily | lily cry
he want | he ask mom + they go ? say find go sleep
/why shows counts for the last ranking. /help repeats this. /quit exits."""


def parse(line, vocab):
    story, mark, tail = line.lower().partition("?")
    choices = tail.split()
    if mark and len(set(choices)) < 2:
        raise ValueError("Give at least two different verbs after ?")
    events = []
    for j, sentence in enumerate(story.split("|")):
        for event in sentence.split("+"):
            fields = event.split()
            if not 2 <= len(fields) <= 3:
                raise ValueError(
                    "Use subject verb [object], e.g. bob see lily | lily cry"
                )
            s, v, *obj = fields
            events.append((s, v, obj[0] if obj else "", j))
    for verb in [e[1] for e in events] + choices:
        if verb not in vocab:
            raise ValueError(
                f"Unknown verb '{verb}'. Try a base form like see, ask or be."
            )
    return events, choices


def main():
    interactive = sys.stdin.isatty()
    if interactive:
        print(HELP)
    model = json.loads(gzip.decompress(artifact.read_bytes()))
    last = None
    while True:
        try:
            line = input("> " if interactive else "").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line.startswith("#"):
            if not interactive:
                print(line)
            continue
        if not interactive:
            print(">", line)
        if line == "/quit":
            break
        if line == "/help":
            print(HELP)
        elif line == "/why":
            if last is None:
                print("+ Enter a story first.")
                continue
            ranked, used = last
            print("+ Starting from overall frequency, each match updates the ranking.")
            for k in used:
                counts = model["table"][k]
                print(
                    f"+ Last {k[1]} event(s), {sum(x[0] for x in counts.values())} continuations"
                )
                for verb in ranked:
                    if verb in counts:
                        n, story, index = counts[verb]
                        print(f"  {verb} × {n} (e.g. story {story}, event {index})")
        else:
            last = None
            try:
                events, choices = parse(line, model["freq"])
            except ValueError as err:
                print("+", err)
                continue
            last = predict(model, events, choices)["recursive"]
            ranked, used = last
            depth = int(used[-1][1]) if used else 0
            match = (
                f"matched last {depth} of {len(events)} events"
                if depth
                else "frequency only"
            )
            print(f"+ Next verb guesses — {', '.join(ranked)} ({match})")


if __name__ == "__main__":
    main()
