"""Rank possible next verbs from the ex55 event table."""

import gzip
import json
from functools import cache

from ex54.predict import predict
from ex55.run import artifact
from readings import INTRANSITIVE, STEMS


@cache
def model():
    with gzip.open(artifact, "rt") as source:
        return json.load(source)


def events(sentences):
    for index, edges in enumerate(sentences):
        for subject, verb, obj in edges:
            if verb == "chosen by":
                subject, verb, obj = obj, "choose", subject
            lemma = STEMS.get(verb, INTRANSITIVE.get(verb, verb)).split()[0]
            yield subject, lemma, obj, index


def forecast(sentences, choices):
    prefix = list(events(sentences))
    data = model()
    if choices and (len(set(choices)) < 2 or any(v not in data["freq"] for v in choices)):
        raise ValueError("Give at least two different known base verbs after ?")
    ranked, used = predict(data, prefix, choices)["recursive"]
    lines = ["Ex55 · starting from overall verb frequency."]
    for subject, verb, obj, index in prefix:
        lines.append(f"Sentence {index + 1} · {subject} {verb} {obj}".rstrip())
    for key in used:
        counts = data["table"][key]
        total = sum(row[0] for row in counts.values())
        lines.append(f"Last {key[1]} event(s) · {total} continuations")
        for verb in ranked:
            if verb in counts:
                count, story, event = counts[verb]
                lines.append(f"{verb} × {count} (story {story}, event {event})")
    match = f"matched last {used[-1][1]} of {len(prefix)} events" if used else "frequency only"
    result = "Possible next verbs — " + ", ".join(ranked) + f" ({match})"
    return result, "\n".join(lines)
