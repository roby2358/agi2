"""Test the REPL's conditional read against the same D loop without steering."""

import json
from pathlib import Path
from dataclasses import replace
import numpy as np
from construction import Memory, Writer, condition
from construction import BUILD
from memory import PEOPLE
from soundings import held, panel, OPENINGS

w = Writer()


def alternatives(ids, state):
    v, c, s, _ = w.votes(ids, state)
    free = v * np.exp(s)
    return np.array(
        [v + c, free * (v.sum() / free.sum()) + c, condition(v, s, w.roles) + c]
    )


def verse():
    rows = []
    drift = 0.0
    changes = []
    for k, ids, t in panel(held):
        state = Memory().scan(w.codec.decode(ids), w)

        p = alternatives(ids, state)
        if w.read(state)[0]:
            changes.append(np.log2(p[2, t] / w.predict(ids, Memory())[t]))
        drift = max(drift, float(abs(np.bincount(w.roles, weights=p[2] - p[0])).max()))
        rows.append([w.content[t] and t not in ids, *(-np.log2(p[:, t]))])
    x = np.array(rows)

    def summarize(y):
        return dict(n=len(y), bits=y[:, 1:].mean(0).tolist())

    return dict(
        all=summarize(x),
        fresh=summarize(x[x[:, 0] > 0]),
        active=len(changes),
        event_gain_active=float(np.mean(changes)),
        event_gain_all=float(sum(changes) / len(rows)),
        max_drift=drift,
    )


def switches():
    rows = []
    a, b = [w.codec.ids[i] for i in ("sound", "sight")]
    for pair in PEOPLE:
        for first, who in (pair, pair[::-1]):
            text = f"years after, the {first} would remember the birds above the trees. the {who} would remember the"
            ids = w.encode(text)
            for order in (pair, pair[::-1]):
                odds = []
                for heard in (who, first):
                    facts = " ".join(
                        f"the {n} {'heard' if n==heard else 'saw'} the birds."
                        for n in order
                    )
                    state = Memory().scan(facts, w).scan(text, w)
                    p = alternatives(ids, state)
                    stale = w.predict(ids, replace(state, active=first))
                    vals = np.vstack([p, stale])
                    odds.append(np.log(vals[:, a] / vals[:, b]))
                rows.append(odds)
    x, y = np.array(rows).transpose(1, 0, 2)
    return dict(
        n=len(x),
        reversals=((x > 0) & (y < 0)).sum(0).tolist(),
        log_shift=(x - y).mean(0).tolist(),
    )


def samples():
    for j, text in enumerate(OPENINGS):
        seed = 972100 + j
        row = dict(prompt=text, seed=seed)
        for i, name in enumerate(["base", "free", "grouped"]):
            ids = w.encode(text)
            rng = np.random.default_rng(seed)
            for _ in range(48):
                state = Memory().scan(w.codec.decode(ids), w)
                p = alternatives(ids, state)[i]
                ids.append(
                    int(
                        np.argmax(
                            np.log(np.maximum(p, 1e-100)) + rng.gumbel(size=len(p))
                        )
                    )
                )
            row[name] = w.codec.decode(ids)
        assert row["grouped"] == w.draw(text, Memory(), np.random.default_rng(seed), 48)
        yield row


if __name__ == "__main__":
    results = dict(
        arms=["base", "free", "grouped", "stale (switch only)"],
        verse=verse(),
        switches=switches(),
    )
    print(results)
    results["registry"] = json.loads((BUILD / "registry.json").read_text())
    for name, data in [("results", results), ("samples", list(samples()))]:
        Path(__file__).with_name(name + ".json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
