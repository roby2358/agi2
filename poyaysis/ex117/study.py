"""Paired goal reversal, closed-loop and fresh-draw comparison."""

import json
from pathlib import Path
import numpy as np
from loop import (
    BUDGET,
    SPAN,
    THEMES,
    SEEDS,
    TOL,
    load,
    read,
    blocked_by_history,
    GAIN,
    ZERO,
    project,
)

AUDIT = (
    set(
        "lake pond pool beach waves wave shore splash splashed splashing wet swimming swam fish boat sand rain raining puddle puddles stream bath".split()
    ),
    set(
        "ate eating meal lunch breakfast bread cookie cookies apple apples cheese pizza soup sandwich sandwiches banana bananas snack snacks chocolate pie delicious yummy fruit vegetables candy carrots ice cream".split()
    ),
)
ROOT = Path(__file__).parent


def audit(words, goal):
    hits = [bool(set(words) & bank) for bank in AUDIT]
    return ("silent", "requested", "opposite", "both")[hits[goal] + 2 * hits[1 - goal]]


def record(model, run, goal):
    best, attempts = run
    words = [model.terms[i] for i in best.words]
    return dict(
        error=best.error,
        passed=best.error <= TOL,
        audit=audit(words, goal),
        attempts=len(attempts),
    )


def summary(rows):
    return dict(
        n=len(rows),
        mean_error=np.mean([r["error"] for r in rows]),
        passed=sum(r["passed"] for r in rows),
        drafts=np.mean([r["attempts"] for r in rows]),
        **{
            label: sum(r["audit"] == label for r in rows)
            for label in ("requested", "opposite", "both", "silent")
        },
    )


def compare(rows, baseline):
    # Two goal orders share an opening. Resample at the opening level.
    diff = np.array([int(r["audit"] == "requested") for r in rows]) - np.array(
        [int(r["audit"] == "requested") for r in baseline]
    )
    paired = diff.reshape(-1, 2).mean(1)
    boot = np.random.default_rng(117).choice(paired, (4000, len(paired))).mean(1)
    return dict(
        net=int(diff.sum()),
        gained=int((diff > 0).sum()),
        lost=int((diff < 0).sum()),
        interval95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def trace(model, prefix, goal, run):
    best, attempts = run
    before = read(model.features[prefix])
    lines = [
        f"Before {before.round(3)} intended change {project(before,goal).round(3)}"
    ]
    if blocked_by_history(model.features[prefix], goal):
        lines.append("Earlier evidence prevents reaching tolerance in this span.")
    for a in attempts:
        line = " ".join(model.terms[i] for i in a.words)
        mark = "*" if a is best else " "
        lines.append(
            f"{mark} {line}\n  query {a.control.round(3)} after {a.after.round(3)} residual {a.residual.round(3)} error {a.error:.3f}"
        )
    return "\n".join(lines)


def conditions(model, prefix, goal, sample):
    # After the first commitment every condition shares the feedback prefix.
    chosen = model.run(prefix, goal, sample, GAIN, True, ZERO)
    attempts = chosen[1]
    offsets = np.stack([a.control - attempts[0].control for a in attempts])
    offsets = np.pad(offsets, ((0, BUDGET - len(offsets)), (0, 0)), mode="edge")
    ramp = 0.64 * np.arange(BUDGET)[:, None] * np.eye(2)[goal]
    controls = {
        "first": (attempts[0], attempts[:1]),
        "fresh": model.run(prefix, goal, sample, 0.0, False, ZERO),
        "feedback": chosen,
        "reversed": model.run(prefix, goal, sample, -GAIN, True, ZERO),
        "ramp": model.run(prefix, goal, sample, 0.0, True, ramp),
    }
    return chosen, controls, offsets


def longer_switch(model, cases):
    """Keep prefixes and the first twelve draws of each proposal identical."""
    from loop import WINDOW

    extra = np.random.default_rng(118).random((len(cases) // 2, BUDGET, WINDOW - SPAN))
    feedback, ramp, blocked = [], [], []
    for i, (prefix, goal, sample, _) in enumerate(cases):
        extended = np.column_stack((sample, extra[i // 2]))
        result = model.run(prefix, goal, extended, GAIN, True, ZERO)
        adjustment = 0.64 * np.arange(BUDGET)[:, None] * np.eye(2)[goal]
        fixed = model.run(prefix, goal, extended, 0.0, True, adjustment)
        feedback.append(record(model, result, goal))
        ramp.append(record(model, fixed, goal))
        if blocked_by_history(model.features[prefix], goal):
            blocked.append(feedback[-1])
    return {
        "feedback": summary(feedback),
        "ramp": summary(ramp),
        "previously_blocked": summary(blocked),
        "paired": compare(feedback, ramp),
    }


def evaluate(model, openings):
    rng = np.random.default_rng(117)
    results = {}
    samples = [
        "# First three openings, both goal orders",
        "",
        "The star marks the committed draft. Coordinates are water and food.",
        "",
    ]
    runs = {
        name: [[], []]
        for name in ("first", "fresh", "feedback", "reversed", "ramp", "replay")
    }
    replay = [[], []]
    for i, opening in enumerate(openings):
        draws = rng.random((2, BUDGET, SPAN))
        for start in (0, 1):
            prefix = model.encode(opening)
            if i < 3:
                samples += [
                    f"## Opening {i+1}, {THEMES[start]} first",
                    "",
                    " ".join(opening),
                    "",
                ]
            for stage, goal in enumerate((start, 1 - start)):
                chosen, controls, offsets = conditions(
                    model, prefix, goal, draws[stage]
                )
                replay[stage].append((prefix, goal, draws[stage], offsets))
                for name, run in controls.items():
                    runs[name][stage].append(record(model, run, goal))
                if i < 3:
                    samples += [
                        f"### {THEMES[goal]}",
                        "",
                        "```",
                        trace(model, prefix, goal, chosen),
                        "```",
                        "",
                    ]
                prefix = prefix + chosen[0].words
    for stage, label in enumerate(("initial", "switch")):
        # Circular shift by one opening, keeping requested theme and stage.
        for j, (prefix, goal, sample, _) in enumerate(replay[stage]):
            donor = replay[stage][j - 2]
            assert donor[1] == goal
            transfer = model.run(prefix, goal, sample, 0.0, True, donor[3])
            runs["replay"][stage].append(record(model, transfer, goal))
        data = {name: rows[stage] for name, rows in runs.items()}
        results[label] = {name: summary(rows) for name, rows in data.items()}
        blocked = [
            blocked_by_history(model.features[p], g) for p, g, _, _ in replay[stage]
        ]
        assert all(not (b and r["passed"]) for b, r in zip(blocked, data["feedback"]))
        results[label]["blocked"] = sum(blocked)
        results[label]["paired"] = {
            name: compare(data["feedback"], data[name])
            for name in ("first", "fresh", "reversed", "ramp", "replay")
        }
        results[label]["feedback_audit"] = {
            key: summary([r for r in data["feedback"] if r["passed"] == passed])
            for key, passed in (("met_target", True), ("missed_target", False))
        }
        results[label]["by_goal"] = {
            THEMES[i]: summary(data["feedback"][(i ^ stage) :: 2]) for i in (0, 1)
        }
        results[label]["both_requests"] = sum(
            a["audit"] == b["audit"] == "requested"
            for a, b in zip(data["feedback"][::2], data["feedback"][1::2])
        )
    results["switch_16"] = longer_switch(model, replay[1])
    return results, samples


if __name__ == "__main__":
    assert not set.union(*SEEDS) & set.union(*AUDIT)
    model, openings = load()
    results, samples = evaluate(model, openings)
    report = json.dumps(results, indent=2) + "\n"
    (ROOT / "results.json").write_text(report)
    (ROOT / "SAMPLES.md").write_text("\n".join(samples))
    print(report)
