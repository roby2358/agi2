import json
import sys
from pathlib import Path

from align import execute, fit, search
from cases import dialogs, worlds
from dialogue import Chat
from language import clause, verbs

out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)


def save(name, obj):
    (out / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")


tiny = [
    [
        ("king", "rules", "kingdom"),
        ("governor", "administers", "province"),
        ("province", "belongs to", "kingdom"),
    ],
    [
        ("ceo", "runs", "corporation"),
        ("manager", "oversees", "division"),
        ("division", "belongs to", "corporation"),
    ],
]


def trial(left, right, known, anchored):
    anchor = {"kingdom": "corporation"} if anchored else {}
    matches = search(left, right, anchor, known)
    a, b = [{x for e in side for x in e[::2]} for side in (left, right)]
    for m in matches:
        f, meta = fit(m, a, b, anchor)
        m["result"] = execute(f, meta, "governor", "hard")
        m["fit"] = meta
    return matches


def discover():
    results = {}
    for known in (True, False):
        for anchored in (True, False):
            matches = trial(*tiny, known, anchored)
            print(
                "dictionary",
                known,
                "anchor",
                anchored,
                len(matches),
                matches[0]["result"],
            )
            results[f"{known}-{anchored}"] = matches
            assert len(matches) == 1 and matches[0]["result"] == (
                "manager" if anchored else None
            )
            assert matches[0]["verbs"] == dict(
                rules="runs", administers="oversees", **{"belongs to": "belongs to"}
            )
    parsed = [
        [clause(s)[0] for s in text.split(".")[:3]]
        for text in list(worlds.values())[:2]
    ]
    assert parsed == tiny
    for known in (True, False):
        for anchored in (True, False):
            assert trial(*parsed, known, anchored) == results[f"{known}-{anchored}"]
    save("discovery", results)


def oracle_maps(swapped):
    from cases import keys

    table = keys.copy()
    if swapped:
        table["spaceship"] = ["officer", "captain", "section", "order"]
    return {
        (a, b): dict(zip([a] + xs, [b] + ys))
        for a, xs in table.items()
        for b, ys in table.items()
    }


def start(mode, swapped=False):
    oracle = oracle_maps(swapped) if mode == "oracle" else None
    chat = Chat(mode, oracle)
    for w, s in worlds.items():
        chat.teach(w, s, "seed")
    return chat


def evaluate():
    summary = {}
    traces = {}
    for mode in (
        "hard",
        "blind",
        "soft",
        "direct",
        "lookup",
        "oracle",
        "wrong",
        "shuffle",
        "reset",
    ):
        correct = full = count = 0
        failures = []
        for name, steps in dialogs.items():
            chat = start(mode, name == "swap")
            passed = True
            for step in steps:
                if len(step) == 3:
                    chat.teach(*step[:2])
                    continue
                q, gold = step
                before = [len(w.facts) for w in chat.worlds.values()]
                reply = chat.ask(q)
                assert before == [len(w.facts) for w in chat.worlds.values()]
                event = chat.log[-1]
                if mode == "hard":
                    print(name, q, reply)
                if event["answer"] != gold:
                    passed = False
                    failures.append([name, q, event["answer"], gold])
                else:
                    correct += 1
                count += 1
                if "evidence" in event:
                    for x, y in event["evidence"]:
                        for record in (x, y):
                            assert record in chat.log[record["turn"] - 1]["added"]
                            assert chat.worlds[record["world"]].has(record["edge"])
                        assert (x["edge"], y["edge"]) in chat.last[4]
            full += passed
            if mode == "hard":
                traces[name] = chat.log
            if mode == "blind":
                traces["blind-" + name] = [
                    {
                        "turn": e["turn"],
                        "answer": e["answer"],
                        "candidates": e["candidates"],
                    }
                    for e in chat.log
                    if "candidates" in e
                ]
        summary[mode] = {
            "correct": correct,
            "count": count,
            "full": full,
            "dialogs": len(dialogs),
            "failures": failures,
        }
        print(mode, correct, count, full)
    runs = [e for k, log in traces.items() if not k.startswith("blind-") for e in log]
    compiled = [e["compiled"] for e in runs if "compiled" in e]
    for c in compiled:
        assert c["hard"]["error"] < 1e-12 and c["soft"]["error"] < 1e-7
        assert c["answers"]["hard"] == c["answers"]["direct"] == c["answers"]["soft"]
    print(
        "runs", len(compiled), "evidence", sum(len(e.get("evidence", [])) for e in runs)
    )
    print("max residual", max(c["residual"] for c in compiled))
    for route in ("hard", "soft", "wrong"):
        print(
            route,
            max(c[route]["error"] for c in compiled),
            min(c[route]["mass"] for c in compiled),
        )
    save("scores", summary)
    save("traces", traces)
    assert all(not summary[m]["failures"] for m in ("hard", "direct", "soft", "oracle"))


if __name__ == "__main__":
    if "--chat" in sys.argv:
        chat = start("hard")
        print("Enter a question or world | sentence. Type /help for commands.")
        interactive = sys.stdin.isatty()
        while True:
            try:
                line = input("> " if interactive else "")
            except EOFError:
                if interactive:
                    print()
                break
            line = " ".join(line.split())
            if not line:
                continue
            if not interactive:
                print(">", line)
            if line == "/help":
                print("+ /help        Show commands and examples")
                print("+ /vocabulary  List known nouns by world and verbs for statements")
                print("+ /reset       Restore the original worlds and clear the conversation")
                print("+ Ctrl-D       Exit chat")
                print("+ Teach        spaceship | A captain commands a spaceship.")
                print("+ Ask          What is a governor?")
                print("+ Compare      Who in a corporation is like a governor?")
                print("+ Follow up    And in a hospital?  /  Why?  /  What might be missing?")
                print("+ Summarize    What do they all have in common?")
                print("+ Check        Does a governor issue medical protocols?")
                continue
            if line == "/vocabulary":
                print("+ Known nouns by world")
                for world, db in sorted(chat.worlds.items()):
                    nouns = ["CEO" if n == "ceo" else n for n in sorted(db.alias)]
                    print(f"+   {world} — {', '.join(nouns)}")
                print("+ Canine nouns to try — alpha, dog, pack, bark")
                print("+ Bark forms — A dog barks. Dogs bark. A dog barks at a fox.")
                print("+ Verbs for statements")
                print("+   " + ", ".join(sorted(verbs)))
                print("+ Teach new nouns with world | sentence.")
                continue
            if line == "/reset":
                chat = start("hard")
                print("+", "Started a fresh conversation.")
                continue
            if line.startswith("/"):
                print("+ Unknown command. Type /help for commands.")
                continue
            try:
                if "|" in line:
                    world, facts = (s.strip() for s in line.split("|", 1))
                    if not world or not facts.strip(". "):
                        print("+", "Use world | sentence.")
                        continue
                    chat.teach(world, facts)
                    count = len(chat.log[-1]["added"])
                    print("+", f"Recorded {count} statement{'s' if count != 1 else ''} in {world}.")
                else:
                    reply = chat.ask(line)
                    if chat.log[-1]["operation"] == ["clarify"]:
                        print("+", "I didn't recognize that wording. Try 'What is a governor?'")
                    else:
                        print("+", reply)
            except ValueError:
                print("+", "Please rephrase.")
    else:
        discover()
        evaluate()
        from audit import audit

        audit()
