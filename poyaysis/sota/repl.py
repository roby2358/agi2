#!/usr/bin/env python3
"""Interactive Poyaysis workbench."""

import itertools
import os
import re
import sys
from pathlib import Path

if __name__ == "__main__" and "PYTHON" not in os.environ:
    python = Path(__file__).resolve().parents[2] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from constructions import say, vocabulary

from clarify import Choice, demo, missing_duties
from readings import PAST, STEMS, interpret, sentences
from continuation import forecast
from engine import Memory, followup, noun, roles
from geometry import suggest, walk
from routes import live, show, stories

HELP = """Teach with world | sentence. For ambiguous names use kingdom/king. Multiple sentences can share a turn.
  pack | An alpha rules a pack.
  What is a king?
  Who in a pack is like a king?
  And in a hospital?
  Why?
  What do they all have in common?
  Does a governor issue medical protocols?

Try a tie, then add evidence and ask again.
  Who in an expedition is like a king?
  /contenders
  /ask
  kingdom | A king appoints a governor.
  expedition | A captain appoints a coordinator.
  Who in an expedition is like a king?
  Why?

Find a role through an intermediate world.
  red | A rover guards a base.
  blue | A scout guards a post. A scout helps a pilot.
  green | A guide helps a hiker.
  Who in green is like a rover?
  /paths

Ask about events and carry a question forward.
  harbor | The chief navigator is helped by a king. A pilot helps a guard.
  Who helps the guard?
  And chief navigator?
  And in a fleet?

Predict a next verb from a short story. Each line starts a fresh story.
  Bob saw Lily. Lily cried.
  What might happen next?
  /why
  /next Bob saw Lily. Bob cried. ? want ask hear come
  /next the king helps the pilot who guards the princess

Explore the compiled grammar. Only /teach records these readings.
  /grammar chief n
  /read the king helps the pilot who is guarded by the queen
  /read the king helps the pilot and is guarded by the queen
  /say king | help | pilot | guard | princess
  /teach court | the king helps the pilot who guards the princess
  /walk court | king | helps | guards

Inspect an ambiguity. Optionally teach the selected reading.
  /read king helps pilot who calls queen and guards princess
  /answer pilot
  /teach court | /selected
  /ccg Ishmael reports to Starbuck
  sea | Ishmael reports to Starbuck.
  Does Ishmael report to Starbuck?
  Did a mason build a wall?
  /probe
  /answer ahab
  /answer report

/worlds                 List worlds and fact counts
/facts kingdom          Show recorded facts
/vocabulary             List nouns and supported predicates
/contenders             Show matches and overlap scores
/why                    Explain shared and missing evidence
/gaps                   Propose missing duties without asserting them
/ask                    Ask what distinguishes tied roles or readings
/answer pilot           Narrow the current choice, or /answer unknown
/ccg Ishmael knows Ahab Trace active CCG reductions with compiled heads
/probe                  Start the ex49 experimental language demo
/export maps.npz        Save current compiled world pairs to a new file
/paths                  Inspect competing routes for the last comparison
/search dog             Find similar words in the 10,000-word story graph
/search dog to tiger    Trace a bounded route between two words
/suggest dog on         Hypotheses by neighbor vote · /why and /contenders
                        Try in, on, is, with or modifies
/walk @story | barber | in | in    Follow one or two story edges
  court | A king helps a pilot. A pilot helps a princess.
/walk court | king | helps | helps   Follow recorded edges in a world
/index                  Show story coverage
/story dog              Look up noisy story evidence
/adapter                Inspect the frozen fleet route
/install                Apply the ex31 rank-one correction
/rollback               Remove that correction
/install kingdom/king -> expedition/scientist   Override one live column
/rollback kingdom -> expedition                 Restore live scores
/undo                   Reverse the last teaching or adapter turn
/reset                  Start over with the original worlds
/help                   Show this guide
/quit                   Leave (session changes are temporary)"""


def describe(edge):
    return " ".join(edge).strip()


def display(x):
    return "CEO" if x == "ceo" else x.capitalize()


class Session:
    def __init__(self):
        self.mem = Memory()
        self.clear()

    def clear(self):
        self.story = []
        self.choice = None
        self.topic = self.question = self.last = None
        self.paths = self.story_rows = None
        self.common = None
        self.trace = "Try a comparison first."

    def read_story(self, text):
        story = sentences(text, story=True)
        self.clear()
        self.story = story
        self.trace = "Reading only\n" + "\n".join(
            describe(edge) for group in story for edge in group
        )
        return self.trace

    def compare(self, role, target):
        self.story = []
        self.choice = None
        source, _, role = role.rpartition("/")
        if role != self.topic or source:
            self.common = None
        self.topic = role
        self.question = None
        self.last = None
        self.paths = self.story_rows = None
        self.trace = "No successful comparison yet."
        if (
            target == "fleet"
            and target not in self.mem.db
            and source in ("", "kingdom")
        ):
            pair = self.mem.fleet(role)
            if not pair:
                return "No frozen route for that role."
            answer, mid = pair
            self.common = None
            self.trace = (
                f"{role} → {mid} → {answer} via kingdom → pack → fleet. "
                + self.status()
            )
            return display(answer) + "."
        if target not in self.mem.db:
            self.common = None
            return f"Teach me about {target} with {target} | sentence."
        sources = [
            w
            for w, edges in self.mem.db.items()
            if (not source or source == w)
            and w != target
            and any(role in (a, b) for a, v, b in edges)
        ]
        if len(sources) != 1:
            self.common = None
            return (
                "Specify world/role (e.g. kingdom/king). Sources for "
                + role
                + " — "
                + (", ".join(sources) or "none")
            )
        src = sources[0]
        if source:
            self.topic = source + "/" + role
        left, _ = self.mem.rank(src, role, target)
        paths = live(self.mem, src, role, target)
        dest = roles(self.mem.db[target])
        rows = sorted(
            [(round(ps[0][0], 12), x, dest[x]) for x, ps in paths.items()],
            key=lambda r: (-r[0], r[1]),
        )
        self.paths = "\n".join(
            show(paths[x], lambda node: "/".join(node)) for _, x, _ in rows[:10]
        )
        self.last = src, target, left, rows
        if not rows:
            self.common = None
            return "No shared relation found."
        best = [x for s, x, r in rows if abs(s - rows[0][0]) < 1e-8]
        notes = [f"{src} → {target} · strongest route · 0.85 per extra hop"]
        for s, x, r in rows[:6]:
            shared = left.keys() & r.keys()
            notes.append(f"{x} ({s:.3f})")
            for (w, a), (z, b) in itertools.pairwise(paths[x][0][1]):
                if self.mem.overrides.get((w, z)) == (a, b):
                    notes.append(f"  Manual override · {w}/{a} → {z}/{b}")
            if len(paths[x][0][1]) > 2:
                notes.append(show(paths[x][:1], lambda node: "/".join(node)))
                path = paths[x][0][1]
                preserved = set(left)
                for (w, a), (z, b) in itertools.pairwise(path):
                    lhs, rhs = self.mem.pair(w, z)[1:]
                    preserved.intersection_update(rhs[b])
                    for k in sorted(lhs[a].keys() & rhs[b].keys()):
                        notes.append(f"  {describe(lhs[a][k])} ↔ {describe(rhs[b][k])}")
                notes.append(
                    "  Shared across every hop — " + ", ".join(sorted(preserved))
                    if preserved
                    else "  Relation changes along this route. No feature survives every hop."
                )
            notes.extend(
                f"  {describe(left[k])} ↔ {describe(r[k])}" for k in sorted(shared)
            )
            if left.keys() - shared:
                notes.append(
                    "  Unmatched in target — " + ", ".join(sorted(left.keys() - shared))
                )
            if r.keys() - shared:
                notes.append("  Target only — " + ", ".join(sorted(r.keys() - shared)))
        self.trace = "\n".join(notes)
        if len(best) > 1:
            self.common = None
            return "Tied — " + " or ".join(sorted(best)) + ". Try /ask."
        keys = left.keys() & rows[0][2].keys()
        if self.mem.overrides.get((src, target)) == (role, best[0]):
            self.common = None
            return display(best[0]) + ". Manual override. Try /why."
        if not keys:
            self.common = None
            return (
                display(best[0])
                + f" is an indirect candidate ({rows[0][0]:.3f}). No direct overlap. Try /paths."
            )
        self.common = keys if self.common is None else self.common & keys
        return display(best[0]) + f". Shared — {', '.join(sorted(keys))}."

    def status(self):
        return "Pack → fleet uses " + (
            "rank one (alpha → officer)."
            if self.mem.patched
            else "the frozen base (alpha → admiral)."
        )

    def respond(self, line):
        raw = " ".join(line.strip().removeprefix(">").split())
        t = raw.lower().rstrip("?.")
        db = self.mem.db
        if not t:
            return ""
        if t == "/help":
            return HELP
        command, _, args = t.partition(" ")
        usage = {
            "/facts": "world",
            "/export": "maps.npz",
            "/search": "word [to word]",
            "/story": "word",
        }
        if command in usage and not args:
            return f"Try {command} {usage[command]}"
        if command == "/next" or t in ("what might happen next", "what happens next"):
            prompt, _, options = args.partition("?") if command == "/next" else ("", "", "")
            story = sentences(prompt, story=True) if prompt.strip() else self.story
            if not story:
                return "Try /next Bob saw Lily. Lily cried."
            result, trace = forecast(story, options.split())
            self.clear()
            self.story = story
            self.trace = trace
            self.story_rows = result
            return result
        if command == "/probe":
            self.clear()
            self.choice = demo()
            self.trace = "Ex49 · ordinary sentences leave three interpretations tied. The marker renames symbols where it acts."
            return (
                "Experimental language · the marker on ‘to’ can rename a verb or recipient. Choose the intended result.\n"
                + self.choice.ask()
            )
        if command == "/answer":
            if self.choice is None:
                return "No active choice. Try /ask after a tie."
            return self.choice.answer(args)
        if self.choice is not None:
            if t in ("/ask", "what would change your mind"):
                return self.choice.ask()
            if t == "/contenders":
                if self.choice.kind == "role":
                    return "\n".join(
                        f"{s:.3f}  {x}"
                        for s, x, _ in self.last[-1]
                        if x in self.choice.items
                    )
                return self.choice.describe()
            if t in ("/why", "why"):
                return "\n".join(
                    [
                        self.trace,
                        *self.choice.history,
                        "Remaining · " + self.choice.describe(),
                    ]
                )
        if command == "/grammar":
            return vocabulary(args)
        if command in ("/read", "/ccg"):
            self.clear()
            if command == "/read" and "." in args:
                return self.read_story(args)
            result = interpret(args, ccg=command == "/ccg", story=command == "/read")
            self.choice = result.choice
            if self.choice:
                self.trace = "The final clause can join the main or relative clause. No facts recorded."
                return (
                    "Reading only\n" + self.choice.describe() + "\n" + self.choice.ask()
                )
            self.story = [result.edges]
            self.trace = (
                result.trace
                if command == "/ccg"
                else "Reading only\n" + "\n".join(map(describe, result.edges))
            )
            return self.trace
        if command == "/say":
            return say(args)
        if command == "/teach" or ("|" in raw and not command.startswith("/")):
            if "?" in raw:
                raise ValueError("Teach a statement, or use /read to inspect it.")
            world, sep, sentence = (args if command == "/teach" else t).partition("|")
            if not sep:
                raise ValueError("Try /teach court | the king helps the pilot")
            world = world.strip()
            if sentence.strip() == "/selected":
                if (
                    not self.choice
                    or self.choice.kind != "reading"
                    or len(self.choice.items) != 1
                ):
                    raise ValueError("Resolve a mixed-clause /read with /answer first.")
                graph = next(iter(self.choice.items.values()))
                facts = [(a, v + "s", b) for a, v, b in graph]
                groups = [facts]
            else:
                groups = sentences(sentence)
                facts = [edge for group in groups for edge in group]
            added = self.mem.add_facts(world, facts)
            previous = self.topic
            self.clear()
            self.story = groups
            if command != "/teach":
                self.topic = previous
            return (
                "Recorded in " + world + " — " + ", ".join(map(describe, added))
                if added
                else "Already recorded."
            )
        if t == "/reset":
            self.__init__()
            return "Fresh session."
        if t == "/undo":
            self.clear()
            return self.mem.undo()
        if args and command in ("/install", "/rollback"):
            left, sep, right = args.partition(" -> ")
            if not sep:
                return "Try /install kingdom/king -> expedition/scientist or /rollback kingdom -> expedition"
            if command == "/install":
                src, _, a = left.partition("/")
                dst, _, b = right.partition("/")
                self.mem.adapt(src, dst, (a, b))
            else:
                self.mem.adapt(left, right, None)
            self.clear()
            return self.respond("/adapter")
        if t == "/adapter":
            return (
                self.status()
                + " Bare /install changes only the frozen fleet route."
                + "".join(
                    f"\nLive override · {src}/{a} → {dst}/{b}"
                    for (src, dst), (a, b) in self.mem.overrides.items()
                )
            )
        if t in ("/install", "/rollback"):
            if self.mem.patched != (t == "/install"):
                self.mem.toggle()
                self.clear()
            return self.status()
        if t == "/worlds":
            return (
                ", ".join(f"{w} ({len(es)})" for w, es in db.items())
                + " · fleet (frozen route unless taught)"
            )
        if command == "/facts":
            return "\n".join(map(describe, db.get(args, []))) or "No recorded facts."
        if t == "/vocabulary":
            return (
                "\n".join(
                    w
                    + " — "
                    + ", ".join(sorted({x for a, v, b in es for x in (a, b) if x}))
                    for w, es in db.items()
                )
                + "\nVerbs — "
                + ", ".join(sorted(STEMS))
                + ", choose, is appointed by. New nouns are welcome."
            )
        if command == "/export":
            path = raw.split(" ", 1)[1]
            if not path.endswith(".npz"):
                return "Choose a new .npz filename."
            return f"Saved {self.mem.export(path)} compiled pair(s) in {path}."
        if command == "/walk":
            self.clear()
            self.paths = walk(db, t[5:].strip())
            self.trace = self.paths
            return self.paths
        if command == "/suggest":
            self.clear()
            result, self.story_rows, self.trace = suggest(t.split()[1:])
            return result
        if command == "/story":
            return stories().evidence(args)
        if t == "/index":
            return stories().stats
        if t == "/paths":
            return self.paths or "No routes to show."
        if command == "/search":
            self.clear()
            word, _, target = args.partition(" to ")
            graph = stories()
            results = graph.search(word, target or None)
            self.story_rows = "\n".join(
                f"{ps[0][0]:.5g}  {x}" for x, ps in results.items()
            )
            if not results:
                self.trace = "No path found within the search budget."
                return self.trace
            self.paths = "\n".join(
                show(ps, graph.words.__getitem__) for ps in results.values()
            )
            best = next(iter(results.values()))
            self.trace = graph.explain(best[0][1])
            return (
                self.paths
                if target
                else "Story similarities · /why for shared contexts · /paths for routes\n"
                + self.story_rows
            )
        if t in ("/why", "why"):
            return self.trace
        if t in ("/gaps", "what might be missing"):
            if not self.last:
                return "Compare recorded worlds first."
            src, dst, left, rows = self.last
            if not rows:
                return "No candidates."
            tied = {x: r for s, x, r in rows if abs(s - rows[0][0]) < 1e-8}
            if self.choice and self.choice.kind == "role":
                tied = self.choice.items
            if len(tied) > 1:
                duties = missing_duties(left, tied)
                if not duties:
                    return "No shared gap to propose. Try /ask."
                return (
                    "Unrecorded for all tied roles · "
                    + ", ".join(describe(left[k]) for k in duties)
                    + ". Try /ask."
                )
            winner, right = next(iter(tied.items()))
            if not (left.keys() & right.keys()):
                return "Only an indirect link. Check the duties with /why before transferring a claim."
            proposals = []
            for k in missing_duties(left, tied):
                a, v, b = left[k]
                hint = "something"
                if b:
                    _, objects = self.mem.rank(src, b, dst)
                    if objects and (len(objects) == 1 or objects[0][0] > objects[1][0]):
                        hint = objects[0][1]
                proposals.append(
                    f"Could {winner} have a duty like “{describe(left[k])}”? Candidate object — {hint}."
                )
            return "\n".join(proposals) or "No unmatched outgoing duties."
        if t == "/contenders" and self.story_rows is not None:
            return self.story_rows or "No candidates."
        if t in ("/ask", "/contenders", "what would change your mind"):
            if not self.last:
                return "Compare two recorded worlds first."
            src, dst, left, rows = self.last
            if t == "/contenders":
                return (
                    "\n".join(f"{s:.3f}  {x}" for s, x, r in rows) or "No candidates."
                )
            if not rows:
                return "Which relation do these roles share?"
            tied = {x: r for s, x, r in rows if abs(s - rows[0][0]) < 1e-8}
            if len(tied) == 1:
                return "One leading role. Try /gaps to explore missing evidence."
            self.choice = Choice("role", tied, left)
            return self.choice.ask()
        if t.startswith("/"):
            return "Unknown command. Try /help."
        if t == "what do they all have in common":
            return (
                "Shared — " + ", ".join(sorted(self.common))
                if self.common
                else "No common pattern established."
            )
        if t.startswith(("does ", "did ")):
            self.clear()
            aux, query = t.split(" ", 1)
            verbs = set(PAST) if aux == "did" else STEMS.keys() - PAST.keys()
            for verb in sorted(verbs, key=lambda v: (-len(v), v)):
                stem = STEMS[verb]
                suffix = "" if verb == "barks" else " (.+)"
                if m := re.fullmatch(rf"(.+?) {re.escape(stem)}" + suffix, query):
                    a = noun(m[1])
                    b = noun(m[2]) if suffix else ""
                    self.topic = a
                    if verb == "chooses":
                        a, verb, b = b, "chosen by", a
                    found = [w for w, es in db.items() if (a, verb, b) in es]
                    if found:
                        return "Yes, in " + ", ".join(found) + "."
                    related = [
                        describe(e)
                        for es in db.values()
                        for e in es
                        if e[1:] == (verb, b)
                    ]
                    return "Unknown." + (
                        " Recorded instead — " + ", ".join(related) if related else ""
                    )
            return "Try Does a governor issue medical protocols? or Did a builder build a house?"
        if m := re.fullmatch(r"what is (.+)", t):
            role = noun(m[1])
            self.clear()
            self.topic = role
            return (
                "\n".join(
                    f"{w} — {describe(e)}."
                    for w, es in db.items()
                    for e in es
                    if e[0] == role
                )
                or "No description for " + role + "."
            )
        if m := re.fullmatch(r"who (?:in|on) (.+?) is (?:like|analogous to) (.+)", t):
            return self.compare(noun(m[2]), noun(m[1]))
        if m := re.fullmatch(
            r"(?:and|who would that be|who is that) (?:in|on) (.+)", t
        ):
            if not self.topic:
                return "Which role? Try What is a king?"
            return self.compare(self.topic, noun(m[1]))
        if t.startswith("and ") and self.question:
            options = followup(self.question, t)
            if len(options) != 1:
                return "Please repeat the full question."
            t = options[0]
        if m := re.fullmatch(r"who (reports to|belongs to|barks at|\w+) (.+)", t):
            v, b = m[1], noun(m[2])
            hits = [(w, e) for w, es in db.items() for e in es if e[1:] == (v, b)]
            self.clear()
            self.question = t
            if not hits:
                return "No recorded answer."
            if len(hits) == 1:
                self.topic = hits[0][1][0]
            self.trace = t + "?\n" + "\n".join(w + " — " + describe(e) for w, e in hits)
            return ", ".join(display(e[0]) for w, e in hits) + "."
        if "?" not in raw:
            return self.read_story(t) + "\nAsk What might happen next?"
        return "Try /help for question forms."


def main():
    session = Session()
    print("+ Poyaysis · /help for a guided conversation · /quit to exit")
    try:
        while True:
            line = input("> ")
            if not sys.stdin.isatty():
                print(line)
            if line.strip().lower() in ("/quit", "/exit"):
                break
            try:
                answer = session.respond(line)
            except (ValueError, OSError) as exc:
                answer = str(exc)
            for part in answer.splitlines():
                print("+", part)
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
