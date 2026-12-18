from align import compatible, execute, fit, search
from language import World, clause, question


def np_name(n):
    if n.endswith("protocols"):
        return n
    if n == "ceo":
        return "a CEO"
    return ("an " if n[0] in "aeiou" else "a ") + n


def say(edge):
    a, v, b = edge
    if v == "barks" and a == b:
        return f"{np_name(a)} barks"
    return f"{np_name(a)} {v} {np_name(b)}"


class Chat:
    def __init__(self, mode="hard", oracle=None):
        self.worlds = {}
        self.log = []
        self.mode = mode
        self.oracle = oracle
        self.reset()

    def reset(self, topic=None):
        self.topic = topic
        self.comparisons = {}
        self.last = None

    def teach(self, world, text, speaker="human"):
        world = world.lower()
        parsed = [(s.strip() + ".", *clause(s)) for s in text.split(".") if s.strip()]
        db = self.worlds.setdefault(world, World())
        event = {
            "turn": len(self.log) + 1,
            "world": world,
            "speaker": speaker,
            "text": text,
            "added": [],
        }
        for sentence, e, neg in parsed:
            record = {
                "turn": event["turn"],
                "sentence": sentence,
                "speaker": speaker,
                "edge": e,
                "negative": neg,
                "world": world,
            }
            db.add(e, neg, record)
            event["added"].append(record)
        self.log.append(event)
        self.reset(self.topic)

    def ask(self, text):
        if self.mode == "reset":
            self.reset()
        op, *args = question(text)
        event = {"turn": len(self.log) + 1, "text": text, "operation": [op, *args]}
        self.log.append(event)

        def done(answer, reply):
            event.update(
                answer=answer,
                reply=reply,
                topic=self.topic,
                comparison=list(self.comparisons),
            )
            return reply

        def clarify():
            return done("clarify", "Which role or comparison do you mean?")

        if op == "clarify":
            return clarify()
        if op in ("define", "check", "map"):
            role = args[0] or (self.topic and self.topic[1])
            sources = [
                w
                for w, d in self.worlds.items()
                if any(role in (a, b) for a, _, b in d.facts)
            ]
            if len(sources) != 1:
                return clarify()
            (src,) = sources
            left = self.worlds[src]
            if (src, role) != self.topic or op == "define":
                self.reset((src, role))
            self.last = None
            if op == "define":
                facts = sorted(e for e in left.facts if e[0] == role)
                if not facts:
                    return done("unknown", "I have no description.")
                return done(facts[0], say(facts[0]).capitalize() + ".")
            if op == "check":
                e = tuple(args)
                if e in left.denied:
                    return done("no", "No. " + left.denied[e]["sentence"])
                if left.has(e):
                    return done("yes", "Yes.")
                other = [
                    d.facts[t]
                    for d in self.worlds.values()
                    for t in d.facts
                    if t[1:] == e[1:]
                ]
                event["related"] = other
                prefix = "I know that " + say(other[0]["edge"]) + ". " if other else ""
                return done(
                    "unknown",
                    prefix + "I have no evidence that " + np_name(role) + " does.",
                )
            target = args[1]
            event["resolved"] = [src, role, target]
            if target not in self.worlds:
                return done("unknown", f"I have no facts about {np_name(target)} yet. Teach me with {target} | sentence.")
            if self.mode == "lookup":
                return done("unknown", "No stored correspondence.")
            right = self.worlds[target]
            if src not in left.alias or target not in self.worlds[target].alias:
                return done(
                    "unknown", "I need facts linking the roles to their organizations."
                )
            anchor = {src: target}
            candidates = search(left.facts, right.facts, anchor, self.mode != "blind")
            event["candidates"] = candidates
            choices = {m["nodes"].get(role) for m in candidates}
            if len(choices) > 1:
                return done(
                    "ambiguous",
                    "Which do you mean, "
                    + " or ".join(sorted(x for x in choices if x))
                    + "?",
                )
            if None in choices:
                return done("unknown", "No matching evidence.")
            m = candidates[0]
            oracle = self.oracle[(src, target)] if self.mode == "oracle" else None
            f, meta = fit(m, left.alias, right.alias, anchor, oracle)
            event["compiled"] = meta
            result = execute(f, meta, role, self.mode)
            if not result:
                return done("unknown", "No unique readout.")
            if result in choices:
                # Only use correspondences agreed on by all best matches.
                common = [
                    p for p in m["pairs"] if all(p in c["pairs"] for c in candidates)
                ]
                self.comparisons[target] = dict(common)
                self.last = (src, target, role, result, common, candidates)
            return done(result, np_name(result)[0].upper() + np_name(result)[1:] + ".")
        if op == "shared":
            if not self.comparisons:
                return clarify()
            role = self.topic[1]
            edges = set.intersection(*(set(m) for m in self.comparisons.values()))
            paths = []
            for a, v, b in sorted(edges):
                if a != role:
                    continue
                paths.append((v,))
                paths.extend((v, w) for c, w, d in sorted(edges) if c == b)
            event["patterns"] = paths
            for path in sorted(paths, key=len, reverse=True):
                if compatible(path[0], "administers"):
                    if path[1:] == ("belongs to",):
                        return done(
                            "subdivision",
                            "Each administers a subdivision of a larger organization.",
                        )
                    return done("administers", "Each administers something.")
            if paths:
                return done(paths[0][0], "Each " + paths[0][0] + " something.")
            return done("unknown", "No shared outgoing relation.")
        if not self.last:
            return clarify()
        src, target, role, result, pairs, candidates = self.last
        left, right = self.worlds[src], self.worlds[target]
        if op == "gap":
            for a, v, b in sorted(left.facts):
                proposals = set()
                for m in candidates:
                    n = m["nodes"]
                    proposals.add((n.get(a), m["verbs"].get(v, v), n.get(b)))
                if len(proposals) != 1:
                    continue
                (e,) = proposals
                if None not in e and e not in right.facts and e not in right.denied:
                    event["hypothesis"] = e
                    event["basis"] = left.facts[a, v, b]
                    return done(
                        e,
                        "Perhaps "
                        + say(e)
                        + ", by analogy with the fact that "
                        + say((a, v, b))
                        + ".",
                    )
            return done("unknown", "No supported proposal.")
        paths = [[(x, y)] for x, y in pairs if x[0] == role]
        if not paths:
            return clarify()
        path = max(
            (p + [q for q in pairs if q[0][0] == p[0][0][2]] for p in paths), key=len
        )
        event["evidence"] = [(left.facts[x], right.facts[y]) for x, y in path]

        def describe(i):
            return say(path[0][i]) + "".join(
                " which " + p[i][1] + " " + np_name(p[i][2]) for p in path[1:]
            )

        reason = describe(1) + " as " + describe(0) + "."
        event["missing_verb"] = {}
        rivals = {a for a, v, _ in right.facts if a != result and v != "belongs to"}
        for ((x, y),) in paths:
            if (x, y) not in path:
                event["evidence"].append((left.facts[x], right.facts[y]))
                reason += " Also, " + say(y) + " as " + say(x) + "."
            for a in sorted(rivals):
                if not any(c == a and w == y[1] for c, w, _ in right.facts):
                    event["missing_verb"].setdefault(a, y[1])
        for rival, missing in event["missing_verb"].items():
            reason += (
                " I have no evidence that "
                + np_name(rival)
                + " "
                + missing
                + " anything."
            )
        return done("explained", reason[0].upper() + reason[1:])
