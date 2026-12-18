"""Role search over linked worlds. Ground truth is held outside Search."""

import heapq
import random
import sys
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ex16"))
from contest import Contest

WORDS = (
    (ROOT.parent / "semantic/resources/training/primer_words.txt").read_text().split()
)
ACTIONS = ("appoint", "elect", "rotate", "vacate", "inherit", "draw lots")


def make(size, seed, width=20, noise=0.12, overlap=1.0, shortcuts=1, twins=False):
    """Each role has six outgoing duties, each pointing at its world's anchor."""
    r = random.Random(seed)
    worlds = size // width
    assert worlds * width == size <= 10000 and worlds >= 8
    pool = WORDS + [f"word{i}" for i in range(max(0, size - len(WORDS)))]
    labels = r.sample(pool, size)
    pattern = [set(r.sample(range(32), 6)) for _ in range(width)]
    if twins:
        pattern[1] = pattern[0].copy()
    groups = []
    duties = {}
    for i in range(worlds):
        group = labels[i * width : (i + 1) * width]
        groups.append(group)
        for name, template in zip(group, pattern):
            keep = [v for v in sorted(template) if r.random() >= noise]
            duties[name] = set(
                keep + r.sample(sorted(set(range(32)) - template), 6 - len(keep))
            )
    # One isolated space. Adjacent worlds share a partial relation dictionary.
    adj = [{} for _ in groups]

    def connect(i, j):
        shared = frozenset(r.sample(range(32), round(overlap * 32)))
        adj[i][j] = adj[j][i] = shared

    for i in range(worlds - 1):
        connect(i, (i + 1) % (worlds - 1))
    for i in range(worlds - 1):
        for _ in range(shortcuts):
            options = sorted(set(range(worlds - 1)) - set(adj[i]) - {i})
            if options:
                connect(i, r.choice(options))
    dist = {0: 0}
    queue = deque([0])
    while queue:
        i = queue.popleft()
        for j in adj[i]:
            if j not in dist:
                dist[j] = dist[i] + 1
                queue.append(j)
    # Only the generator uses the original role indices.
    query = groups[0][0]
    cases = []
    for index, kind in enumerate(
        ["near", "middle", "far", "tie", "exception", "isolated", "empty"]
    ):
        depth = min([1, 3, 6, 3, 3, 0, 0][index], max(dist.values()))
        pool = [i for i in dist if dist[i] == depth]
        donor = r.choice(pool) if depth else worlds - 1
        a, b, c, d, e, f = r.sample(ACTIONS, 6)
        facts = {}
        truth = [a]
        valid = []
        if kind != "empty":
            facts[groups[donor][0]] = a
            valid.append(groups[donor][0])
        else:
            truth = []
        if kind == "tie":
            second = r.choice([i for i in dist if i not in (0, donor)])
            facts[groups[second][0]] = b
            valid.append(groups[second][0])
            truth.append(b)
        if kind == "exception":
            truth = [f]
        if kind not in ("empty", "isolated"):
            for k, action in enumerate((c, d, e, b if kind != "tie" else f), 1):
                other = r.choice(list(adj[0]) if k == 1 else list(dist)[1:])
                facts[groups[other][k]] = action
        cases.append(
            dict(
                kind=kind,
                facts=facts,
                truth=truth,
                valid=valid,
                distance=min(
                    (dist.get(i, 999) for i, g in enumerate(groups) if g[0] in valid),
                    default=999,
                ),
            )
        )
    for g in groups:
        r.shuffle(g)
    assert all(query not in c["facts"] for c in cases)
    return Search(groups, adj, duties, query), cases


class Search:
    def __init__(self, groups, adj, duties, query):
        self.groups, self.adj, self.duties, self.query = groups, adj, duties, query
        self.home = {x: i for i, g in enumerate(groups) for x in g}
        self.index = defaultdict(set)
        for name, verbs in duties.items():
            for v in verbs:
                self.index[self.home[name], v].add(name)
        self.cache = {}

    def step(self, name, j):
        if (name, j) not in self.cache:
            # ex16 score with one fixed obligation per source predicate.
            shared = self.adj[self.home[name]][j]
            scope = self.duties[name]
            visible = scope & shared
            hits = sorted(set().union(*(self.index[j, v] for v in visible)))
            maps = [(x, (), (), [((x, v), 1) for v in sorted(scope)]) for x in hits]
            contest = Contest(maps)
            observations = {(x, v): 1 for x in hits for v in visible & self.duties[x]}
            self.cache[name, j] = [
                (contest.score(i, observations)[1], x) for i, x in enumerate(hits)
            ]
        return self.cache[name, j]

    def routes(self, hops=6, beam=3, weak=False):
        """Enumerate simple space paths, optionally pruning by distinct roles per space."""
        heap = [(-1.0, 0, (self.query,), (0,))]
        kept = defaultdict(set)
        endpoints = defaultdict(list)
        rejected = {}
        expansions = 0
        while heap:
            neg, h, path, spaces = heapq.heappop(heap)
            name = path[-1]
            i = spaces[-1]
            if beam and (name in kept[i] or len(kept[i]) >= beam):
                rejected.setdefault(
                    name, [h, i, "repeat" if name in kept[i] else "beam"]
                )
                continue
            kept[i].add(name)
            if h:
                endpoints[name].append((-neg, path))
            if h >= hops:
                continue
            expansions += 1
            for j in self.adj[i]:
                if j in spaces:
                    continue
                for score, other in self.step(name, j):
                    value = min(-neg, score) if weak else -neg * score
                    heapq.heappush(
                        heap, (-value, h + 1, path + (other,), spaces + (j,))
                    )
        return dict(endpoints=endpoints, pruned=rejected, expanded=expansions)

    def explain(self, path):
        links = []
        for x, y in zip(path, path[1:]):
            a, b = self.home[x], self.home[y]
            verbs = sorted(self.duties[x] & self.duties[y] & self.adj[a][b])
            links.append(
                dict(
                    source=x,
                    target=y,
                    worlds=[a, b],
                    support=verbs,
                    ids=[f"{name}/{v}" for name in (x, y) for v in verbs],
                )
            )
        return links


def collect(routes, facts):
    # Deduplicate by terminal observation. Never count repeated paths as new votes.
    by_action = defaultdict(dict)
    for name, action in facts.items():
        options = routes["endpoints"].get(name, [])
        if options:
            score, path = max(options)
            by_action[action][name] = (score, path)
    return sorted(
        [
            (max(m.values())[0], act, max(m.values())[1], sorted(m))
            for act, m in by_action.items()
        ],
        key=lambda r: (-r[0], r[1]),
    )


def decide(ranking):
    if not ranking:
        return []
    return [act for s, act, _, _ in ranking if abs(s - ranking[0][0]) < 1e-10]
