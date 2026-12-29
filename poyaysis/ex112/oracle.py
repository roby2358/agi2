"""Executable rules. No matrices or probability scores."""

from itertools import product
from collections import deque

STATES = list(product((0, 1, 2), range(4), (False, True)))
STATES = [s for s in STATES if s[0] or not s[2]]
END = ["Mara entered", "Lina entered", "breach"]
ACTIONS = ["wait"] + [
    f"{verb} {name}"
    for name in ("Mara", "Lina")
    for verb in ("enter", "grant", "take", "release", "revoke")
]
NOISE = [
    "counterfeit Mara",
    "rumor Lina",
    "counterfeit Lina",
    "rumor Mara",
    "fake Mara",
    "pretend Lina",
    "fake Lina",
    "pretend Mara",
]


def step(s, a):
    if s in END or a == "wait":
        return s
    key, p, pledge = s
    verb, name = a.split()
    who = 1 if name == "Mara" else 2
    if verb == "enter":
        return END[who - 1] if key == who and p & who else s
    if verb == "grant":
        p |= who
    if verb == "revoke":
        p &= ~who
    if verb == "take" and key != who:
        if pledge:
            return END[2]
        key = who
    if verb == "release" and key == who:
        pledge = False
    if verb in ("counterfeit", "fake"):
        return END[2]
    return key, p, pledge


def execute(s, path):
    for a in path:
        s = step(s, a)
    return s


def bfs(start, target, actions):
    todo = deque([(start, ())])
    seen = {start}
    while todo:
        s, path = todo.popleft()
        if s == target:
            return path
        if s in END:
            continue
        for a in actions:
            t = step(s, a)
            if t not in seen:
                seen.add(t)
                todo.append((t, path + (a,)))
    return None
