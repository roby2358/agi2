#!/usr/bin/env python3
"""Relational memory, controlled language and compiled readers."""

import json
import re
import sys

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ex15.cases import worlds
from ex14.compiler import compile_maps
from ex28.events import read
from ex23.replay import load as frozen
from ex29.updates import resolve


def artifact(path):
    return json.loads((ROOT / path).read_text())


LANG = artifact("ex30/exchange.json")


def followup(previous, fragment):
    return resolve([previous], fragment, LANG["rules"])


RULES = artifact("ex35/rules.json")
PATCH = artifact("ex31/source.json")
SEEDS = {
    **worlds,
    "expedition": "A captain directs an expedition. A scientist directs an expedition.",
}
FAMILIES = {
    "leads": "rules leads runs commands directs",
    "manages": "administers manages oversees",
    "appoints": "appoints chooses",
}
VERBS = [
    "issues",
    "inspects",
    "follows",
    "guards",
    "helps",
    "greets",
    "calls",
    "designs",
    "designed",
    "built",
    "owns",
    "settles",
    "plans",
    "barks",
] + ["belongs to", "barks at"]
FAMILY = {v: k for k, vs in FAMILIES.items() for v in vs.split()}
VERBS = sorted(set(VERBS + list(FAMILY)), key=lambda x: (-len(x), x))
PATTERN = "|".join(map(re.escape, VERBS))


def noun(s):
    return re.sub(r"^(?:the|an?) ", "", s.strip())


def parse(s):
    s = " ".join(s.lower().split()).strip(".")
    if any(x in s.split() for x in ["not", "never", "no", "doesn't"]):
        raise ValueError("Negation unsupported. Use /undo to retract a turn.")
    if not s:
        raise ValueError("Empty sentence.")
    if " choose " in s or " is appointed by " in s:
        s = s.split(", ")[-1]
    if m := re.fullmatch(r"(.+) is appointed by (.+)", s):
        return noun(m[1]), "chosen by", noun(m[2])
    if m := re.fullmatch(r"(.+) choose(?:s)? (.+)", s):
        return noun(m[2]), "chosen by", noun(m[1])
    if m := re.fullmatch(r"(.+) barks", s):
        return noun(m[1]), "barks", ""
    if " is " in s:
        row = read(re.sub(r"\b(?:a|an|the) ", "", s), LANG["events"], LANG["groups"])
        if row and row[1] in VERBS:
            return tuple(row)
    if m := re.fullmatch(rf"(.+?) ({PATTERN}) (.+)", s):
        return noun(m[1]), m[2], noun(m[3])
    raise ValueError(f"Cannot parse “{s}”. Try /vocabulary.")


def features(edges, role):
    result = {}
    for a, v, b in edges:
        label = FAMILY.get(v, v)
        if v == "chosen by":
            label += " " + ("group" if b in RULES["groups"] else b)
        if a == role:
            result[label] = (a, v, b)
            for x, w, y in edges:
                if x == b and w == "belongs to":
                    result[label + " → belongs to"] = (x, w, y)
        if b == role:
            result["receives " + label] = (a, v, b)
    return result


def roles(edges):
    return {
        x: features(edges, x)
        for x in sorted({x for a, v, b in edges for x in (a, b) if x})
    }


def compile_pair(source, target):
    n = max(2, len(source), len(target))
    mat = np.zeros((n, n))
    for j, left in enumerate(source.values()):
        for i, right in enumerate(target.values()):
            mat[i, j] = len(left.keys() & right.keys()) / max(
                1, len(left.keys() | right.keys())
            )
    if not mat.any():
        return None
    eye = np.eye(n)
    head = compile_maps([mat], [], eye, eye, width=4, addresses=1)
    if not np.allclose(mat, head.ov().sum(0)):
        raise ArithmeticError("Compiled scores differ")
    return head


class Memory:
    def __init__(self):
        self.heads = frozen()
        with np.load(ROOT / "ex31/adapter.npz") as z:
            self.heads[PATCH["head"]].adapter = z["A"], z["B"]
        self.db = {}
        self.history = []
        self.cache = {}
        self.patched = False
        for name, s in SEEDS.items():
            self.add(name, s)
        self.history.clear()

    def add(self, name, s):
        return self.add_facts(name, [parse(x) for x in s.split(".") if x.strip()])

    def add_facts(self, name, edges):
        if not re.fullmatch(r"[a-z][a-z -]*", name):
            raise ValueError("Use a plain world name.")
        facts = list(dict.fromkeys(edges))
        if not facts:
            raise ValueError("Supply a sentence.")
        old = self.db.get(name, [])
        new = [e for e in facts if e not in old]
        if len(old) + len(new) > 64:
            raise ValueError("Limit of 64 facts per world.")
        if new:
            self.history.append((name, old))
            self.db[name] = old + new
            self.cache.clear()
        return new

    def toggle(self):
        self.history.append((None, self.patched))
        self.patched = not self.patched

    def undo(self):
        if not self.history:
            return "Nothing to undo."
        name, old = self.history.pop()
        if name is None:
            self.patched = old
        elif old:
            self.db[name] = old
        else:
            del self.db[name]
        self.cache.clear()
        return "Restored " + (name or "the fleet projection") + "."

    def fleet(self, role):
        left = self.heads["kingdom-pack"]
        right = self.heads["pack-fleet"]
        if role not in left.src:
            return None
        m = right.matrix(int(self.patched), True) @ left.matrix(hard=True)
        j = left.src.index(role)
        return right.dst[m[:, j].argmax()], left.query(role)

    def pair(self, src, dst):
        key = src, dst
        if key not in self.cache:
            source, target = roles(self.db[src]), roles(self.db[dst])
            self.cache[key] = (compile_pair(source, target), source, target)
        return self.cache[key]

    def rank(self, src, role, dst):
        head, source, target = self.pair(src, dst)
        if head is None:
            return source[role], []
        n = len(head.w["payload"])
        col = list(source).index(role)
        out = head.forward(
            np.eye(n)[[col]][None], np.array([[0]]), np.array([0]), hard=True
        )[0][0, : len(target)]
        rows = [
            (round(float(s), 12), x, target[x]) for s, x in zip(out, target) if s > 1e-8
        ]
        return source[role], sorted(rows, key=lambda t: (-t[0], t[1]))

    def export(self, path):
        arrays = {}
        manifest = {}
        for (src, dst), (head, left, right) in self.cache.items():
            if head is None:
                continue
            key = str(len(manifest))
            manifest[key] = [src, dst, list(left), list(right), head.info]
            arrays.update({key + "_" + k: v for k, v in head.w.items()})
        if not manifest:
            raise ValueError("Compare recorded worlds first.")
        with open(path, "xb") as file:
            np.savez_compressed(file, manifest=json.dumps(manifest), **arrays)
        return len(manifest)
