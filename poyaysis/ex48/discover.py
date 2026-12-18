"""Discover jointly varying subtrees in unlabeled reductions."""

from collections import defaultdict
from pathlib import Path
import json, sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "ex14"))
from compiler import Frozen, compile_maps


# A tree is an atom or [direction,result,argument]. Integers denote variables.
def shape(tree):
    if isinstance(tree, str):
        return "*"
    return tree[0], shape(tree[1]), shape(tree[2])


def induce(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(map(shape, row))].append(row)
    for examples in groups.values():
        columns = {}

        def generalize(trees):
            if isinstance(trees[0], str):
                return columns.setdefault(tuple(trees), len(columns))
            return [trees[0][0]] + [generalize([t[j] for t in trees]) for j in [1, 2]]

        rule = [generalize(list(ts)) for ts in zip(*examples)]
        yield rule


def matches(pattern, tree, env, loose=False):
    if isinstance(pattern, int):
        previous = env.setdefault(pattern, tree)
        return loose or previous == tree
    return (
        isinstance(tree, list)
        and tree[0] == pattern[0]
        and all(matches(pattern[j], tree[j], env, loose) for j in [1, 2])
    )


def select(rules, left, right, loose=False):
    for i, (a, b, _) in enumerate(rules):
        env = {}
        if matches(a, left, env, loose) and matches(b, right, env, loose):
            return i


def routing(rule):
    # Two seven-node inputs. Use the same routing for each feature channel.
    matrix = np.zeros((14, 14))
    sources = {}

    def index(tree, node, offset):
        key = tree if isinstance(tree, int) else tree[0]
        sources.setdefault(key, (node, offset))
        if isinstance(tree, list):
            for j in [1, 2]:
                index(tree[j], 2 * node + j, offset)

    index(rule[0], 0, 0)
    index(rule[1], 0, 7)

    def fill(tree, dest, source=None):
        if dest >= 7:
            return
        src, offset = source or sources[tree if isinstance(tree, int) else tree[0]]
        if src >= 7:
            return
        matrix[dest, offset + src] = 1
        for j in [1, 2]:
            if isinstance(tree, int):
                fill(tree, 2 * dest + j, (2 * src + j, offset))
            else:
                fill(tree[j], 2 * dest + j)

    fill(rule[2], 0)
    return matrix


def compile_rules(rows):
    rules = list(induce(rows))
    eye = np.eye(14)
    heads = compile_maps([routing(rule) for rule in rules], [], eye, eye, addresses=1)
    np.savez(HERE / "heads.npz", **heads.w)
    (HERE / "rules.json").write_text(
        json.dumps(dict(rules=rules, info=heads.info), indent=2) + "\n"
    )
    return rules


def load():
    meta = json.loads((HERE / "rules.json").read_text())
    with np.load(HERE / "heads.npz") as data:
        return meta["rules"], Frozen(dict(data), meta["info"], [])


def apply(heads, i, left, right):
    payload = np.vstack([left, right]).T
    address = np.zeros(len(payload), int)
    out = heads.forward(payload[:, None, :], address[:, None], address, group=i)[0]
    return out.T[:7]
