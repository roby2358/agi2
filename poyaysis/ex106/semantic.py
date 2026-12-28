"""Compile one vocabulary attention head from unordered TinyStories."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.special import softmax

ROOT = Path(__file__).parent
STOP = set(
    """a an the and but so or if then when while as for of at on in into out to up down around through by from with without under over off near next behind across between before after until than about like
i me my mine myself you your yours yourself he him his himself she her hers herself we us our ours ourselves they them their theirs themselves it its itself
this these that those there here where who whose which what why how whatever
is am are was were be been being has have had having do does did done can could will would shall should may might must
not no yes never ever always just very too really still even also again once now only much more most some any many all few every both other another each one two first last little big
said say says asked ask told went go get got came come wanted want wants going going looked saw see put made make let let's didn't don't doesn't won't couldn't can't wasn't isn't wouldn't i'm it's that's i'll you're he's she's we're they're there's i'll well oh please
something someone everyone everything anything nothing thing things time day days long back away together then soon sometimes how much because though such yet suddenly finally right left way much enough""".split()
)
PROMPTS = (ROOT / "example.txt").read_text().splitlines()


def incidence(rows, lookup, width):
    docs = [np.unique(lookup[s]) for s in rows]
    lengths = np.array(list(map(len, docs)))
    cols = np.concatenate(docs)
    ids = np.repeat(np.arange(len(rows)), lengths)
    keep = cols >= 0
    return sparse.csr_matrix(
        (np.ones(keep.sum()), (ids[keep], cols[keep])), shape=(len(rows), width)
    )


def counts(docs):
    return (docs.T @ docs).toarray()


def affinity(c, n):
    f = c.diagonal()
    ratio = c * n / np.maximum(1, np.outer(f, f))
    score = np.log(ratio.clip(1)) * c / (c + 5)
    np.fill_diagonal(score, 0)
    return score


def compile_head(a, width):
    from run import top

    scores = np.log(a)
    scores -= scores.mean(1, keepdims=True)
    u, s = top(scores @ scores.T, width)
    q = u * np.sqrt(s) * width**0.25
    k = (scores.T @ u) / np.sqrt(s) * width**0.25
    joined = np.concatenate((q, k), axis=1)
    _, w = eigh(joined.T @ joined, subset_by_index=(width, 2 * width - 1))
    e = joined @ w
    wq, wk = np.split(w.T, 2, axis=1)
    return e, wq, wk


def logits(e, wq, wk):
    return (e @ wq) @ (e @ wk).T / np.sqrt(wq.shape[1])


def stream(score, prompt, length, seed):
    rng = np.random.default_rng(seed)
    anchor = score[prompt].mean(0)
    state = anchor.copy()
    result = []
    for _ in range(length):
        x = 0.65 * anchor + 0.35 * state
        x[list(prompt) + result] = -np.inf
        # Sample only the 16 highest-scoring available memory entries.
        top_ids = np.argsort(-x, kind="stable")[:16]
        word = int(rng.choice(top_ids, p=softmax(x[top_ids])))
        result.append(word)
        state = 0.5 * state + 0.5 * score[word]
    return result


def trials(docs, freq):
    rng = np.random.default_rng(106)
    order = np.argsort(freq)
    rank = np.argsort(order)
    rows = []
    for i in range(docs.shape[0]):
        ids = docs.indices[docs.indptr[i] : docs.indptr[i + 1]]
        if len(ids) < 3:
            continue
        a, b, c = rng.choice(ids, 3, replace=False)
        r = rank[c]
        near = order[max(0, r - 12) : r + 13]
        pool = near[~np.isin(near, ids)]
        if len(pool):
            rows.append((a, b, c, rng.choice(pool)))
    return np.array(rows)


def unseen_trials(docs, c):
    # Match the intruder on both training frequency and absence of direct edges.
    rng = np.random.default_rng(107)
    order = np.argsort(c.diagonal())
    ranks = np.argsort(order)
    cases = []
    for i in range(docs.shape[0]):
        ids = docs.indices[docs.indptr[i] : docs.indptr[i + 1]]
        absent = c[np.ix_(ids, ids)] == 0
        for index in rng.permutation(np.flatnonzero(absent.sum(1) >= 2)):
            target = ids[index]
            a, b = rng.choice(ids[absent[index]], 2, replace=False)
            r = ranks[target]
            near = order[max(0, r - 12) : r + 13]
            pool = near[(c[a, near] + c[b, near] == 0) & ~np.isin(near, ids)]
            if len(pool):
                cases.append((a, b, target, rng.choice(pool)))
                break
    return np.array(cases).reshape(-1, 4)


def evaluate(score, bank, masks):
    a, b, c, d = bank.T
    x = score[a, c] - score[a, d]
    y = score[b, c] - score[b, d]
    credit = lambda v: (v > 1e-10) + 0.5 * (np.abs(v) <= 1e-10)
    one = (credit(x) + credit(y)) / 2
    two = credit(x + y)
    out = {}
    for key, mask in masks.items():
        if not mask.any():
            continue
        diff = (two - one)[mask]
        out[key] = dict(
            n=len(diff),
            one=float(one[mask].mean()),
            two=float(two[mask].mean()),
            gain=float(diff.mean()),
            se=float(diff.std() / np.sqrt(len(diff))),
        )
    return out


def retention(score, bank, test):
    prompts = bank[:300, :2]
    generated = np.array([stream(score, p, 12, i) for i, p in enumerate(prompts)])
    hits = test[prompts[:, :, None], generated[:, None, :]]
    wrong = test[np.roll(prompts, 1, axis=0)[:, :, None], generated[:, None, :]]
    excess = (hits - wrong).mean(1)
    return dict(
        first=float(excess[:, :4].mean()),
        last=float(excess[:, -4:].mean()),
        distinct=int(len(np.unique(generated))),
        by_position=excess.mean(0).tolist(),
    )


def main():
    from run import load

    vocab, data = load()
    terms = [w for w in vocab if w not in STOP]
    ids = {w: i for i, w in enumerate(terms)}
    lookup = np.full(len(vocab) + 1, -1)
    for w, i in ids.items():
        lookup[vocab[w]] = i
    train = incidence(data[:90000], lookup, len(terms))
    test = incidence(data[90000:], lookup, len(terms))
    c = counts(train)
    a = softmax(affinity(c, train.shape[0]) / 0.35, axis=1)
    e, wq, wk = compile_head(a, 64)
    head = logits(e, wq, wk)
    np.savez(ROOT / "head.npz", terms=terms, e=e, wq=wq, wk=wk)
    order = np.random.default_rng(106).permutation(len(terms))
    bank = trials(test, c.diagonal())
    special = unseen_trials(test, c)
    i, j, k, l = bank.T
    unseen = c[i, k] + c[j, k] == 0
    masks = dict(
        all=np.ones(len(bank), bool),
        rare=c[i, k] + c[j, k] <= 5,
        unseen=unseen,
        both_unseen=unseen & (c[i, l] + c[j, l] == 0),
    )
    result = dict(
        words=len(terms),
        tv=float(np.abs(a - softmax(head, axis=1)).sum(1).mean() / 2),
        top1=float((a.argmax(1) == head.argmax(1)).mean()),
    )
    held = affinity(counts(test), test.shape[0])
    for name, score in [
        ("target", np.log(a)),
        ("head", head),
        ("shuffled", head[np.ix_(order, order)]),
    ]:
        cases = evaluate(score, bank, masks)
        if len(special):
            cases.update(
                evaluate(
                    score, special, dict(targeted_unseen=np.ones(len(special), bool))
                )
            )
        print(name, cases["all"], cases.get("targeted_unseen"), flush=True)
        result[name] = dict(
            cases=cases, retention=retention(score, bank, held), examples={}
        )
        for text in PROMPTS:
            if all(w in ids for w in text.split()):
                result[name]["examples"][text] = " ".join(
                    terms[t]
                    for t in stream(score, [ids[w] for w in text.split()], 12, 106)
                )
    (ROOT / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
