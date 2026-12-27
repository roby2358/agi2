"""Factor the Whitman pointer into copy preference and conditional location."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp, softmax

from compile_model import indexed_chunks
from corpus import SPECIAL, START, V, decode, encode, split
from evaluate import Style, evaluation_batches
from lexical import draw, load_head, tokenizer
from model import WINDOW, generation_model, load, recent_window, vote_logits
from persistence import OPENINGS, score

ARMS = ("baseline", "source", "mass", "treatment")


def features(ids, t):
    """Compare suffix ending at t to suffix ending just before candidate j."""
    j = np.arange(len(ids))[None, :]
    q = t[:, None]
    visible = (j <= q) & (ids != START)
    match = visible.copy()
    history = np.zeros(match.shape, dtype=int)
    for k in range(min(3, len(ids) - 1)):
        match &= (q >= k) & (j > k) & (ids[q - k] == ids[j - k - 1])
        history += match
    lag = np.searchsorted([0, 2, 7, 31, 127], q - j)
    source = 2 * (6 * history + lag) + (ids < len(SPECIAL))
    span = np.searchsorted([7, 31, 127], t)
    gate = 2 * (4 * history.max(1) + span) + (ids[t] < len(SPECIAL))
    return visible, source, gate


def compile_tables(seqs):
    prior = np.bincount(np.concatenate([s[1:] for s in seqs]), minlength=V)
    prior = prior / prior.sum()
    exposed, hits = np.zeros((2, 48))
    repeats, chance, count = np.zeros((3, 32))
    for batch, targets, valid, _ in indexed_chunks(seqs, WINDOW, WINDOW // 2):
        for ids, y, keep in zip(batch, targets, valid):
            t = np.flatnonzero(keep)
            visible, source, gate = features(ids, t)
            same = visible & (y[t, None] == ids)
            copies = same.sum(1)
            exposed += np.bincount(source[visible], minlength=48)
            hits += np.bincount(
                source[same],
                np.broadcast_to(1 / copies.clip(1)[:, None], same.shape)[same],
                minlength=48,
            )
            # The chance a unigram draw is already somewhere in the prefix.
            _, first = np.unique(ids, return_index=True)
            new = np.zeros(len(ids))
            new[first] = prior[ids[first]]
            chance += np.bincount(gate, new.cumsum()[t], minlength=32)
            repeats += np.bincount(gate[copies > 0], minlength=32)
            count += np.bincount(gate, minlength=32)
    strength = np.clip((repeats - chance) / (count - chance + 16), 0, 1)
    location = np.log((hits + 1) / (exposed + 48))
    return strength, location


def channels(ids, t, vocab, copy, tables):
    visible, source, gate = features(ids, t)
    learned = np.isfinite(copy) & visible
    possible = learned.any(1)
    native = expit(logsumexp(copy, axis=1) - logsumexp(vocab, axis=1))
    strength, location = tables
    for mass, scores in ((native, copy), (strength[gate], location[source])):
        safe = np.where(learned, scores, -np.inf)
        safe[~possible] = 0
        yield mass * possible, softmax(safe, axis=1) * possible[:, None]


def combine(base, masses, shares):
    (native, positions), (gate, locations) = masses
    for name, m, w in zip(
        ARMS, (native, native, gate, gate), (positions, locations, positions, locations)
    ):
        yield name, (1 - m) * base + m * shares(w), m


def visible_matches(ids, t, target):
    return (ids == target[:, None]) & (np.arange(len(ids)) <= t[:, None])


def evaluate(seqs, model, tables):
    totals = {k: np.zeros(2) for k in ARMS}
    strata = {}
    n = 0
    for batch, y, valid, active in evaluation_batches(seqs, model):
        vocab, copy, _ = vote_logits(batch, active, True, False)
        for i, ids in enumerate(batch):
            t = np.flatnonzero(valid[i])
            n += len(t)
            target = y[i, t]
            v = vocab[i, t].astype(float)
            c = copy[i, t].astype(float)
            base = softmax(v, axis=1)[np.arange(len(t)), target]
            same = visible_matches(ids, t, target)
            strata_masks = {
                "separator": target < len(SPECIAL),
                "seen_piece": same.any(1) & (target >= len(SPECIAL)),
                "new_piece": ~same.any(1) & (target >= len(SPECIAL)),
            }
            for name, p, m in combine(
                base, channels(ids, t, v, c, tables), lambda w: (w * same).sum(1)
            ):
                loss = -np.log2(p)
                totals[name] += [loss.sum(), m.sum()]
                for group, mask in strata_masks.items():
                    strata.setdefault(group, {}).setdefault(name, np.zeros(2))[:] += [
                        loss[mask].sum(),
                        mask.sum(),
                    ]
    by_group = {
        group: {arm: float(bits / count) for arm, (bits, count) in row.items()}
        for group, row in strata.items()
    }
    print(by_group, flush=True)
    return (
        n,
        by_group,
        {k: float(a / n) for k, (a, b) in totals.items()},
        {k: float(b / n) for k, (a, b) in totals.items()},
    )


def generate(prompt, model, lex, tables, seed, arm):
    rng = np.random.default_rng(seed)
    if arm == "baseline":
        return draw(prompt, model, lex, rng, 96)
    history = list(prompt)
    model = generation_model(model, history)
    for step in range(96 + len(lex.attention)):
        legal = lex.allowed(history)
        ids, active = recent_window(history, model)
        v, c, _ = vote_logits(ids[None], active, True, True)
        v = np.where(legal, v[0], -np.inf).astype(float)
        c = np.where(legal[ids], c[0], -np.inf).astype(float)
        options = channels(ids, np.array([len(ids) - 1]), v, c, tables)
        for name, p, _ in combine(
            softmax(v[0]), options, lambda w: np.bincount(ids, w[0], minlength=V)
        ):
            if name == arm:
                break
        noise = rng.gumbel(size=V)
        token = int(np.argmax(np.where(legal, np.log(p + 1e-35) + noise, -np.inf)))
        history.append(token)
        if step >= 95 and lex.values[token, -1]:
            return history
    raise AssertionError("unfinished word")


def main():
    tok = tokenizer()
    train, held = split()
    tables = compile_tables([np.asarray(encode(tok, p)) for p in train])
    model, lex = load("loop"), load_head(tok)
    n, by_group, bits, mass = evaluate(
        [np.asarray(encode(tok, p)) for p in held], model, tables
    )
    print(n, bits, mass, flush=True)
    style = Style(train)
    anchors = [style.content(p) for p in OPENINGS]
    samples = []
    for seed in range(97300, 97303):
        for i, prompt in enumerate(OPENINGS):
            draws, margins = {}, {}
            for arm in ARMS:
                full = generate(encode(tok, prompt), model, lex, tables, seed, arm)
                draws[arm] = decode(tok, full)
                margins[arm] = score(style, anchors, i, draws[arm])
            samples.append(dict(prompt=prompt, seed=seed, draws=draws, margins=margins))
        print(seed, flush=True)
    summary = {}
    for arm in ARMS:
        summary[arm] = style.report([s["draws"][arm] for s in samples])
        summary[arm]["margin"] = float(
            np.mean(
                [s["margins"][arm] for s in samples if s["margins"][arm] is not None]
            )
        )
        print(arm, summary[arm])
    result = dict(
        n=n,
        strata=by_group,
        held_bits=bits,
        copy_mass=mass,
        summary=summary,
        samples=samples,
        strength=tables[0].tolist(),
        location=tables[1].tolist(),
    )
    Path(__file__).with_name("results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
