import numpy as np
from experiment import PROBES
from occurrence import update, successors, windows
from spaces import margins, margin, credit, compare, embedding, corpus, evaluate
from joint import joint, leading
from select_space import select


def candidates(ops):
    pool = joint(ops)
    return dict(joint=leading(pool), closed=select(pool, ops, 64)[0])


def choose(train):
    fitting = [p for i, p in enumerate(train) if i % 10]
    _, _, held, _, ops = corpus(fitting, train[::10])
    scores = {
        name: float(credit(margin(embedding(space), held)).mean())
        for name, space in candidates(ops).items()
    }
    return dict(selected=max(scores, key=scores.get), scores=scores, n=len(held))


def writes(seqs, emb, prefix):
    e = emb.copy()
    e[0] = 0
    prior = successors(windows(seqs, 2), e)
    delta = update(seqs, e, prior, prefix.reshape(-1, 2), 1)
    return delta.reshape(len(prefix), 2, -1)


def contextual(data, space):
    vocab, seqs, held, _, _ = data
    emb = embedding(space)
    plain = margin(emb, held)
    delta = writes(seqs, emb, held[:, :, 6:8])
    shift = 16 * margins(delta, emb[held[:, :, 8]]) / 8
    own = credit(plain + shift)
    swap = credit(plain - shift)
    result = evaluate(data, space, credit(plain))
    result["static"] = result.pop("assignment")
    result["assignment"] = compare(seqs, held, own, credit(plain))
    result["exchanged"] = compare(seqs, held, swap, credit(plain))
    result["own_vs_exchanged"] = compare(seqs, held, own, swap)
    cues = np.array([[vocab[w] for w in p.split()] for p in PROBES])
    endings = np.stack([cues[:, :2], np.repeat(cues[:, 2:3], 2, axis=1)], axis=-1)
    effects = margins(writes(seqs, emb, endings), emb[cues[:, 3:]])
    result["probe_updates"] = dict(zip(PROBES, effects.tolist()))
    return result
