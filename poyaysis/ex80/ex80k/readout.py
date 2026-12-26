"""Exchange the two vocabulary contributions while holding position and last ID fixed."""

from collections import defaultdict
from pathlib import Path
import json
import math
from themes import Daughter, first, rms_norm, torch, update
from prepare import draw

ROOT = Path(__file__).resolve().parent


def terms(m, ids):
    x = first(m, ids)
    h = rms_norm(x)
    x = x + (update(m, h, 1, 0) + update(m, h, 1, 1))
    w = m.W
    pre = rms_norm(x)
    h = rms_norm(x + (pre @ w["layers.1.first"].T).relu() @ w["layers.1.second"].T)
    return (
        h @ w["output.word"],
        (h @ w["output.meaning"]) @ w["descriptors"],
        pre @ m.unembed.T,
    )


def matches(ids):
    rows = []
    for t in range(7, ids.shape[1]):
        by = defaultdict(list)
        for i, last in enumerate(ids[:, t].tolist()):
            by[last].append(i)
        for group in by.values():
            for i, j in zip(group[::2], group[1::2]):
                if not torch.equal(ids[i, :t], ids[j, :t]):
                    rows.extend([(i, t), (j, t)])
    return torch.tensor(rows).T


def alphabet(m):
    return torch.tensor([i > 1 and c.isalpha() for i, c in enumerate(m.vocab)])


def absent(m, ids):
    seen = torch.nn.functional.one_hot(ids, len(m.vocab)).bool().cummax(1).values
    return alphabet(m) & ~seen


def swap(x):
    return x.reshape(-1, 2, *x.shape[1:]).flip(1).flatten(0, 1)


def condition(z, mask):
    return z.masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0)


def summaries(scores, mask, keep):
    logs = {name: condition(z[keep], mask[keep]) for name, z in scores.items()}
    p = logs["full"].exp() * mask[keep]
    out = {}
    for name, lp in logs.items():
        q = lp.exp() * mask[keep]
        out[name] = dict(
            kl_bits=float((p * (logs["full"] - lp)).sum(1).mean() / math.log(2)),
            agreement=float((q.argmax(1) == p.argmax(1)).double().mean()),
            entropy_bits=float(-(q * lp).sum(1).mean() / math.log(2)),
        )
    return dict(pairs=int(keep.sum()) // 2, arms=out)


def examples(m, ids, i, t, scores, mask):
    z = scores["full"].masked_fill(~mask, -torch.inf)
    first_id = z.argmax(1)
    other = swap(first_id)
    selected = []
    for r in range(0, len(i), 2):
        if first_id[r] == other[r] or t[r] < 12:
            continue
        winners = [int(first_id[r]), int(other[r])]
        pair = dict(choices=m.decode(winners), prefixes=[])
        for k in (r, r + 1):

            def gap(name):
                a, b = scores[name][k, winners]
                return float(a - b)

            pair["prefixes"].append(
                dict(
                    text=m.decode(ids[i[k], : t[k] + 1].tolist()),
                    word=gap("word"),
                    descriptor=gap("descriptor"),
                    bias=gap("bias"),
                    total=gap("full"),
                )
            )
        selected.append(pair)
        if len(selected) == 10:
            break
    return selected


@torch.no_grad()
def examine(m, ids):
    raw = torch.cat([m.forward(b) for b in ids.split(24)])
    missing = absent(m, ids)
    p = raw.exp()
    mass = (p * missing).sum(-1)
    wins = missing.gather(2, p.argmax(-1, keepdim=True)).squeeze(-1)
    i, t = matches(ids)
    mask = missing[i, t] & swap(missing[i, t])
    batches = [terms(m, b) for b in ids.split(24)]
    word, desc, pre = [torch.cat(blocks)[i, t] for blocks in zip(*batches)]
    scores = readouts(word, desc, pre, m.W["bias"][t])
    err = (condition(scores["full"], mask) - condition(raw[i, t], mask)).abs().max()
    assert err < 1e-10
    letter = alphabet(m)[ids[i, t]]
    panels = {
        k: summaries(scores, mask, keep)
        for k, keep in [
            ("all", torch.ones_like(letter)),
            ("letter", letter),
            ("other", ~letter),
        ]
    }
    return dict(
        sequences=len(ids),
        positions=mass[:, 7:].numel(),
        absent_mass=float(mass[:, 7:].mean()),
        absent_wins=float(wins[:, 7:].double().mean()),
        max_log_error=float(err),
        panels=panels,
        examples=examples(m, ids, i, t, scores, mask),
    )


def readouts(word, desc, pre, bias):
    return dict(
        full=word + desc + bias,
        word=word,
        descriptor=desc,
        bias=bias,
        word_bias=word + bias,
        descriptor_bias=desc + bias,
        no_bias=word + desc,
        before_ff1=pre + bias,
        swap_word=swap(word) + desc + bias,
        swap_descriptor=word + swap(desc) + bias,
        swap_both=swap(word + desc) + bias,
    )


if __name__ == "__main__":
    m = Daughter.load("../ex76")
    ids = torch.cat([draw(m, 80110 + j, 48) for j in range(4)])
    result = examine(m, ids)
    (ROOT / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(result["panels"]["all"])
