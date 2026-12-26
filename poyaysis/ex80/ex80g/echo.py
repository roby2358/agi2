"""Separate pointer geometry, FF routing and repeated-cue behavior."""

import json
from pathlib import Path
from intertwine import Daughter, torch, rms_norm, update

ROOT = Path(__file__).resolve().parent
SONG = (19, 57)


def states(m, ids, skip=None, replay=None, remove=None):
    x = m.embed[ids]
    for l in range(2):
        h = rms_norm(x)
        write = (
            replay
            if l == 1 and replay is not None
            else sum(update(m, h, l, i) for i in range(2))
        )
        x = x + write
        act = (rms_norm(x) @ m.W[f"layers.{l}.first"].T).relu()
        if remove is not None and l == remove[0]:
            act[:, :, remove[1]] = 0
        if l != skip:
            x = x + act @ m.W[f"layers.{l}.second"].T
    return rms_norm(x), write


def project(m, h):
    q = h @ m.W["pointer.q"].T
    k = h @ m.W["pointer.k"].T
    k = torch.cat(
        [torch.nn.functional.pad(k[:, :-1, :64], (0, 0, 1, 0)), k[:, :, 64:]], 2
    )
    return q, k


def factors(q, k):
    # SVD of all training query/key dot products via two small QR factors.
    a = torch.linalg.qr(q.flatten(0, 1), mode="r").R
    b = torch.linalg.qr(k.flatten(0, 1), mode="r").R
    u, s, v = torch.linalg.svd(a @ b.T)
    left = torch.linalg.solve(a, u * s.sqrt())
    right = torch.linalg.solve(b, v.T * s.sqrt())
    return left, right


def dot(q, k):
    return q @ k.transpose(1, 2) / 128**0.5


def parts(q, k, u, v):
    # Exact symmetric allocation of the bilinear interaction.
    avg = (q + u) / 2
    return torch.stack(
        [
            dot(q - u, (k + v) / 2),
            dot(avg[:, :, :64], (k - v)[:, :, :64]),
            dot(avg[:, :, 64:], (k - v)[:, :, 64:]),
        ]
    )


def center(s, mask):
    a = s.masked_fill(~mask, 0)
    return (a - a.sum(-1, keepdim=True) / mask.sum(-1, keepdim=True)).masked_fill(
        ~mask, 0
    )


def combine(ids, logits, scores):
    joint = torch.cat([logits, scores], -1).softmax(-1)
    p, copy = joint.split([logits.size(-1), ids.size(1)], -1)
    return p.scatter_add(2, ids[:, None, :].expand_as(copy), copy), copy


def letter(p):
    p = p.clone()
    p[:, :, 1] = 0
    return p.argmax(-1)


def main():
    m = Daughter.load("../ex76")
    texts = json.loads((ROOT / "histories.json").read_text())
    ids = torch.tensor([m.encode(t) for t in texts])
    h, write = states(m, ids)
    q, k = project(m, h)
    L, R = factors(q[:96], k[:96])
    n = ids.size(1)
    mask = torch.ones(n, n, dtype=torch.bool).tril()
    bias = m.W["position.2"][:n, :n].masked_fill(~mask, -torch.inf)
    raw = dot(q, k)
    logits = h @ m.unembed.T + m.W["bias"][:n]
    p, copy = combine(ids, logits, raw + bias)
    torch.testing.assert_close(p, m.forward(ids).exp(), atol=1e-12, rtol=1e-10)
    win = (raw + bias).argmax(-1)
    test = torch.zeros_like(ids, dtype=torch.bool)
    test[96:, 1:] = True
    # A previous occurrence of this cue followed by the selected position.
    succ = torch.nn.functional.pad(ids[:, :, None] == ids[:, None, :-1], (1, 0)) & mask
    eligible = succ.any(-1) & test
    doubled = eligible & (ids == ids.roll(1, 1))

    def match(w):
        return succ.gather(2, w.unsqueeze(-1)).squeeze(-1)

    def fraction(b):
        return float(b[test].double().mean())

    out = dict(prefixes=int(test.sum()), repeated=int(eligible.sum()), arms={}, song={})
    out["doubled"] = int(doubled.sum())
    target = center(raw, mask)[test].square().sum()

    def measure(name, s):
        alt = s + bias
        w = alt.argmax(-1)
        prob, c = combine(ids, logits, alt)
        change = (win != w) & test
        row = dict(
            flips=int(change.sum()),
            position=fraction(win == w),
            character=fraction(letter(p) == letter(prob)),
            explained=float(1 - center(raw - s, mask)[test].square().sum() / target),
            tv=float((p - prob).abs().sum(2)[test].mean() / 2),
        )
        out["arms"][name] = row
        song = {}
        for ch in "唱聽":
            tok = m.id[ch]
            song[ch] = [float(prob[SONG][tok]), float(c[SONG][ids[19] == tok].sum())]
        out["song"][name] = song
        return change, w

    measure("intact", raw)
    measure("position", torch.zeros_like(raw))
    for r in [8, 16, 24, 32, 48, 64, 128]:
        s = dot(q @ L[:, :r], k @ R[:, :r])
        if r == 128:
            torch.testing.assert_close(s, raw)
        measure(str(r), s)
    perm = torch.randperm(24, generator=torch.Generator().manual_seed(807))
    measure("shuffle", dot(q @ L[:, :24], k @ R[:, perm]))
    for name, skip, patch in [("FF0", 0, None), ("replay", 0, write), ("FF1", 1, None)]:
        u, v = project(m, states(m, ids, skip, patch)[0])
        alt = dot(u, v)
        change, w = measure(name, alt)
        if name == "FF0":
            first = change
        if name == "replay":
            out["restored"] = int((first & ~change).sum())
        delta = parts(q, k, u, v)
        torch.testing.assert_close(delta.sum(0), raw - alt)

        def at(idx):
            return delta.gather(
                -1, idx[None, :, :, None].expand(3, -1, -1, -1)
            ).squeeze(-1)

        dif = at(win) - at(w)
        for label, selected in [
            ("suppress", eligible & match(w) & ~match(win)),
            ("promote", eligible & ~match(w) & match(win)),
            ("all", change),
        ]:
            locations = selected.nonzero()
            vals = dif[:, selected]
            examples = []
            for j in vals.sum(0).argsort(descending=True)[:5]:
                a, b = locations[j].tolist()
                examples.append(
                    dict(
                        row=a,
                        prefix=texts[a][: b + 1],
                        bypass=int(w[a, b]),
                        intact=int(win[a, b]),
                        gap=vals[:, j].tolist(),
                    )
                )
            out["arms"][name][label] = dict(
                count=len(locations),
                doubled=int((selected & doubled).sum()),
                means=vals.mean(1).tolist(),
                examples=examples,
            )
    # Exploratory check. Does the FF0 write at this position alone explain the change?
    noff = states(m, ids, 0)[0]
    u, v = project(m, noff)
    for name, a, b in [("no_query", u, k), ("no_keys", q, v)]:
        measure(name, dot(a, b))
    for label, sel in [("double", doubled), ("other", eligible & ~doubled)]:
        stats = {}
        for name, a, b in [
            ("intact", q, k),
            ("FF0", u, v),
            ("no_query", u, k),
            ("no_keys", q, v),
        ]:
            s = dot(a, b) + bias
            winner = s.argmax(-1)
            pr, _ = combine(ids, logits, s)
            repeat = ids.gather(1, winner) == ids
            stats[name] = dict(
                successor=int((sel & match(winner)).sum()),
                repeat=int((sel & repeat).sum()),
                final_repeat=int((sel & (letter(pr) == ids)).sum()),
            )
        out[label] = stats
    (ROOT / "results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
