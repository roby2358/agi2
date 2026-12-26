"""Exchange verbs and clause order before interpreting an SVD direction."""

import json, itertools
from pathlib import Path
import numpy as np
from echo import (
    Daughter,
    torch,
    states,
    project,
    factors,
    dot,
    combine,
    ROOT as SOURCE,
    SONG,
)

ROOT = Path(__file__).resolve().parent
VERBS = "問答來去記忘笑走夢醒寫看"
PAIRS = ["".join(p) for p in itertools.combinations(VERBS, 2)]
ROLES = ["你我", "我你", "她我", "他我"]


def frames(cue):
    for pair, (partner, speaker), early, swap, control in itertools.product(
        PAIRS, ROLES, range(2), range(2), range(2)
    ):
        a, b = pair[:: 1 - 2 * swap]
        subject = "也" if control else partner
        left, right = subject + a, speaker + "也" + b
        if not early:
            left, right = right, left
        text = "~昨夜" + left + "。今夜" + right + "，" + speaker + cue
        yield text, text.index(a), text.index(b)


def score(m, ids, h, L, R, t):
    q, k = project(m, h)
    Q = q[:, t] @ L
    K = k @ R
    contributions = Q[:, None, :] * K / 128**0.5
    exact = dot(q[:, t : t + 1], k)[:, 0] + m.W["position.2"][t, : ids.shape[1]]
    logits = h[:, t] @ m.unembed.T + m.W["bias"][t]

    def votes(scores):
        p = combine(ids, logits[:, None, :], scores[:, None, :])[0][:, 0]
        p[:, 1] = 0
        return scores.argmax(-1), p.argmax(-1), p

    full = votes(exact)
    cut = votes(exact - contributions[:, :, 2])
    return contributions, exact, full, cut


def panel(m, L, R, cue):
    rows = list(frames(cue))
    ids = torch.tensor([m.encode(t) for t, _, _ in rows])
    assert not (ids == 1).any()
    a, b = [torch.tensor(x) for x in list(zip(*rows))[1:]]
    i = torch.arange(len(rows))
    h, _ = states(m, ids)
    c, s, full, cut = score(m, ids, h, L, R, ids.size(1) - 1)
    margin = s[i, a] - s[i, b]
    d = c[i, a] - c[i, b]
    vals = torch.cat([d, margin[:, None]], 1).reshape(
        len(PAIRS), len(ROLES), 2, 2, 2, 25
    )
    effects = (vals[:, :, :, :, 0] - vals[:, :, :, :, 1]).mean((1, 3)).numpy()
    by_pair = effects.mean(1)
    baseline = vals[:, :, :, :, 0].mean((0, 1, 3)).numpy()
    # Compare the same two tokens in the final distribution, with all copy votes.
    out = {}
    for label, mask in [("partner", i % 2 == 0), ("control", i % 2 == 1)]:

        def count(x):
            return int(x[mask].sum())

        out[label] = dict(
            n=count(mask),
            pointer_flips=count(full[0] != cut[0]),
            character_flips=count(full[1] != cut[1]),
            a_pointer_wins=[count(x[0] == a) for x in (full, cut)],
            a_beats_b=[
                count(x[i, ids[i, a]] > x[i, ids[i, b]]) for x in (full[2], cut[2])
            ],
            a_position_beats_b=[count(x > 0) for x in (margin, margin - d[:, 2])],
        )
    out.update(
        mean=by_pair.mean(0).tolist(),
        by_order=effects.mean(0).tolist(),
        positive=(by_pair > 0).sum(0).tolist(),
        pair_effects=by_pair.tolist(),
        raw_by_order=baseline.tolist(),
        by_role=(vals[:, :, :, :, 0] - vals[:, :, :, :, 1])
        .mean((0, 2, 3))[:, 2]
        .tolist(),
    )
    # Split the change in the product into query, predecessor key and verb key.
    q, k = project(m, h)
    u = (q[:, -1] @ L[:, 2]).reshape(-1, 2)
    delta = k[i, a] - k[i, b]
    parts = []
    for sl in (slice(64), slice(64, None)):
        v = (delta[:, sl] @ R[sl, 2]).reshape(-1, 2)
        parts.append(u.mean(1) * (v[:, 0] - v[:, 1]))
        parts.append(v.mean(1) * (u[:, 0] - u[:, 1]))
    terms = torch.stack([parts[1] + parts[3], parts[0], parts[2]], dim=1) / 128**0.5
    out["parts"] = terms.mean(0).tolist()
    out["parts_by_role"] = (
        terms.reshape(len(PAIRS), len(ROLES), 2, 2, 3).mean((0, 2, 3)).tolist()
    )
    assert np.isclose(sum(out["parts"]), out["mean"][2])
    return out


def main():
    m = Daughter.load("../ex76")
    texts = json.loads((SOURCE / "histories.json").read_text())
    ids = torch.tensor([m.encode(t) for t in texts])
    h, _ = states(m, ids)
    q, k = project(m, h)
    L, R = factors(q[:96], k[:96])
    L, R = L[:, :24], R[:, :24]
    result = dict(pairs=PAIRS, roles=ROLES)
    for cue in "也又":
        result[cue] = panel(m, L, R, cue)
    result["fit_counts"] = {c: int((ids[:96] == m.id[c]).sum()) for c in "我你她他也又"}
    # The motivating case, isolated from subsequent positions.
    j, t = SONG

    def example(text):
        x = torch.tensor([m.encode(text)])
        a, b = text.index("唱"), text.index("聽")
        z, _ = states(m, x)
        c, s, f, g = score(m, x, z, L, R, t)
        return dict(
            text=text,
            positions=[a, b],
            margin=float(s[0, a] - s[0, b]),
            d3=float(c[0, a, 2] - c[0, b, 2]),
            votes=[
                dict(
                    position=int(v[0][0]),
                    top=m.vocab[int(v[1][0])],
                    sing_hear=v[2][0, m.encode("唱聽")].tolist(),
                )
                for v in [f, g]
            ],
        )

    song = texts[j][: t + 1]
    result["song"] = [
        example(song),
        example(song.translate(str.maketrans("唱聽", "聽唱"))),
    ]
    # Delete just one contribution in the intact model on the second seed.
    tt = ids[96:]
    q, k = project(m, h[96:])
    s = dot(q, k) + m.W["position.2"][:64, :64].tril().masked_fill(
        ~torch.ones(64, 64, dtype=torch.bool).tril(), -torch.inf
    )
    logits = h[96:] @ m.unembed.T + m.W["bias"][:64]

    def decisions(scores):
        p = combine(tt, logits, scores)[0]
        p[:, :, 1] = 0
        return scores.argmax(-1), p.argmax(-1)

    orig = decisions(s)
    change = decisions(s - (q @ L[:, 2:3]) @ (k @ R[:, 2:3]).transpose(1, 2) / 128**0.5)
    result["natural"] = dict(
        n=96 * 63,
        flips=[int((x[:, 1:] != y[:, 1:]).sum()) for x, y in zip(orig, change)],
    )
    (ROOT / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
